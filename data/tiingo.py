"""Tiingo end-of-day client and the local raw store.

The store holds exactly what the API returned, one parquet file per symbol. Raw OHLCV
plus `divCash` and `splitFactor` are the source of truth; vendor `adjClose` is kept for
cross-checking our own adjustment but is never the input to it. See `docs/spec/data.md`: a
back-adjusted price at date *t* embeds corporate actions that had not happened at *t*,
so any operator over price levels built on it is not point-in-time.

Refresh cannot be a naive incremental append. Tiingo restates a ticker's whole history
whenever a split or dividend lands, so newly fetched rows carrying `splitFactor != 1` or
`divCash > 0` invalidate everything already stored for that symbol and force a full
refetch.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

CACHE_DIR = Path(__file__).parent / "cache" / "tiingo"
#: Minimum seconds between requests. Tiingo's free tier caps hourly requests strictly
#: and a bare loop over ~900 symbols trips it; the paid tiers are far more generous, so
#: this is deliberately small and adjustable rather than conservative.
MIN_REQUEST_INTERVAL = float(os.environ.get("TIINGO_MIN_INTERVAL", "0.2"))
#: Statuses worth retrying: the rate limiter, and transient upstream failures.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 4
RETRY_BACKOFF = 2.0
MAX_RESPONSE_BYTES = 50 * 1024 * 1024
MAX_RESPONSE_ROWS = 20_000
SYMBOL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,31}$")

_last_request = 0.0


def _throttle() -> None:
    """Space requests out, so a long ingest does not trip the hourly cap."""
    global _last_request
    wait = MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


BASE_URL = "https://api.tiingo.com/tiingo/daily"
START_DATE = "2004-01-01"

#: Exactly the fields the EOD endpoint returns.
COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adjOpen",
    "adjHigh",
    "adjLow",
    "adjClose",
    "adjVolume",
    "divCash",
    "splitFactor",
]


class TiingoError(Exception):
    """The API refused a request or returned something unusable."""


def api_token() -> str:
    token = os.environ.get("TIINGO_API_KEY")
    if not token:
        raise TiingoError(
            "TIINGO_API_KEY is not set. Copy .env.example to .env and add your token."
        )
    return token


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env reader, so callers need no extra dependency."""
    path = path or Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class FetchResult:
    symbol: str
    frame: pd.DataFrame
    status: str  # "ok" | "empty" | "error"
    detail: str = ""


def _safe_symbol(symbol: str) -> str:
    if not SYMBOL_PATTERN.fullmatch(symbol):
        raise TiingoError(f"invalid symbol {symbol!r}")
    return symbol


def _to_frame(payload: list[dict[str, Any]]) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame(columns=COLUMNS).set_index("date")
    df = pd.DataFrame(payload)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()
    for col in COLUMNS:
        if col not in df:
            df[col] = pd.NA
    return df[COLUMNS].set_index("date").sort_index()


def fetch(
    symbol: str,
    session: requests.Session | None = None,
    start: str = START_DATE,
    end: str | None = None,
) -> FetchResult:
    """Fetch one symbol's daily bars. Network errors are reported, not raised."""
    try:
        symbol = _safe_symbol(symbol)
    except TiingoError as exc:
        return FetchResult(symbol, _to_frame([]), "error", str(exc))
    session = session or requests.Session()
    params = {"token": api_token(), "startDate": start}
    if end:
        params["endDate"] = end

    for attempt in range(MAX_RETRIES):
        _throttle()
        try:
            response = session.get(f"{BASE_URL}/{symbol}/prices", params=params, timeout=30)
        except requests.RequestException as exc:
            return FetchResult(symbol, _to_frame([]), "error", type(exc).__name__)
        # 429 is the rate limiter, and 5xx is usually transient. Both are worth waiting
        # out: an ingest of ~900 symbols that gives up on the first throttle leaves the
        # panel silently short of names rather than failing loudly.
        if response.status_code in RETRY_STATUS and attempt < MAX_RETRIES - 1:
            time.sleep(RETRY_BACKOFF * (2**attempt))
            continue
        break

    if response.status_code != 200:
        return FetchResult(symbol, _to_frame([]), "error", f"http{response.status_code}")
    length = response.headers.get("Content-Length")
    if length is not None and length.isdigit() and int(length) > MAX_RESPONSE_BYTES:
        return FetchResult(symbol, _to_frame([]), "error", "response too large")
    if len(response.content) > MAX_RESPONSE_BYTES:
        return FetchResult(symbol, _to_frame([]), "error", "response too large")
    try:
        payload = response.json()
    except ValueError:
        return FetchResult(symbol, _to_frame([]), "error", "invalid json")
    if not isinstance(payload, list) or not payload:
        return FetchResult(symbol, _to_frame([]), "empty", "no rows")
    if len(payload) > MAX_RESPONSE_ROWS or not all(
        isinstance(row, dict) and "date" in row for row in payload
    ):
        return FetchResult(symbol, _to_frame([]), "error", "invalid response schema")
    return FetchResult(symbol, _to_frame(payload), "ok")


def store_path(symbol: str, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"{_safe_symbol(symbol)}.parquet"


def read_stored(symbol: str, cache_dir: Path = CACHE_DIR) -> pd.DataFrame | None:
    path = store_path(symbol, cache_dir)
    return pd.read_parquet(path) if path.exists() else None


def write_stored(symbol: str, frame: pd.DataFrame, cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = store_path(symbol, cache_dir)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}-", dir=cache_dir)
    os.close(descriptor)
    path = Path(temporary)
    try:
        frame.to_parquet(path, compression="zstd")
        path.replace(target)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def has_corporate_action(frame: pd.DataFrame) -> bool:
    """True if any row carries a split or a dividend.

    Such a row means Tiingo has restated the whole series, so anything already stored
    for this symbol is stale regardless of its dates.
    """
    if frame.empty:
        return False
    split = pd.to_numeric(frame["splitFactor"], errors="coerce").fillna(1.0).ne(1.0).any()
    div = pd.to_numeric(frame["divCash"], errors="coerce").fillna(0.0).gt(0.0).any()
    return bool(split or div)


def refresh(
    symbol: str,
    session: requests.Session | None = None,
    cache_dir: Path = CACHE_DIR,
    end: str | None = None,
) -> FetchResult:
    """Bring one symbol's stored history up to date.

    Fetches only the unseen tail, then refetches the entire history if that tail
    contains a corporate action — because the action restates every earlier bar.
    """
    stored = read_stored(symbol, cache_dir)
    if stored is None or stored.empty:
        result = fetch(symbol, session, end=end)
        if result.status == "ok":
            write_stored(symbol, result.frame, cache_dir)
        return result

    resume = (stored.index.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tail = fetch(symbol, session, start=resume, end=end)
    if tail.status == "error":
        return tail
    if tail.frame.empty:
        return FetchResult(symbol, stored, "ok", "already current")

    if has_corporate_action(tail.frame):
        full = fetch(symbol, session, end=end)
        if full.status == "ok":
            write_stored(symbol, full.frame, cache_dir)
            return FetchResult(symbol, full.frame, "ok", "refetched after corporate action")
        return full

    merged = pd.concat([stored, tail.frame])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    write_stored(symbol, merged, cache_dir)
    return FetchResult(symbol, merged, "ok", f"appended {len(tail.frame)} rows")
