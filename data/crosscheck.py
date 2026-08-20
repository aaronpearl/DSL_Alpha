"""Checking our prices against somebody else's.

`outlier_mask` may only use same-day evidence, so it catches a close outside its own
bar and nothing subtler — a reversal is tomorrow's information and acting on it would be
lookahead. `reversal_candidates` records that evidence for review instead of applying it.
Neither notices a *sustained* error: a price simply wrong from a given date onward, a
mis-applied split, a stale series that never recovers.

Rank IC lives in the tails, so a handful of bad prints can dominate it. A second source
is the only way to notice.

Yahoo's chart endpoint is used because it needs no key and is independent of Tiingo.
Stooq was the original source, but made CSV history key-gated in 2026; treating its 404
page as “unavailable” made every release fail without identifying the obsolete source.
The check is a sample rather than the whole universe: the point is to detect a
*systematic* problem — an adjustment convention that disagrees, a survivorship artefact
— and fifty tickers answer that as well as five hundred.

Network-dependent, so it is a command rather than a test.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?period1=0&period2={period2}&interval=1d&events=history&includeAdjustedClose=true"
)
MAX_RESPONSE_BYTES = 20_000_000

#: Relative disagreement above which a date is called a mismatch. Loose enough to absorb
#: differing adjustment conventions on dividend dates, tight enough to catch a real error.
TOLERANCE = 0.02
#: Share of overlapping dates that may disagree before a ticker is reported.
MAX_MISMATCH_RATE = 0.05
#: A single return disagreement this large is a finding on its own. A mis-applied split
#: or a re-based series shows up as *one* enormous mismatch on the day it happens and
#: agreement everywhere else, so a rate threshold alone would never see it.
MAX_SINGLE_GAP = 0.10
MIN_AVAILABLE_RATE = 0.80
MAX_SUSPECT_SHARE = 0.05


class CrossCheckError(RuntimeError):
    """A cross-source report does not meet the snapshot release threshold."""


@dataclass
class CrossCheck:
    ticker: str
    overlapping: int = 0
    mismatches: int = 0
    max_gap: float = float("nan")
    excluded_cash_actions: int = 0
    error: str = ""

    @property
    def rate(self) -> float:
        return self.mismatches / self.overlapping if self.overlapping else float("nan")

    @property
    def suspect(self) -> bool:
        """Either persistent low-level disagreement, or one large one.

        Both matter and they look nothing alike: a wrong adjustment convention disagrees
        a little on many days, while a mis-applied split disagrees enormously on exactly
        one and agrees perfectly on either side of it.
        """
        if not self.overlapping:
            return False
        return self.rate > MAX_MISMATCH_RATE or (
            np.isfinite(self.max_gap) and self.max_gap > MAX_SINGLE_GAP
        )


def fetch_yahoo(symbol: str, session: requests.Session | None = None) -> pd.Series | None:
    """Adjusted daily closes from Yahoo, or None if the symbol is unavailable."""
    session = session or requests.Session()
    vendor_symbol = symbol.replace(".", "-")
    try:
        response = session.get(
            YAHOO_URL.format(symbol=vendor_symbol, period2=int(time.time())),
            headers={"User-Agent": "DSL-Alpha/0.1 independent-price-check"},
            timeout=30,
        )
    except requests.RequestException:
        return None
    if response.status_code != 200 or len(response.content) > MAX_RESPONSE_BYTES:
        return None
    try:
        payload = response.json()
        chart = payload["chart"]
        if chart.get("error") or not chart.get("result"):
            return None
        result = chart["result"][0]
        timestamps = result["timestamp"]
        adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not timestamps or len(timestamps) != len(adjusted):
        return None
    return (
        pd.Series(
            pd.to_numeric(pd.Series(adjusted), errors="coerce").to_numpy(dtype=float),
            index=pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize(),
            name=symbol,
        )
        .dropna()
        .sort_index()
    )


def compare(
    ours: pd.Series,
    theirs: pd.Series,
    tolerance: float = TOLERANCE,
    excluded_cash_actions: pd.DatetimeIndex | None = None,
) -> CrossCheck:
    """Compare two close series on their overlapping dates.

    Both are compared as *returns*, not levels. Adjustment conventions differ — Stooq and
    Tiingo do not have to agree on how far back a split is applied — but a return series
    is invariant to that, so a disagreement in returns is a real disagreement.
    """
    check = CrossCheck(ticker=str(ours.name))
    joined = pd.concat([ours.rename("ours"), theirs.rename("theirs")], axis=1).dropna()
    if len(joined) < 60:
        check.error = "too little overlap"
        return check

    a = joined["ours"].pct_change().dropna()
    b = joined["theirs"].pct_change().dropna()
    gap = (a - b).abs()
    if excluded_cash_actions is not None:
        excluded = gap.index.intersection(excluded_cash_actions)
        check.excluded_cash_actions = len(excluded)
        gap = gap.drop(excluded)
    check.overlapping = len(gap)
    check.mismatches = int((gap > tolerance).sum())
    check.max_gap = float(gap.max())
    return check


def cross_check(
    closes: pd.DataFrame,
    tickers: list[str],
    session: requests.Session | None = None,
    cash_action_dates: dict[str, pd.DatetimeIndex] | None = None,
) -> pd.DataFrame:
    """Compare a sample of our closes against Stooq's."""
    session = session or requests.Session()
    rows = []
    for ticker in tickers:
        theirs = fetch_yahoo(ticker, session)
        if theirs is None:
            rows.append(CrossCheck(ticker=ticker, error="unavailable"))
            continue
        rows.append(
            compare(
                closes[ticker].dropna(),
                theirs,
                excluded_cash_actions=(cash_action_dates or {}).get(ticker),
            )
        )
    return pd.DataFrame([vars(r) | {"rate": r.rate, "suspect": r.suspect} for r in rows])


def sample_tickers(closes: pd.DataFrame, n: int = 50, seed: int = 0) -> list[str]:
    """A random sample of names with enough history to compare."""
    usable = [c for c in closes.columns if closes[c].notna().sum() > 500]
    rng = np.random.default_rng(seed)
    return list(rng.choice(usable, size=min(n, len(usable)), replace=False))


def report_payload(
    frame: pd.DataFrame,
    *,
    snapshot: str,
    seed: int,
) -> dict[str, Any]:
    """Versioned, serializable data-quality evidence and its release decision."""
    total = len(frame)
    available = int(frame["error"].fillna("").eq("").sum()) if total else 0
    suspects = int(frame["suspect"].fillna(False).sum()) if total else 0
    available_rate = available / total if total else 0.0
    suspect_share = suspects / available if available else 1.0
    passed = available_rate >= MIN_AVAILABLE_RATE and suspect_share <= MAX_SUSPECT_SHARE
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "snapshot": snapshot,
        "seed": seed,
        "thresholds": {
            "return_gap_tolerance": TOLERANCE,
            "max_mismatch_rate": MAX_MISMATCH_RATE,
            "max_single_gap": MAX_SINGLE_GAP,
            "min_available_rate": MIN_AVAILABLE_RATE,
            "max_suspect_share": MAX_SUSPECT_SHARE,
        },
        "summary": {
            "sampled": total,
            "available": available,
            "suspects": suspects,
            "available_rate": available_rate,
            "suspect_share": suspect_share,
            "release_passed": passed,
        },
        "results": frame.replace({np.nan: None}).to_dict("records"),
    }


def write_report(payload: dict[str, Any], path: Path) -> Path:
    """Atomically persist a cross-source report so a snapshot can cite it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary).replace(path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def require_release_quality(payload: dict[str, Any]) -> None:
    if not payload.get("summary", {}).get("release_passed", False):
        summary = payload.get("summary", {})
        raise CrossCheckError(
            "cross-source validation failed: "
            f"available={summary.get('available_rate')}, "
            f"suspect={summary.get('suspect_share')}"
        )
