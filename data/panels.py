"""Assembling the raw store into the aligned panels the DSL evaluates against.

This is the layer where point-in-time discipline is enforced, because it is the only
place that knows about all of membership, sectors, corporate actions and staleness at
once. A name contributes a value on a date only when it was an index member, was
actually trading, and has a sector to be ranked within.

The result carries an `as_of` stamp. Tiingo restates history on every corporate action,
so the same alpha scored in January and June sees different inputs unless the panel it
was scored against is pinned — without that, the alpha library's reproducibility
guarantee is fiction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from dsl import Context

from .adjust import STALE_RUN_DAYS, adjust_symbol, stale_mask
from .symbols import resolve_all
from .tiingo import CACHE_DIR, read_stored

REFERENCE_DIR = Path(__file__).parent / "reference"
PANEL_DIR = Path(__file__).parent / "cache" / "panels"
MEMBERSHIP_TABLE = REFERENCE_DIR / "sp500_membership.csv"
SECTOR_TABLE = REFERENCE_DIR / "sp500_sectors.csv"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
VIX_CACHE = Path(__file__).parent / "cache" / "vix.csv"

PRICE_FIELDS = ("open", "high", "low", "close", "volume")
#: Drop dates where hardly anything traded — holidays and vendor artefacts.
MIN_COVERAGE = 0.5
#: Membership intervals starting here carry a reconstruction floor, not a real join date.
START_FLOOR = "2004-01-01"


class PanelError(Exception):
    """The panels could not be assembled."""


@dataclass(frozen=True)
class PanelSet:
    panels: dict[str, pd.DataFrame]
    market: dict[str, pd.Series]
    sectors: pd.DataFrame
    as_of: pd.Timestamp
    #: Intervals excluded because the ticker had been reassigned to another company.
    recycled: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_context(self, min_names_per_sector: int = 5) -> Context:
        return Context(
            panels=dict(self.panels),
            market=dict(self.market),
            sectors=self.sectors,
            min_names_per_sector=min_names_per_sector,
        )


def load_membership(path: Path = MEMBERSHIP_TABLE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    if df.empty:
        raise PanelError(f"{path} is empty")
    return df


def load_sectors(path: Path = SECTOR_TABLE) -> pd.Series:
    df = pd.read_csv(path)
    return pd.Series(df["sector"].values, index=df["ticker"].values)


def fetch_vix(cache: Path = VIX_CACHE, refresh: bool = False) -> pd.Series:
    """Daily VIX closes from CBOE. Tiingo's EOD coverage excludes index data."""
    if refresh or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(VIX_URL, timeout=60)
        response.raise_for_status()
        cache.write_bytes(response.content)
    df = pd.read_csv(cache)
    date_col = next(c for c in df.columns if c.strip().upper().startswith("DATE"))
    close_col = next(c for c in df.columns if c.strip().upper().endswith("CLOSE"))
    out = pd.Series(
        pd.to_numeric(df[close_col], errors="coerce").values,
        index=pd.to_datetime(df[date_col], errors="coerce"),
        name="vix",
    )
    return out[out.index.notna()].sort_index()


def membership_mask(
    membership: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index
) -> pd.DataFrame:
    """True where a ticker was an index member on that date."""
    mask = pd.DataFrame(False, index=index, columns=columns)
    for row in membership.itertuples():
        if row.ticker not in mask.columns:
            continue
        end = row.end_date if pd.notna(row.end_date) else index[-1]
        window = (index >= row.start_date) & (index <= end)
        mask.loc[window, row.ticker] = True
    return mask


def recycled_intervals(
    membership: pd.DataFrame,
    first_bar: dict[str, pd.Timestamp],
    floor: pd.Timestamp | None = None,
    max_start_lag_days: int = 365,
) -> pd.DataFrame:
    """Membership intervals whose price history belongs to a different company.

    A ticker released after one company delists gets reassigned to another. Tiingo
    files everything under the current holder, so requesting `IR` returns the company
    that took the symbol in 2017, not the Ingersoll-Rand that was an index member from
    2010 — roughly 2,300 bars of somebody else's returns inside the old interval.

    The signal is a price history that begins long after a *known* join date. Intervals
    whose start sits on the reconstruction floor are skipped: those start dates are an
    artefact of not having pre-2004 index changes, so a late-starting file there is an
    ordinary IPO or spin-off (Mastercard 2006, Philip Morris 2008) rather than a reuse.
    """
    floor = pd.Timestamp(START_FLOOR) if floor is None else floor
    suspect = []
    for row in membership.itertuples():
        start = row.start_date
        if start <= floor or row.ticker not in first_bar:
            continue
        begins = first_bar[row.ticker]
        end = row.end_date if pd.notna(row.end_date) else begins
        if (begins - start).days > max_start_lag_days and begins <= max(end, begins):
            suspect.append(
                {
                    "ticker": row.ticker,
                    "start_date": start,
                    "end_date": row.end_date,
                    "first_bar": begins,
                    "days_late": (begins - start).days,
                }
            )
    return pd.DataFrame(
        suspect, columns=["ticker", "start_date", "end_date", "first_bar", "days_late"]
    )


def build_panels(
    tickers: list[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    stale_run: int = STALE_RUN_DAYS,
    min_coverage: float = MIN_COVERAGE,
    vix: pd.Series | None = None,
) -> PanelSet:
    """Assemble point-in-time panels from whatever the raw store holds."""
    membership = load_membership()
    sector_by_ticker = load_sectors()
    tickers = sorted(set(tickers if tickers is not None else membership["ticker"].unique()))
    symbols = resolve_all(tickers)

    adjusted: dict[str, pd.DataFrame] = {}
    stale: dict[str, pd.Series] = {}
    for ticker in tickers:
        raw = read_stored(symbols[ticker], cache_dir)
        if raw is None or raw.empty:
            continue
        adjusted[ticker] = adjust_symbol(raw)
        stale[ticker] = stale_mask(raw, stale_run)
    if not adjusted:
        raise PanelError(f"no stored symbols found under {cache_dir}")

    index = pd.DatetimeIndex(sorted(set().union(*(f.index for f in adjusted.values()))))
    columns = pd.Index(sorted(adjusted))

    panels = {
        field: pd.DataFrame(
            {t: adjusted[t][field].reindex(index) for t in columns}, index=index, columns=columns
        )
        for field in PRICE_FIELDS
    }

    # A date on which almost nothing traded is a vendor artefact, not a session.
    coverage = panels["close"].notna().mean(axis=1)
    keep = coverage >= min_coverage
    index = index[keep]
    panels = {field: frame.loc[index] for field, frame in panels.items()}

    tradeable = membership_mask(membership, index, columns)

    # Exclude intervals whose price history belongs to a company that took the ticker
    # later. Dropping them loses a little data; keeping them injects foreign returns.
    first_bar = {t: adjusted[t].index.min() for t in columns if not adjusted[t].empty}
    recycled = recycled_intervals(membership, first_bar)
    for row in recycled.itertuples():
        end = row.end_date if pd.notna(row.end_date) else index[-1]
        tradeable.loc[(index >= row.start_date) & (index <= end), row.ticker] = False
    stale_frame = pd.DataFrame(
        {t: stale[t].reindex(index).fillna(True) for t in columns}, index=index, columns=columns
    ).astype(bool)
    tradeable &= ~stale_frame
    panels = {field: frame.where(tradeable) for field, frame in panels.items()}

    sectors = pd.DataFrame(
        {t: sector_by_ticker.get(t, pd.NA) for t in columns}, index=index, columns=columns
    ).where(tradeable)

    vix_series = fetch_vix() if vix is None else vix
    market = {"vix": vix_series.reindex(index).ffill()}

    return PanelSet(
        panels=panels,
        market=market,
        sectors=sectors,
        as_of=pd.Timestamp.today().normalize(),
        recycled=recycled,
    )


def save_panels(panel_set: PanelSet, directory: Path = PANEL_DIR) -> Path:
    """Pin a panel set on disk under its as-of date, for reproducible scoring."""
    target = directory / panel_set.as_of.strftime("%Y-%m-%d")
    target.mkdir(parents=True, exist_ok=True)
    for name, frame in panel_set.panels.items():
        frame.to_parquet(target / f"{name}.parquet", compression="zstd")
    panel_set.sectors.to_parquet(target / "sectors.parquet", compression="zstd")
    pd.DataFrame(panel_set.market).to_parquet(target / "market.parquet", compression="zstd")
    return target
