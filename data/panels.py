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
RESTRUCTURE_TABLE = REFERENCE_DIR / "gics_2018_restructure.csv"
SECTOR_TABLE = REFERENCE_DIR / "sp500_sectors.csv"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
VIX_CACHE = Path(__file__).parent / "cache" / "vix.csv"

PRICE_FIELDS = ("open", "high", "low", "close", "volume")
#: Drop dates where hardly anything traded — holidays and vendor artefacts.
MIN_COVERAGE = 0.5
#: Membership intervals starting here carry a reconstruction floor, not a real join date.
START_FLOOR = "2004-01-01"
#: Trailing window for the liquidity screen, and the within-date percentile below which
#: a name is treated as untradeable.
LIQUIDITY_WINDOW = 20
MIN_LIQUIDITY_PCT = 0.10
#: A one-day move beyond this that reverses the next day is a bad print, not a price.
MAX_DAILY_MOVE = 0.50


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

    def summary(self) -> pd.DataFrame:
        """Coverage by year, so a data problem is visible before it distorts a search.

        This existed as prose in the blueprint and nowhere as code, which meant nobody
        looked at it.
        """
        close = self.panels["close"]
        by_year = close.notna().sum(axis=1).groupby(close.index.year)
        sectors = self.sectors.nunique(axis=1).groupby(close.index.year)
        return pd.DataFrame(
            {
                "dates": close.notna().any(axis=1).groupby(close.index.year).sum(),
                "mean_names": by_year.mean().round(1),
                "min_names": by_year.min(),
                "max_names": by_year.max(),
                "sectors": sectors.max(),
            }
        )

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
    """Flat ticker -> sector, as classified today.

    Kept because several callers want the current label, but it is *not* what the panel
    is built from. See `sector_frame`, which is time-varying.
    """
    df = pd.read_csv(path)
    return pd.Series(df["sector"].values, index=df["ticker"].values)


def load_restructure(path: Path = RESTRUCTURE_TABLE) -> pd.DataFrame:
    """Reclassifications that took effect on a date, rather than retroactively."""
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "old_sector", "new_sector", "effective_date"])
    df = pd.read_csv(path)
    df["effective_date"] = pd.to_datetime(df["effective_date"])
    return df


def sector_frame(
    index: pd.DatetimeIndex,
    columns: pd.Index,
    sectors: pd.Series | None = None,
    restructure: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A date x ticker frame of sector labels, honouring reclassification dates.

    The reference tables carry `valid_from`/`valid_to`, but the panel was built by
    broadcasting one label across all dates — so every name that has ever been
    reclassified was ranked against the wrong peer group for the whole history.

    The September 2018 GICS restructure makes that concrete. Communication Services did
    not exist before 2018-09-24; on that date the whole Telecommunication Services sector
    was renamed into it and twenty-three names moved across from Information Technology
    and Consumer Discretionary — including Alphabet, Facebook, Disney, Comcast and
    Netflix, which is to say several of the largest weights in the index. A static map
    labels them Communication Services back to 2004, which is wrong twice over: those
    names are ranked against a peer group that did not exist, and the sectors they
    actually belonged to are left without them.

    Sector-neutrality is the invariant this whole system is built on, and it is only as
    good as the peer groups. This is not a refinement.
    """
    sectors = load_sectors() if sectors is None else sectors
    restructure = load_restructure() if restructure is None else restructure

    frame = pd.DataFrame({t: sectors.get(t, pd.NA) for t in columns}, index=index, columns=columns)
    for row in restructure.itertuples():
        if row.ticker not in frame.columns:
            continue
        # Only correct a name we can currently classify. Backfilling an old sector onto
        # a ticker with no reference entry would leave it labelled before the effective
        # date and unknown after it — half-classified, which is worse than unclassified:
        # the early half would silently join a peer group and the late half would not.
        if frame[row.ticker].isna().all():
            continue
        # The reference tables record where a name sits *now*, so the correction runs
        # backwards: before the effective date it belonged to the old sector.
        frame.loc[index < row.effective_date, row.ticker] = row.old_sector
    return frame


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


def liquidity_mask(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    window: int = LIQUIDITY_WINDOW,
    percentile: float = MIN_LIQUIDITY_PCT,
) -> pd.DataFrame:
    """False where a name is too thinly traded to hold a position in.

    The zombie filter catches prices that stopped moving; this catches names that still
    move but cannot absorb a trade. It matters more than the raw count suggests, because
    a cross-sectional alpha puts all of its capital in the tails of the ranking — so the
    least liquid names are exactly the ones it wants to hold most.

    The threshold is a within-date percentile of trailing median dollar volume, so it
    adapts to two decades of secular volume growth instead of drifting into
    meaninglessness the way a fixed dollar floor would.
    """
    dollar_volume = (close * volume).rolling(window, min_periods=window // 2).median()
    floor = dollar_volume.quantile(percentile, axis=1)
    return dollar_volume.ge(floor, axis=0) | dollar_volume.isna()


def outlier_mask(close: pd.DataFrame, max_move: float = MAX_DAILY_MOVE) -> pd.DataFrame:
    """False on a bar whose move is too large to be a price and too isolated to be news.

    A single bad print propagates through every operator that touches that date, and
    `cs_winsorize` lives inside the DSL, which is far too late — by then the bad value
    has already set the cross-sectional mean and standard deviation that everything else
    is measured against. Rank IC lives in the tails, so a handful of bad prints can
    dominate it.

    Only moves that reverse are dropped. A genuine repricing stays put; a typo does not,
    and requiring the reversal is what keeps real crash days in the panel.
    """
    returns = close.pct_change()
    spike = returns.abs() > max_move
    reverses = (returns * returns.shift(-1)) < -(max_move**2)
    return ~(spike & reverses)


def build_panels(
    tickers: list[str] | None = None,
    cache_dir: Path = CACHE_DIR,
    stale_run: int = STALE_RUN_DAYS,
    min_coverage: float = MIN_COVERAGE,
    vix: pd.Series | None = None,
    refresh_vix: bool = False,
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
    tradeable &= liquidity_mask(panels["close"], panels["volume"])
    tradeable &= outlier_mask(panels["close"])
    panels = {field: frame.where(tradeable) for field, frame in panels.items()}

    sectors = sector_frame(index, columns, sector_by_ticker).where(tradeable)

    # Cached by default. Reaching for the live CBOE file on every build made the panel
    # depend on a network call that has nothing to do with the pinning it exists for.
    vix_series = fetch_vix(refresh=refresh_vix) if vix is None else vix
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
