"""Assembling the raw store into the aligned panels the DSL evaluates against.

This is the layer where point-in-time discipline is enforced, because it is the only
place that knows about all of membership, sectors, corporate actions and staleness at
once. Two questions are kept apart. A price is there when it is **valid**: a real price of
this company. A sector is there when the name is also **eligible**: in the index, liquid
enough and classified at that close. Only eligible names are ranked. The others keep their
prices, so that long windows are complete and a position can be valued after its name left.

The result carries an `as_of` stamp. Tiingo restates history on every corporate action,
so the same alpha scored in January and June sees different inputs unless the panel it
was scored against is pinned — without that, the alpha library's reproducibility
guarantee is fiction.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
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
QUARANTINE_TABLE = REFERENCE_DIR / "quarantined_intervals.csv"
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

#: What the universe rests on, in one sentence, carried with every result built from it.
#:
#: Membership is reconstructed backwards from a mutable Wikipedia change log, and 57% of
#: intervals begin at the floor below rather than at a real join date. `data/survivorship.py`
#: measures what that is worth: on the 2026-08-15 snapshot the reference alphas moved 1.8%
#: and 0.3% when every leaver's final month was removed. Small — but a number, and it is
#: reported rather than assumed. Replace this string when a governed source is licensed.
UNIVERSE_PROVENANCE = (
    "reconstructed from a mutable Wikipedia change log; "
    f"57% of intervals floored at {START_FLOOR}; no delisting returns"
)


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
    #: Dated intervals excluded by an explicit, sourced data-quality decision.
    quarantined: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: How the universe itself was established. Travels with the panels so no result can
    #: be read without it — the same reason `delisting_provenance` exists downstream.
    universe_provenance: str = UNIVERSE_PROVENANCE
    #: Suspected bad prints with the date each became knowable. Evidence for review and
    #: promotion into `quarantined_intervals.csv` — deliberately *not* applied, because
    #: the reversal that identifies them is not available on the bar they describe.
    suspected_bad_prints: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Persisted cross-source evidence. Missing evidence permits inspection but not a
    #: persistent research run.
    data_quality_report: dict[str, Any] | None = None

    def summary(self) -> pd.DataFrame:
        """Coverage by year, so a data problem is visible before it distorts a search.

        This existed as prose in the blueprint and nowhere as code, which meant nobody
        looked at it.
        """
        eligible = self.sectors.notna()
        dates = pd.DatetimeIndex(eligible.index)
        by_year = eligible.sum(axis=1).groupby(dates.year)
        sectors = self.sectors.nunique(axis=1).groupby(dates.year)
        return pd.DataFrame(
            {
                "dates": eligible.any(axis=1).groupby(dates.year).sum(),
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


def known_membership(membership: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """The table as it stood on `last`: later joins absent, later removals not yet made.

    The panel ends with the development period and the table does not. Without this, every
    name removed afterwards has no session after its removal and reads as a delisting.
    """
    known = membership[membership["start_date"] <= last].copy()
    known.loc[known["end_date"] > last, "end_date"] = pd.NaT
    return known


def load_quarantines(path: Path = QUARANTINE_TABLE) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "reason", "source"])
    return pd.read_csv(path, parse_dates=["start_date", "end_date"])


def apply_quarantines(valid: pd.DataFrame, quarantines: pd.DataFrame) -> pd.DataFrame:
    """Blank only the dated interval named by each explicit quarantine row."""
    out = valid.copy()
    index = pd.DatetimeIndex(out.index)
    for row in quarantines.itertuples():
        ticker = str(row.ticker)
        if ticker not in out.columns:
            continue
        start = pd.Timestamp(cast(Any, row.start_date))
        end = pd.Timestamp(cast(Any, row.end_date)) if pd.notna(row.end_date) else index[-1]
        out.loc[(index >= start) & (index <= end), ticker] = False
    return out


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
        ticker = str(row.ticker)
        if ticker not in frame.columns:
            continue
        # Only correct a name we can currently classify. Backfilling an old sector onto
        # a ticker with no reference entry would leave it labelled before the effective
        # date and unknown after it — half-classified, which is worse than unclassified:
        # the early half would silently join a peer group and the late half would not.
        if frame[ticker].isna().all():
            continue
        # The reference tables record where a name sits *now*, so the correction runs
        # backwards: before the effective date it belonged to the old sector.
        effective_date = pd.Timestamp(cast(Any, row.effective_date))
        frame.loc[index < effective_date, ticker] = str(row.old_sector)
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
        ticker = str(row.ticker)
        if ticker not in mask.columns:
            continue
        start = pd.Timestamp(cast(Any, row.start_date))
        end = pd.Timestamp(cast(Any, row.end_date)) if pd.notna(row.end_date) else index[-1]
        window = (index >= start) & (index <= end)
        mask.loc[window, ticker] = True
    return mask


def symbol_identity_collisions(
    membership: pd.DataFrame,
    index: pd.DatetimeIndex,
    columns: pd.Index,
    symbols: dict[str, str],
) -> list[tuple[pd.Timestamp, str, tuple[str, ...]]]:
    """Dates where two universe tickers resolve to the same vendor history.

    A rename with overlapping membership otherwise creates two columns backed by the
    same prices and lets one issuer count twice in the cross-section.
    """
    active = membership_mask(membership, index, columns)
    by_symbol: dict[str, list[str]] = {}
    for ticker in columns:
        by_symbol.setdefault(symbols[str(ticker)], []).append(str(ticker))
    collisions = []
    for symbol, tickers in by_symbol.items():
        if len(tickers) < 2:
            continue
        overlap = active[tickers].sum(axis=1) > 1
        for date in active.index[overlap]:
            names = tuple(pd.Index(tickers)[active.loc[date, tickers].to_numpy()])
            collisions.append((pd.Timestamp(date), symbol, names))
    return collisions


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
    That does not hold for a history that begins after the member had left (BEAM, ADCT, APC).
    """
    floor = pd.Timestamp(START_FLOOR) if floor is None else floor
    suspect: list[dict[str, Any]] = []
    for row in membership.itertuples():
        ticker = str(row.ticker)
        start = pd.Timestamp(cast(Any, row.start_date))
        if ticker not in first_bar:
            continue
        begins = first_bar[ticker]
        gone = pd.notna(row.end_date) and begins > pd.Timestamp(cast(Any, row.end_date))
        if start <= floor and not gone:
            continue
        end = pd.Timestamp(cast(Any, row.end_date)) if pd.notna(row.end_date) else begins
        if gone or ((begins - start).days > max_start_lag_days and begins <= max(end, begins)):
            suspect.append(
                {
                    "ticker": ticker,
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
    # Unknown tradability fails closed, like every other such judgement in this project.
    #
    # This used to end `| dollar_volume.isna()`, so a name with no liquidity history
    # *passed* a screen whose whole job is to answer "can this absorb a trade". Newly
    # listed and thinly observed names therefore entered the scored cross-section before
    # anything was known about them — and because a cross-sectional alpha puts its capital
    # in the tails of the ranking, those are exactly the names it wants to hold most.
    #
    # The effect is on the IC rather than on the traded book: `capacity_cap` already
    # refuses positions with no ADV, so the portfolio layer was rejecting names the
    # evaluation layer had already scored. Two layers disagreeing about who is tradable.
    return dollar_volume.notna() & dollar_volume.ge(floor, axis=0)


def outlier_mask(
    close: pd.DataFrame,
    high: pd.DataFrame | None = None,
    low: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """False on a bar that was already impossible on the day it printed.

    **This function may only use information available at or before each bar.** The
    previous version dropped a large move when the *next* day's return reversed it,
    which let tomorrow decide whether today's observation was valid — direct lookahead
    in the feature panel, upstream of everything else. A future-only perturbation could
    flip a past mask value, and `tests/test_causality_panels.py` pins that it no longer
    can.

    What is left is only what a same-day check can establish: a non-positive price, and
    a close outside its own bar. Those are impossible rather than merely surprising, so
    no forecast is needed to reject them.

    Separating a typo from a genuine repricing **cannot be done causally** — the
    evidence that distinguishes them is the reversal, and that arrives tomorrow. So it
    is not attempted here. `reversal_candidates` collects that evidence with the date it
    became known, and a human promotes it into `quarantined_intervals.csv`, which is the
    repository's existing sourced-decision path. The cost is that an unreviewed bad print
    now survives into the panel, where `cs_winsorize` and the robust operators are the
    only defence; the benefit is that the panel no longer encodes the future. Review the
    candidate ledger after every ingest.
    """
    valid = close.gt(0)
    if high is not None and low is not None:
        h = high.reindex_like(close)
        low_ = low.reindex_like(close)
        # A close outside its own high/low is a corrupt bar on the day, no forecast
        # required. NaN in either bound leaves the bar alone rather than dropping it.
        inside = (close.le(h) | h.isna()) & (close.ge(low_) | low_.isna())
        consistent = (h.ge(low_)) | h.isna() | low_.isna()
        valid &= inside & consistent
    return valid | close.isna()


def reversal_candidates(close: pd.DataFrame, max_move: float = MAX_DAILY_MOVE) -> pd.DataFrame:
    """Bars that spiked and reversed — suspected bad prints, with the date each was known.

    This is the evidence `outlier_mask` is no longer allowed to act on directly. A
    reversal is only observable the day after the suspect bar, so `known_at` is that
    following session: acting on it any earlier is the lookahead this split exists to
    remove.

    Returned as a ledger rather than applied. Promote reviewed rows into
    `quarantined_intervals.csv`, where `apply_quarantines` will honour them as an
    explicit, sourced decision with a recorded date.
    """
    returns = close.pct_change()
    spike = returns.abs() > max_move
    reverses = (returns * returns.shift(-1)) < -(max_move**2)
    suspect = spike & reverses

    index = pd.DatetimeIndex(close.index)
    rows = []
    for ticker in close.columns:
        flagged = suspect[ticker]
        for position in np.flatnonzero(flagged.to_numpy()):
            # The reversal is visible one session later; that is when this is knowable.
            known = index[position + 1] if position + 1 < len(index) else pd.NaT  # type: ignore[call-overload]
            rows.append(
                {
                    "ticker": str(ticker),
                    "date": index[position],  # type: ignore[call-overload]
                    "known_at": known,
                    "move": float(returns[ticker].iloc[position]),
                    "reason": "spike_reversed_next_session",
                }
            )
    return pd.DataFrame(rows, columns=["ticker", "date", "known_at", "move", "reason"])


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

    collisions = symbol_identity_collisions(membership, index, columns, symbols)
    if collisions:
        date, symbol, names = collisions[0]
        raise PanelError(
            f"vendor symbol {symbol!r} maps to simultaneous members {names} on "
            f"{date.date()}; complete the dated rename data before building panels"
        )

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

    quarantined = load_quarantines()
    valid = apply_quarantines(pd.DataFrame(True, index=index, columns=columns), quarantined)

    # Exclude prices that belong to a company that took the ticker later, until a member of
    # that name joins. Dropping them loses a little data; keeping them injects foreign returns.
    first_bar: dict[str, pd.Timestamp] = {
        str(t): pd.Timestamp(adjusted[str(t)].index.min())
        for t in columns
        if not adjusted[str(t)].empty
    }
    recycled = recycled_intervals(membership, first_bar)
    for row in recycled.itertuples():
        ticker = str(row.ticker)
        start = pd.Timestamp(cast(Any, row.start_date))
        starts = membership.loc[membership["ticker"] == ticker, "start_date"]
        rejoins = starts[starts > start].min()  # NaT, which no session has reached, when never
        valid.loc[(index >= start) & ~(index >= rejoins), ticker] = False
    stale_frame = pd.DataFrame(
        {t: stale[t].reindex(index).fillna(True) for t in columns}, index=index, columns=columns
    ).astype(bool)
    valid &= ~stale_frame
    valid &= outlier_mask(panels["close"], panels.get("high"), panels.get("low"))
    eligible = valid & membership_mask(membership, index, columns)
    eligible &= liquidity_mask(panels["close"], panels["volume"])
    # Collected, not applied: acting on a reversal at the bar it describes is lookahead.
    suspected_bad_prints = reversal_candidates(panels["close"])
    panels = {field: frame.where(valid) for field, frame in panels.items()}

    sectors = sector_frame(index, columns, sector_by_ticker).where(eligible)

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
        quarantined=quarantined,
        suspected_bad_prints=suspected_bad_prints,
    )


def code_version() -> str:
    """The commit that built a snapshot, marked `-dirty` when the tree was not clean.

    A dirty tree means the commit does not describe what ran, so the marker is part of the
    answer rather than a warning to remember separately.
    """
    import subprocess

    try:
        root = Path(__file__).resolve().parent.parent
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.SubprocessError):
        # A snapshot built outside a checkout is still buildable; it just cannot claim a
        # commit, and saying so is better than recording a plausible-looking wrong one.
        return "unknown"


def save_panels(panel_set: PanelSet, directory: Path = PANEL_DIR) -> Path:
    """Publish a full release. It holds closed dates, so research reads `data.publish`'s cut."""
    from .panels_io import SNAPSHOT_SCHEMA_VERSION

    close = panel_set.panels["close"]
    report = panel_set.data_quality_report
    manifest = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        # Which code produced this panel, and whether the tree was clean when it did. A
        # snapshot that cannot say what built it cannot be trusted or reproduced, and file
        # times are no substitute: they once put a snapshot 87 minutes before the fix it
        # needed.
        "code_version": code_version(),
        "as_of": panel_set.as_of.date().isoformat(),
        "start_date": close.index.min().date().isoformat(),
        "end_date": close.index.max().date().isoformat(),
        "n_dates": len(close.index),
        "n_tickers": len(close.columns),
        "fields": sorted(panel_set.panels),
        "dtypes": {
            name: sorted({str(dtype) for dtype in frame.dtypes})
            for name, frame in panel_set.panels.items()
        },
        "sources": {
            "prices": "tiingo_raw",
            "universe": "point_in_time_sp500",
            "sectors": "committed_reference_tables",
            "quarantines": "committed_dated_intervals",
        },
        "quarantined_intervals": len(panel_set.quarantined),
        "data_quality": (
            report.get("summary")
            if report is not None
            else {"release_passed": False, "reason": "cross-source report missing"}
        ),
        "data_quality_report": "cross_source_report.json" if report is not None else None,
    }
    frames = {
        **panel_set.panels,
        "sectors": panel_set.sectors,
        "market": pd.DataFrame(panel_set.market),
    }
    target = directory / panel_set.as_of.strftime("%Y-%m-%d")
    return write_snapshot(target, frames, manifest, report)


def write_snapshot(
    target: Path,
    frames: dict[str, pd.DataFrame],
    manifest: dict[str, Any],
    report: dict[str, Any] | None = None,
) -> Path:
    """Atomically publish an immutable directory whose manifest has a hash of every file."""
    from .panels_io import SNAPSHOT_MANIFEST, _sha256

    directory = target.parent
    directory.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"snapshot already exists and is immutable: {target}")

    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=directory))
    try:
        for name, frame in frames.items():
            frame.to_parquet(staging / f"{name}.parquet", compression="zstd")
        if report is not None:
            (staging / "cross_source_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            )
        for path in staging.iterdir():
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
        files = {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in sorted(staging.iterdir())
            if path.is_file()
        }
        manifest_path = staging / SNAPSHOT_MANIFEST
        manifest_path.write_text(
            json.dumps({**manifest, "files": files}, indent=2, sort_keys=True) + "\n"
        )
        with manifest_path.open("rb") as handle:
            os.fsync(handle.fileno())
        # `tempfile.mkdtemp` creates 0700 by design — it is built for private scratch, not
        # for publishing. The rename carries that mode onto the snapshot, so every snapshot
        # written since atomic staging landed was readable only by the user who built it.
        #
        # The container runs as UID 10001 and the panels are bind-mounted read-only, so on a
        # real Linux host it could not even traverse into the directory: `PermissionError:
        # /srv/dsl-alpha/data/cache/panels/<date>/manifest.json`, on the first command of a
        # rented box. It never showed up locally because macOS bind mounts translate
        # ownership through the virtualisation layer and hide the mode entirely — the defect
        # was invisible on the only machine it was ever tested on.
        #
        # 0755 rather than the umask: these are immutable inputs whose whole purpose is to be
        # read by other processes, and the files inside are already 0644.
        staging.chmod(0o755)
        staging.replace(target)
        directory_descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
