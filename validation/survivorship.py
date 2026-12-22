"""How much of the measured edge might be survivorship, and how much a purchase would buy.

The universe is reconstructed backwards from a mutable Wikipedia change log. That is a
known limitation and the decision was taken to defer buying a governed point-in-time
security master. **A deferral without a number attached is not a decision, it is an
omission**, so this module measures what is at stake.

Three things it reports, in increasing order of usefulness:

1. **Reconstruction provenance.** How many membership intervals begin at the
   reconstruction floor rather than at a real join date. A floored start is an artefact
   of not knowing when the name joined, not evidence that it joined then.
2. **Exposure.** Names leaving the index per year, how many of those stop trading at
   almost the same moment — a candidate hard delisting rather than an index rebalance —
   and what share of scored cells come from names that later left.
3. **A bound on the bias.** Mean within-sector IC for a reference alpha, recomputed with
   the final sessions of every leaver removed. The difference is the order of magnitude a
   governed universe would buy back, in the units the system actually optimises.

The third is the one that matters. Shumway's delisting bias is measured on Nasdaq
microcaps that vanish without warning; an S&P 500 constituent is normally *removed from
the index* before it dies, and dated membership already handles removal. So the residual
exposure here is plausibly small — but "plausibly" is exactly the word this module exists
to replace.

Run it: `python -m validation.survivorship`

It lives in `validation/` and not `data/` because it is a measurement, not an assembly
step — `data` may import only `dsl`, and this needs `backtesting` for the IC path. The
import-graph test made that call, not preference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import rank_ic_within_sector
from backtesting.returns import forward_returns
from data.panels import START_FLOOR, load_membership
from dsl import Context, evaluate_alpha, parse

#: Sessions between a name's removal from the index and its last price. Inside this, the
#: two events are the same event — the name stopped trading, rather than being rotated
#: out of the index while continuing to trade.
HARD_DELISTING_WINDOW = 5

#: Sessions before removal that a leaver's data is dropped for, when bounding the bias.
#: One month: long enough to contain the collapse that precedes a distressed removal,
#: short enough not to be simply "delete the leavers".
BIAS_WINDOW = 21

#: Reference alphas the bound is measured on. Published effects with known signs, so a
#: change in their IC is attributable to the universe rather than to the alpha.
BOUND_ALPHAS = (
    ("momentum_12_1", "cs_rank(ts_returns(ts_delay(close, 21), 231))"),
    ("reversal_1m", "cs_rank(ts_returns(close, 21))"),
)


@dataclass
class SurvivorshipReport:
    """Every number this module produces, and nothing derived elsewhere."""

    n_intervals: int = 0
    n_floored_starts: int = 0
    n_leavers: int = 0
    n_hard_delistings: int = 0
    leaver_cell_share: float = float("nan")
    by_year: pd.DataFrame = field(default_factory=pd.DataFrame)
    ic_bound: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def floored_share(self) -> float:
        return self.n_floored_starts / self.n_intervals if self.n_intervals else float("nan")

    @property
    def worst_relative_shift(self) -> float:
        """Largest |IC change| as a fraction of the IC, across the reference alphas.

        This is the decision number. Above roughly 0.10 the universe is contributing
        enough of the measured edge that a governed source should be bought rather than
        deferred.
        """
        if self.ic_bound.empty:
            return float("nan")
        return float(self.ic_bound["relative_shift"].abs().max())

    def summary(self) -> str:
        lines = [
            f"membership intervals      {self.n_intervals}",
            f"  starting at the floor   {self.n_floored_starts} ({self.floored_share:.1%})"
            "  <- reconstruction artefact, not a join date",
            f"  leaving the index       {self.n_leavers}",
            f"  stopping trading with   {self.n_hard_delistings} "
            f"(within {HARD_DELISTING_WINDOW} sessions of removal)",
            f"scored cells from leavers {self.leaver_cell_share:.2%}",
            "",
            f"bias bound — mean within-sector IC, leavers' final {BIAS_WINDOW} sessions removed:",
        ]
        for row in self.ic_bound.itertuples():
            lines.append(
                f"  {row.alpha:<16} {row.ic_full:+.5f} -> {row.ic_trimmed:+.5f}"
                f"   shift {row.shift:+.5f} ({row.relative_shift:+.1%})"
            )
        if np.isfinite(self.worst_relative_shift):
            lines.append("")
            lines.append(f"worst relative shift      {self.worst_relative_shift:.1%}")
        return "\n".join(lines)


def membership_provenance(membership: pd.DataFrame | None = None) -> tuple[int, int, int]:
    """`(intervals, floored starts, leavers)` from the reconstructed membership table."""
    membership = load_membership() if membership is None else membership
    floored = int((membership["start_date"] == pd.Timestamp(START_FLOOR)).sum())
    leavers = int(membership["end_date"].notna().sum())
    return len(membership), floored, leavers


def known_membership(membership: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """The table as it stood on `last`: later joins absent, later removals not yet made.

    The panel ends with the development period and the table does not. Without this, every
    name removed afterwards has no session after its removal and reads as a delisting.
    """
    known = membership[membership["start_date"] <= last].copy()
    known.loc[known["end_date"] > last, "end_date"] = pd.NaT
    return known


def leaver_last_bars(close: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """For each name that left the index, its removal date and its last traded session.

    A name whose price ends at its removal date stopped existing. One that keeps trading
    was rotated out — a different event with different bias implications, and conflating
    them is how a rebalance gets counted as a delisting.
    """
    index = pd.DatetimeIndex(close.index)
    rows = []
    for row in membership[membership["end_date"].notna()].itertuples():
        ticker = str(row.ticker)
        if ticker not in close.columns:
            continue
        traded = close[ticker].dropna()
        if traded.empty:
            continue
        removal = pd.Timestamp(row.end_date)  # type: ignore[arg-type]
        last_bar = pd.Timestamp(traded.index[-1])
        # Sessions, not calendar days: a two-day gap over a weekend is not a delay.
        after = int(((index > removal) & (index <= last_bar)).sum())
        rows.append(
            {
                "ticker": ticker,
                "removal": removal,
                "last_bar": last_bar,
                "sessions_after_removal": after,
                "hard_delisting": after <= HARD_DELISTING_WINDOW,
            }
        )
    return pd.DataFrame(rows)


def yearly_turnover(membership: pd.DataFrame) -> pd.DataFrame:
    """Index entries and exits per year, with the floored share of entries."""
    starts = membership["start_date"]
    entries = starts.groupby(starts.dt.year).size().rename("entered")
    floored = (
        (starts == pd.Timestamp(START_FLOOR))
        .groupby(starts.dt.year)
        .sum()
        .rename("of_which_floored")
    )
    ends = membership["end_date"].dropna()
    exits = ends.groupby(ends.dt.year).size().rename("left")
    return pd.concat([entries, floored, exits], axis=1).fillna(0).astype(int)


def _trimmed_context(ctx: Context, leavers: pd.DataFrame, window: int) -> Context:
    """`ctx` with each leaver's final `window` sessions before removal blanked.

    Only the panels are trimmed; sectors keep their labels, so a trimmed name simply has
    no value to rank rather than dropping out of its peer group and changing everyone
    else's denominator.
    """
    index = pd.DatetimeIndex(ctx.index)
    panels = {name: frame.copy() for name, frame in ctx.panels.items()}
    for row in leavers.itertuples():
        if row.ticker not in panels["close"].columns:
            continue
        removal = pd.Timestamp(row.removal)  # type: ignore[arg-type]
        position = int(index.searchsorted(removal))
        lo = max(0, position - window)
        for frame in panels.values():
            frame.iloc[lo : position + 1, frame.columns.get_loc(row.ticker)] = np.nan  # type: ignore[index]
    return Context(
        panels=panels,
        market=dict(ctx.market),
        sectors=ctx.sectors,
        min_names_per_sector=ctx.min_names_per_sector,
        warmup=ctx.warmup,
    )


def ic_bound(
    ctx: Context,
    leavers: pd.DataFrame,
    horizon: int = 5,
    window: int = BIAS_WINDOW,
    alphas: tuple[tuple[str, str], ...] = BOUND_ALPHAS,
) -> pd.DataFrame:
    """Mean within-sector IC with and without the leavers' final sessions.

    The difference is the bound: how much of the measured edge could be coming from names
    whose exit the reconstruction may be mistiming or missing.
    """
    fwd = forward_returns(ctx.panels["close"], horizon)
    trimmed = _trimmed_context(ctx, leavers, window)
    trimmed_fwd = forward_returns(trimmed.panels["close"], horizon)

    rows = []
    for name, source in alphas:
        expr = parse(source)
        full = float(rank_ic_within_sector(evaluate_alpha(expr, ctx), fwd, ctx.sectors).mean())
        cut = float(
            rank_ic_within_sector(
                evaluate_alpha(expr, trimmed), trimmed_fwd, trimmed.sectors
            ).mean()
        )
        shift = cut - full
        rows.append(
            {
                "alpha": name,
                "ic_full": full,
                "ic_trimmed": cut,
                "shift": shift,
                "relative_shift": shift / full if full else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def analyse(ctx: Context, membership: pd.DataFrame | None = None) -> SurvivorshipReport:
    """The whole report, as of the last session of `ctx`."""
    membership = load_membership() if membership is None else membership
    membership = known_membership(membership, ctx.index[-1])
    n_intervals, n_floored, n_leavers = membership_provenance(membership)

    close = ctx.panels["close"]
    leavers = leaver_last_bars(close, membership)
    hard = int(leavers["hard_delisting"].sum()) if not leavers.empty else 0

    present = close.notna()
    total_cells = int(present.to_numpy().sum())
    leaver_cols = [t for t in leavers["ticker"].tolist() if t in close.columns]
    leaver_cells = int(present[leaver_cols].to_numpy().sum()) if leaver_cols else 0

    return SurvivorshipReport(
        n_intervals=n_intervals,
        n_floored_starts=n_floored,
        n_leavers=n_leavers,
        n_hard_delistings=hard,
        leaver_cell_share=leaver_cells / total_cells if total_cells else float("nan"),
        by_year=yearly_turnover(membership),
        ic_bound=ic_bound(ctx, leavers) if not leavers.empty else pd.DataFrame(),
    )


def main() -> None:
    from data.panels_io import latest_snapshot, load_context

    path = latest_snapshot()
    print(f"snapshot {path.name}\n")
    report = analyse(load_context(path))
    print(report.summary())
    print("\nby year:")
    print(report.by_year.to_string())


if __name__ == "__main__":
    main()
