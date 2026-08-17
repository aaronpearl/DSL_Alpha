"""W12 — monotonicity as a decision with states, not a float that might be `None`.

Three problems with the single Spearman correlation this replaces.

**It cannot say "I do not know."** A jumbled middle and a degenerate bucketing produce
similar numbers, and an unmeasured gate produced `None`, which readers took for failure.
Every outcome here is one of `PASS`, `FAIL`, `INSUFFICIENT_DATA`, `DEGENERATE_BUCKETS`,
`NOT_REACHED` or `ERROR`, and `INSUFFICIENT_DATA` fails closed for admission.

**Global quantiles contradict a sector-neutral signal.** The root contract leaves the
signal with zero cross-sector variation, so cutting the whole universe into five buckets
mixes sectors in a way the strategy never trades. Buckets are formed **within sector** and
aggregated afterwards.

**One rank correlation over five points has no uncertainty attached.** Five buckets give a
Spearman of ±1.0 far too easily. Reported alongside it: adjacent-step consistency, the
top-minus-bottom spread with dependence-aware inference, per-bucket counts, and a
bootstrap interval — so a gate can be set on a lower bound rather than a point estimate.

Monotonicity stays **out of search fitness**. It is defined against returns, so it cannot
follow the magnitude term onto a residual series, and a binary decision on more data is a
cleaner statement than a discount computed on the wrong object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import newey_west_tstat

from .ledger import GateStatus

#: Buckets. Five is the usual choice; the report includes a sensitivity across 3/5/10
#: because a conclusion that only holds at one bin count is a bin-count artefact.
DEFAULT_QUANTILES = 5
#: Names a sector-date needs before it can be cut into buckets at all. Below this the
#: buckets are not estimates, they are individual stocks wearing bucket labels.
MIN_NAMES_PER_BUCKET = 3
#: Scored dates below which nothing here is worth computing.
MIN_DATES = 60
#: Bootstrap draws for the spread interval, and the block length preserving the label
#: overlap that makes neighbouring days dependent.
BOOTSTRAP_DRAWS = 500
BLOCK = 20


@dataclass
class MonotonicityReport:
    """What the quantile response looked like, and whether it decides anything."""

    status: GateStatus = GateStatus.NOT_REACHED
    #: Spearman of bucket number against mean bucket return, oriented by the IC sign.
    rank_correlation: float = float("nan")
    #: Share of adjacent bucket steps moving in the expected direction. Robust where the
    #: rank correlation is brittle over five points.
    adjacent_consistency: float = float("nan")
    #: Top minus bottom bucket, per date, and its dependence-aware t-statistic.
    spread_mean: float = float("nan")
    spread_tstat: float = float("nan")
    spread_lower: float = float("nan")
    spread_upper: float = float("nan")
    #: Mean return per bucket, and how many (date, sector) cells contributed.
    bucket_means: dict[int, float] = field(default_factory=dict)
    bucket_counts: dict[int, int] = field(default_factory=dict)
    n_dates: int = 0
    reason: str = ""

    @property
    def decided(self) -> bool:
        return self.status.was_measured

    def summary(self) -> str:
        if not self.decided:
            return f"{self.status.value}: {self.reason or 'not evaluated'}"
        return (
            f"{self.status.value}  rho={self.rank_correlation:+.3f}  "
            f"adjacent={self.adjacent_consistency:.0%}  "
            f"spread={self.spread_mean:+.5f} (t={self.spread_tstat:+.2f}, "
            f"[{self.spread_lower:+.5f}, {self.spread_upper:+.5f}])  n={self.n_dates}"
        )


def within_sector_buckets(
    signal: pd.DataFrame,
    sectors: pd.DataFrame,
    n_quantiles: int = DEFAULT_QUANTILES,
    min_names: int = MIN_NAMES_PER_BUCKET,
) -> pd.DataFrame:
    """Bucket labels 1..n formed inside each `(date, sector)` group.

    Global buckets would cut across sectors, which a sector-neutral signal has no
    variation along — so the resulting ordering would be dominated by whichever sector
    happened to rank high that day, which the strategy never trades.
    """
    labels = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for sector in pd.unique(sectors.to_numpy().ravel()):
        if sector is None or (isinstance(sector, float) and np.isnan(sector)):
            continue
        mask = sectors.eq(sector)
        inside = signal.where(mask)
        counts = inside.notna().sum(axis=1)
        # Ranks scaled to [0, 1) then cut into n bins, which handles ragged group sizes
        # without assuming every sector has the same number of names on every date.
        ranks = inside.rank(axis=1, pct=True, method="first")
        binned = np.ceil(ranks * n_quantiles).clip(1, n_quantiles)
        # `method="first"` breaks ties by column order, so a signal that is constant
        # within a group still gets sorted into buckets — an ordering invented from the
        # column layout rather than measured. A group needs at least as many distinct
        # values as buckets before any bucketing means anything.
        distinct = inside.nunique(axis=1)
        usable = (counts >= n_quantiles * min_names) & (distinct >= n_quantiles)
        labels = labels.where(~mask, binned.where(usable, np.nan))  # type: ignore[attr-defined]
    return labels


def assess_monotonicity(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    sectors: pd.DataFrame,
    ic_sign: float = 1.0,
    n_quantiles: int = DEFAULT_QUANTILES,
    min_dates: int = MIN_DATES,
    min_consistency: float = 0.5,
    seed: int = 0,
) -> MonotonicityReport:
    """Decide whether the quantile response is ordered, with a state and an interval.

    `ic_sign` orients the expectation: a reliably negative alpha should show returns
    *falling* across buckets, and testing it for a rising response would fail it for
    having the sign it was selected for.
    """
    buckets = within_sector_buckets(signal, sectors, n_quantiles)
    if not buckets.notna().any().any():
        return MonotonicityReport(
            status=GateStatus.DEGENERATE_BUCKETS,
            reason=f"no (date, sector) group had {n_quantiles * MIN_NAMES_PER_BUCKET} names",
        )

    per_bucket = {q: fwd.where(buckets == q).mean(axis=1) for q in range(1, n_quantiles + 1)}
    frame = pd.DataFrame(per_bucket)
    usable = frame.dropna(how="any")
    if len(usable) < min_dates:
        return MonotonicityReport(
            status=GateStatus.INSUFFICIENT_DATA,
            n_dates=len(usable),
            reason=f"{len(usable)} complete dates, need {min_dates}",
        )

    means = usable.mean() * float(np.sign(ic_sign) or 1.0)
    counts = {q: int(fwd.where(buckets == q).notna().sum().sum()) for q in per_bucket}

    if means.nunique() < 2:
        return MonotonicityReport(
            status=GateStatus.INSUFFICIENT_DATA,
            n_dates=len(usable),
            reason="every bucket has the same mean return",
        )

    rho = float(
        pd.Series(means.index, dtype=float).corr(pd.Series(means.to_numpy()), method="spearman")
    )
    steps = np.diff(means.to_numpy())
    adjacent = float((steps > 0).mean()) if steps.size else float("nan")

    spread = (usable[n_quantiles] - usable[1]) * float(np.sign(ic_sign) or 1.0)
    lower, upper = _block_bootstrap_interval(spread.to_numpy(), seed=seed)

    # The decision rests on adjacent consistency and a spread interval that excludes
    # zero, not on the rank correlation alone: over five points a Spearman of 1.0 is
    # cheap, and a single reordered pair drops it to 0.9 without meaning much.
    ordered = np.isfinite(adjacent) and adjacent >= min_consistency
    status = GateStatus.PASS if ordered and lower > 0 else GateStatus.FAIL
    return MonotonicityReport(
        status=status,
        rank_correlation=rho,
        adjacent_consistency=adjacent,
        spread_mean=float(spread.mean()),
        spread_tstat=newey_west_tstat(spread, lags=5),
        spread_lower=lower,
        spread_upper=upper,
        bucket_means={int(q): float(v) for q, v in means.items()},  # type: ignore[call-overload]
        bucket_counts=counts,
        n_dates=len(usable),
        reason="" if status is GateStatus.PASS else "ordering or spread interval failed",
    )


def _block_bootstrap_interval(
    values: np.ndarray, draws: int = BOOTSTRAP_DRAWS, block: int = BLOCK, seed: int = 0
) -> tuple[float, float]:
    """A 90% interval for the mean, resampling contiguous blocks.

    Blocks preserve the serial dependence overlapping labels create. An i.i.d. bootstrap
    would report an interval far narrower than the data supports, which for a gate set on
    a lower bound is the difference between a decision and a formality.
    """
    values = values[np.isfinite(values)]
    if values.size < block * 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(values.size / block))
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, values.size - block, size=n_blocks)
        sample = np.concatenate([values[s : s + block] for s in starts])
        means[i] = sample[: values.size].mean()
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))
