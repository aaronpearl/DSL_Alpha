"""Randomisation and resampling tests.

Moved out of `backtesting/`: a permutation test is not a simulation of trading, and a
reader looking for "how do we know this is not noise" looks in `validation/`. Leaving
them under `backtesting/` also made `search/fitness.py` import from the backtesting
layer, which inverts the pipeline's own direction of flow.

Non-parametric significance tests and out-of-sample validation.

The parametric t-statistic on an IC series is unreliable here. Scoring an h-day forward
return every day means neighbouring observations share h-1 days of return, and the
literature finds Newey-West still leaves t-statistics inflated by around 80% at a
60-day overlap. Everything in this module sidesteps that by resampling the data itself
rather than assuming a distribution for it.

Three tests, answering three different questions:

- **Permutation** — could this IC have arisen from a signal with no information at all?
  Shuffling the signal within each date destroys any relationship with returns while
  leaving the cross-section of returns, the signal's own distribution and the panel's
  missingness exactly as they were.
- **Block bootstrap** — how precisely is the mean IC pinned down? Resampling contiguous
  blocks preserves the autocorrelation that the overlap creates, which an ordinary
  bootstrap would destroy and so report far too tight an interval.
- **Walk-forward** — does the signal survive out of sample? Every fold trains on the
  past and is scored on the future, so no fold can see data that follows it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import (
    MIN_SECTOR_NAMES,
    _row_corr,
    _row_ranks,
    ic_summary,
    rank_ic,
    rank_ic_within_sector,
)


@dataclass(frozen=True)
class PermutationResult:
    observed: float
    p_value: float
    null_mean: float
    null_std: float
    n_iter: int

    @property
    def z_score(self) -> float:
        return (
            (self.observed - self.null_mean) / self.null_std if self.null_std > 0 else float("nan")
        )


def _rank_groups(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    sectors: pd.DataFrame | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-group `(signal ranks, forward ranks, per-date counts)`.

    One group per sector, or a single whole-universe group when no sectors are given.
    Everything here is invariant under the permutation — only the signal ranks get
    shuffled — so it is computed once rather than once per draw.
    """
    signal_values = signal.to_numpy(dtype=float)
    fwd_values = fwd.to_numpy(dtype=float)

    if sectors is None:
        members = [np.ones(signal_values.shape, dtype=bool)]
    else:
        labels = sectors.to_numpy()
        members = [
            labels == label
            for label in pd.unique(labels.ravel())
            if label is not None and not (isinstance(label, float) and np.isnan(label))
        ]

    groups = []
    for member in members:
        a = np.where(member, signal_values, np.nan)
        b = np.where(member, fwd_values, np.nan)
        valid = np.isfinite(a) & np.isfinite(b)
        groups.append(
            (
                _row_ranks(pd.DataFrame(np.where(valid, a, np.nan), index=signal.index)),
                _row_ranks(pd.DataFrame(np.where(valid, b, np.nan), index=signal.index)),
                valid.sum(axis=1),
            )
        )
    return groups


def _grouped_mean_ic(
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    signal_ranks: list[np.ndarray],
    min_names: int,
) -> float:
    """Exactly the aggregation `rank_ic_within_sector` performs, then the mean over dates."""
    n_dates = groups[0][2].shape[0]
    numerator = np.zeros(n_dates)
    denominator = np.zeros(n_dates)
    for (_, fwd_ranks, counts), ranks in zip(groups, signal_ranks, strict=True):
        rho = _row_corr(ranks, fwd_ranks, min_names)
        usable = (counts >= min_names) & np.isfinite(rho)
        numerator += np.where(usable, rho * counts, 0.0)
        denominator += np.where(usable, counts, 0.0)
    per_date = np.where(
        denominator > 0, numerator / np.where(denominator > 0, denominator, 1), np.nan
    )
    return float(np.nanmean(per_date))


def permutation_test(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    sectors: pd.DataFrame | None = None,
    n_iter: int = 500,
    min_names: int = MIN_SECTOR_NAMES,
    seed: int = 0,
) -> PermutationResult:
    """Empirical p-value for the mean IC against a shuffled-signal null.

    **The null must be the same experiment as the gate.** This previously ranked and
    shuffled across the whole universe while the acceptance statistic was within-sector
    IC, so the observed value and its null distribution described different quantities
    under different exchangeability assumptions — a p-value for a test nobody was
    running. Pass `sectors` and both sides use `rank_ic_within_sector`'s definition:
    ranks formed inside each sector, aggregated weighted by group size.

    The shuffle happens within each `(date, sector)` group, so the null keeps everything
    about the data — the cross-section of returns, the signal's own distribution, group
    sizes and missingness — except the pairing between a name's signal and its own
    forward return. Permuting the ranks is equivalent to permuting the values, since
    within a group the ranks are a permutation of the same set either way.

    Two-sided: an alpha that predicts reliably backwards is as interesting as one that
    predicts forwards, since the genetic algorithm can flip the sign.

    `sectors=None` falls back to a whole-universe null. That is a *different* test, kept
    for signals that carry no sector structure; it is not what the gate should use.
    """
    groups = _rank_groups(signal, fwd, sectors)
    observed = _grouped_mean_ic(groups, [g[0] for g in groups], min_names)

    rng = np.random.default_rng(seed)
    null = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        shuffled = []
        for signal_ranks, _, _ in groups:
            draw = signal_ranks.copy()
            for row in range(draw.shape[0]):
                finite = np.flatnonzero(np.isfinite(draw[row]))
                if finite.size > 1:
                    draw[row, finite] = rng.permutation(draw[row, finite])
            shuffled.append(draw)
        null[i] = _grouped_mean_ic(groups, shuffled, min_names)

    p = float((np.abs(null) >= abs(observed)).mean())
    return PermutationResult(
        observed=observed,
        # Never report p = 0: with n_iter draws the resolution is 1/n_iter.
        p_value=max(p, 1.0 / n_iter),
        null_mean=float(np.nanmean(null)),
        null_std=float(np.nanstd(null, ddof=1)),
        n_iter=n_iter,
    )


@dataclass(frozen=True)
class BootstrapResult:
    mean: float
    lower: float
    upper: float
    block: int
    n_iter: int


def block_bootstrap_ic(
    ic: pd.Series,
    block: int = 20,
    n_iter: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """Confidence interval for the mean IC, resampling contiguous blocks.

    Blocks preserve the serial dependence that overlapping returns induce. An i.i.d.
    bootstrap would treat neighbouring days as independent and report an interval far
    narrower than the data supports.
    """
    values = ic.dropna().to_numpy(dtype=float)
    n = len(values)
    if n < block * 2:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), block, 0)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_iter, n_blocks))
    offsets = np.arange(block)
    means = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        idx = (starts[i][:, None] + offsets).ravel()[:n]
        means[i] = values[idx].mean()

    tail = (1.0 - confidence) / 2.0
    return BootstrapResult(
        mean=float(values.mean()),
        lower=float(np.quantile(means, tail)),
        upper=float(np.quantile(means, 1.0 - tail)),
        block=block,
        n_iter=n_iter,
    )


@dataclass(frozen=True)
class WalkForwardResult:
    folds: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def mean_oos_ic(self) -> float:
        return float(self.folds["oos_mean_ic"].mean()) if len(self.folds) else float("nan")

    @property
    def oos_hit_rate(self) -> float:
        """Share of folds whose out-of-sample IC keeps the in-sample sign."""
        if not len(self.folds):
            return float("nan")
        agree = np.sign(self.folds["oos_mean_ic"]) == np.sign(self.folds["is_mean_ic"])
        return float(agree.mean())

    @property
    def decay_ratio(self) -> float:
        """Out-of-sample IC as a fraction of in-sample. Near 1 travels; near 0 was a fit."""
        if not len(self.folds):
            return float("nan")
        is_mean = float(self.folds["is_mean_ic"].mean())
        return float(self.mean_oos_ic / is_mean) if is_mean != 0 else float("nan")


def walk_forward(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    n_folds: int = 5,
    min_train: int = 252,
    expanding: bool = True,
    min_names: int = 20,
    sectors: pd.DataFrame | None = None,
    horizon: int = 1,
) -> WalkForwardResult:
    """Temporal forward stability: does the edge hold in successive later blocks?

    Not model training, despite the "train" naming this kept for years. A DSL expression
    has no fitted coefficients, so the earlier section measures the alpha's past sign and
    strength — nothing is estimated on it and carried forward. Read the fold table as a
    stability report.

    With an expanding window each fold measures on everything before it and is scored on
    the block that follows. A rolling window instead holds the earlier length fixed,
    which is the better choice when the aim is to detect regime dependence.

    **Two corrections.** The earlier section used to run right up to the test boundary,
    so with an `h`-day label its last `h` observations were built from prices inside the
    test block — the same seam leak `split_context` purges between segments, reintroduced
    between folds. It is now purged by `horizon`.

    And `oos_icir` was annualised with `ic_summary(oos_ic, 1)` regardless of the real
    horizon, which overstates it by `sqrt(horizon)` — a factor of 2.2 at the default
    5-day label. The configured horizon is now passed through.
    """
    index = signal.index
    n = len(index)
    if n < min_train + n_folds:
        return WalkForwardResult()

    fold_size = (n - min_train) // n_folds
    if fold_size < 1:
        return WalkForwardResult()

    rows = []
    for k in range(n_folds):
        test_start = min_train + k * fold_size
        test_end = test_start + fold_size if k < n_folds - 1 else n
        train_start = 0 if expanding else max(0, test_start - min_train)
        # Purge the label window: an h-day forward return computed on the last measured
        # date is made of prices from the first days of the test block.
        train_end = max(train_start, test_start - horizon)

        train = slice(train_start, train_end)
        test = slice(test_start, test_end)
        if train_end <= train_start:
            continue
        # Scored on the same statistic the gates read, or the fold agreement would be
        # measuring a different quantity from the one it gates.
        if sectors is None:
            is_ic = rank_ic(signal.iloc[train], fwd.iloc[train], min_names)
            oos_ic = rank_ic(signal.iloc[test], fwd.iloc[test], min_names)
        else:
            is_ic = rank_ic_within_sector(signal.iloc[train], fwd.iloc[train], sectors.iloc[train])
            oos_ic = rank_ic_within_sector(signal.iloc[test], fwd.iloc[test], sectors.iloc[test])
        rows.append(
            {
                "fold": k,
                "train_start": index[train_start],
                "train_end": index[train_end - 1],
                "test_start": index[test_start],
                "test_end": index[test_end - 1],
                "is_mean_ic": is_ic.mean(),
                "oos_mean_ic": oos_ic.mean(),
                "oos_icir": ic_summary(oos_ic, horizon)["icir"],
                "n_test_dates": float(oos_ic.notna().sum()),
            }
        )
    if not rows:
        return WalkForwardResult()
    return WalkForwardResult(folds=pd.DataFrame(rows).set_index("fold"))
