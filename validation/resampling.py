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


def permutation_test(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    n_iter: int = 500,
    min_names: int = 20,
    seed: int = 0,
) -> PermutationResult:
    """Empirical p-value for the mean IC against a shuffled-signal null.

    The shuffle happens within each date, so the null keeps everything about the data
    except the pairing between a name's signal and its own forward return. Two-sided:
    an alpha that predicts reliably backwards is as interesting as one that predicts
    forwards, since the genetic algorithm can flip the sign.
    """
    both = signal.notna() & fwd.notna()
    s_ranks = _row_ranks(signal.where(both))
    f_ranks = _row_ranks(fwd.where(both))
    observed = float(np.nanmean(_row_corr(s_ranks, f_ranks, min_names)))

    rng = np.random.default_rng(seed)
    null = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        shuffled = s_ranks.copy()
        for row in range(shuffled.shape[0]):
            finite = np.flatnonzero(np.isfinite(shuffled[row]))
            if finite.size > 1:
                shuffled[row, finite] = rng.permutation(shuffled[row, finite])
        null[i] = np.nanmean(_row_corr(shuffled, f_ranks, min_names))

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
) -> WalkForwardResult:
    """Score the alpha on successive out-of-sample blocks.

    With an expanding window each fold trains on everything before it and is scored on
    the block that follows, which is the honest ordering for time-series data: no fold
    ever sees its own future. A rolling window instead holds the training length fixed,
    which is the better choice when the aim is to detect regime dependence.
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

        train = slice(train_start, test_start)
        test = slice(test_start, test_end)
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
                "test_start": index[test_start],
                "test_end": index[test_end - 1],
                "is_mean_ic": is_ic.mean(),
                "oos_mean_ic": oos_ic.mean(),
                "oos_icir": ic_summary(oos_ic, 1)["icir"],
                "n_test_dates": float(oos_ic.notna().sum()),
            }
        )
    return WalkForwardResult(folds=pd.DataFrame(rows).set_index("fold"))
