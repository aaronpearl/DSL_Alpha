"""Cross-validation for overlapping financial labels.

Ordinary k-fold is invalid here, and quietly so. A sample dated *t* carries a label
built from the following five days, so it shares four of them with the sample at *t+1*.
Put one in training and the other in validation and the model has effectively seen its
own validation label — the validation score comes back inflated, early stopping fires
too late, and the ensemble looks better than it is.

Two corrections, both from Lopez de Prado's *Advances in Financial Machine Learning*:

- **Purging** removes training samples whose label window overlaps the validation block.
- **Embargo** additionally drops training samples immediately *after* the block, because
  serial correlation in returns leaks information backwards across the boundary even
  when the label windows themselves do not overlap.

Folds are also contiguous in time rather than randomly assigned. Shuffling would let the
model train on 2024 to predict 2019, which no live system could ever do.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def purged_time_series_splits(
    dates: pd.DatetimeIndex,
    n_splits: int = 5,
    label_horizon: int = 5,
    embargo: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train, validation) positional indices over contiguous date blocks.

    `label_horizon` is how many sessions a label spans; `embargo` how many further
    sessions to drop after the validation block. Both are in *dates*, not rows, so the
    caller maps them onto a stacked panel afterwards.
    """
    n = len(dates)
    if n_splits < 2 or n < n_splits * 2:
        return

    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    for k in range(n_splits):
        start, stop = bounds[k], bounds[k + 1]
        if stop - start < 1:
            continue
        validation = np.arange(start, stop)

        # Purge the label window before the block, and embargo after it.
        purge_from = max(0, start - label_horizon)
        embargo_to = min(n, stop + label_horizon + embargo)
        keep = np.ones(n, dtype=bool)
        keep[purge_from:embargo_to] = False
        train = np.flatnonzero(keep)
        if train.size and validation.size:
            yield train, validation


def forward_splits(
    dates: pd.DatetimeIndex,
    n_splits: int = 5,
    label_horizon: int = 5,
    embargo: int = 5,
    min_train_fraction: float = 0.3,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield expanding `(train, test)` blocks where training is strictly in the past.

    `purged_time_series_splits` purges *around* each validation block and keeps
    everything else, so the earliest fold trains on the entire future — measured, fold 0
    took 100% of its training rows from after its own test block. That is a legitimate
    robustness check and a poor model-selection procedure, because no deployed model can
    be fitted on data that has not happened.

    Here training is everything before the block, minus the label window that straddles
    the boundary. The embargo has nothing to do on this side — it exists to stop
    information leaking backwards from after a block — but it is honoured when the caller
    supplies one, since a purge shorter than the serial correlation is the failure it
    guards against.

    `min_train_fraction` reserves a burn-in so the first fold is not fitted on almost
    nothing; blocks are cut from the remainder.
    """
    n = len(dates)
    if n_splits < 1 or n < n_splits * 2:
        return

    start_at = int(n * min_train_fraction)
    if start_at < 1 or n - start_at < n_splits:
        return

    bounds = np.linspace(start_at, n, n_splits + 1).astype(int)
    for k in range(n_splits):
        lo, hi = bounds[k], bounds[k + 1]
        if hi - lo < 1:
            continue
        test = np.arange(lo, hi)
        train_end = max(0, lo - label_horizon - embargo)
        if train_end < 1:
            continue
        yield np.arange(0, train_end), test


def date_blocks_to_rows(
    row_dates: pd.DatetimeIndex, dates: pd.DatetimeIndex, positions: np.ndarray
) -> np.ndarray:
    """Map a set of date positions onto the rows of a stacked panel."""
    selected = dates[positions]
    return np.flatnonzero(row_dates.isin(selected))
