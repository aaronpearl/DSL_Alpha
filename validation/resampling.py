"""Does the edge hold in successive later blocks of the segment?"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import ic_summary, rank_ic, rank_ic_within_sector
from backtesting.returns import EXECUTION_GAP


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

    `horizon` is the length of the labels in `fwd`.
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
        # A label is known only after the wait to trade and the holding period, so the
        # last ones before the boundary are made of prices from the test block.
        train_end = max(train_start, test_start - (EXECUTION_GAP + horizon))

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
