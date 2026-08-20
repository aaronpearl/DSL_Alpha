"""A.6 — the ensemble is selected and scored forward-only, on the metric it is judged by.

Four defects, measured on the tree before this fix:

1. `purged_time_series_splits` keeps every date outside the validation block, so the
   earliest fold trained on 70 rows of which **70 came after its own test block**.
2. `select_iterations` and `cross_validate` received identical deterministic inputs, so
   the boosting length was chosen on the folds that then reported its performance.
3. The fold score was one Spearman over every `(date, asset)` row flattened together —
   a model can win that by ranking *days* without ordering any cross-section correctly.
4. Baselines were computed in-sample on the full segment and compared against a
   cross-validated model score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ensemble.cv import forward_splits, purged_time_series_splits
from ensemble.model import daily_ic, spearman

DATES = pd.date_range("2020-01-01", periods=500, freq="B")


def test_forward_splits_never_train_on_the_future():
    """The property. Every training index must precede every test index."""
    folds = list(forward_splits(DATES, n_splits=5))
    assert folds, "no folds produced"
    for train, test in folds:
        assert train.max() < test.min(), (
            f"{(train > test.min()).sum()} training rows sit after the test block starts"
        )


def test_the_purged_splitter_really_does_train_on_the_future():
    """Guards the reason `forward_splits` exists — and keeps the old tool honest.

    `purged_time_series_splits` is not wrong, it answers a different question. This
    asserts the difference is real, so nobody 'simplifies' one into the other.
    """
    folds = list(purged_time_series_splits(DATES, n_splits=5))
    future_rows = [int((train > test.max()).sum()) for train, test in folds]
    assert future_rows[0] > 0, "the first fold should be trained entirely on later data"


def test_forward_splits_purge_the_label_window():
    horizon, embargo = 5, 10
    for train, test in forward_splits(DATES, n_splits=4, label_horizon=horizon, embargo=embargo):
        gap = test.min() - train.max()
        assert gap > horizon, f"only {gap} sessions between train and test"


def test_daily_ic_is_not_the_flattened_correlation():
    """A signal that ranks days but not names scores well pooled and zero daily.

    This is the failure mode the flattened metric could not see: nothing in a
    daily-rebalanced book can trade a forecast that only orders periods.
    """
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.date_range("2020-01-01", periods=40, freq="B"), 30)
    level = np.repeat(rng.normal(size=40) * 5.0, 30)  # varies across days, constant within
    actual = level + rng.normal(size=len(dates)) * 0.01
    # Knows the day exactly; its within-day ordering is independent of the actual one.
    # (Constant-within-day would make the daily IC undefined rather than zero, which is
    # correct behaviour but does not demonstrate the point.)
    predicted = level + rng.normal(size=len(dates)) * 0.01

    pooled = spearman(predicted, actual)
    within = daily_ic(predicted, actual, pd.DatetimeIndex(dates))

    assert pooled > 0.9, f"pooled correlation should be near perfect, got {pooled}"
    assert abs(within) < 0.2, f"daily IC should be near zero, got {within}"


def test_daily_ic_matches_a_hand_computed_case():
    """A golden case, so the aggregation is pinned rather than merely self-consistent."""
    dates = pd.DatetimeIndex(["2020-01-01"] * 10 + ["2020-01-02"] * 10)
    perfect = np.concatenate([np.arange(10.0), np.arange(10.0)])
    reversed_second = np.concatenate([np.arange(10.0), np.arange(10.0)[::-1]])
    # One day perfectly ordered, one day perfectly inverted -> mean of +1 and -1.
    assert daily_ic(perfect, reversed_second, dates) == pytest.approx(0.0, abs=1e-9)
    assert daily_ic(perfect, perfect, dates) == pytest.approx(1.0, abs=1e-9)


def test_daily_ic_weights_every_date_equally():
    """A date with more names must not count for more than a thin one."""
    dates = pd.DatetimeIndex(["2020-01-01"] * 100 + ["2020-01-02"] * 10)
    good = np.concatenate([np.arange(100.0), np.arange(10.0)])
    # The wide day is perfect, the thin day is inverted. Equal weighting -> 0.
    actual = np.concatenate([np.arange(100.0), np.arange(10.0)[::-1]])
    assert daily_ic(good, actual, dates) == pytest.approx(0.0, abs=1e-9)
