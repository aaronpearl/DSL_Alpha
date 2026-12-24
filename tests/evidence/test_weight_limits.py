import numpy as np
import pandas as pd

from backtesting.risk import feasible_weights


def test_limits_and_neutrality_hold_together():
    g = np.random.default_rng(0)
    idx, cols = pd.RangeIndex(200), [f"A{i}" for i in range(300)]
    target = pd.DataFrame(g.normal(size=(200, 300)), idx, cols) / 240
    sectors = pd.DataFrame(np.tile([f"S{i % 10}" for i in range(300)], (200, 1)), idx, cols)
    limit = pd.DataFrame(np.minimum(0.02, g.exponential(0.01, (200, 300))), idx, cols)
    limit = limit.mask(g.random((200, 300)) < 0.1)  # no liquidity evidence

    w = feasible_weights(target, sectors, limit)

    assert (w.abs() <= limit.fillna(0.0) + 1e-12).all().all()
    for s in range(10):
        assert w[[c for i, c in enumerate(cols) if i % 10 == s]].sum(axis=1).abs().max() < 1e-12
    assert w.abs().sum(axis=1).between(0.95, 1.0 + 1e-9).all()


def test_an_infeasible_book_gets_smaller_not_illegal():
    target = pd.DataFrame([[0.25, 0.25, -0.25, -0.25]])
    limit = pd.DataFrame([[0.02, np.nan, 0.02, 0.02]])
    w = feasible_weights(target, pd.DataFrame([["S"] * 4]), limit)
    assert w.iloc[0, 1] == 0.0 and w.abs().sum(axis=1).iloc[0] <= 0.04 + 1e-12
    assert abs(w.iloc[0].sum()) < 1e-12
