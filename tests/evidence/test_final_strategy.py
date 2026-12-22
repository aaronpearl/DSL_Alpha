"""The last test before money: a pool of noise must fail it and a real edge must pass.

Everything here goes through `assess`, the function behind `python -m research strategy`,
on synthetic prices whose answer is known. Only the database queries are replaced.
"""

import numpy as np
import pandas as pd
import pytest

from dsl import FEATURES, Context, Type
from research import strategy

T, N, SECTORS = 4500, 120, 8
DATES = pd.DatetimeIndex(list(pd.bdate_range("2004-01-01", periods=T)))
NAMES = [f"A{i:03d}" for i in range(N)]
#: Twenty panel features to hold twenty unrelated signals.
FIELDS = [n for n, kind in FEATURES.items() if kind is Type.PANEL and n not in ("close", "volume")]
FIELDS = FIELDS[:20]


def pool(seed, edge):
    """Twenty slow signals and the prices they do, or do not, predict.

    Every second one predicts backwards, and is stored that way: as an alpha to be sold.
    """
    rng = np.random.default_rng(seed)
    direction = np.where(np.arange(len(FIELDS)) % 2 == 0, 1.0, -1.0)
    panels, drift = {}, np.zeros((T, N))
    for sign, name in zip(direction, FIELDS, strict=True):
        shocks = rng.normal(size=(T, N)) * np.sqrt(1 - 0.95**2)
        values = np.empty((T, N))
        values[0] = shocks[0]
        for t in range(1, T):
            values[t] = 0.95 * values[t - 1] + shocks[t]
        panels[name] = pd.DataFrame(values, index=DATES, columns=NAMES)
        drift[2:] += edge * sign * values[:-2]
    moves = rng.normal(0.0002, 0.015, (T, N)) + 0.015 * drift
    close = pd.DataFrame(100 * np.exp(np.cumsum(moves, axis=0)), index=DATES, columns=NAMES)
    ctx = Context(
        panels={
            "close": close,
            "volume": pd.DataFrame(1e8, index=DATES, columns=NAMES),
            **panels,
        },
        market={"vix": pd.Series(20.0, index=DATES)},
        sectors=pd.DataFrame(
            [[f"S{i % SECTORS}" for i in range(N)]] * T, index=DATES, columns=NAMES
        ),
    )
    rows = pd.DataFrame(
        {
            "alpha_hash": [f"{i:012d}" for i in range(len(FIELDS))],
            "expression": [f"cs_rank({name})" for name in FIELDS],
            "orientation": direction,
        }
    )
    return ctx, rows


def assess(monkeypatch, seed, edge):
    ctx, rows = pool(seed, edge)
    monkeypatch.setattr(strategy, "accepted_alphas", lambda conn: rows)
    monkeypatch.setattr(strategy, "require_unexposed", lambda conn, sessions: None)
    verdict, evidence = strategy.assess(object(), ctx)
    print(f"\nseed {seed} edge {edge}: {verdict.summary()}")
    return verdict, evidence


@pytest.mark.parametrize(
    "seed", [0, *[pytest.param(s, marks=pytest.mark.slow) for s in range(1, 9)]]
)
def test_twenty_noise_alphas_are_rejected(monkeypatch, seed):
    verdict, _ = assess(monkeypatch, seed, edge=0.0)
    assert not verdict.accepted
    assert verdict.net_sharpe < 1.0


@pytest.mark.parametrize("seed", [100, pytest.param(101, marks=pytest.mark.slow)])
def test_a_planted_edge_is_accepted(monkeypatch, seed):
    """The strength `test_evidence_chain.py` plants."""
    verdict, evidence = assess(monkeypatch, seed, edge=0.02)
    assert verdict.accepted, verdict.summary()
    assert verdict.n_configurations == evidence["net_returns"].shape[1] == len(FIELDS) + 2


@pytest.mark.slow
@pytest.mark.parametrize("seed", [100, 101])
def test_half_that_edge_is_measured_but_not_proven(monkeypatch, seed):
    """The edge also widens the measured spread, and two years cannot clear that hurdle."""
    verdict, _ = assess(monkeypatch, seed, edge=0.01)
    assert verdict.net_sharpe > 3.0
    assert verdict.rejected_by == "fails multiple-testing correction"
    assert 0.8 < verdict.deflated_sharpe < 0.95
