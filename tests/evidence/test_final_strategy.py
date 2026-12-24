"""The last test before money: a pool of noise must fail it and a real edge must pass.

Everything here goes through `assess`, the function behind `python -m research strategy`,
on synthetic prices whose answer is known. Only the database queries are replaced.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import recorded
from scipy.signal import lfilter
from scipy.stats import rankdata

from backtesting.returns import forward_returns
from dsl import FEATURES, Context, Type
from research import strategy
from search import split_context
from tests.evidence.test_evidence_chain import SmallRidge
from validation.strategy import assess_strategy

T, N, SECTORS = 4500, 120, 8
DATES = pd.DatetimeIndex(list(pd.bdate_range("2004-01-01", periods=T)))
NAMES = [f"A{i:03d}" for i in range(N)]
#: Twenty panel features to hold twenty unrelated signals.
STORED = ("close", "volume", "dollar_volume")
FIELDS = [n for n, kind in FEATURES.items() if kind is Type.PANEL and n not in STORED]
FIELDS = FIELDS[:20]
MODELS = ("trees", "ridge")


def quick_and_slow(quick, seeds):
    """Every seed with both models. Only the first with the command's own runs by default."""
    return [
        pytest.param(
            seed, model, marks=[] if (seed, model) == (quick, "trees") else pytest.mark.slow
        )
        for seed in seeds
        for model in MODELS
    ]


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
    ctx = market(close, panels)
    return ctx, stored(ctx, direction)


def market(close, panels):
    return Context(
        panels={
            "close": close,
            "volume": pd.DataFrame(1e8, index=DATES, columns=NAMES),
            "dollar_volume": 1e8 * close,
            **panels,
        },
        market={"vix": pd.Series(20.0, index=DATES)},
        sectors=pd.DataFrame(
            [[f"S{i % SECTORS}" for i in range(N)]] * T, index=DATES, columns=NAMES
        ),
    )


def stored(ctx, direction):
    """The rows `library validate` leaves behind when it lets every field in."""
    return pd.DataFrame(
        {
            "alpha_hash": [f"{i:012d}" for i in range(len(FIELDS))],
            "expression": [f"cs_rank({name})" for name in FIELDS],
            "orientation": direction,
            "judged_through": split_context(ctx, purge=5)[1].index[-1].date(),
        }
    )


def best_of_noise(seed, tried=800):
    """The twenty of `tried` worthless signals that did best where `library validate` looks."""
    rng = np.random.default_rng(seed)
    moves = rng.normal(0.0002, 0.015, (T, N))
    close = pd.DataFrame(100 * np.exp(np.cumsum(moves, axis=0)), index=DATES, columns=NAMES)
    admission = split_context(market(close, {}), purge=5)[1]
    begin = admission.warmup
    paid = forward_returns(admission.panels["close"], 5).iloc[begin:].dropna(how="all")
    payoff = ranks_in_sector(paid.to_numpy())
    kept: list[tuple[float, np.ndarray]] = []
    for _ in range(tried):
        shocks = rng.normal(size=(T - begin, N)) * np.sqrt(1 - 0.95**2)
        shocks[0] = rng.normal(size=N)
        values = lfilter([1.0], [1.0, -0.95], shocks, axis=0)
        ic = float((ranks_in_sector(values[: len(paid)]) * payoff).mean())
        kept = sorted([*kept, (ic, values)], key=lambda pair: -pair[0])[: len(FIELDS)]
    panels = {
        name: pd.DataFrame(values, index=DATES[begin:], columns=NAMES).reindex(DATES)
        for name, (_, values) in zip(FIELDS, kept, strict=True)
    }
    print(f"\nmean IC of the twenty kept: {np.mean([ic for ic, _ in kept]):+.4f}")
    ctx = market(close, panels)
    return ctx, stored(ctx, 1.0)


def ranks_in_sector(values):
    """Standardised, so that the mean product of two is their rank IC, as
    `rank_ic_within_sector` measures it but faster. Column i is in sector i % SECTORS."""
    ranks = rankdata(values.reshape(len(values), -1, SECTORS), axis=1)
    return (ranks - ranks.mean(axis=1, keepdims=True)) / ranks.std(axis=1, keepdims=True)


def assess(monkeypatch, ctx, rows, model="trees"):
    """`trees` is the model the command uses. Ridge takes its place, and nothing else changes."""
    if model == "ridge":
        monkeypatch.setattr(strategy, "default_model", lambda seed: SmallRidge())
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    monkeypatch.setattr(strategy, "require_unexposed", lambda conn, sessions: None)
    verdict, evidence = strategy.assess(object(), ctx)
    print(f"{model}: {verdict.summary()}")
    return verdict, evidence


def equal_weight_verdict(evidence):
    """The same test on the plain average, which has no model to be wrong (decision D5)."""
    books = evidence["net_returns"]
    # The last two signals are paid after the segment.
    verdict = assess_strategy(books, "equal_weight", books.columns, books.index[:-2])
    print(f"equal weight: {verdict.summary()}")
    return verdict


@pytest.mark.slow
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("seed", range(9))
def test_twenty_noise_alphas_are_rejected(monkeypatch, seed, model):
    verdict, _ = assess(monkeypatch, *pool(seed, edge=0.0), model)
    assert not verdict.accepted
    assert verdict.net_sharpe < 1.0


# Seed 1 runs by default because its equal-weight book is accepted when picking and judging
# share their days: net Sharpe +3.30. So are 2 to 5; seed 0 stops just short.
@pytest.mark.parametrize(("seed", "model"), quick_and_slow(1, range(6)))
def test_the_luckiest_of_many_noise_alphas_are_rejected(monkeypatch, seed, model):
    """Picking them is honest only if they are then judged on days that did not pick them."""
    verdict, evidence = assess(monkeypatch, *best_of_noise(seed), model)
    equal = equal_weight_verdict(evidence)
    assert not verdict.accepted
    assert not equal.accepted
    assert max(verdict.net_sharpe, equal.net_sharpe) < 1.0


@pytest.mark.parametrize(("seed", "model"), quick_and_slow(100, (100, 101)))
def test_a_planted_edge_is_accepted(monkeypatch, seed, model):
    """The strength `test_evidence_chain.py` plants."""
    verdict, evidence = assess(monkeypatch, *pool(seed, edge=0.02), model)
    assert verdict.accepted, verdict.summary()
    assert verdict.n_configurations == evidence["net_returns"].shape[1] == len(FIELDS) + 2


@pytest.mark.slow
@pytest.mark.parametrize("seed", [100, 101])
def test_half_that_edge_is_measured_and_its_verdict_only_reported(monkeypatch, seed):
    """Near the limit, where a cheaper book already turns a refusal into an acceptance (D19)."""
    verdict, _ = assess(monkeypatch, *pool(seed, edge=0.01))
    assert verdict.net_sharpe > 3.0


@pytest.mark.slow
@pytest.mark.parametrize("seed", [100, 101])
def test_a_quarter_of_that_edge_is_measured_but_not_proven(monkeypatch, seed):
    """The owner fixed this edge and these seeds before any run (D19). No other edge is tried."""
    verdict, _ = assess(monkeypatch, *pool(seed, edge=0.005))
    assert verdict.net_sharpe > 0.0
    assert verdict.rejected_by == "fails multiple-testing correction"
