"""A signal that is nothing but factor exposure must be fully explained by the factors.

It is traded at close t+1 and paid at close t+2, so it is explained only when the factor
row of session t+2 is joined to the signal of session t. Every check here goes through
`run_loop` or the validation gate, because those are the two places that join factors.
"""

import logging

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from backtesting.returns import alpha_returns, forward_returns
from data.factors import FACTOR_COLUMNS, FactorError
from dsl import Context, evaluate_alpha, parse
from research import runner
from search import split_context
from search.fitness import evaluate_fitness, factor_residual_series
from validation.attribution import attribute
from validation.gates import gate_attribution, gate_orientation
from validation.pipeline import validate

T, N, S = 1500, 120, 6
DATES = pd.DatetimeIndex(list(pd.bdate_range("2018-01-01", periods=T)))
NAMES = [f"A{i:03d}" for i in range(N)]
#: Volume is a constant ranking of each name's exposure, so this formula is the factor.
CLONE = parse("cs_rank(volume)")


@pytest.fixture(scope="module")
def world():
    """Prices driven by one factor, and a panel field that reveals each name's exposure."""
    rng = np.random.default_rng(0)
    factors = pd.DataFrame(
        rng.normal(0.0, 0.01, (T, len(FACTOR_COLUMNS))), index=DATES, columns=FACTOR_COLUMNS
    )
    factors["HML"] += 0.003  # a premium worth finding, if it were not already known
    exposure = rng.normal(size=N)
    moves = np.outer(factors["HML"], exposure) + rng.normal(0, 0.005, (T, N))
    close = pd.DataFrame(100 * np.exp(np.cumsum(moves, axis=0)), index=DATES, columns=NAMES)
    volume = pd.DataFrame(np.tile(1e6 * np.exp(exposure), (T, 1)), index=DATES, columns=NAMES)
    sectors = pd.DataFrame([[f"S{i % S}" for i in range(N)]] * T, index=DATES, columns=NAMES)
    ctx = Context(
        panels={"close": close, "volume": volume},
        market={"vix": pd.Series(20.0, index=DATES)},
        sectors=sectors,
    )
    return ctx, factors


class PoolReached(Exception):
    """Raised in place of starting the worker pool."""


def search_inputs(monkeypatch, tmp_path, ctx, factors):
    """What `run_loop` hands its scoring workers, and the training segment it scores on."""
    seen = {}

    def capture(*args, **kwargs):
        seen.update(kwargs["fitness_kwargs"])
        raise PoolReached

    split = runner.split_context

    def keep_train(*args, **kwargs):
        segments = split(*args, **kwargs)
        seen["train"] = segments[0]
        return segments

    monkeypatch.setattr(runner, "load_context", lambda _: ctx)
    monkeypatch.setattr(runner, "split_context", keep_train)
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors)
    monkeypatch.setattr("search.parallel.ParallelEvaluator", capture)
    with pytest.raises(PoolReached):
        runner.run_loop(
            runner.LoopConfig(persist_results=False),
            snapshot=tmp_path / "2026-01-01",
            checkpoint_dir=tmp_path,
        )
    return seen.pop("train"), seen


def r_squared_in_search(train, scoring):
    daily = forward_returns(train.panels["close"], 1)
    signal = evaluate_alpha(CLONE, train)
    earned = alpha_returns(signal, daily)
    residual = factor_residual_series(signal, daily, scoring["factors"])
    assert residual is not None
    return 1.0 - residual.var() / earned.loc[residual.index].var()


def test_the_search_explains_a_factor_clone(monkeypatch, tmp_path, world):
    ctx, factors = world
    train, scoring = search_inputs(monkeypatch, tmp_path, ctx, factors)
    aligned = r_squared_in_search(train, scoring)
    # The same factor values two rows later is what joining on the signal date looks like.
    train, late = search_inputs(monkeypatch, tmp_path, ctx, factors.shift(2))
    misaligned = r_squared_in_search(train, late)
    print(f"search R2: joined on the earning day {aligned:.3f}, on the signal day {misaligned:.3f}")
    assert aligned > 0.9
    assert misaligned < 0.1


def test_the_search_pays_nothing_for_a_factor_clone(monkeypatch, tmp_path, world):
    ctx, factors = world
    train, scoring = search_inputs(monkeypatch, tmp_path, ctx, factors)
    close = train.panels["close"]
    result = evaluate_fitness(
        CLONE, train, forward_returns(close, 5), daily_fwd=forward_returns(close, 1), **scoring
    )
    earned = alpha_returns(evaluate_alpha(CLONE, train), forward_returns(close, 1))
    raw = earned.mean() / earned.std()
    print(f"clone daily Sharpe: raw {raw:+.4f}, after factors {result.residual_sharpe:+.4f}")
    assert abs(result.residual_sharpe) < 0.5 * abs(raw)


def attributed(ctx, factors):
    verdict, _ = validate(
        CLONE,
        ctx,
        factors,
        n_trials=1,
        in_sample_ic=0.01,
        gates=(gate_orientation, gate_attribution),
    )
    assert verdict.attribution is not None
    return verdict


def test_the_gate_explains_a_factor_clone(world):
    ctx, factors = world
    aligned = attributed(ctx, factors)
    misaligned = attributed(ctx, factors.shift(2)).attribution.r_squared
    print(f"gate R2: {aligned.attribution.r_squared:.3f} and {misaligned:.3f}")
    assert aligned.attribution.r_squared > 0.9
    assert aligned.attribution.dominant_factor() == "HML"
    assert misaligned < 0.1


def test_the_whole_gate_sequence_rejects_a_factor_clone_because_of_the_factors(world):
    """In the order `library validate` runs them, on a segment with its warm-up history."""
    ctx, factors = world
    validation = split_context(ctx)[1]
    assert validation.warmup > 0
    verdict, _ = validate(
        CLONE, validation, factors, n_trials=1, in_sample_ic=0.01, permutations=50
    )
    print(f"fold agreement {verdict.walk_forward_agreement:.2f}, stopped by: {verdict.rejected_by}")
    assert verdict.walk_forward_agreement == 1.0, "the edge has the same sign in every fold"
    assert verdict.rejected_by == "explained by known factors"
    assert verdict.attribution.r_squared > 0.9


# --- missing factor data is an error or a count, never a silent drop ---------


def test_a_missing_factor_column_stops_the_search_and_the_gate(monkeypatch, tmp_path, world):
    ctx, factors = world
    short = factors.drop(columns="Mom")
    with pytest.raises(runner.FactorModeError, match="Mom"):
        search_inputs(monkeypatch, tmp_path, ctx, short)
    with pytest.raises(FactorError, match="Mom"):
        attributed(ctx, short)


def test_a_factor_file_that_misses_the_segment_is_an_error_not_a_verdict(world):
    ctx, factors = world
    with pytest.raises(FactorError, match="covers 98 of 1498 sessions"):
        attributed(ctx, factors.iloc[:100])


def test_a_formula_that_is_rarely_live_gets_a_named_rejection_not_a_crash(world):
    """The file covers the segment; this one formula has a signal on too few of its days."""
    ctx, factors = world
    vix = pd.Series(20.0, index=DATES)
    vix.iloc[600:625] = 40.0
    rare = Context(panels=ctx.panels, market={"vix": vix}, sectors=ctx.sectors)
    verdict, _ = validate(
        parse("where(gt(vix, 30), volume, div(volume, sub(volume, volume)))"),
        rare,
        factors.iloc[: T - 40],
        n_trials=1,
        in_sample_ic=0.01,
        gates=(gate_orientation, gate_attribution),
    )
    print(f"{verdict.rejected_by}: {verdict.notes}")
    assert verdict.rejected_by == "too few sessions to attribute"
    assert verdict.attribution.n_obs < 30


def test_days_without_factor_data_are_counted(monkeypatch, tmp_path, world, caplog):
    ctx, factors = world
    # The published file ends before the prices do: 40 sessions short of the training end.
    train_end = int(T * 0.6) - 5
    with caplog.at_level(logging.WARNING):
        search_inputs(monkeypatch, tmp_path, ctx, factors.iloc[: train_end - 40])
    assert "no factor data for 42 of 895 training sessions" in caplog.text

    verdict = attributed(ctx, factors.iloc[: T - 40])
    # 40 missing sessions, of which each explains the signal dated two sessions before it.
    assert verdict.attribution.n_missing_factors == 40
    assert verdict.row()["factor_days_lost"] == 40


# --- the significance of what is left ----------------------------------------


def noisy_returns(intercept):
    """Autocorrelated returns with real factor exposure, where the shortcut goes wrong."""
    rng = np.random.default_rng(5)
    x = pd.DataFrame(rng.normal(0.002, 0.004, (600, 3)), columns=["Mkt-RF", "SMB", "HML"])
    noise = np.zeros(600)
    for t in range(1, 600):
        noise[t] = 0.4 * noise[t - 1] + rng.normal(0, 0.003)
    return intercept + 0.8 * x["Mkt-RF"] - 0.5 * x["HML"] + noise, x


def test_the_intercept_t_statistic_matches_statsmodels():
    returns, x = noisy_returns(0.0004)
    ours = attribute(returns, x, nw_lags=5)
    theirs = sm.OLS(returns, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    print(f"intercept t: ours {ours.alpha_tstat:.4f}, statsmodels {theirs.tvalues['const']:.4f}")
    assert ours.alpha_tstat == pytest.approx(theirs.tvalues["const"], rel=1e-9)


def test_a_significantly_negative_intercept_does_not_pass():
    returns, x = noisy_returns(-0.003)
    result = attribute(returns, x)
    assert result.alpha_tstat < -2.0
    assert result.explained_by_factors(), "it loses money once the factors are removed"
