"""The same formula gets the same score whichever way the run reaches it.

The random engine once scored raw IC while the genetic one scored the factor residual, and
the benchmark that compared them could not have noticed. Here twenty formulas go through
every route that can score one, including a real worker pool and a resumed campaign.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from benchmarks import bakeoff
from data.factors import FACTOR_COLUMNS
from data.panels_io import load_context
from dsl import canonical, parse
from research import runner
from search import GRAMMARS, evaluate_fitness, evolve, random_search, split_context
from search.parallel import ParallelEvaluator
from search.scoring import ScoringError
from tests.test_research_loop import write_snapshot

T = 1000  # 600 training days, few enough that two stacked one-year windows are thin
FORMULAS = [
    parse(text)
    for text in (
        "cs_rank(close)",
        "cs_rank(volume)",
        "cs_rank(ts_returns(close, 5))",
        "cs_rank(ts_returns(close, 20))",
        "ts_slope(close, 20)",
        "ts_mean(volume, 10)",
        "cs_rank(ts_std(close, 20))",
        "ts_zscore(close, 20)",
        "ts_zscore(volume, 20)",
        "ts_rank(close, 60)",
        "ts_delta(close, 5)",
        "ts_mean(high, 20)",
        "abs(ts_returns(close, 5))",
        "ts_corr(close, volume, 20)",
        "ts_max(high, 20)",
        "ts_min(low, 20)",
        "sub(close, open)",
        "div(high, low)",
        "cs_zscore(close)",
        "ts_std(ts_mean(close, 252), 252)",
    )
]
KEYS = [canonical(expr) for expr in FORMULAS]


def reading(fitness):
    """Name of the score, its value, its direction, and why it was rejected if it was."""
    return (
        fitness.scored_on if not fitness.rejected else None,
        fitness.value,
        None if np.isnan(fitness.ic_mean) else fitness.ic_mean,
        fitness.rejected,
        fitness.fitness_version,
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    ctx = make_context(seed=3, n_dates=T)
    snapshot = write_snapshot(tmp_path_factory.mktemp("panels") / "2026-01-01", ctx)
    factors = pd.DataFrame(
        np.random.default_rng(1).normal(0.0002, 0.008, (T, len(FACTOR_COLUMNS))),
        index=ctx.index,
        columns=FACTOR_COLUMNS,
    )
    return snapshot, load_context(snapshot), factors


@pytest.fixture
def only_these_formulas(monkeypatch):
    """Make the grammar hand out the twenty formulas, in order, to every engine."""

    def propose(rng, max_depth=4):
        propose.count += 1
        return FORMULAS[(propose.count - 1) % len(FORMULAS)]

    propose.count = 0
    monkeypatch.setitem(GRAMMARS, "productive", (propose, lambda rng, n, depth: FORMULAS[:n]))


def campaign(snapshot, folder, engine, horizon, cycles=1):
    config = runner.LoopConfig(
        cycles=cycles,
        generations_per_cycle=1,
        population_size=len(FORMULAS),
        horizon=horizon,
        engine=engine,
        processes=2,
        random_cycle_fraction=1.0,
        persist_results=False,
    )
    runner.run_loop(config, snapshot=snapshot, checkpoint_dir=folder, verbose=False)
    return runner.load_checkpoint_cache("default", folder)


@pytest.mark.integration
@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_every_route_gives_the_same_score(
    world, only_these_formulas, monkeypatch, tmp_path, horizon
):
    snapshot, ctx, factors = world
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors)
    train, *_ = split_context(ctx, 0.6, 0.2, purge=horizon)
    scoring = runner.campaign_scoring(train, horizon, factor_orthogonal=True)

    direct = {k: evaluate_fitness(e, train, scoring) for k, e in zip(KEYS, FORMULAS, strict=True)}
    assert direct["cs_zscore(close)"].rejected == "redundant root"
    assert direct["ts_std(ts_mean(close, 252), 252)"].rejected == "thin coverage"
    assert {f.scored_on for f in direct.values() if not f.rejected} == {"residual_sharpe"}
    rejected = {k: f.rejected for k, f in direct.items() if f.rejected}
    assert len(rejected) == 2, rejected

    routes = {
        "genetic": evolve(train, scoring, generations=1, population_size=20).cache,
        "random": random_search(train, scoring, budget=20).cache,
    }
    with ParallelEvaluator(snapshot, scoring, processes=2) as pool:
        routes["pool"] = pool.score(FORMULAS)

    for name in ("evolve", "random_search"):
        engine = getattr(bakeoff, name)

        def record(*args, engine=engine, name=name, **kwargs):
            result = engine(*args, **kwargs)
            routes[f"bake-off {name}"] = result.cache
            return result

        monkeypatch.setattr(bakeoff, name, record)
    bakeoff.main(
        ["--snapshot", str(snapshot), "--horizon", str(horizon)]
        + ["--budget", "20", "--population", "20", "--seeds", "1"]
    )

    routes["campaign, genetic"] = campaign(snapshot, tmp_path / "ga", "genetic", horizon)
    routes["campaign, random"] = campaign(snapshot, tmp_path / "rs", "random", horizon)

    assert len(routes) == 7
    for route, cache in routes.items():
        wrong = {k: reading(cache[k]) for k in KEYS if reading(cache[k]) != reading(direct[k])}
        print(f"h={horizon} {route}: {len(wrong)} of 20 differ from the direct call")
        assert not wrong, route


class Interrupted(Exception):
    """The machine went away just after a checkpoint was written."""


def interrupted_campaign(monkeypatch, snapshot, folder, horizon):
    """The first of two cycles, and the scores it left in its checkpoint."""
    save = runner.save_checkpoint

    def save_then_stop(*args):
        save(*args)
        raise Interrupted

    with monkeypatch.context() as patch, pytest.raises(Interrupted):
        patch.setattr(runner, "save_checkpoint", save_then_stop)
        campaign(snapshot, folder, "genetic", horizon, cycles=2)
    return runner.load_checkpoint_cache("default", folder)


@pytest.mark.integration
@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_a_resumed_campaign_scores_like_a_direct_call(
    world, only_these_formulas, monkeypatch, tmp_path, horizon
):
    snapshot, ctx, factors = world
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors)
    before = interrupted_campaign(monkeypatch, snapshot, tmp_path, horizon)
    after = campaign(snapshot, tmp_path, "genetic", horizon, cycles=2)
    print(f"scored before the interruption {len(before)}, after resuming {len(after)}")
    assert set(KEYS) <= set(before) < set(after)

    train, *_ = split_context(ctx, 0.6, 0.2, purge=horizon)
    scoring = runner.campaign_scoring(train, horizon, factor_orthogonal=True)
    for key, fitness in after.items():
        assert reading(fitness) == reading(evaluate_fitness(parse(key), train, scoring)), key

    # The same campaign cannot be continued against different factor data.
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors * 1.01)
    with pytest.raises(runner.CheckpointError, match="does not match"):
        campaign(snapshot, tmp_path, "genetic", horizon, cycles=2)


@pytest.mark.integration
def test_a_campaign_cannot_resume_after_its_prices_changed(world, monkeypatch, tmp_path):
    """The snapshot keeps its name; only the numbers in it move."""
    _, ctx, factors = world
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors)
    snapshot = write_snapshot(tmp_path / "2026-01-01", ctx)
    assert interrupted_campaign(monkeypatch, snapshot, tmp_path / "run", 5)
    close = pd.read_parquet(snapshot / "close.parquet")
    close.iloc[100, 0] *= 1.01
    close.to_parquet(snapshot / "close.parquet")
    with pytest.raises(runner.CheckpointError, match="does not match"):
        campaign(snapshot, tmp_path / "run", "genetic", 5, cycles=2)


@pytest.mark.integration
@pytest.mark.parametrize("objective", ["residual", "raw"])
def test_missing_labels_stop_the_run_before_the_first_trial(world, monkeypatch, objective):
    """No session is 300 days from the end of its segment, so there is nothing to predict."""
    snapshot, _, factors = world
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors)
    scored = []
    for name in ("evolve", "random_search"):
        monkeypatch.setattr(bakeoff, name, lambda *a, **k: scored.append(a))
    flags = [] if objective == "residual" else ["--raw-ic"]
    with pytest.raises(ScoringError, match="labels cover"):
        bakeoff.main(["--snapshot", str(snapshot), "--horizon", "300", "--budget", "20", *flags])
    assert not scored


@pytest.mark.integration
@pytest.mark.parametrize("engine", ["genetic", "random"])
def test_a_missing_factor_column_stops_the_run_before_the_first_trial(
    world, monkeypatch, tmp_path, engine
):
    snapshot, _, factors = world
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors.drop(columns="HML"))
    scored = []
    monkeypatch.setattr("search.parallel.ParallelEvaluator.score", lambda *a: scored.append(a))
    with pytest.raises(runner.FactorModeError, match="HML"):
        campaign(snapshot, tmp_path, engine, 5)
    assert not scored
    assert not list(tmp_path.iterdir()), "nothing may be recorded for a run that never started"
