"""W9 — the comparison that decides whether the genetic algorithm earns its cost.

It has sat on the build list since the search was written and never run. That is not a
cosmetic gap: a GA generates a large number of *correlated* trials, and every
deflated-Sharpe threshold in the project is harder to clear because of the count. If
undirected sampling finds as many distinct alphas per candidate, the GA is buying nothing
and charging for it.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.bakeoff import DISTINCT_RHO, Bakeoff, EngineResult, count_distinct, run_pair


def _individual(fingerprint, value=1.0):
    from search.evolve import Individual
    from search.fitness import Fitness

    return Individual(expr=None, fitness=Fitness(value=value, fingerprint=fingerprint))


def test_identical_signals_count_as_one_idea():
    fp = np.linspace(0, 1, 64)
    assert count_distinct([_individual(fp), _individual(fp.copy())]) == 1


def test_uncorrelated_signals_count_separately():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=256), rng.normal(size=256)
    assert count_distinct([_individual(a), _individual(b)]) == 2


def test_an_individual_without_a_fingerprint_is_skipped():
    """A candidate that never scored cannot be evidence of diversity."""
    assert count_distinct([_individual(None), _individual(np.linspace(0, 1, 64))]) == 1


def test_the_comparison_unit_is_per_trial_not_per_run():
    """Trials are what the multiple-testing correction charges for.

    Comparing raw counts would let whichever engine happened to score more candidates look
    better for having spent more.
    """
    lean = EngineResult(engine="a", seed=0, trials=100, distinct=10)
    greedy = EngineResult(engine="b", seed=0, trials=1000, distinct=20)
    assert lean.distinct_per_1k > greedy.distinct_per_1k


def test_the_verdict_names_random_as_the_winner_when_it_wins():
    """The report must be able to say the GA lost, or it is not a comparison.

    There is no prize for owning a genetic algorithm, and a bakeoff that can only ever
    confirm the incumbent is decoration.
    """
    result = Bakeoff(
        rows=[
            EngineResult(engine="genetic", seed=0, trials=1000, distinct=5),
            EngineResult(engine="random", seed=0, trials=1000, distinct=50),
        ]
    )
    verdict = result.verdict()
    assert "Random search wins" in verdict
    assert "0.10x" in verdict


def test_an_empty_bakeoff_says_so_rather_than_dividing_by_zero():
    assert Bakeoff().verdict() == "no runs"


@pytest.mark.integration
def test_both_engines_run_on_the_same_budget(dsl_context):
    """Reachability. The engines must actually be comparable, not merely both callable."""
    from backtesting.returns import forward_returns

    fwd = forward_returns(dsl_context.panels["close"], 5)
    rows = run_pair(dsl_context, fwd, budget=40, seed=0, population=20)

    assert {r.engine for r in rows} == {"genetic", "random"}
    for row in rows:
        assert row.trials > 0, f"{row.engine} scored nothing"
        assert 0 <= row.distinct <= row.kept

    genetic, random_ = (next(r for r in rows if r.engine == e) for e in ("genetic", "random"))
    # Within a factor of three: a comparison at wildly unequal budget measures the budget.
    assert 1 / 3 < genetic.trials / random_.trials < 3, (
        f"budgets differ too much to compare: {genetic.trials} vs {random_.trials}"
    )
    # And the same number of candidates, which the first version of this bakeoff did not do.
    assert genetic.kept == random_.kept, (
        f"comparing {genetic.kept} genetic candidates against {random_.kept} random ones "
        "measures the result-set size, not the engine"
    )


def test_both_engines_are_truncated_to_the_same_count():
    """The bug this bakeoff shipped with, as a regression test.

    `EvolutionResult.best` is the accumulated hall of fame and grows past `keep_best`;
    `RandomSearchResult.best` is exactly `keep_best`. The first run compared 206 genetic
    candidates against 60 random ones and announced that the genetic algorithm found
    "4.09x the distinct alphas per 1,000 trials" — most of which was 3.4x the candidates.
    """
    from benchmarks.bakeoff import TOP_N, _summarise

    rng = np.random.default_rng(0)
    many = [_individual(rng.normal(size=64), value=float(v)) for v in range(200)]
    few = [_individual(rng.normal(size=64), value=float(v)) for v in range(30)]

    assert _summarise("a", 0, many, trials=100).kept == TOP_N
    assert _summarise("b", 0, few, trials=100).kept == 30


def test_truncation_keeps_the_best_not_the_first():
    """Ranked by value, or the comparison would reward whichever engine happened to
    return its candidates in a luckier order."""
    from benchmarks.bakeoff import _summarise

    weak = _individual(np.linspace(0, 1, 64), value=0.01)
    strong = _individual(np.linspace(1, 0, 64), value=0.99)
    assert _summarise("a", 0, [weak, strong], trials=10, top_n=1).best_value == 0.99


def test_distinct_threshold_matches_the_stated_gate():
    """0.9 is the number the plan and `library/prune.py` both state."""
    assert DISTINCT_RHO == 0.9
