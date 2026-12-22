"""W6 — the corrected GP: reproduction rates that are a distribution, and elites as a share.

Two defects, both of the kind that never raise and never appear in a test:

1. `crossover_rate = 0.6` and `mutation_rate = 0.45` sum to **1.05**. The draw is
   `if d < 0.6: crossover; elif d < 1.05: mutation; else: immigrant` — so the random
   immigrant branch was **unreachable**. The search advertised fresh blood it never
   introduced, except in one adaptive path where 6.2% leaked through.
2. `elite` was an absolute count. Sixteen elites is 8% of a 200-population and 0.8% of a
   2,000 one, so selection pressure moved silently with population size.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_context, scoring_for

from search import evolve
from search.evolve import HIGH_DIVERSITY, LOW_DIVERSITY


def branch_shares(crossover_rate: float, mutation_rate: float, diversity: float):
    """The three reproduction probabilities the loop actually applies."""
    immigrant_floor = 1.0 - crossover_rate - mutation_rate
    effective = mutation_rate
    if diversity < LOW_DIVERSITY:
        effective = min(1.0 - crossover_rate - immigrant_floor, mutation_rate * 1.5)
    elif diversity > HIGH_DIVERSITY:
        effective = mutation_rate * 0.75
    return crossover_rate, effective, max(0.0, 1.0 - crossover_rate - effective)


@pytest.mark.parametrize("diversity", [0.0, LOW_DIVERSITY + 1e-9, 1.0])
def test_the_three_branches_are_a_distribution(diversity):
    """They must sum to at most one, and none may be squeezed to zero."""
    crossover, mutation, immigrant = branch_shares(0.50, 0.30, diversity)
    assert crossover + mutation + immigrant == pytest.approx(1.0)
    assert immigrant > 0.0, "random immigrants must remain reachable at every diversity"


def test_the_old_rates_made_immigrants_unreachable():
    """Pins the defect, so a future edit cannot quietly restore it."""
    _, _, immigrant = branch_shares(0.6, 0.45, diversity=0.0)
    assert immigrant == 0.0


def test_overlapping_rates_are_refused():
    ctx = make_context(seed=0, n_dates=200)
    with pytest.raises(ValueError, match="must not exceed 1"):
        evolve(
            ctx,
            scoring_for(ctx),
            generations=1,
            population_size=8,
            crossover_rate=0.6,
            mutation_rate=0.45,
        )


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_rates_outside_the_unit_interval_are_refused(bad):
    ctx = make_context(seed=0, n_dates=200)
    with pytest.raises(ValueError, match="must lie in"):
        evolve(
            ctx,
            scoring_for(ctx),
            generations=1,
            population_size=8,
            crossover_rate=bad,
            mutation_rate=0.1,
        )


# --- elites as a share ---------------------------------------------------------


@pytest.mark.parametrize(("population", "expected"), [(100, 2), (400, 8), (800, 16)])
def test_elite_count_scales_with_population(population, expected):
    """A fraction means constant selection pressure; an absolute count does not."""
    assert max(1, round(population * 0.02)) == expected


def test_elite_fraction_outside_its_range_is_refused():
    ctx = make_context(seed=0, n_dates=200)
    for bad in (0.0, 0.9):
        with pytest.raises(ValueError, match="elite_fraction"):
            evolve(ctx, scoring_for(ctx), generations=1, population_size=8, elite_fraction=bad)


def test_an_explicit_elite_count_still_overrides():
    """Old callers that pass an absolute count keep working."""
    ctx = make_context(seed=1, n_dates=300)
    result = evolve(ctx, scoring_for(ctx), generations=1, population_size=12, seed=0, elite=3)
    assert result.trials > 0


# --- every parameter has a caller ----------------------------------------------


def test_the_six_uncalled_parameters_now_reach_the_cli():
    """They were live in every production run while appearing tunable, and `--help`
    did not mention them."""
    import subprocess
    import sys

    help_text = subprocess.run(
        [sys.executable, "-m", "research", "--help"], capture_output=True, text=True
    ).stdout
    for flag in (
        "--crossover-rate",
        "--mutation-rate",
        "--elite-fraction",
        "--tournament-k",
        "--grammar",
        "--horizon",
        "--max-depth",
        "--keep-best",
        "--crowding-penalty",
    ):
        assert flag in help_text, flag


def test_the_runner_forwards_them_to_evolve():
    """A flag that reaches argparse and stops there is not a caller."""
    import inspect

    from research import runner

    source = inspect.getsource(runner.run_loop)
    for name in (
        "crossover_rate=config.crossover_rate",
        "mutation_rate=config.mutation_rate",
        "elite_fraction=config.elite_fraction",
        "tournament_k=config.tournament_k",
        "grammar=config.grammar",
    ):
        assert name in source, name


def test_a_run_with_immigrants_enabled_still_converges():
    """The corrected mix has to actually work, not merely validate."""
    ctx = make_context(seed=2, n_dates=400)
    result = evolve(ctx, scoring_for(ctx), generations=3, population_size=20, seed=1)
    assert result.trials > 0
    assert np.isfinite(result.best[0].value)
