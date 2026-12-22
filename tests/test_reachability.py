"""Can the system actually produce each operator, end to end?

CONFORMANCE.md §6. This is the test the repository keeps needing and keeps not having.

A unit test asks *does this operator compute the right answer*. It passes for an operator
that no expression can ever contain. Five operators — `trade_when`, `xor`, `and`, `or`,
`not` — were legal in the type system, correctly implemented, individually unit-tested,
and could not appear in any expression the search would score. Two had been added one PR
earlier to fill gaps they were then unable to fill. Everything was green.

Two independent barriers produced that, which is why the check has to run the whole path:

1. **Generation.** The generator drew children blind and relied on the type check to
   reject mismatches. Booleans have no leaf, so a slot needing one was filled by accident
   or not at all: in 8,000 draws, `where` appeared 18 times and every two-boolean
   operator appeared zero times.
2. **Scoring.** `evaluate_fitness` capped branching and comparison in a single budget of
   two. A boolean can only come from a comparison, so the cheapest legal
   `trade_when(gt(a,b), x, lt(c,d))` cost three before it began.

Neither barrier is visible from inside the operator. Both are visible here.
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pytest

sys.path.insert(0, "tests")
from conftest import make_context, scoring_for  # noqa: E402

from backtesting.returns import forward_returns  # noqa: E402
from dsl import OPERATORS, canonical  # noqa: E402
from search.fitness import evaluate_fitness  # noqa: E402
from search.generate import random_alpha  # noqa: E402

#: Draws to take when asking whether the generator can produce an operator at all.
SAMPLE = 6000


@pytest.fixture(scope="module")
def population():
    """One sample of random alphas, scored, shared by every check below."""
    ctx = make_context(seed=11, n_dates=500)
    forward_returns(ctx.panels["close"], 5)
    rng = np.random.default_rng(0)

    generated: dict[str, int] = dict.fromkeys(OPERATORS, 0)
    scored: dict[str, int] = dict.fromkeys(OPERATORS, 0)

    for _ in range(SAMPLE):
        expr = random_alpha(rng, max_depth=4)
        text = canonical(expr)
        present = {name for name in OPERATORS if re.search(rf"\b{name}\(", text)}
        for name in present:
            generated[name] += 1
        if present and not evaluate_fitness(expr, ctx, scoring_for(ctx)).rejected:
            for name in present:
                scored[name] += 1
    return generated, scored


def test_every_operator_can_be_generated(population):
    """Emitted by the generator at least once. Zero means unreachable, not rare."""
    generated, _ = population
    never = sorted(name for name, count in generated.items() if count == 0)
    assert not never, f"never generated in {SAMPLE} draws: {never}"


def test_every_operator_survives_scoring(population):
    """Reaching `evaluate_fitness` and being rejected every time is the same as absent.

    This is the half a construction-rule test cannot see: the operator is built fine and
    an unrelated cap elsewhere rejects the tree containing it.
    """
    generated, scored = population
    dead = sorted(name for name in OPERATORS if generated[name] > 0 and scored[name] == 0)
    assert not dead, f"generated but never scored: {dead}"


def test_the_conditional_operators_are_not_merely_rare(population):
    """They were the casualties, so they get a floor rather than a non-zero check."""
    generated, scored = population
    for name in ("where", "trade_when", "and", "or", "not", "xor"):
        assert generated[name] >= 5, f"{name} generated only {generated[name]} times"
        assert scored[name] >= 1, f"{name} never survived scoring"


def test_a_capped_operator_would_be_caught():
    """The check itself has to be able to fail, or it proves nothing.

    Reinstates the single-budget rule that made the five unreachable and asserts this
    file's method detects it.
    """
    import search.fitness as fitness

    ctx = make_context(seed=2, n_dates=400)
    forward_returns(ctx.panels["close"], 5)
    from dsl import parse

    trade = parse("trade_when(gt(vix, 20.0), ts_returns(close, 5), lt(vix, 12.0))")
    assert evaluate_fitness(trade, ctx, scoring_for(ctx)).rejected == "", (
        "should score under split budgets"
    )

    original = fitness.MAX_BRANCHING
    try:
        # Emulate the old conflated budget: branching + comparisons against one cap.
        fitness.MAX_BRANCHING = 0
        assert evaluate_fitness(trade, ctx, scoring_for(ctx)).rejected == "too many branches"
    finally:
        fitness.MAX_BRANCHING = original
