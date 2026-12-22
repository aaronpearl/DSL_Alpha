"""W7 and W8 — evaluation identity, and typed random search as the control engine.

W7: the fitness cache keys on canonical text, which answers "is this the same formula"
and not "may I reuse this score". A score is a function of the panels, the target, the
evaluator, the grammar and the scoring arithmetic as well as the formula. Merging two
different experiments under one key both corrupts the result and understates the trial
count the deflated Sharpe ratio depends on.

W8: the system has never known whether its GP beats undirected sampling at equal budget.
In the last corrected campaign, 15 of the top 20 stored candidates were a bare feature or
a single operator on one. This is the control that settles it.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_context, scoring_for

from backtesting.returns import forward_returns
from dsl import canonical, parse
from search import EvaluationKey, evaluation_identity, expression_identity, random_search

FIELDS = dict(
    snapshot="abc123",
    segment="train",
    horizon=5,
    fitness_version=2,
    scored_on="residual_sharpe",
    grammar_version=1,
    factors="ff5mom-v1",
)


def key(expr_text: str = "ts_returns(close, 5)", **overrides) -> EvaluationKey:
    return evaluation_identity(parse(expr_text), **{**FIELDS, **overrides})


# --- W7: identity --------------------------------------------------------------


def test_the_same_formula_has_the_same_expression_identity():
    a = expression_identity(parse("ts_returns(close, 5)"))
    b = expression_identity(parse("ts_returns(close,5)"))  # whitespace only
    assert a == b


def test_different_formulas_have_different_expression_identity():
    a = expression_identity(parse("ts_returns(close, 5)"))
    b = expression_identity(parse("ts_returns(close, 6)"))
    assert a != b


def test_identical_context_is_compatible():
    assert key().compatible_with(key())


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot", "different"),
        ("segment", "validation"),
        ("horizon", 10),
        ("fitness_version", 3),
        ("scored_on", "icir"),
        ("grammar_version", 2),
        ("factors", "none"),
    ],
)
def test_every_component_breaks_compatibility(field, value):
    """Each field must matter. One that does not is a silent equivalence claim."""
    assert not key().compatible_with(key(**{field: value})), field


def test_a_different_formula_breaks_compatibility():
    assert not key().compatible_with(key("ts_returns(close, 21)"))


def test_the_digest_is_order_independent_and_stable():
    first = key().digest()
    second = evaluation_identity(
        parse("ts_returns(close, 5)"), **dict(reversed(list(FIELDS.items())))
    )
    assert first == second.digest()
    assert first == key().digest()


def test_no_field_has_a_default_that_could_be_inherited():
    """A default here would be a silent claim the component does not affect the score."""
    import dataclasses

    required = [
        f.name
        for f in dataclasses.fields(EvaluationKey)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    ]
    assert set(required) == {"expression", *FIELDS}, required


# --- W8: random search ---------------------------------------------------------


@pytest.fixture(scope="module")
def panel():
    ctx = make_context(seed=3, n_dates=400)
    return ctx, forward_returns(ctx.panels["close"], 5)


def test_budget_counts_distinct_expressions_not_proposals(panel):
    """Counting proposals would let a generator look efficient by repeating itself, and
    would make the trial count an accident of the duplicate rate."""
    ctx, fwd = panel
    result = random_search(ctx, scoring_for(ctx), budget=200, seed=0)
    assert result.trials == 200
    assert result.duplicates > 0, "no duplicates at all suggests the counter is not wired"


def test_no_expression_is_scored_twice(panel):
    ctx, fwd = panel
    result = random_search(ctx, scoring_for(ctx), budget=150, seed=1)
    texts = [canonical(i.expr) for i in result.best]
    assert len(texts) == len(set(texts))


def test_a_rejected_formula_is_never_among_the_best():
    """What is kept is stored, and a formula nobody could score has no direction to trade."""
    ctx = make_context(seed=0, n_dates=300)
    result = random_search(ctx, scoring_for(ctx), budget=40, seed=0, keep_best=60)
    assert result.rejected > 0, "the draw rejected nothing, so this shows nothing"
    assert result.best and all(i.fitness.viable for i in result.best)
    assert len(result.best) + result.rejected == result.trials == 40


def test_random_search_is_deterministic_under_a_seed(panel):
    ctx, fwd = panel
    a = random_search(ctx, scoring_for(ctx), budget=80, seed=5)
    b = random_search(ctx, scoring_for(ctx), budget=80, seed=5)
    assert [canonical(i.expr) for i in a.best] == [canonical(i.expr) for i in b.best]
    assert a.trials == b.trials


def test_a_different_seed_explores_differently(panel):
    ctx, fwd = panel
    a = random_search(ctx, scoring_for(ctx), budget=80, seed=5)
    b = random_search(ctx, scoring_for(ctx), budget=80, seed=6)
    assert [canonical(i.expr) for i in a.best] != [canonical(i.expr) for i in b.best]


def test_it_finds_something_viable(panel):
    """A control that never produces a viable candidate cannot be a baseline."""
    ctx, fwd = panel
    result = random_search(ctx, scoring_for(ctx), budget=200, seed=2)
    assert result.best
    assert np.isfinite(result.best[0].value)


def test_rejections_are_counted_separately_from_trials(panel):
    ctx, fwd = panel
    result = random_search(ctx, scoring_for(ctx), budget=200, seed=3)
    assert result.rejected > 0
    assert result.rejected <= result.trials


def test_both_grammars_are_usable(panel):
    ctx, fwd = panel
    for grammar in ("productive", "retry"):
        result = random_search(ctx, scoring_for(ctx), budget=60, seed=0, grammar=grammar)
        assert result.trials == 60, grammar


def test_an_unknown_grammar_is_refused(panel):
    ctx, fwd = panel
    with pytest.raises(ValueError, match="unknown grammar"):
        random_search(ctx, scoring_for(ctx), budget=10, grammar="nope")


def test_keep_best_bounds_what_is_retained(panel):
    ctx, fwd = panel
    result = random_search(ctx, scoring_for(ctx), budget=200, seed=4, keep_best=10)
    assert len(result.best) == 10
    values = [i.value for i in result.best]
    assert values == sorted(values, reverse=True)
