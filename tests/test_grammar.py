"""W2 — the productive typed grammar.

The retry generator drew an operator from all 57, built children blind, and let the type
checker reject the mismatches. It worked, but the realised grammar was an artefact of
retry statistics rather than of any declared prior: `ts_returns` took 9.02% of operator
nodes against a 1.75% uniform share, and the four boolean connectives shared 0.30%.
"""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
import pytest
from conftest import scoring_for

from dsl import OPERATORS, Const, Expr, Feature, Op, Type, TypeError_, walk
from search import random_alpha as retry_alpha
from search.grammar import (
    LEAF_TYPES,
    can_produce,
    producible,
    productions_for,
    random_alpha,
    random_typed,
    return_type,
)

SAMPLE = {
    Type.PANEL: Feature("close"),
    Type.MARKET: Feature("vix"),
    Type.SCALAR: Const(1.0),
    Type.BOOL_PANEL: Op("gt", (Feature("close"), Const(0.0))),
    Type.BOOL_MARKET: Op("gt", (Feature("vix"), Const(0.0))),
}


def depth_of(expr: Expr) -> int:
    if not isinstance(expr, Op):
        return 0
    return 1 + max((depth_of(c) for c in expr.children), default=0)


# --- the productivity table must agree with the type checker ------------------


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_return_type_agrees_with_the_constructor(name):
    """The table predicts what `Op` would build, without building it.

    This is the whole basis of the grammar: if the prediction and the constructor ever
    disagree, generation is either discarding legal trees or emitting illegal ones.
    """
    sig = OPERATORS[name]
    for combo in product(SAMPLE, repeat=sig.arity):
        predicted = return_type(name, combo)
        children = tuple(SAMPLE[t] for t in combo)
        params = tuple(2 for _ in sig.params)
        try:
            actual = Op(name, children, params).type
        except TypeError_:
            # The constructor also enforces rules the table deliberately does not encode
            # — self-nesting, redundant nests, canonical window order. Those are policy
            # about what is worth building, not about what is well-typed, so a rejection
            # here is only a contradiction when the table claimed the call was ill-typed
            # for *type* reasons and the sample expressions cannot trigger the others.
            continue
        assert predicted == actual, f"{name}{combo}: table said {predicted}, builder said {actual}"


def test_every_type_is_producible_and_booleans_need_a_level():
    """Booleans have no leaf, so they cannot exist at depth 0."""
    assert producible(0) == LEAF_TYPES
    assert Type.BOOL_PANEL not in producible(0)
    assert Type.BOOL_PANEL in producible(1)
    for t in Type:
        assert can_produce(t, 3), t


def test_stored_combinations_really_yield_the_target():
    """Every combination in the table produces the type it is filed under."""
    for target in Type:
        for prod in productions_for(target, 3):
            assert prod.combos, f"{prod.name} filed under {target} with no combinations"
            for combo in prod.combos:
                assert return_type(prod.name, combo) is target, (prod.name, combo, target)


def test_no_production_exists_below_depth_one():
    for t in Type:
        assert productions_for(t, 0) == ()


# --- generation ---------------------------------------------------------------


def test_every_generated_alpha_is_a_panel():
    """The root contract. A per-slot type union broke this in 158 of 4,000 draws.

    `add` yields PANEL from both (PANEL, MARKET) and (MARKET, PANEL), so per-slot unions
    are both {PANEL, MARKET} — and independent sampling can draw (MARKET, MARKET), which
    yields MARKET. Combinations are stored jointly to make that unconstructable.
    """
    rng = np.random.default_rng(0)
    for _ in range(1500):
        assert random_alpha(rng, max_depth=4).type is Type.PANEL


def test_generation_respects_the_depth_budget():
    rng = np.random.default_rng(1)
    for budget in (1, 2, 3, 4, 5):
        for _ in range(200):
            assert depth_of(random_alpha(rng, max_depth=budget)) <= budget


def test_a_requested_type_is_the_type_returned():
    rng = np.random.default_rng(2)
    for target in Type:
        for _ in range(100):
            expr = random_typed(rng, frozenset({target}), 4)
            if expr is not None:
                assert expr.type is target


def test_generation_is_deterministic_under_a_seed():
    from dsl import canonical

    first = [canonical(random_alpha(np.random.default_rng(7), max_depth=4)) for _ in range(1)]
    second = [canonical(random_alpha(np.random.default_rng(7), max_depth=4)) for _ in range(1)]
    assert first == second


# --- the measurement the package exists for ------------------------------------


def survey(fn, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    ops = Counter()
    for _ in range(n):
        ops.update(x.name for x in walk(fn(rng, max_depth=4)) if isinstance(x, Op))
    return ops


def deviation_from_uniform(ops: Counter) -> float:
    total = sum(ops.values())
    uniform = total / len(OPERATORS)
    return sum(abs(ops.get(n, 0) - uniform) for n in OPERATORS) / total


def test_the_realised_distribution_is_closer_to_uniform_than_retry_sampling():
    """The point of the package, stated as a number.

    Not a claim that uniform is the right prior — it is the claim that the realised
    frequency should follow a *declared* prior rather than fall out of how often a blind
    draw happened to type.
    """
    productive = deviation_from_uniform(survey(random_alpha))
    retry = deviation_from_uniform(survey(retry_alpha))
    assert productive < retry, f"productive {productive:.3f} vs retry {retry:.3f}"
    assert productive < 0.25, productive


def test_boolean_connectives_are_actually_reachable():
    """0.30% of nodes under retry sampling; they need to be findable, not theoretical."""
    ops = survey(random_alpha)
    total = sum(ops.values())
    connectives = sum(ops.get(n, 0) for n in ("and", "or", "not", "xor"))
    assert connectives > 0, "no connective generated at all"
    assert connectives / total > 0.005, f"connectives only {connectives / total:.2%} of nodes"


def test_no_operator_is_unreachable():
    """The failure this repository has shipped repeatedly."""
    ops = survey(random_alpha, n=3000)
    missing = sorted(set(OPERATORS) - set(ops))
    assert not missing, f"unreachable: {missing}"


# --- the caller ----------------------------------------------------------------


def test_both_grammars_are_selectable_and_run(dsl_context):
    """A grammar nobody can select is a grammar nobody uses."""
    from backtesting.returns import forward_returns
    from search import DEFAULT_GRAMMAR, GRAMMARS, evolve

    assert DEFAULT_GRAMMAR == "productive"
    assert set(GRAMMARS) == {"productive", "retry"}

    forward_returns(dsl_context.panels["close"], 5)
    for name in GRAMMARS:
        result = evolve(
            dsl_context,
            scoring_for(dsl_context),
            generations=1,
            population_size=8,
            seed=1,
            grammar=name,
        )
        assert result.trials > 0, name


def test_an_unknown_grammar_is_refused():
    from conftest import make_context

    from search import evolve

    with pytest.raises(ValueError, match="unknown grammar"):
        evolve(
            ctx := make_context(seed=0, n_dates=200),
            scoring_for(ctx),
            generations=1,
            population_size=4,
            grammar="nope",
        )
