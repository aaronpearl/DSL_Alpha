"""Negations the search cannot tell apart."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import scoring_for

from backtesting.metrics import rank_ic
from backtesting.returns import forward_returns
from dsl import canonical, evaluate_alpha, parse
from search.simplify import fold_negations


def folded(text: str) -> str:
    return canonical(fold_negations(parse(text)))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A negation at the root is the whole point: fitness reads abs(icir).
        ("neg(ts_slope(close, 20))", "ts_slope(close, 20)"),
        # Below a linear operator it hoists out, because L(-x) == -L(x)...
        ("ts_slope(neg(close), 20)", "ts_slope(close, 20)"),
        ("ts_mean(neg(close), 10)", "ts_mean(close, 10)"),
        ("ts_delta(neg(volume), 5)", "ts_delta(volume, 5)"),
        # ...and keeps hoisting through a chain of them.
        ("ts_mean(ts_slope(neg(close), 5), 10)", "ts_mean(ts_slope(close, 5), 10)"),
        # Two negations cancel. Materialising this would build neg(neg(...)), which the
        # construction rules reject, so the fold has to carry the sign as a flag.
        ("ts_mean(neg(ts_slope(neg(close), 5)), 10)", "ts_mean(ts_slope(close, 5), 10)"),
    ],
)
def test_negations_hoist_out_of_linear_operators(text, expected):
    assert folded(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "abs(neg(close))",  # abs is not odd
        "ts_corr(neg(close), volume, 20)",  # correlation is not linear in its inputs
        "add(neg(close), open)",  # linear, but the negation is on one addend only
        "ts_rank(neg(close), 10)",  # rank is monotone, not linear
    ],
)
def test_a_negation_that_cannot_be_hoisted_is_left_alone(text):
    assert folded(text) == canonical(parse(text))


def test_an_expression_without_negations_is_untouched():
    for text in ("ts_slope(close, 20)", "cs_rank(ts_corr(close, volume, 10))"):
        assert folded(text) == canonical(parse(text))


def test_the_folded_form_really_is_the_same_alpha_up_to_sign(dsl_context):
    """The identity the rejection rests on, measured rather than asserted.

    `ts_slope(close, 20)` and `ts_slope(neg(close), 20)` were both in the real library at
    train ICIR -0.1368 and +0.1368.
    """
    fwd = forward_returns(dsl_context.panels["close"], 5)
    for text in ("ts_slope(neg(close), 20)", "neg(ts_mean(close, 10))"):
        original = rank_ic(evaluate_alpha(parse(text), dsl_context), fwd).mean()
        simplified = rank_ic(evaluate_alpha(fold_negations(parse(text)), dsl_context), fwd).mean()
        assert np.isfinite(original)
        assert original == pytest.approx(-simplified, rel=1e-9)


def test_the_search_rejects_a_sign_duplicate(dsl_context):
    from search.fitness import evaluate_fitness

    forward_returns(dsl_context.panels["close"], 5)
    assert evaluate_fitness(
        parse("ts_slope(neg(close), 20)"), dsl_context, scoring_for(dsl_context)
    ).rejected == ("sign duplicate")
    # The form it folds to is exactly what the search should keep instead.
    assert (
        evaluate_fitness(
            parse("ts_slope(close, 20)"), dsl_context, scoring_for(dsl_context)
        ).rejected
        == ""
    )
