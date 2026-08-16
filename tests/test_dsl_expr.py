"""Type system, construction rules, and expression identity."""

import pytest

from dsl import (
    Const,
    Feature,
    Op,
    Type,
    TypeError_,
    canonical,
    expr_hash,
    max_lookback,
    parse,
    size,
)

CLOSE = Feature("close")
VOLUME = Feature("volume")
VIX = Feature("vix")


# --- typing -----------------------------------------------------------------


def test_feature_types_carry_shape():
    assert CLOSE.type is Type.PANEL
    assert VIX.type is Type.MARKET
    assert Const(3).type is Type.SCALAR


def test_time_series_ops_preserve_shape():
    assert Op("ts_mean", (CLOSE,), (20,)).type is Type.PANEL
    assert Op("ts_mean", (VIX,), (20,)).type is Type.MARKET


def test_cs_rank_rejects_market_series():
    """Ranking a market-wide series across the cross-section is degenerate."""
    with pytest.raises(TypeError_, match="cs_rank argument 0"):
        Op("cs_rank", (VIX,))


def test_arithmetic_broadcasts_market_against_panel():
    assert Op("div", (CLOSE, VIX)).type is Type.PANEL
    assert Op("div", (VIX, Const(20))).type is Type.MARKET


def test_comparison_yields_bool_of_matching_shape():
    assert Op("gt", (CLOSE, Const(0))).type is Type.BOOL_PANEL
    assert Op("gt", (VIX, Const(20))).type is Type.BOOL_MARKET


def test_where_conditioned_on_market_regime_yields_panel():
    """The motivating case: momentum when VIX is low, reversal when high."""
    momentum = Op("ts_returns", (CLOSE,), (20,))
    reversal = Op("mul", (momentum, Const(-1)))
    expr = Op("where", (Op("lt", (VIX, Const(20))), momentum, reversal))
    assert expr.type is Type.PANEL


def test_where_rejects_non_boolean_condition():
    with pytest.raises(TypeError_, match="where argument 0"):
        Op("where", (CLOSE, CLOSE, VOLUME))


def test_arithmetic_rejects_boolean_operand():
    """No implicit bool->float coercion; `where` is the only consumer of a bool."""
    with pytest.raises(TypeError_, match="add argument 0"):
        Op("add", (Op("gt", (CLOSE, Const(0))), CLOSE))


def test_all_scalar_arithmetic_rejected():
    with pytest.raises(TypeError_, match="non-scalar"):
        Op("add", (Const(1), Const(2)))


def test_rolling_op_rejects_scalar_input():
    with pytest.raises(TypeError_, match="ts_mean argument 0"):
        Op("ts_mean", (Const(5),), (10,))


# --- construction rules ------------------------------------------------------


def test_window_is_a_param_not_a_child():
    """Keeps ts_mean(close, close) unconstructable."""
    with pytest.raises(TypeError_, match="takes 1 argument"):
        Op("ts_mean", (CLOSE, CLOSE), (20,))


@pytest.mark.parametrize("bad", [0, -5])
def test_window_must_be_positive(bad):
    with pytest.raises(TypeError_, match="must be >= 1"):
        Op("ts_mean", (CLOSE,), (bad,))


@pytest.mark.parametrize("bad", [2.5, True, "20"])
def test_window_must_be_an_int(bad):
    with pytest.raises(TypeError_, match="must be an int"):
        Op("ts_mean", (CLOSE,), (bad,))


def test_missing_param_rejected():
    with pytest.raises(TypeError_, match="takes params"):
        Op("ts_mean", (CLOSE,))


def test_unknown_operator_and_feature_rejected():
    with pytest.raises(TypeError_, match="unknown operator"):
        Op("ts_hurst", (CLOSE,), (20,))
    with pytest.raises(TypeError_, match="unknown feature"):
        Feature("market_cap")


@pytest.mark.parametrize("name", ["indneutralize", "scale", "exp", "eq"])
def test_deliberately_excluded_operators_stay_out(name):
    """See registry docstring: neutralisation is structural, not an operator."""
    with pytest.raises(TypeError_, match="unknown operator"):
        Op(name, (CLOSE,))


def test_forward_returns_are_not_addressable():
    """The leakage firewall: an expression cannot reference its own target."""
    for name in ("fwd_ret_1d", "fwd_ret_5d", "forward_return", "target"):
        with pytest.raises(TypeError_, match="unknown feature"):
            Feature(name)


def test_const_rejects_non_numbers():
    with pytest.raises(TypeError_, match="real number"):
        Const("1.0")
    with pytest.raises(TypeError_, match="real number"):
        Const(True)


# --- identity ----------------------------------------------------------------


def test_structural_equality_and_hashability():
    a = Op("cs_rank", (Op("ts_mean", (CLOSE,), (20,)),))
    b = Op("cs_rank", (Op("ts_mean", (CLOSE,), (20,)),))
    assert a == b
    assert len({a, b}) == 1


def test_canonical_form():
    expr = Op("cs_rank", (Op("ts_mean", (Op("ts_returns", (CLOSE,), (1,)),), (20,)),))
    assert canonical(expr) == "cs_rank(ts_mean(ts_returns(close, 1), 20))"


def test_canonical_renders_integral_constants_without_decimal():
    assert canonical(Op("gt", (CLOSE, Const(20.0)))) == "gt(close, 20)"
    assert canonical(Op("gt", (CLOSE, Const(0.5)))) == "gt(close, 0.5)"


def test_hash_is_stable_and_discriminating():
    a = Op("ts_mean", (CLOSE,), (20,))
    b = Op("ts_mean", (CLOSE,), (21,))
    assert expr_hash(a) == expr_hash(Op("ts_mean", (CLOSE,), (20,)))
    assert expr_hash(a) != expr_hash(b)


def test_hash_does_not_claim_semantic_equivalence():
    """Commuted operands are a different expression; only structure is hashed."""
    assert expr_hash(Op("add", (CLOSE, VOLUME))) != expr_hash(Op("add", (VOLUME, CLOSE)))


# --- lookback and size -------------------------------------------------------


def test_rolling_window_consumes_w_minus_one_bars():
    assert max_lookback(Op("ts_mean", (CLOSE,), (20,))) == 19


def test_delay_consumes_full_window():
    assert max_lookback(Op("ts_delay", (CLOSE,), (5,))) == 5


def test_lookback_accumulates_through_nesting():
    expr = Op("ts_mean", (Op("ts_returns", (CLOSE,), (1,)),), (20,))
    assert max_lookback(expr) == 19 + 1


def test_lookback_takes_the_deepest_branch():
    expr = Op("add", (Op("ts_mean", (CLOSE,), (50,)), Op("ts_mean", (VOLUME,), (10,))))
    assert max_lookback(expr) == 49


def test_leaves_have_no_lookback():
    assert max_lookback(CLOSE) == 0
    assert max_lookback(Const(1)) == 0


def test_size_counts_every_node():
    assert size(Op("cs_rank", (Op("ts_mean", (CLOSE,), (20,)),))) == 3


# --- expanded operator set ---------------------------------------------------


def test_registry_covers_the_reference_operator_families():
    """Every family from Alpha101 that survives our admission rules is present."""
    from dsl import OPERATORS

    expected = {
        # time-series unary
        "ts_mean",
        "ts_std",
        "ts_rank",
        "ts_sum",
        "ts_product",
        "ts_min",
        "ts_max",
        "ts_argmin",
        "ts_argmax",
        "ts_median",
        "ts_zscore",
        "ts_skew",
        "ts_kurt",
        "ts_decay_linear",
        "ts_slope",
        "ts_delay",
        "ts_returns",
        "ts_delta",
        # time-series binary
        "ts_corr",
        "ts_cov",
        # cross-sectional
        "cs_rank",
        "cs_zscore",
        "cs_demean",
        "cs_scale",
        "cs_winsorize",
        # elementwise
        "abs",
        "log",
        "sign",
        "sqrt",
        "neg",
        "inverse",
        "tanh",
        "signed_power",
        "add",
        "sub",
        "mul",
        "div",
        "maximum",
        "minimum",
        # comparison / logical / selection
        "gt",
        "lt",
        "ge",
        "le",
        "and",
        "or",
        "not",
        "where",
    }
    assert expected <= set(OPERATORS)


@pytest.mark.parametrize(
    "name",
    [
        "ts_sum",
        "ts_min",
        "ts_max",
        "ts_argmin",
        "ts_argmax",
        "ts_median",
        "ts_zscore",
        "ts_skew",
        "ts_kurt",
        "ts_decay_linear",
        "ts_slope",
        "ts_product",
        "ts_delta",
    ],
)
def test_time_series_ops_accept_panel_and_market(name):
    assert Op(name, (CLOSE,), (10,)).type is Type.PANEL
    assert Op(name, (VIX,), (10,)).type is Type.MARKET


@pytest.mark.parametrize("name", ["ts_corr", "ts_cov"])
def test_rolling_bivariate_ops_broadcast(name):
    """corr(stock, VIX) is well-formed: a per-stock series against a market series."""
    assert Op(name, (CLOSE, VOLUME), (20,)).type is Type.PANEL
    assert Op(name, (CLOSE, VIX), (20,)).type is Type.PANEL
    assert Op(name, (VIX, VIX), (20,)).type is Type.MARKET


@pytest.mark.parametrize("name", ["cs_rank", "cs_zscore", "cs_demean", "cs_scale"])
def test_cross_sectional_ops_are_panel_only(name):
    assert Op(name, (CLOSE,)).type is Type.PANEL
    with pytest.raises(TypeError_, match=f"{name} argument 0"):
        Op(name, (VIX,))


@pytest.mark.parametrize("name", ["abs", "log", "sign", "sqrt", "neg", "inverse", "tanh"])
def test_elementwise_unary_preserves_shape_and_rejects_scalars(name):
    assert Op(name, (CLOSE,)).type is Type.PANEL
    assert Op(name, (VIX,)).type is Type.MARKET
    with pytest.raises(TypeError_, match=f"{name} argument 0"):
        Op(name, (Const(4),))


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_elementwise_binary_min_max(name):
    assert Op(name, (CLOSE, Const(0))).type is Type.PANEL


@pytest.mark.parametrize("name", ["ge", "le"])
def test_added_comparisons_yield_bools(name):
    assert Op(name, (CLOSE, Const(0))).type is Type.BOOL_PANEL


def test_logical_ops_combine_conditions():
    cheap = Op("lt", (CLOSE, Const(10)))
    liquid = Op("gt", (VOLUME, Const(1000000)))
    assert Op("and", (cheap, liquid)).type is Type.BOOL_PANEL
    assert Op("not", (cheap,)).type is Type.BOOL_PANEL
    assert (
        Op("or", (Op("gt", (VIX, Const(20))), Op("lt", (VIX, Const(10))))).type is Type.BOOL_MARKET
    )


def test_logical_ops_reject_non_bool():
    with pytest.raises(TypeError_, match="and argument 0"):
        Op("and", (CLOSE, CLOSE))


def test_non_window_params_do_not_consume_history():
    """An exponent and a winsorising threshold are numbers, not spans of days."""
    assert max_lookback(Op("signed_power", (CLOSE,), (2,))) == 0
    assert max_lookback(Op("cs_winsorize", (CLOSE,), (4,))) == 0
    # ...but a window underneath them still counts.
    assert max_lookback(Op("signed_power", (Op("ts_mean", (CLOSE,), (20,)),), (3,))) == 19


def test_ts_delta_consumes_full_window_like_delay():
    assert max_lookback(Op("ts_delta", (CLOSE,), (5,))) == 5


def test_bivariate_lookback_counts_the_window_once():
    expr = Op("ts_corr", (CLOSE, VOLUME), (20,))
    assert max_lookback(expr) == 19


# --- linear operators may not nest in themselves ------------------------------


@pytest.mark.parametrize(
    "name", ["ts_slope", "ts_mean", "ts_sum", "ts_delta", "ts_decay_linear", "ts_ewma"]
)
def test_a_linear_self_nest_admits_exactly_one_ordering(name):
    """Linear filters commute, so the two orderings are one signal under two names.

    Measured: ts_mean(ts_mean(x, 2), 10) and ts_mean(ts_mean(x, 10), 2) agree to 1e-13.
    That is a *spelling* problem. Banning the form — which is what this rule used to do —
    fixed it by deleting a filter shape, and the shape is real: a mean of a mean is
    triangular, and over windows 2..15 the closest single boxcar to ts_mean(ts_mean(x,5),5)
    was ts_mean(x, 9), still off by 3.18. Nine operators lost reachable forms that way.

    So the nested form stays and only the wider-window-outside spelling is admitted.
    """
    wider_outside = Op(name, (Op(name, (CLOSE,), (5,)),), (20,))
    assert wider_outside.type is Type.PANEL

    with pytest.raises(TypeError_, match="commutes"):
        Op(name, (Op(name, (CLOSE,), (20,)),), (5,))


def test_ts_delay_still_folds_and_is_rejected_outright():
    """The one operator whose nested form really does collapse to a single node."""
    with pytest.raises(TypeError_, match="folds when nested"):
        Op("ts_delay", (Op("ts_delay", (CLOSE,), (2,)),), (3,))


def test_equal_windows_nest_because_there_is_only_one_spelling():
    assert Op("ts_mean", (Op("ts_mean", (CLOSE,), (5,)),), (5,)).type is Type.PANEL


@pytest.mark.parametrize(
    ("outer", "inner"),
    [
        ("ts_rank", "ts_rank"),
        ("ts_zscore", "ts_zscore"),
        ("ts_zscore", "ts_rank"),
        ("ts_rank", "ts_zscore"),
    ],
)
def test_a_normaliser_may_not_wrap_another_normaliser(outer, inner):
    """Stacked time-series normalisation is a node spent on in-sample fit.

    These are not *exactly* idempotent — the windows differ, so a rank of a rank is
    technically a different filter — which is why they escape `rejects_self_nesting`.
    But the difference is a hair, and the search was visibly walking through the gap:
    `ts_zscore(ts_zscore(high, 252), 10)` reached the top twenty by buying a fraction of
    fitness for a whole extra node. Judged not worth the bloat it invites.
    """
    with pytest.raises(TypeError_, match="re-normalises"):
        Op(outer, (Op(inner, (CLOSE,), (5,)),), (20,))


def test_a_normaliser_may_still_wrap_anything_else():
    """The rule is narrow: only normaliser-on-normaliser."""
    assert Op("ts_zscore", (Op("ts_mean", (CLOSE,), (5,)),), (20,)).type is Type.PANEL
    assert Op("ts_rank", (Op("ts_slope", (CLOSE,), (5,)),), (20,)).type is Type.PANEL
    # Cross-sectional and time-series normalisation answer different questions.
    assert Op("cs_rank", (Op("ts_zscore", (CLOSE,), (20,)),)).type is Type.PANEL


def test_linear_operators_may_nest_through_something_else():
    """Only a *direct* self-nest is redundant; mixed compositions stay reachable."""
    assert canonical(parse("ts_slope(ts_mean(close, 5), 20)")) == "ts_slope(ts_mean(close, 5), 20)"
    assert canonical(parse("ts_slope(ts_rank(high, 5), 60)")) == "ts_slope(ts_rank(high, 5), 60)"
    # Indirect self-nesting is still allowed: normalising it away would need algebra.
    assert parse("ts_slope(ts_rank(ts_slope(close, 5), 10), 20)").type is Type.PANEL


def test_different_linear_operators_may_nest():
    assert parse("ts_mean(ts_slope(close, 20), 5)").type is Type.PANEL
    assert parse("ts_sum(ts_delta(close, 3), 10)").type is Type.PANEL


@pytest.mark.parametrize("name", ["abs", "sign", "cs_rank", "cs_zscore", "cs_demean", "cs_scale"])
def test_an_idempotent_operator_cannot_nest_directly_in_itself(name):
    """f(f(x)) == f(x), verified on real panels, so the nested form is a longer spelling."""
    with pytest.raises(TypeError_, match="idempotent"):
        Op(name, (Op(name, (CLOSE,)),))


def test_an_involution_cannot_nest_directly_in_itself():
    """f(f(x)) == x on the whole domain, so the pair rewrites its own input."""
    with pytest.raises(TypeError_, match="undoes itself"):
        Op("neg", (Op("neg", (CLOSE,)),))


def test_inverse_is_not_treated_as_an_involution():
    """Measured: under protected division inverse(inverse(0.0)) is NaN, not 0.0.

    The rule claimed an identity that does not hold at the boundary, so rejecting the
    pair changed semantics rather than preserving them. Small in practice; the point is
    that a rejection rule has to rest on an identity that holds everywhere.
    """
    assert Op("inverse", (Op("inverse", (CLOSE,)),)).type is Type.PANEL


def test_different_idempotent_operators_may_still_compose():
    """Only a self-nest is pointless; mixing them is a genuinely different transform."""
    assert parse("abs(neg(close))").type is Type.PANEL
    assert parse("cs_rank(cs_zscore(close))").type is Type.PANEL
    assert parse("sign(cs_demean(close))").type is Type.PANEL


def test_a_single_application_is_always_fine():
    for text in ("neg(close)", "abs(close)", "cs_rank(close)", "inverse(close)"):
        assert parse(text).type is Type.PANEL


def test_indirect_self_nesting_is_still_reachable():
    """Normalising this away would need algebra; the rule stays deliberately narrow."""
    assert parse("cs_rank(ts_mean(cs_rank(close), 5))").type is Type.PANEL
