"""Type system, construction rules, and expression identity."""

import pytest

from dsl import Const, Feature, Op, Type, TypeError_, canonical, expr_hash, max_lookback, size

CLOSE = Feature("close")
VOLUME = Feature("volume")
VIX = Feature("vix")


# --- typing -----------------------------------------------------------------


def test_feature_types_carry_shape():
    assert CLOSE.type is Type.PANEL
    assert VIX.type is Type.MARKET
    assert Const(3).type is Type.SCALAR


def test_time_series_ops_preserve_shape():
    assert Op("sma", (CLOSE,), (20,)).type is Type.PANEL
    assert Op("sma", (VIX,), (20,)).type is Type.MARKET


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
    momentum = Op("returns", (CLOSE,), (20,))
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
    with pytest.raises(TypeError_, match="sma argument 0"):
        Op("sma", (Const(5),), (10,))


# --- construction rules ------------------------------------------------------


def test_window_is_a_param_not_a_child():
    """Keeps sma(close, close) unconstructable."""
    with pytest.raises(TypeError_, match="takes 1 argument"):
        Op("sma", (CLOSE, CLOSE), (20,))


@pytest.mark.parametrize("bad", [0, -5])
def test_window_must_be_positive(bad):
    with pytest.raises(TypeError_, match="must be >= 1"):
        Op("sma", (CLOSE,), (bad,))


@pytest.mark.parametrize("bad", [2.5, True, "20"])
def test_window_must_be_an_int(bad):
    with pytest.raises(TypeError_, match="must be an int"):
        Op("sma", (CLOSE,), (bad,))


def test_missing_param_rejected():
    with pytest.raises(TypeError_, match="takes params"):
        Op("sma", (CLOSE,))


def test_unknown_operator_and_feature_rejected():
    with pytest.raises(TypeError_, match="unknown operator"):
        Op("ts_zscore", (CLOSE,), (20,))
    with pytest.raises(TypeError_, match="unknown feature"):
        Feature("market_cap")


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
    a = Op("cs_rank", (Op("sma", (CLOSE,), (20,)),))
    b = Op("cs_rank", (Op("sma", (CLOSE,), (20,)),))
    assert a == b
    assert len({a, b}) == 1


def test_canonical_form():
    expr = Op("cs_rank", (Op("sma", (Op("returns", (CLOSE,), (1,)),), (20,)),))
    assert canonical(expr) == "cs_rank(sma(returns(close, 1), 20))"


def test_canonical_renders_integral_constants_without_decimal():
    assert canonical(Op("gt", (CLOSE, Const(20.0)))) == "gt(close, 20)"
    assert canonical(Op("gt", (CLOSE, Const(0.5)))) == "gt(close, 0.5)"


def test_hash_is_stable_and_discriminating():
    a = Op("sma", (CLOSE,), (20,))
    b = Op("sma", (CLOSE,), (21,))
    assert expr_hash(a) == expr_hash(Op("sma", (CLOSE,), (20,)))
    assert expr_hash(a) != expr_hash(b)


def test_hash_does_not_claim_semantic_equivalence():
    """Commuted operands are a different expression; only structure is hashed."""
    assert expr_hash(Op("add", (CLOSE, VOLUME))) != expr_hash(Op("add", (VOLUME, CLOSE)))


# --- lookback and size -------------------------------------------------------


def test_rolling_window_consumes_w_minus_one_bars():
    assert max_lookback(Op("sma", (CLOSE,), (20,))) == 19


def test_delay_consumes_full_window():
    assert max_lookback(Op("delay", (CLOSE,), (5,))) == 5


def test_lookback_accumulates_through_nesting():
    expr = Op("sma", (Op("returns", (CLOSE,), (1,)),), (20,))
    assert max_lookback(expr) == 19 + 1


def test_lookback_takes_the_deepest_branch():
    expr = Op("add", (Op("sma", (CLOSE,), (50,)), Op("sma", (VOLUME,), (10,))))
    assert max_lookback(expr) == 49


def test_leaves_have_no_lookback():
    assert max_lookback(CLOSE) == 0
    assert max_lookback(Const(1)) == 0


def test_size_counts_every_node():
    assert size(Op("cs_rank", (Op("sma", (CLOSE,), (20,)),))) == 3
