"""Round-tripping the canonical form, which is how the alpha library stores alphas."""

import pytest

from dsl import Const, Feature, Op, ParseError, canonical, expr_hash, parse

CLOSE = Feature("close")
VIX = Feature("vix")

ROUND_TRIP = [
    "close",
    "20",
    "0.5",
    "-3",
    "cs_rank(close)",
    "sma(close, 20)",
    "cs_rank(sma(returns(close, 1), 20))",
    "div(close, sma(close, 50))",
    "gt(close, 0)",
    "where(lt(vix, 20), returns(close, 20), mul(returns(close, 20), -1))",
    "cs_rank(div(sub(close, sma(close, 20)), std(returns(close, 1), 20)))",
    "ts_rank(delay(volume, 5), 60)",
]


@pytest.mark.parametrize("text", ROUND_TRIP)
def test_parse_canonical_round_trip(text):
    expr = parse(text)
    assert canonical(expr) == text
    assert parse(canonical(expr)) == expr


@pytest.mark.parametrize("text", ROUND_TRIP)
def test_round_trip_preserves_identity(text):
    assert expr_hash(parse(text)) == expr_hash(parse(canonical(parse(text))))


def test_whitespace_is_insignificant():
    assert parse("cs_rank( sma( close , 20 ) )") == parse("cs_rank(sma(close, 20))")
    assert parse("sma(close,20)") == parse("sma(close, 20)")


def test_parsed_tree_matches_hand_built():
    assert parse("cs_rank(sma(close, 20))") == Op("cs_rank", (Op("sma", (CLOSE,), (20,)),))
    assert parse("gt(vix, 20)") == Op("gt", (VIX, Const(20)))


def test_parser_enforces_the_type_system():
    """Parsing is not a way around construction-time checks."""
    with pytest.raises(ParseError, match="cs_rank argument 0"):
        parse("cs_rank(vix)")
    with pytest.raises(ParseError, match="must be >= 1"):
        parse("sma(close, 0)")
    with pytest.raises(ParseError, match="non-scalar"):
        parse("add(1, 2)")


@pytest.mark.parametrize(
    "text,match",
    [
        ("", "empty expression"),
        ("sma(close, 20", "expected"),
        ("sma close, 20)", "unknown feature"),
        ("cs_rank(close) extra", "trailing input"),
        ("ts_zscore(close, 20)", "unknown operator"),
        ("market_cap", "unknown feature"),
        ("sma(close, 20) @", "unexpected character"),
        ("sma(close, close)", "window params must be integer"),
    ],
)
def test_malformed_input_rejected(text, match):
    with pytest.raises(ParseError, match=match):
        parse(text)


def test_negative_and_float_constants():
    assert parse("mul(close, -1)") == Op("mul", (CLOSE, Const(-1)))
    assert parse("mul(close, 1.5e2)") == Op("mul", (CLOSE, Const(150.0)))
