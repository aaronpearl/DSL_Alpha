"""Operator semantics against known answers, and the sector-neutral root contract."""

import numpy as np
import pandas as pd
import pytest

from dsl import (
    Const,
    Context,
    ContextError,
    EvaluationError,
    Feature,
    Op,
    evaluate,
    evaluate_alpha,
    parse,
)

CLOSE = Feature("close")


def _panel(values, dates=None, cols=("A", "B")):
    arr = np.asarray(values, dtype=float)
    idx = dates if dates is not None else pd.bdate_range("2020-01-01", periods=len(arr))
    return pd.DataFrame(arr, index=idx, columns=list(cols))


def tiny_context(close_values, sectors=("S1", "S1"), min_names=1) -> Context:
    close = _panel(close_values)
    ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    return Context(
        panels={"close": close, "open": close, "high": close, "low": close, "volume": ones},
        market={"vix": pd.Series(20.0, index=close.index)},
        sectors=pd.DataFrame(
            [list(sectors)] * len(close), index=close.index, columns=close.columns
        ),
        min_names_per_sector=min_names,
    )


# --- time-series semantics ---------------------------------------------------


def test_ts_mean_known_answer():
    ctx = tiny_context([[1, 10], [2, 20], [3, 30], [4, 40]])
    out = evaluate(Op("ts_mean", (CLOSE,), (2,)), ctx)
    assert out.iloc[0].isna().all()  # window never full
    assert out["A"].tolist()[1:] == [1.5, 2.5, 3.5]


def test_min_periods_equals_window_strictly():
    """No partial windows: a 3-day mean from 2 observations is not a 3-day mean."""
    ctx = tiny_context([[1, 1], [2, 2], [3, 3]])
    out = evaluate(Op("ts_mean", (CLOSE,), (3,)), ctx)
    assert out.iloc[:2].isna().all().all()
    assert out["A"].iloc[2] == 2.0


def test_ts_delta_and_delay_and_returns():
    ctx = tiny_context([[10, 1], [12, 1], [15, 1]])
    assert evaluate(Op("ts_delta", (CLOSE,), (1,)), ctx)["A"].tolist()[1:] == [2.0, 3.0]
    assert evaluate(Op("ts_delay", (CLOSE,), (1,)), ctx)["A"].tolist()[1:] == [10.0, 12.0]
    got = evaluate(Op("ts_returns", (CLOSE,), (1,)), ctx)["A"].tolist()[1:]
    assert got == pytest.approx([0.2, 0.25])


def test_ts_argmax_counts_bars_since_the_extreme():
    """0 means the maximum is today."""
    ctx = tiny_context([[1, 1], [5, 1], [3, 1], [2, 1]])
    out = evaluate(Op("ts_argmax", (CLOSE,), (3,)), ctx)["A"].tolist()
    assert out[2:] == [1.0, 2.0]  # max was 1 then 2 bars ago


def test_ts_decay_linear_weights_recent_observations_more():
    ctx = tiny_context([[1, 1], [0, 1], [0, 1]])
    older = evaluate(Op("ts_decay_linear", (CLOSE,), (3,)), ctx)["A"].iloc[2]
    ctx2 = tiny_context([[0, 1], [0, 1], [1, 1]])
    newer = evaluate(Op("ts_decay_linear", (CLOSE,), (3,)), ctx2)["A"].iloc[2]
    assert newer > older
    assert newer == pytest.approx(3 / 6)
    assert older == pytest.approx(1 / 6)


def test_ts_slope_recovers_a_linear_trend():
    ctx = tiny_context([[1, 1], [3, 1], [5, 1], [7, 1]])
    assert evaluate(Op("ts_slope", (CLOSE,), (4,)), ctx)["A"].iloc[3] == pytest.approx(2.0)


def test_ts_rank_is_normalised_to_unit_interval():
    ctx = tiny_context([[1, 1], [2, 1], [3, 1]])
    out = evaluate(Op("ts_rank", (CLOSE,), (3,)), ctx)["A"].iloc[2]
    assert out == pytest.approx(1.0)  # today is the highest of the last three


# --- numerical safety --------------------------------------------------------


def test_division_by_zero_is_nan_not_infinity():
    ctx = tiny_context([[1, 0], [1, 0]])
    out = evaluate(Op("div", (CLOSE, Feature("close")), ()), ctx)
    assert not np.isinf(out.to_numpy()).any()
    assert out["B"].isna().all()


def test_log_and_sqrt_of_invalid_input_are_nan():
    ctx = tiny_context([[-1, 4], [-2, 9]])
    assert evaluate(Op("log", (CLOSE,)), ctx)["A"].isna().all()
    assert evaluate(Op("sqrt", (CLOSE,)), ctx)["A"].isna().all()
    assert evaluate(Op("sqrt", (CLOSE,)), ctx)["B"].tolist() == [2.0, 3.0]


def test_log_of_zero_is_nan_but_sqrt_of_zero_is_zero():
    ctx = tiny_context([[0, 1], [0, 1]])
    assert evaluate(Op("log", (CLOSE,)), ctx)["A"].isna().all()
    assert evaluate(Op("sqrt", (CLOSE,)), ctx)["A"].tolist() == [0.0, 0.0]


def test_comparison_against_missing_data_is_unknown_not_false():
    """A missing price must not silently become a tradeable signal."""
    close = _panel([[1.0, np.nan], [2.0, 5.0]])
    ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    ctx = Context(
        panels={"close": close, "open": close, "high": close, "low": close, "volume": ones},
        market={"vix": pd.Series(20.0, index=close.index)},
        sectors=pd.DataFrame("S1", index=close.index, columns=close.columns),
        min_names_per_sector=1,
    )
    out = evaluate(Op("gt", (CLOSE, Const(0))), ctx)
    assert np.isnan(out["B"].iloc[0])
    assert out["A"].iloc[0] == 1.0


def test_where_selects_elementwise_and_accepts_scalar_branches():
    ctx = tiny_context([[1, -1], [1, -1]])
    expr = parse("where(gt(close, 0), 10, -10)")
    out = evaluate(expr, ctx)
    assert out["A"].tolist() == [10.0, 10.0]
    assert out["B"].tolist() == [-10.0, -10.0]


def test_logical_operators_compose():
    ctx = tiny_context([[5, -5], [5, -5]])
    both = parse("where(and(gt(close, 0), lt(close, 10)), 1, 0)")
    assert evaluate(both, ctx)["A"].tolist() == [1.0, 1.0]
    assert evaluate(both, ctx)["B"].tolist() == [0.0, 0.0]
    assert evaluate(parse("where(not(gt(close, 0)), 1, 0)"), ctx)["B"].tolist() == [1.0, 1.0]


# --- cross-sectional ---------------------------------------------------------


def test_cs_rank_ranks_within_sector_not_across_the_market():
    close = _panel([[1, 2, 100, 200]], cols=("A", "B", "C", "D"))
    ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    ctx = Context(
        panels={"close": close, "open": close, "high": close, "low": close, "volume": ones},
        market={"vix": pd.Series(20.0, index=close.index)},
        sectors=pd.DataFrame([["S1", "S1", "S2", "S2"]], index=close.index, columns=close.columns),
        min_names_per_sector=2,
    )
    out = evaluate(Op("cs_rank", (CLOSE,)), ctx).iloc[0]
    # Both sectors rank independently, so each contains a 0.5 and a 1.0.
    assert out["A"] == pytest.approx(0.5) and out["B"] == pytest.approx(1.0)
    assert out["C"] == pytest.approx(0.5) and out["D"] == pytest.approx(1.0)


def test_thin_sectors_yield_nan(ctx):
    """Ranking a handful of names cross-sectionally carries no information."""
    close = _panel([[1, 2, 3]], cols=("A", "B", "C"))
    ones = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    thin = Context(
        panels={"close": close, "open": close, "high": close, "low": close, "volume": ones},
        market={"vix": pd.Series(20.0, index=close.index)},
        sectors=pd.DataFrame([["S1", "S1", "S2"]], index=close.index, columns=close.columns),
        min_names_per_sector=3,
    )
    assert evaluate(Op("cs_rank", (CLOSE,)), thin).iloc[0].isna().all()


def test_cs_demean_sums_to_zero_within_each_sector(ctx):
    out = evaluate(Op("cs_demean", (CLOSE,)), ctx)
    for label, mask in ctx.sector_masks.items():
        assert out.where(mask).sum(axis=1).abs().max() < 1e-9, label


# --- the sector-neutral root contract ---------------------------------------


def test_alpha_root_is_sector_neutral_on_every_date(ctx):
    """The invariant BLUEPRINT specifies: each (date, sector) group nets to zero."""
    alpha = parse("cs_rank(div(sub(close, ts_mean(close, 10)), ts_std(close, 10)))")
    out = evaluate_alpha(alpha, ctx)
    for label, mask in ctx.sector_masks.items():
        sums = out.where(mask).sum(axis=1, min_count=1).dropna()
        assert len(sums) > 0
        assert sums.abs().max() < 1e-9, label


@pytest.mark.parametrize(
    "text",
    [
        "close",
        "cs_rank(close)",
        "ts_mean(volume, 5)",
        "mul(ts_returns(close, 5), ts_rank(volume, 10))",
        "where(lt(vix, 20), ts_returns(close, 5), neg(ts_returns(close, 5)))",
    ],
)
def test_even_degenerate_alphas_come_out_neutral(text, ctx):
    """Neutrality is a property of the pipeline, not of the expression."""
    out = evaluate_alpha(parse(text), ctx)
    for mask in ctx.sector_masks.values():
        sums = out.where(mask).sum(axis=1, min_count=1).dropna()
        assert sums.abs().max() < 1e-9


def test_alpha_warmup_is_blanked(ctx):
    alpha = parse("cs_rank(ts_mean(close, 30))")
    out = evaluate_alpha(alpha, ctx)
    assert out.iloc[:29].isna().all().all()
    assert out.iloc[29:].notna().any().any()


def test_market_series_cannot_be_an_alpha(ctx):
    """A market-wide series has no cross-section to rank."""
    with pytest.raises(EvaluationError, match="must evaluate to a panel"):
        evaluate_alpha(parse("ts_mean(vix, 5)"), ctx)


# --- context validation ------------------------------------------------------


def test_misaligned_panels_are_rejected():
    a = _panel([[1, 2], [3, 4]])
    b = _panel([[1, 2], [3, 4]], dates=pd.bdate_range("2021-01-01", periods=2))
    with pytest.raises(ContextError, match="index differs"):
        Context(
            panels={"close": a, "open": b},
            market={},
            sectors=pd.DataFrame("S1", index=a.index, columns=a.columns),
        )


def test_unsorted_dates_are_rejected():
    a = _panel([[1, 2], [3, 4]])
    a = a.iloc[::-1]
    with pytest.raises(ContextError, match="sorted ascending"):
        Context(
            panels={"close": a},
            market={},
            sectors=pd.DataFrame("S1", index=a.index, columns=a.columns),
        )


def test_features_outside_the_whitelist_are_rejected():
    a = _panel([[1, 2]])
    with pytest.raises(ContextError, match="not in the DSL whitelist"):
        Context(
            panels={"close": a, "fwd_ret_5d": a},
            market={},
            sectors=pd.DataFrame("S1", index=a.index, columns=a.columns),
        )


def test_market_feature_supplied_as_a_panel_is_rejected():
    a = _panel([[1, 2]])
    with pytest.raises(ContextError, match="declared"):
        Context(
            panels={"close": a, "vix": a},
            market={},
            sectors=pd.DataFrame("S1", index=a.index, columns=a.columns),
        )
