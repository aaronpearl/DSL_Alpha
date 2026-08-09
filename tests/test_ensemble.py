"""The gradient-boosted ensemble and its cross-validation.

The load-bearing test is `test_purging_removes_the_overlapping_label_window`. With a
5-day label, a sample at *t* shares four days of return with the sample at *t+1*; if
those land on opposite sides of a fold the validation score is inflated and early
stopping fires too late. Purging is what makes the reported score mean anything.
"""

import numpy as np
import pandas as pd
import pytest

from dsl import Context
from ensemble import (
    build_design,
    default_model,
    fit_ensemble,
    forecast,
    predictions_to_panel,
    purged_time_series_splits,
    sector_rank,
    spearman,
)


@pytest.fixture
def dates():
    return pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=500)))


# --- purged cross-validation -------------------------------------------------


def test_folds_are_contiguous_and_cover_the_span(dates):
    """Shuffled folds would train on 2024 to predict 2019."""
    splits = list(purged_time_series_splits(dates, n_splits=5, label_horizon=5, embargo=5))
    assert len(splits) == 5
    for _, val in splits:
        assert np.array_equal(val, np.arange(val[0], val[-1] + 1)), "validation must be a block"
    covered = np.concatenate([v for _, v in splits])
    assert len(np.unique(covered)) == len(dates)


def test_purging_removes_the_overlapping_label_window(dates):
    """No training date may sit within one label horizon before the validation block."""
    horizon, embargo = 5, 5
    for train, val in purged_time_series_splits(dates, 5, horizon, embargo):
        start = val[0]
        assert not np.any((train >= start - horizon) & (train < start)), "label window leaked"


def test_embargo_removes_dates_just_after_the_block(dates):
    horizon, embargo = 5, 5
    for train, val in purged_time_series_splits(dates, 5, horizon, embargo):
        stop = val[-1] + 1
        assert not np.any((train >= stop) & (train < stop + horizon + embargo)), "embargo leaked"


def test_train_and_validation_never_intersect(dates):
    for train, val in purged_time_series_splits(dates, 5, 5, 5):
        assert not set(train) & set(val)


def test_no_splits_when_history_is_too_short():
    tiny = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=4)))
    assert list(purged_time_series_splits(tiny, n_splits=5)) == []


def test_a_larger_embargo_removes_more_training_data(dates):
    small = sum(len(t) for t, _ in purged_time_series_splits(dates, 5, 5, 0))
    large = sum(len(t) for t, _ in purged_time_series_splits(dates, 5, 5, 40))
    assert large < small


# --- design matrix -----------------------------------------------------------


def _panel(rng, ctx, scale=1.0):
    return pd.DataFrame(
        rng.normal(size=(len(ctx.index), len(ctx.columns))) * scale,
        index=ctx.index,
        columns=ctx.columns,
    )


def test_target_is_a_within_sector_rank(dsl_context):
    values = pd.DataFrame(
        np.tile(np.arange(len(dsl_context.columns), dtype=float), (len(dsl_context.index), 1)),
        index=dsl_context.index,
        columns=dsl_context.columns,
    )
    ranked = sector_rank(values, dsl_context.sectors, min_names=5)
    row = ranked.iloc[0].dropna()
    assert row.min() > 0 and row.max() == pytest.approx(1.0)
    # Each sector ranks independently, so 1.0 appears once per sector, not once overall.
    assert (row == 1.0).sum() == len(dsl_context.sector_masks)


def test_design_matrix_aligns_alphas_and_target(dsl_context):
    rng = np.random.default_rng(0)
    signals = {"a": _panel(rng, dsl_context), "b": _panel(rng, dsl_context)}
    design = build_design(signals, dsl_context, horizon=5)
    assert design.feature_names == ["a", "b"]
    assert len(design.x) == len(design.y) == len(design.dates)
    assert design.y.notna().all(), "rows without a target must be dropped"
    assert design.y.between(0, 1).all(), "target is a rank"


def test_design_requires_at_least_one_alpha(dsl_context):
    with pytest.raises(ValueError, match="no alphas"):
        build_design({}, dsl_context)


def test_rows_with_no_alpha_values_are_dropped(dsl_context):
    rng = np.random.default_rng(0)
    blanked = _panel(rng, dsl_context)
    blanked.iloc[:50] = np.nan
    design = build_design({"a": blanked}, dsl_context, horizon=5)
    assert design.dates.min() > dsl_context.index[40]


def test_predictions_map_back_onto_the_grid(dsl_context):
    rng = np.random.default_rng(0)
    design = build_design({"a": _panel(rng, dsl_context)}, dsl_context, horizon=5)
    panel = predictions_to_panel(np.arange(len(design), dtype=float), design, dsl_context)
    assert panel.index.equals(dsl_context.index)
    assert panel.columns.equals(dsl_context.columns)
    assert panel.notna().sum().sum() == len(design)


# --- fitting -----------------------------------------------------------------


def informative_context(base: Context, seed: int = 0) -> tuple[Context, dict]:
    """Two alphas that genuinely predict the target, plus one that is pure noise."""
    rng = np.random.default_rng(seed)
    from backtesting.returns import forward_returns

    target = sector_rank(forward_returns(base.panels["close"], 5), base.sectors, 5)
    signals = {
        "useful": target + rng.normal(0, 0.35, target.shape),
        "weak": target + rng.normal(0, 1.2, target.shape),
        "noise": pd.DataFrame(
            rng.normal(size=target.shape), index=target.index, columns=target.columns
        ),
    }
    return base, signals


def test_ensemble_learns_to_combine_informative_alphas(dsl_context):
    ctx, signals = informative_context(dsl_context)
    result = fit_ensemble(signals, ctx, horizon=5, n_splits=3, compute_importances=False)
    assert result.n_samples > 500
    assert result.mean_cv_score > 0.2, "should recover the planted relationship"


def test_permutation_importance_ranks_the_useful_alpha_first(dsl_context):
    ctx, signals = informative_context(dsl_context)
    result = fit_ensemble(signals, ctx, horizon=5, n_splits=3)
    assert result.importances.index[0] == "useful"
    assert result.importances["useful"] > result.importances["noise"]


def test_ensemble_finds_nothing_in_unrelated_alphas(dsl_context):
    rng = np.random.default_rng(1)
    signals = {f"n{i}": _panel(rng, dsl_context) for i in range(3)}
    result = fit_ensemble(signals, dsl_context, horizon=5, n_splits=3, compute_importances=False)
    assert abs(result.mean_cv_score) < 0.1, "noise must not score"


def test_fit_refuses_a_dataset_too_small_to_learn_from(dsl_context):
    from search import slice_context

    tiny = slice_context(dsl_context, 0, 12)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="too few"):
        fit_ensemble({"a": _panel(rng, tiny)}, tiny, horizon=5)


# --- forecasting -------------------------------------------------------------


def test_forecast_is_sector_neutral(dsl_context):
    """The combined forecast obeys the same root contract as any single alpha."""
    ctx, signals = informative_context(dsl_context)
    result = fit_ensemble(signals, ctx, horizon=5, n_splits=3, compute_importances=False)
    out = forecast(result, signals, ctx, horizon=5)
    for mask in ctx.sector_masks.values():
        sums = out.where(mask).sum(axis=1, min_count=1).dropna()
        assert len(sums) > 0
        assert sums.abs().max() < 1e-9


def test_forecast_beats_its_own_inputs(dsl_context):
    """Combining should not be worse than the best single alpha it was given."""
    from backtesting import forward_returns, rank_ic

    ctx, signals = informative_context(dsl_context)
    result = fit_ensemble(signals, ctx, horizon=5, n_splits=3, compute_importances=False)
    combined = forecast(result, signals, ctx, horizon=5)

    fwd = forward_returns(ctx.panels["close"], 5)
    best_single = max(abs(rank_ic(s, fwd).mean()) for s in signals.values())
    assert abs(rank_ic(combined, fwd).mean()) >= best_single * 0.9


def test_forecast_refuses_missing_alphas(dsl_context):
    ctx, signals = informative_context(dsl_context)
    result = fit_ensemble(signals, ctx, horizon=5, n_splits=3, compute_importances=False)
    with pytest.raises(ValueError, match="not supplied"):
        forecast(result, {"useful": signals["useful"]}, ctx, horizon=5)


def test_spearman_handles_degenerate_input():
    assert np.isnan(spearman(np.array([1.0]), np.array([1.0])))
    assert np.isnan(spearman(np.ones(10), np.arange(10.0)))
    assert spearman(np.arange(10.0), np.arange(10.0)) == pytest.approx(1.0)


def test_model_defaults_are_regularised():
    model = default_model()
    assert model.max_depth == 3
    assert model.learning_rate <= 0.05
    assert model.l2_regularization > 0
