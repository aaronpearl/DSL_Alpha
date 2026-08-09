"""The gradient-boosted ensemble.

This stage learns how to *combine* alphas that have already survived validation. It
never sees a DSL expression — only the signals of accepted alphas — which is why it sits
after the search, the acceptance gates and the redundancy screen rather than alongside
them. Feeding it a pile of near-duplicates would simply give it collinearity to overfit.

Boosting rather than a random forest: fitting successive residuals is the better tool
for combining weak, correlated predictors, which is exactly what a set of alphas is.
A forest averages independent trees and would mostly re-derive the mean signal.

The output goes back through the same sector-neutral root contract as any single alpha,
so the ensemble forecast is directly comparable with its own inputs and can be scored by
exactly the same harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dsl import Context
from dsl.operators import normalize_sector_neutral

from .cv import purged_time_series_splits
from .features import DesignMatrix, build_design, predictions_to_panel


@dataclass
class EnsembleResult:
    model: HistGradientBoostingRegressor
    feature_names: list[str] = field(default_factory=list)
    cv_scores: list[float] = field(default_factory=list)
    importances: pd.Series = field(default_factory=pd.Series)
    n_samples: int = 0

    @property
    def mean_cv_score(self) -> float:
        return float(np.mean(self.cv_scores)) if self.cv_scores else float("nan")


def default_model(seed: int = 0, **kwargs) -> HistGradientBoostingRegressor:
    """Deliberately small trees and heavy regularisation.

    The signal-to-noise ratio in cross-sectional equity prediction is low enough that an
    unconstrained booster memorises the training period. Shallow trees and a slow
    learning rate keep the model closer to a smart weighting of its inputs than to a
    fresh model of returns.
    """
    params = dict(
        max_depth=3,
        max_iter=300,
        learning_rate=0.03,
        min_samples_leaf=200,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    params.update(kwargs)
    return HistGradientBoostingRegressor(**params)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, the metric that matches how the forecast is used."""
    if len(a) < 3:
        return float("nan")
    ar = pd.Series(a).rank().to_numpy()
    br = pd.Series(b).rank().to_numpy()
    if ar.std() == 0 or br.std() == 0:
        return float("nan")
    return float(np.corrcoef(ar, br)[0, 1])


def cross_validate(
    design: DesignMatrix,
    n_splits: int = 5,
    label_horizon: int = 5,
    embargo: int = 5,
    seed: int = 0,
    model_kwargs: dict | None = None,
) -> list[float]:
    """Score the ensemble with purged, embargoed, contiguous folds."""
    dates = pd.DatetimeIndex(sorted(design.dates.unique()))
    row_dates = design.dates
    scores: list[float] = []

    for train_pos, val_pos in purged_time_series_splits(
        dates, n_splits=n_splits, label_horizon=label_horizon, embargo=embargo
    ):
        train_rows = np.flatnonzero(row_dates.isin(dates[train_pos]))
        val_rows = np.flatnonzero(row_dates.isin(dates[val_pos]))
        if train_rows.size < 100 or val_rows.size < 100:
            continue
        model = default_model(seed, **(model_kwargs or {}))
        model.fit(design.x.iloc[train_rows], design.y.iloc[train_rows])
        predicted = model.predict(design.x.iloc[val_rows])
        scores.append(spearman(predicted, design.y.iloc[val_rows].to_numpy()))
    return scores


def permutation_importance(
    model: HistGradientBoostingRegressor,
    design: DesignMatrix,
    seed: int = 0,
    n_repeats: int = 3,
) -> pd.Series:
    """Drop in score when each alpha's column is shuffled.

    Preferred to a split-count importance, which rewards a feature merely for being
    used often. This measures what the forecast actually loses without it.
    """
    rng = np.random.default_rng(seed)
    baseline = spearman(model.predict(design.x), design.y.to_numpy())
    losses = {}
    for name in design.feature_names:
        drops = []
        for _ in range(n_repeats):
            shuffled = design.x.copy()
            shuffled[name] = rng.permutation(shuffled[name].to_numpy())
            drops.append(baseline - spearman(model.predict(shuffled), design.y.to_numpy()))
        losses[name] = float(np.mean(drops))
    return pd.Series(losses).sort_values(ascending=False)


def fit_ensemble(
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    horizon: int = 5,
    n_splits: int = 5,
    embargo: int = 5,
    seed: int = 0,
    model_kwargs: dict | None = None,
    compute_importances: bool = True,
) -> EnsembleResult:
    """Fit the combiner on one segment, scoring it with purged folds first."""
    design = build_design(signals, ctx, horizon=horizon)
    if len(design) < 500:
        raise ValueError(f"only {len(design)} usable samples; too few to fit an ensemble")

    scores = cross_validate(
        design,
        n_splits=n_splits,
        label_horizon=horizon,
        embargo=embargo,
        seed=seed,
        model_kwargs=model_kwargs,
    )
    model = default_model(seed, **(model_kwargs or {}))
    model.fit(design.x, design.y)

    importances = (
        permutation_importance(model, design, seed=seed)
        if compute_importances
        else pd.Series(dtype=float)
    )
    return EnsembleResult(
        model=model,
        feature_names=design.feature_names,
        cv_scores=scores,
        importances=importances,
        n_samples=len(design),
    )


def forecast(
    result: EnsembleResult,
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    horizon: int = 5,
) -> pd.DataFrame:
    """Apply a fitted ensemble to a segment, returning a sector-neutral panel.

    The forecast passes through the same root contract as any single alpha, so it nets
    to zero within every sector on every date and can be scored by the same harness.
    """
    missing = set(result.feature_names) - set(signals)
    if missing:
        raise ValueError(f"ensemble was fitted with alphas not supplied here: {sorted(missing)}")

    design = build_design({n: signals[n] for n in result.feature_names}, ctx, horizon=horizon)
    predictions = result.model.predict(design.x[result.feature_names])
    panel = predictions_to_panel(predictions, design, ctx)
    return normalize_sector_neutral(panel, ctx)
