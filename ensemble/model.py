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
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dsl import Context
from dsl.operators import normalize_sector_neutral

from .cv import forward_splits, purged_time_series_splits
from .features import DesignMatrix, build_design, predictions_to_panel

#: Sessions held out after a fold's label window as well as before it. Five matched the
#: label span but not the serial correlation around it, which runs longer.
DEFAULT_EMBARGO = 10

#: Smallest share of full weight a mid-book sample keeps. Zero would discard the middle
#: of the cross-section entirely, and the model still needs to know where it is.
TAIL_WEIGHT_FLOOR = 0.2


@dataclass
class EnsembleResult:
    model: HistGradientBoostingRegressor
    feature_names: list[str] = field(default_factory=list)
    alpha_names: list[str] = field(default_factory=list)
    cv_scores: list[float] = field(default_factory=list)
    importances: pd.Series = field(default_factory=pd.Series)
    importance_std: pd.Series = field(default_factory=pd.Series)
    n_samples: int = 0
    #: Iterations chosen on the purged folds rather than fixed in advance.
    n_iterations: int = 0
    #: What the ensemble has to beat to have earned its complexity.
    baselines: dict[str, float] = field(default_factory=dict)

    @property
    def mean_cv_score(self) -> float:
        return float(np.mean(self.cv_scores)) if self.cv_scores else float("nan")

    @property
    def lift_over_best_alpha(self) -> float:
        """Cross-validated score minus the best single input's. Negative means it lost."""
        best = self.baselines.get("best_single_alpha", float("nan"))
        return self.mean_cv_score - best

    def summary(self) -> str:
        parts = [f"cv {self.mean_cv_score:+.4f}"]
        for name, value in self.baselines.items():
            parts.append(f"{name} {value:+.4f}")
        return "  ".join(parts)


def tail_weights(target: np.ndarray, floor: float = TAIL_WEIGHT_FLOOR) -> np.ndarray:
    """Weight each sample by how far its rank sits from the middle of the book.

    A market-neutral book is built from the top and bottom of the ranking; the middle is
    never traded and is also where the noise lives. Fitting squared error uniformly
    spends most of the model's capacity there. Weighting by |rank - 0.5| concentrates it
    on the part of the cross-section that becomes a position.

    This is the cheap, robust half of the learning-to-rank idea. A lambdarank objective
    would go further, but NDCG-style gains over-weight the top of the book, and a
    long-short book needs both tails equally.
    """
    return floor + 2.0 * (1.0 - floor) * np.abs(np.asarray(target, dtype=float) - 0.5)


def lightgbm_available() -> bool:
    """Whether the optional LightGBM backend can be used."""
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def default_model(seed: int = 0, backend: str = "sklearn", **kwargs: Any) -> Any:
    """Deliberately small trees and heavy regularisation.

    The signal-to-noise ratio in cross-sectional equity prediction is low enough that an
    unconstrained booster memorises the training period. Shallow trees and a slow
    learning rate keep the model closer to a smart weighting of its inputs than to a
    fresh model of returns.

    `backend="lightgbm"` swaps in LGBMRegressor where the package is installed. It is
    optional rather than required: the gain the literature reports for LightGBM here is
    mostly the learning-to-rank objective, and the cheap half of that idea — weighting
    samples towards the tails of the book — needs no new dependency and is what
    `tail_weights` does. LightGBM earns its place if that plateaus.
    """
    if backend == "lightgbm":
        from lightgbm import LGBMRegressor

        params = dict(
            max_depth=3,
            n_estimators=kwargs.pop("max_iter", 300),
            learning_rate=0.03,
            min_child_samples=200,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbosity=-1,
        )
        params.update(kwargs)
        return LGBMRegressor(**params)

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
    """Rank correlation over a flat vector.

    **Not the ensemble's fold score** — see `daily_ic`. Kept for the places where a
    single pooled correlation really is the question.
    """
    if len(a) < 3:
        return float("nan")
    ar = pd.Series(a).rank().to_numpy()
    br = pd.Series(b).rank().to_numpy()
    if ar.std() == 0 or br.std() == 0:
        return float("nan")
    return float(np.corrcoef(ar, br)[0, 1])


def daily_ic(
    predicted: np.ndarray,
    actual: np.ndarray,
    dates: pd.DatetimeIndex,
    sectors: np.ndarray | None = None,
    min_names: int = 10,
) -> float:
    """Mean daily rank IC, formed within sector, weighted by group size.

    The fold score used to be one Spearman correlation over every `(date, asset)` row
    flattened together. That is a different quantity from the one the system is built
    around, and a more flattering one: pooling dates lets a model score well by ranking
    *days* — high-dispersion periods above quiet ones — without ordering any single
    cross-section correctly. Nothing in a daily-rebalanced sector-neutral book can trade
    that. It also silently weights dates by how many names they carry.

    This computes the same statistic `rank_ic_within_sector` does for individual alphas,
    so an ensemble score and an alpha score are finally comparable numbers.
    """
    frame = pd.DataFrame({"p": predicted, "a": actual}, index=dates)
    if sectors is not None:
        frame["g"] = sectors
        keys = ["date", "g"]
        frame.index.name = "date"
        grouped = frame.reset_index().groupby(keys, observed=True)
    else:
        frame.index.name = "date"
        grouped = frame.reset_index().groupby("date", observed=True)  # type: ignore[assignment]

    rows = []
    for _, block in grouped:
        if len(block) < min_names:
            continue
        rho = spearman(block["p"].to_numpy(), block["a"].to_numpy())
        if np.isfinite(rho):
            rows.append((block["date"].iloc[0], rho, len(block)))
    if not rows:
        return float("nan")

    per_group = pd.DataFrame(rows, columns=["date", "rho", "n"])
    # Weighted within a date by group size, then every date counts once.
    by_date = per_group.groupby("date").apply(  # type: ignore[call-overload]
        lambda g: float(np.average(g["rho"], weights=g["n"])), include_groups=False
    )
    return float(by_date.mean())


def cross_validate(
    design: DesignMatrix,
    n_splits: int = 5,
    label_horizon: int = 5,
    embargo: int = DEFAULT_EMBARGO,
    seed: int = 0,
    model_kwargs: dict[str, Any] | None = None,
    weight_tails: bool = True,
    forward: bool = True,
) -> tuple[list[float], list[int]]:
    """Score the ensemble on forward-only folds, with the daily within-sector IC.

    `forward=True` trains strictly on the past. The purged K-fold alternative keeps
    everything outside the validation block, which measured 100% future rows in the
    earliest fold — a fair robustness statement, and not a model-selection procedure any
    deployed system could reproduce. `forward=False` keeps it available for exactly that
    robustness reading.

    Returns the fold scores and the iteration count each fold preferred. The second is
    what makes `max_iter` a fitted quantity rather than a guess — it was pinned at 300
    with early stopping switched off, which is the one hyperparameter most in need of
    data and the one getting none.
    """
    dates = pd.DatetimeIndex(sorted(design.dates.unique()))
    row_dates = design.dates
    scores: list[float] = []
    iterations: list[int] = []

    splitter = forward_splits if forward else purged_time_series_splits
    for train_pos, val_pos in splitter(
        dates, n_splits=n_splits, label_horizon=label_horizon, embargo=embargo
    ):
        train_rows = np.flatnonzero(row_dates.isin(dates[train_pos]))
        val_rows = np.flatnonzero(row_dates.isin(dates[val_pos]))
        if train_rows.size < 100 or val_rows.size < 100:
            continue
        y_train = design.y.iloc[train_rows]
        model = default_model(seed, **(model_kwargs or {}))
        model.fit(
            design.x.iloc[train_rows],
            y_train,
            sample_weight=_fold_weights(design, train_rows, weight_tails),
        )
        predicted = model.predict(design.x.iloc[val_rows])
        scores.append(
            daily_ic(
                predicted,
                design.y.iloc[val_rows].to_numpy(),
                row_dates[val_rows],
                None if design.sectors is None else design.sectors[val_rows],
            )
        )
        iterations.append(int(getattr(model, "n_iter_", 0)))
    return scores, iterations


def _fold_weights(design: DesignMatrix, rows: np.ndarray, weight_tails: bool) -> np.ndarray | None:
    """Sample weights that give every date the same total influence.

    Rows from dates carrying more eligible names used to receive proportionally more
    total loss, so the model was fitted hardest to whichever period had the widest
    cross-section — a property of index membership, not of the signal. Normalising by
    the per-date count removes that; the tail emphasis rides on top of it.
    """
    dates = design.dates[rows]
    counts = pd.Series(1.0, index=dates).groupby(level=0).transform("sum").to_numpy()
    per_date = 1.0 / np.where(counts > 0, counts, 1.0)
    if not weight_tails:
        return per_date
    return per_date * tail_weights(design.y.iloc[rows].to_numpy())


#: Iteration counts tried when fitting the boosting length to the data.
ITERATION_GRID = (50, 100, 200, 300)


def select_iterations(
    design: DesignMatrix,
    grid: tuple[int, ...] = ITERATION_GRID,
    n_splits: int = 5,
    label_horizon: int = 5,
    embargo: int = DEFAULT_EMBARGO,
    seed: int = 0,
) -> int:
    """Choose the boosting length on the purged folds instead of fixing it in advance.

    `max_iter` was pinned at 300 with `early_stopping=False` — the single
    hyperparameter most in need of data, and the one getting none. It cannot be read off
    a fitted model either: with early stopping disabled `n_iter_` is always exactly
    `max_iter`, so a first attempt at this "selected" 300 every time and selected
    nothing.

    A small explicit grid is the honest version. It costs one cross-validation per grid
    point, which an offline fit can afford.
    """
    best_score, best_iterations = -np.inf, grid[-1]
    for iterations in grid:
        scores, _ = cross_validate(
            design,
            n_splits=n_splits,
            label_horizon=label_horizon,
            embargo=embargo,
            seed=seed,
            model_kwargs={"max_iter": iterations},
        )
        mean = float(np.mean(scores)) if scores else float("-inf")
        if np.isfinite(mean) and mean > best_score:
            best_score, best_iterations = mean, iterations
    return best_iterations


def baseline_scores(design: DesignMatrix) -> dict[str, float]:
    """What the ensemble must beat to have earned its complexity.

    Without these there is no way to tell whether the booster is combining alphas or
    merely re-deriving the best one with extra steps.
    """
    y = design.y.to_numpy()
    alphas = design.x[design.alpha_names]
    equal_weight = alphas.mean(axis=1, skipna=True).to_numpy()
    singles = [abs(spearman(alphas[n].to_numpy(), y)) for n in design.alpha_names]
    return {
        "equal_weighted_alphas": spearman(equal_weight, y),
        "best_single_alpha": float(np.nanmax(singles)) if singles else float("nan"),
    }


def permutation_importance(
    model: HistGradientBoostingRegressor,
    design: DesignMatrix,
    seed: int = 0,
    n_repeats: int = 10,
) -> tuple[pd.Series, pd.Series]:
    """Drop in score when each column is shuffled, with its dispersion.

    Preferred to a split-count importance, which rewards a feature merely for being
    used often. This measures what the forecast actually loses without it.

    Returns (mean, std). Three repeats gave a point estimate with no way to tell "A
    matters more than B" from noise; ten and a standard deviation do.
    """
    rng = np.random.default_rng(seed)
    baseline = spearman(model.predict(design.x), design.y.to_numpy())
    means, stds = {}, {}
    for name in design.feature_names:
        drops = []
        for _ in range(n_repeats):
            shuffled = design.x.copy()
            shuffled[name] = rng.permutation(shuffled[name].to_numpy())
            drops.append(baseline - spearman(model.predict(shuffled), design.y.to_numpy()))
        means[name] = float(np.mean(drops))
        stds[name] = float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0
    order = pd.Series(means).sort_values(ascending=False)
    return order, pd.Series(stds).reindex(order.index)


def _nested_forward_scores(
    design: DesignMatrix,
    n_splits: int,
    horizon: int,
    embargo: int,
    seed: int,
    model_kwargs: dict[str, Any] | None,
) -> tuple[list[float], list[dict[str, float]], list[int]]:
    """Outer forward folds; iterations chosen on inner folds of each outer train only.

    Returns per-fold scores, per-fold baselines, and the iteration count each outer fold
    selected. Nothing here lets a hyperparameter see the rows it will be scored on.
    """
    dates = pd.DatetimeIndex(sorted(design.dates.unique()))
    row_dates = design.dates
    scores: list[float] = []
    baselines: list[dict[str, float]] = []
    chosen: list[int] = []

    for train_pos, test_pos in forward_splits(
        dates, n_splits=n_splits, label_horizon=horizon, embargo=embargo
    ):
        train_rows = np.flatnonzero(row_dates.isin(dates[train_pos]))
        test_rows = np.flatnonzero(row_dates.isin(dates[test_pos]))
        if train_rows.size < 200 or test_rows.size < 100:
            continue

        inner = _subset(design, train_rows)
        params = dict(model_kwargs or {})
        if "max_iter" not in params:
            params["max_iter"] = select_iterations(
                inner,
                n_splits=max(2, n_splits - 1),
                label_horizon=horizon,
                embargo=embargo,
                seed=seed,
            )
        chosen.append(int(params["max_iter"]))

        model = default_model(seed, **params)
        model.fit(
            design.x.iloc[train_rows],
            design.y.iloc[train_rows],
            sample_weight=_fold_weights(design, train_rows, True),
        )
        predicted = model.predict(design.x.iloc[test_rows])
        fold_sectors = None if design.sectors is None else design.sectors[test_rows]
        scores.append(
            daily_ic(
                predicted, design.y.iloc[test_rows].to_numpy(), row_dates[test_rows], fold_sectors
            )
        )
        baselines.append(_baselines_on(design, test_rows, fold_sectors))

    return scores, baselines, chosen


def _subset(design: DesignMatrix, rows: np.ndarray) -> DesignMatrix:
    """A DesignMatrix restricted to `rows`, so an inner fold cannot reach outside."""
    return DesignMatrix(
        x=design.x.iloc[rows],
        y=design.y.iloc[rows],
        dates=design.dates[rows],
        assets=design.assets[rows],
        feature_names=list(design.feature_names),
        alpha_names=list(design.alpha_names),
        sectors=None if design.sectors is None else design.sectors[rows],
    )


def _baselines_on(
    design: DesignMatrix, rows: np.ndarray, sectors: np.ndarray | None
) -> dict[str, float]:
    """Equal-weight and best-single-alpha, on the same rows and metric as the model."""
    y = design.y.iloc[rows].to_numpy()
    dates = design.dates[rows]
    alphas = design.x[design.alpha_names].iloc[rows]
    equal = alphas.mean(axis=1, skipna=True).to_numpy()
    singles = [abs(daily_ic(alphas[n].to_numpy(), y, dates, sectors)) for n in design.alpha_names]
    finite = [s for s in singles if np.isfinite(s)]
    return {
        "equal_weighted_alphas": daily_ic(equal, y, dates, sectors),
        "best_single_alpha": float(max(finite)) if finite else float("nan"),
    }


def fit_ensemble(
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    horizon: int = 5,
    n_splits: int = 5,
    embargo: int = DEFAULT_EMBARGO,
    seed: int = 0,
    model_kwargs: dict[str, Any] | None = None,
    compute_importances: bool = True,
) -> EnsembleResult:
    """Fit the combiner on one segment, scored by nested forward-only folds.

    **Nested, because selection and reporting cannot share folds.** The previous version
    ran `select_iterations` and then `cross_validate` with identical `design`,
    `n_splits`, `label_horizon`, `embargo` and `seed` — deterministic inputs, therefore
    the same partition — so the boosting length was chosen on the very folds that then
    reported how well it did. That is selection bias measured as performance.

    The structure now is:

        outer expanding train -> future test
            inner folds inside the outer train -> choose iterations
            refit on the whole outer train
            score the untouched outer test

    so the reported number comes from data no hyperparameter ever saw. Baselines are
    computed per outer fold on the same rows, which is the only way the comparison is
    like for like — they used to be computed in-sample on the full segment and set
    against a cross-validated model score.
    """
    design = build_design(signals, ctx, horizon=horizon)
    if len(design) < 500:
        raise ValueError(f"only {len(design)} usable samples; too few to fit an ensemble")

    scores, fold_baselines, chosen_iters = _nested_forward_scores(
        design,
        n_splits=n_splits,
        horizon=horizon,
        embargo=embargo,
        seed=seed,
        model_kwargs=model_kwargs,
    )

    chosen = dict(model_kwargs or {})
    if "max_iter" not in chosen:
        # The final model is fitted on everything, so its length is the typical choice
        # across the outer folds rather than a fresh selection on the whole segment.
        chosen["max_iter"] = int(np.median(chosen_iters)) if chosen_iters else ITERATION_GRID[-1]

    model = default_model(seed, **chosen)
    model.fit(
        design.x,
        design.y,
        sample_weight=_fold_weights(design, np.arange(len(design)), True),
    )

    importances, importance_std = (
        permutation_importance(model, design, seed=seed)
        if compute_importances
        else (pd.Series(dtype=float), pd.Series(dtype=float))
    )
    return EnsembleResult(
        model=model,
        feature_names=design.feature_names,
        alpha_names=design.alpha_names,
        cv_scores=scores,
        importances=importances,
        importance_std=importance_std,
        n_samples=len(design),
        n_iterations=int(getattr(model, "n_iter_", 0)),
        # Averaged across the outer folds, on the same rows and the same metric as the
        # model's own score. `baseline_scores` computed these in sample on the whole
        # segment and set them against a cross-validated number, which flatters whichever
        # side saw more data.
        baselines=(
            {key: float(np.nanmean([b[key] for b in fold_baselines])) for key in fold_baselines[0]}
            if fold_baselines
            else {}
        ),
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
    wanted = result.alpha_names or result.feature_names
    missing = set(wanted) - set(signals)
    if missing:
        raise ValueError(f"ensemble was fitted with alphas not supplied here: {sorted(missing)}")

    design = build_design({n: signals[n] for n in wanted}, ctx, horizon=horizon)
    predictions = result.model.predict(design.x[result.feature_names])
    panel = predictions_to_panel(predictions, design, ctx)
    return normalize_sector_neutral(panel, ctx)
