"""The gradient-boosted model that combines the alphas.

Boosting rather than a random forest: fitting successive residuals is the better tool
for combining weak, correlated predictors, which is exactly what a set of alphas is.
A forest averages independent trees and would mostly re-derive the mean signal.
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor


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

    `backend="lightgbm"` swaps in LGBMRegressor where the package is installed.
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
