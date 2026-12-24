"""Risk-factor attribution: is this alpha, or is it beta wearing a hat?

An alpha's information coefficient says nothing about *why* it predicts. A signal that
ranks stocks by trailing twelve-month return will show real predictive power and be
almost entirely the momentum factor — thirty years old, widely harvested, and available
far more cheaply than a bespoke search. Attribution regresses the alpha's own long-short
return on the Fama-French factors and asks what survives.

The number that matters is the intercept: return unexplained by known premia. A large
R-squared with an insignificant intercept means the alpha has been reconstructed from
factors, whatever its IC.

Betas are estimated two ways. Ordinary least squares gives one constant loading over
the whole sample. A Kalman filter treats the loadings as a random walk and tracks them
through time, which matters because exposures genuinely drift — a signal can be neutral
on average while being heavily loaded in both directions at different times, and OLS
reports that as no exposure at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import t as student

from backtesting.metrics import TRADING_DAYS, newey_west_dof
from backtesting.returns import EXECUTION_GAP
from data.factors import FactorError, factors_on_realization
from dsl import Context

#: How far back the residual return may depend on itself. It is a daily return, not an
#: overlapping label, so this is shorter than for an IC.
ATTRIBUTION_LAGS = 5
#: Fewer sessions than this say nothing about seven factors. The IC needs as many (D13).
MIN_ATTRIBUTION_SESSIONS = 250


@dataclass(frozen=True)
class Attribution:
    alpha_daily: float
    alpha_annual: float
    alpha_tstat: float
    r_squared: float
    betas: pd.Series = field(default_factory=pd.Series)
    n_obs: int = 0
    #: Days the alpha earned a return that no factor row covers. They are left out of the
    #: regression, so the reader has to be told how many there were.
    n_missing_factors: int = 0

    @property
    def p_value(self) -> float:
        """How often luck alone leaves a gain this sure. One-sided: a loss is no evidence."""
        return float(student.sf(self.alpha_tstat, newey_west_dof(self.n_obs, ATTRIBUTION_LAGS)))

    def explained_by_factors(self, t_threshold: float = 2.0) -> bool:
        """True when no *gain* survives the factors.

        The returns arrive already oriented, so a significantly negative intercept is a
        loss, not an edge to be flipped.
        """
        return not self.alpha_tstat >= t_threshold

    def dominant_factor(self) -> str:
        if self.betas.empty:
            return ""
        return str(self.betas.abs().idxmax())


def segment_factors(
    factors: pd.DataFrame, ctx: Context, minimum: int
) -> tuple[pd.DataFrame, int, int]:
    """Factor rows for the scored sessions of `ctx`, how many are missing, and of how many.

    A file that lacks a column or does not reach the segment is an error, not an alpha the
    factors explain. Only dates are read here, never a price.
    """
    aligned = factors_on_realization(factors, pd.DatetimeIndex(ctx.score_index), ctx.index)
    # The last signals of a segment are paid after it ends, so no row is expected for them.
    expected = aligned.iloc[: -(EXECUTION_GAP + 1)]
    sessions, covered = len(expected), int(expected.notna().all(axis=1).sum())
    if covered < minimum and covered < sessions:
        raise FactorError(
            f"factor data covers {covered} of {sessions} sessions and {minimum} are needed; "
            "download it again with `python -m data.factors` and run `python -m data.publish` "
            "for a new release"
        )
    return aligned, sessions - covered, sessions


def attribute(returns: pd.Series, factors: pd.DataFrame) -> Attribution:
    """Regress alpha returns on factor returns; report what the factors cannot explain."""
    earned = returns.rename("y").dropna()
    joined = pd.concat([earned, factors.reindex(earned.index)], axis=1).dropna()
    lost = len(earned) - len(joined)
    if len(joined) < MIN_ATTRIBUTION_SESSIONS:
        return Attribution(
            np.nan, np.nan, np.nan, np.nan, pd.Series(dtype=float), len(joined), lost
        )

    y = joined["y"].to_numpy(dtype=float)
    names = list(factors.columns)
    x = joined[names].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(y)), x])

    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    residual = y - fitted

    total_ss = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - float((residual**2).sum()) / total_ss if total_ss > 0 else np.nan

    intercept = float(coefficients[0])
    variance = _newey_west_covariance(design, residual, ATTRIBUTION_LAGS)[0, 0]
    t_stat = intercept / float(np.sqrt(variance)) if variance > 0 else float("nan")

    return Attribution(
        alpha_daily=intercept,
        alpha_annual=intercept * TRADING_DAYS,
        alpha_tstat=t_stat,
        r_squared=r_squared,
        betas=pd.Series(coefficients[1:], index=names),
        n_obs=len(joined),
        n_missing_factors=lost,
    )


def _newey_west_covariance(design: np.ndarray, residual: np.ndarray, lags: int) -> np.ndarray:
    """Covariance of all the coefficients, allowing for autocorrelated residuals.

    The intercept is uncertain partly because the betas are, so its error has to come from
    the whole regression. Treating the betas as known understates it whenever a factor has
    a non-zero mean.
    """
    scores = design * residual[:, None]
    middle = scores.T @ scores
    for lag in range(1, min(lags, len(scores) - 1) + 1):
        cross = scores[lag:].T @ scores[:-lag]
        middle += (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    bread = np.linalg.pinv(design.T @ design)
    return bread @ middle @ bread


def kalman_betas(
    returns: pd.Series,
    factors: pd.DataFrame,
    observation_var: float | None = None,
    drift_var: float = 1e-6,
) -> pd.DataFrame:
    """Time-varying factor loadings, tracked by a Kalman filter.

    The loadings are modelled as a random walk: `beta_t = beta_{t-1} + w_t`. Each day
    the prediction is widened by `drift_var`, then corrected by how far the realised
    return sits from what the current loadings implied.

    This is strictly better suited than a rolling regression, which weights an
    observation from the edge of its window identically to yesterday's and then drops it
    entirely. Raising `drift_var` lets the loadings move faster; at zero the filter
    converges to ordinary least squares over the whole sample.
    """
    joined = pd.concat([returns.rename("y"), factors], axis=1).dropna()
    if joined.empty:
        return pd.DataFrame(columns=factors.columns)

    y = joined["y"].to_numpy(dtype=float)
    x = joined[list(factors.columns)].to_numpy(dtype=float)
    n_obs, k = x.shape

    if observation_var is None:
        observation_var = float(np.var(y)) or 1e-6

    beta = np.zeros(k)
    covariance = np.eye(k) * 1.0
    drift = np.eye(k) * drift_var
    path = np.empty((n_obs, k))

    for t in range(n_obs):
        # Predict: the loadings may have drifted since yesterday.
        covariance = covariance + drift
        row = x[t]
        innovation_var = float(row @ covariance @ row) + observation_var
        gain = (covariance @ row) / innovation_var
        # Correct by the surprise in today's return.
        beta = beta + gain * (y[t] - float(row @ beta))
        covariance = covariance - np.outer(gain, row @ covariance)
        path[t] = beta

    return pd.DataFrame(path, index=joined.index, columns=list(factors.columns))
