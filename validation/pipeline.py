"""The acceptance pipeline: which alphas are real?

Everything before this stage was permissive by design — the search is supposed to
generate freely. This is where candidates are rejected, and the gates are ordered so
the cheap ones run first.

1. **Holdout** — score on dates the search never saw. `split_context` made that
   structurally true.
2. **Multiple testing** — the deflated Sharpe ratio, against the number of distinct
   candidates the search examined. This is the gate that matters most: after tens of
   thousands of trials the benchmark for "good" is not zero but the expected best of
   that many draws from noise, and the test suite shows the search reaching ICIR 0.2-0.3
   on a pure random walk.
3. **Permutation** — an empirical p-value that assumes nothing about the distribution.
4. **Window sensitivity** — whether the edge survives nudging the windows the search
   chose. A real effect sits on a plateau; a fitted one is a spike at one setting.
5. **Factor attribution** — what survives the known risk premia.
6. **Redundancy** — what the library does not already contain.

A candidate must clear every gate. The report records which one stopped it, because
"rejected" without a reason teaches nothing about the search.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import deflated_sharpe_ratio, ic_summary, rank_ic, sharpe
from backtesting.returns import forward_returns
from backtesting.validation import permutation_test, walk_forward
from dsl import Context, Expr, canonical, evaluate_alpha, expr_hash

from .attribution import Attribution, alpha_returns, attribute
from .factors import align_factors
from .redundancy import PCAReport, RedundancyReport, effective_trials, screen_correlation
from .sensitivity import SensitivityReport, window_sensitivity


@dataclass
class Thresholds:
    min_abs_icir: float = 0.03
    min_deflated_sharpe: float = 0.95
    max_permutation_p: float = 0.05
    min_alpha_tstat: float = 2.0
    max_correlation: float = 0.7
    min_oos_dates: int = 250
    #: Median neighbouring-window |IC| as a share of the alpha's own, below which the
    #: edge is a spike at the chosen windows rather than a property of the signal.
    min_window_retention: float = 0.5
    #: Share of neighbours that must still predict in the same direction.
    min_sign_agreement: float = 0.6


@dataclass
class Verdict:
    expression: str
    alpha_hash: str
    accepted: bool = False
    rejected_by: str = ""
    oos_icir: float = float("nan")
    oos_ic_mean: float = float("nan")
    spread_sharpe: float = float("nan")
    deflated_sharpe: float = float("nan")
    permutation_p: float = float("nan")
    attribution: Attribution | None = None
    redundancy: RedundancyReport | None = None
    walk_forward_agreement: float = float("nan")
    sensitivity: SensitivityReport | None = None
    n_trials_charged: float = float("nan")
    notes: str = ""

    def row(self) -> dict:
        return {
            "expression": self.expression,
            "accepted": self.accepted,
            "rejected_by": self.rejected_by,
            "oos_icir": self.oos_icir,
            "deflated_sharpe": self.deflated_sharpe,
            "perm_p": self.permutation_p,
            "alpha_t": self.attribution.alpha_tstat if self.attribution else np.nan,
            "factor_r2": self.attribution.r_squared if self.attribution else np.nan,
            "max_corr": self.redundancy.max_correlation if self.redundancy else np.nan,
            "win_retention": self.sensitivity.retention if self.sensitivity else np.nan,
        }


def validate(
    expr: Expr,
    oos_ctx: Context,
    factors: pd.DataFrame,
    n_trials: int,
    accepted: dict[str, pd.DataFrame] | None = None,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    permutations: int = 200,
    seed: int = 0,
    population: PCAReport | None = None,
) -> tuple[Verdict, pd.DataFrame | None]:
    """Run one candidate through every gate. Returns the verdict and its OOS signal.

    `population` describes how much the search's candidates repeat each other. When
    supplied, the trial count charged by the multiple-testing gate is discounted to the
    number of genuinely independent draws, because the deflated Sharpe ratio assumes
    independence and a converging search does not deliver it.
    """
    t = thresholds or Thresholds()
    accepted = accepted or {}
    verdict = Verdict(expression=canonical(expr), alpha_hash=expr_hash(expr))

    try:
        signal = evaluate_alpha(expr, oos_ctx)
    except Exception as exc:  # noqa: BLE001 - a broken candidate is a rejection
        verdict.rejected_by = "evaluation"
        verdict.notes = type(exc).__name__
        return verdict, None

    close = oos_ctx.panels["close"]
    fwd = forward_returns(close, horizon)
    ic = rank_ic(signal, fwd)
    summary = ic_summary(ic, horizon)
    verdict.oos_icir = summary["icir"]
    verdict.oos_ic_mean = summary["mean"]

    if summary["n_dates"] < t.min_oos_dates:
        verdict.rejected_by = "insufficient holdout"
        return verdict, signal
    if not np.isfinite(summary["icir"]) or abs(summary["icir"]) < t.min_abs_icir:
        verdict.rejected_by = "weak out-of-sample ic"
        return verdict, signal

    # The alpha's own long-short return stream, used for both the Sharpe-based
    # multiple-testing gate and the factor regression.
    daily = alpha_returns(signal, forward_returns(close, 1))
    # Sign-agnostic: the search treats an inverted alpha as equally valuable.
    oriented = daily if summary["mean"] >= 0 else -daily
    verdict.spread_sharpe = sharpe(oriented)

    charged_trials = (
        effective_trials(n_trials, population) if population is not None else float(n_trials)
    )
    verdict.n_trials_charged = charged_trials
    verdict.deflated_sharpe = deflated_sharpe_ratio(
        observed_sr=verdict.spread_sharpe / np.sqrt(252),  # per-period, as the formula expects
        n_trials=max(int(charged_trials), 1),
        n_obs=int(oriented.notna().sum()),
        skew=float(oriented.skew()),
        kurtosis=float(oriented.kurtosis() + 3.0),
    )
    if not np.isfinite(verdict.deflated_sharpe) or verdict.deflated_sharpe < t.min_deflated_sharpe:
        verdict.rejected_by = "fails multiple-testing correction"
        return verdict, signal

    perm = permutation_test(signal, fwd, n_iter=permutations, seed=seed)
    verdict.permutation_p = perm.p_value
    if perm.p_value > t.max_permutation_p:
        verdict.rejected_by = "permutation test"
        return verdict, signal

    verdict.sensitivity = window_sensitivity(
        expr,
        oos_ctx,
        fwd,
        min_retention=t.min_window_retention,
        min_sign_agreement=t.min_sign_agreement,
    )
    if verdict.sensitivity.fragile:
        verdict.rejected_by = "window-sensitive"
        verdict.notes = verdict.sensitivity.summary()
        return verdict, signal

    wf = walk_forward(signal, fwd, n_folds=4)
    verdict.walk_forward_agreement = wf.oos_hit_rate

    verdict.attribution = attribute(oriented, align_factors(factors, oriented.index))
    if verdict.attribution.explained_by_factors(t.min_alpha_tstat):
        verdict.rejected_by = "explained by known factors"
        verdict.notes = f"dominant: {verdict.attribution.dominant_factor()}"
        return verdict, signal

    verdict.redundancy = screen_correlation(signal, accepted, t.max_correlation)
    if verdict.redundancy.redundant:
        verdict.rejected_by = "redundant"
        verdict.notes = f"closest: {verdict.redundancy.closest}"
        return verdict, signal

    verdict.accepted = True
    return verdict, signal


@dataclass
class LibraryResult:
    verdicts: list[Verdict] = field(default_factory=list)
    signals: dict[str, pd.DataFrame] = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([v.row() for v in self.verdicts])

    @property
    def accepted(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.accepted]

    def rejection_reasons(self) -> pd.Series:
        return pd.Series([v.rejected_by for v in self.verdicts if not v.accepted]).value_counts()


def build_library(
    candidates: list[Expr],
    oos_ctx: Context,
    factors: pd.DataFrame,
    n_trials: int,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    permutations: int = 200,
    seed: int = 0,
    population: PCAReport | None = None,
) -> LibraryResult:
    """Validate candidates in order, growing the accepted set as it goes.

    Order matters: redundancy is judged against what has already been accepted, so the
    strongest candidate should be offered first and its near-duplicates will then be
    rejected rather than the other way round.
    """
    result = LibraryResult()
    for expr in candidates:
        verdict, signal = validate(
            expr,
            oos_ctx,
            factors,
            n_trials,
            accepted=result.signals,
            horizon=horizon,
            thresholds=thresholds,
            permutations=permutations,
            population=population,
            seed=seed,
        )
        result.verdicts.append(verdict)
        if verdict.accepted and signal is not None:
            result.signals[verdict.expression] = signal
    return result
