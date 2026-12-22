"""Deciding which alphas are real: holdout, multiple testing, factors, redundancy."""

from backtesting.returns import alpha_returns
from data.factors import FactorError, factors_on_realization, fetch_factors

from .attribution import Attribution, attribute, kalman_betas
from .attribution_report import redundancy_attribution, summarise
from .calibration import calibrate, shuffled_return_null
from .ledger import GateLedger, GateOutcome, GateStatus, funnel
from .monotone import MonotonicityReport, assess_monotonicity
from .perturbation import PerturbationReport, assess_perturbation
from .pipeline import LibraryResult, Thresholds, Verdict, build_library, validate
from .redundancy import (
    PCAReport,
    RedundancyReport,
    correlation_matrix,
    effective_trials,
    pca_report,
    screen_correlation,
    shrink_correlation,  # noqa: F401
)
from .reference import (
    CONTROLS,
    GATE_ALPHAS,
    REFERENCE_ALPHAS,
    Reference,
    score_controls,
    score_references,
)
from .report import AlphaReport, score
from .resampling import (
    BootstrapResult,
    PermutationResult,
    WalkForwardResult,
    block_bootstrap_ic,
    permutation_test,
    walk_forward,
)
from .strategy import (
    StrategyVerdict,
    Tier2Thresholds,
    assess_strategy,
    probability_of_backtest_overfitting,
)

__all__ = [
    "StrategyVerdict",
    "Tier2Thresholds",
    "PerturbationReport",
    "assess_perturbation",
    "MonotonicityReport",
    "assess_monotonicity",
    "GateLedger",
    "GateOutcome",
    "GateStatus",
    "funnel",
    "assess_strategy",
    "probability_of_backtest_overfitting",
    "redundancy_attribution",
    "summarise",
    "CONTROLS",
    "GATE_ALPHAS",
    "REFERENCE_ALPHAS",
    "Reference",
    "score_controls",
    "score_references",
    "calibrate",
    "shuffled_return_null",
    "AlphaReport",
    "correlation_matrix",
    "score",
    "BootstrapResult",
    "PermutationResult",
    "WalkForwardResult",
    "block_bootstrap_ic",
    "permutation_test",
    "walk_forward",
    "Attribution",
    "FactorError",
    "LibraryResult",
    "PCAReport",
    "RedundancyReport",
    "Thresholds",
    "Verdict",
    "alpha_returns",
    "attribute",
    "build_library",
    "correlation_matrix",
    "effective_trials",
    "factors_on_realization",
    "fetch_factors",
    "kalman_betas",
    "pca_report",
    "screen_correlation",
    "validate",
]
