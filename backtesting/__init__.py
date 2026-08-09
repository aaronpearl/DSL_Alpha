"""Alpha evaluation: forward returns, quality metrics, and validation."""

from .costs import CostModel, capacity_estimate
from .engine import BacktestResult, PortfolioConfig, run_backtest, target_weights
from .metrics import (
    alpha_correlation,
    decay_profile,
    deflated_sharpe_ratio,
    ic_half_life,
    ic_summary,
    information_ratio_from_ic,
    max_drawdown,
    monotonicity,
    quantile_labels,
    quantile_returns,
    quantile_turnover,
    rank_autocorrelation,
    rank_ic,
    sharpe,
    signal_half_life,
    spread_series,
)
from .report import AlphaReport, correlation_matrix, score
from .returns import EXECUTION_GAP, forward_returns
from .validation import (
    BootstrapResult,
    PermutationResult,
    WalkForwardResult,
    block_bootstrap_ic,
    permutation_test,
    walk_forward,
)

__all__ = [
    "EXECUTION_GAP",
    "AlphaReport",
    "BacktestResult",
    "CostModel",
    "PortfolioConfig",
    "BootstrapResult",
    "PermutationResult",
    "WalkForwardResult",
    "alpha_correlation",
    "block_bootstrap_ic",
    "capacity_estimate",
    "correlation_matrix",
    "decay_profile",
    "deflated_sharpe_ratio",
    "forward_returns",
    "ic_half_life",
    "ic_summary",
    "information_ratio_from_ic",
    "max_drawdown",
    "monotonicity",
    "permutation_test",
    "quantile_labels",
    "quantile_returns",
    "quantile_turnover",
    "rank_autocorrelation",
    "rank_ic",
    "run_backtest",
    "score",
    "sharpe",
    "signal_half_life",
    "spread_series",
    "target_weights",
    "walk_forward",
]
