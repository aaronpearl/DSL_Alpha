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
    rank_ic_within_sector,
    sharpe,
    signal_half_life,
    spread_series,
)
from .returns import EXECUTION_GAP, alpha_returns, forward_returns

__all__ = [
    "EXECUTION_GAP",
    "BacktestResult",
    "CostModel",
    "PortfolioConfig",
    "alpha_correlation",
    "capacity_estimate",
    "decay_profile",
    "deflated_sharpe_ratio",
    "alpha_returns",
    "forward_returns",
    "ic_half_life",
    "ic_summary",
    "information_ratio_from_ic",
    "max_drawdown",
    "monotonicity",
    "quantile_labels",
    "quantile_returns",
    "quantile_turnover",
    "rank_autocorrelation",
    "rank_ic",
    "rank_ic_within_sector",
    "run_backtest",
    "sharpe",
    "signal_half_life",
    "spread_series",
    "target_weights",
]
