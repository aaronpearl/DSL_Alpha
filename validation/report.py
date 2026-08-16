"""Scoring one alpha, end to end.

Moved out of `backtesting/` along with the resampling tests. This is the evaluation
harness — "is this alpha real?" — not a simulation of trading, and keeping it under
`backtesting/` forced that package to import `validation/`, which imports it back. The
layers now run one way: data -> dsl -> backtesting (simulation and metrics) ->
validation -> library.

Scoring an alpha end to end.

`score` is what the genetic algorithm's fitness function will call. It evaluates the
expression, pairs it with forward returns under the timing contract, and returns every
metric in one object so a candidate can be judged on predictive power, decay shape,
tradability and statistical honesty at once — rather than on a single number that is
easy to overfit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backtesting.metrics import (
    decay_profile,
    ic_half_life,
    ic_summary,
    information_ratio_from_ic,
    max_drawdown,
    monotonicity,
    quantile_returns,
    quantile_turnover,
    rank_autocorrelation,
    rank_ic_within_sector,
    sharpe,
    signal_half_life,
    spread_series,
)
from backtesting.returns import forward_returns
from dsl import Context, Expr, canonical, evaluate_alpha, expr_hash, max_lookback, size

from .resampling import (
    BootstrapResult,
    PermutationResult,
    WalkForwardResult,
    block_bootstrap_ic,
    permutation_test,
    walk_forward,
)

#: 5 days is the objective; the rest trace the decay curve.
DEFAULT_HORIZONS = (1, 2, 3, 5, 10, 20)
PRIMARY_HORIZON = 5
N_QUANTILES = 5


def _fmt(value: float, suffix: str = "", places: int = 1) -> str:
    """Render a metric, or `n/a` when it is undefined rather than printing 'nan'."""
    import math

    return "n/a" if value is None or math.isnan(value) else f"{value:.{places}f}{suffix}"


@dataclass
class AlphaReport:
    expression: str
    alpha_hash: str
    complexity: int
    lookback: int
    horizon: int

    ic: dict[str, float] = field(default_factory=dict)
    decay: pd.DataFrame = field(default_factory=pd.DataFrame)
    ic_half_life: float = float("nan")

    quantile_means: pd.Series = field(default_factory=pd.Series)
    monotonicity: float = float("nan")
    spread_sharpe: float = float("nan")
    spread_max_drawdown: float = float("nan")

    rank_autocorr: float = float("nan")
    turnover: float = float("nan")
    signal_half_life: float = float("nan")

    breadth: float = float("nan")
    implied_ir: float = float("nan")
    coverage: float = float("nan")

    permutation: PermutationResult | None = None
    bootstrap: BootstrapResult | None = None
    walk_forward: WalkForwardResult | None = None

    def summary(self) -> str:
        p = self.permutation
        b = self.bootstrap
        w = self.walk_forward
        lines = [
            f"{self.expression}",
            f"  hash={self.alpha_hash[:12]}  nodes={self.complexity}  lookback={self.lookback}",
            f"  IC({self.horizon}d)  mean={self.ic.get('mean', float('nan')):+.4f} "
            f"ICIR={self.ic.get('icir', float('nan')):+.3f} "
            f"ann={self.ic.get('icir_ann', float('nan')):+.2f} "
            f"t={self.ic.get('t_stat', float('nan')):+.2f} "
            f"hit={self.ic.get('hit_rate', float('nan')):.1%}",
            f"  decay half-life={_fmt(self.ic_half_life, 'd')}   "
            f"monotonicity={self.monotonicity:+.2f}   "
            f"spread Sharpe={self.spread_sharpe:+.2f}  maxDD={self.spread_max_drawdown:.1%}",
            f"  turnover={self.turnover:.1%}/day  rank autocorr={self.rank_autocorr:.3f}  "
            f"signal half-life={_fmt(self.signal_half_life, 'd', 0)}",
            f"  breadth={self.breadth:.0f}  implied IR={self.implied_ir:+.2f}  "
            f"coverage={self.coverage:.1%}",
        ]
        if p:
            lines.append(f"  permutation p={p.p_value:.4f} (z={p.z_score:+.2f}, {p.n_iter} draws)")
        if b and b.n_iter:
            lines.append(
                f"  bootstrap mean IC {b.mean:+.4f}  95% CI [{b.lower:+.4f}, {b.upper:+.4f}]"
            )
        if w and len(w.folds):
            lines.append(
                f"  walk-forward OOS IC={w.mean_oos_ic:+.4f}  "
                f"sign agreement={w.oos_hit_rate:.0%}  IS->OOS retention={w.decay_ratio:+.2f}"
            )
        return "\n".join(lines)


def score(
    expr: Expr,
    ctx: Context,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    primary: int = PRIMARY_HORIZON,
    n_quantiles: int = N_QUANTILES,
    permutations: int = 200,
    bootstrap_iter: int = 500,
    walk_forward_folds: int = 5,
    seed: int = 0,
) -> AlphaReport:
    """Evaluate an alpha and measure it from every angle worth measuring."""
    signal = evaluate_alpha(expr, ctx)
    close = ctx.panels["close"]

    ic_by_horizon = {
        h: rank_ic_within_sector(signal, forward_returns(close, h), ctx.sectors) for h in horizons
    }
    primary_fwd = forward_returns(close, primary)
    if primary not in ic_by_horizon:
        ic_by_horizon[primary] = rank_ic_within_sector(signal, primary_fwd, ctx.sectors)
    primary_ic = ic_by_horizon[primary]

    profile = decay_profile(ic_by_horizon)
    quantiles = quantile_returns(signal, primary_fwd, n_quantiles)
    # Non-overlapping samples, so the spread compounds as one portfolio not `primary`.
    spread = spread_series(signal, primary_fwd, n_quantiles, step=primary)
    breadth = float(signal.notna().sum(axis=1).mean())

    summary = ic_summary(primary_ic, primary)
    report = AlphaReport(
        expression=canonical(expr),
        alpha_hash=expr_hash(expr),
        complexity=size(expr),
        lookback=max_lookback(expr),
        horizon=primary,
        ic=summary,
        decay=profile,
        ic_half_life=ic_half_life(profile),
        quantile_means=quantiles.mean(),
        monotonicity=monotonicity(quantiles.mean()),
        # The spread is a per-period return at the primary horizon, so it compounds
        # roughly 252/horizon times a year rather than daily.
        spread_sharpe=sharpe(spread, periods_per_year=252 / primary),
        spread_max_drawdown=max_drawdown(spread),
        rank_autocorr=float(rank_autocorrelation(signal, 1).mean()),
        turnover=float(quantile_turnover(signal, n_quantiles).mean()),
        signal_half_life=signal_half_life(signal),
        breadth=breadth,
        implied_ir=information_ratio_from_ic(summary["mean"], breadth),
        coverage=float(signal.notna().mean().mean()),
    )

    if permutations:
        report.permutation = permutation_test(
            signal, primary_fwd, ctx.sectors, n_iter=permutations, seed=seed
        )
    if bootstrap_iter:
        report.bootstrap = block_bootstrap_ic(
            primary_ic, block=max(primary * 4, 20), n_iter=bootstrap_iter, seed=seed
        )
    if walk_forward_folds:
        report.walk_forward = walk_forward(
            signal, primary_fwd, n_folds=walk_forward_folds, horizon=primary
        )
    return report


def correlation_matrix(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pairwise rank correlation between alphas, for reading rather than for algebra.

    One implementation, in `redundancy`, with the missing-pair policy made explicit:
    a report leaves an incomputable pair blank instead of printing it as 0.00.
    """
    from .redundancy import correlation_matrix as _matrix

    return _matrix(signals, fill_missing=None)
