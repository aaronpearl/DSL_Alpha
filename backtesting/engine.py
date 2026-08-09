"""The portfolio simulation.

This turns a forecast into a strategy: positions, trades, costs and a net return series.
It is the first stage where anything is claimed about money rather than about prediction.

The timing contract is BLUEPRINT's, and it is the whole reason the engine exists as a
separate layer. A signal computed from data through the close of day *t* is traded at the
close of *t+1* and earns the return from *t+1* to *t+2*. Nothing here may consult a price
the signal could not have seen.

Rebalancing is sequential rather than vectorised, because it has to be. Positions drift
with returns between rebalances, and a turnover cap makes today's holdings depend on
yesterday's — neither can be expressed as a single frame operation without quietly
assuming the portfolio is rebuilt from scratch each day, which is precisely the
assumption that hides trading costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel, capacity_estimate
from .metrics import TRADING_DAYS, max_drawdown, sharpe
from .returns import EXECUTION_GAP


@dataclass(frozen=True)
class PortfolioConfig:
    #: Total long plus short exposure, as a multiple of capital.
    gross_exposure: float = 1.0
    #: Largest absolute weight in any single name.
    max_weight: float = 0.02
    #: Cap on one-way turnover per day, as a fraction of capital. None disables it.
    max_turnover: float | None = 0.20
    capital: float = 100_000_000.0


@dataclass
class BacktestResult:
    returns: pd.Series = field(default_factory=pd.Series)
    gross_returns: pd.Series = field(default_factory=pd.Series)
    costs: pd.Series = field(default_factory=pd.Series)
    turnover: pd.Series = field(default_factory=pd.Series)
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    capacity: pd.Series = field(default_factory=pd.Series)

    def summary(self) -> dict[str, float]:
        net, gross = self.returns.dropna(), self.gross_returns.dropna()
        return {
            "net_sharpe": sharpe(net),
            "gross_sharpe": sharpe(gross),
            "net_annual_return": float(net.mean() * TRADING_DAYS),
            "gross_annual_return": float(gross.mean() * TRADING_DAYS),
            "annual_cost_drag": float(self.costs.dropna().mean() * TRADING_DAYS),
            "max_drawdown": max_drawdown(net),
            "daily_turnover": float(self.turnover.dropna().mean()),
            "n_days": float(len(net)),
            "median_capacity": float(self.capacity.dropna().median())
            if len(self.capacity.dropna())
            else float("nan"),
        }

    def report(self) -> str:
        s = self.summary()
        return (
            f"  net Sharpe {s['net_sharpe']:+.2f}   gross {s['gross_sharpe']:+.2f}"
            f"   (cost drag {s['annual_cost_drag']:.2%}/yr)\n"
            f"  net return {s['net_annual_return']:+.2%}/yr   maxDD {s['max_drawdown']:.1%}"
            f"   turnover {s['daily_turnover']:.1%}/day\n"
            f"  capacity ~${s['median_capacity'] / 1e6:,.0f}m   over {s['n_days']:.0f} days"
        )


def target_weights(
    signal: pd.DataFrame, config: PortfolioConfig, max_passes: int = 8
) -> pd.DataFrame:
    """Convert a sector-neutral signal into position weights.

    The signal already nets to zero within each sector and carries unit gross per
    sector, courtesy of the root contract, so this rescales to the requested gross
    exposure and applies the per-name cap.

    Capping alone would shrink the book: clipping the largest positions removes exposure
    that is never put back, so a tight cap quietly leaves the portfolio under-invested.
    The excess is instead redistributed across the names still below the cap, repeating
    until the gross target is met or every name is capped.
    """
    gross = signal.abs().sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = signal.div(gross.replace(0.0, np.nan), axis=0) * config.gross_exposure
    weights = weights.fillna(0.0)

    cap = config.max_weight
    for _ in range(max_passes):
        clipped = weights.clip(-cap, cap)
        deficit = config.gross_exposure - clipped.abs().sum(axis=1)
        at_cap = clipped.abs() >= cap - 1e-15
        headroom = clipped.abs().where(~at_cap, 0.0).sum(axis=1)
        # Nothing left to redistribute into, or nothing left to redistribute.
        if (deficit <= 1e-12).all() or (headroom <= 1e-12).all():
            return clipped
        with np.errstate(divide="ignore", invalid="ignore"):
            boost = (1.0 + deficit / headroom.replace(0.0, np.nan)).fillna(1.0)
        weights = clipped.where(at_cap, clipped.mul(boost, axis=0))
    return weights.clip(-cap, cap)


def _apply_turnover_cap(
    current: np.ndarray, target: np.ndarray, cap: float | None
) -> tuple[np.ndarray, float]:
    """Move partway toward the target when the full trade would breach the cap."""
    desired = target - current
    one_way = np.abs(desired).sum() / 2.0
    if cap is None or one_way <= cap or one_way == 0:
        return target, one_way
    # Scale the whole trade rather than dropping names, which would distort the book.
    return current + desired * (cap / one_way), cap


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    config: PortfolioConfig | None = None,
    costs: CostModel | None = None,
    gap: int = EXECUTION_GAP,
) -> BacktestResult:
    """Simulate trading a forecast, with costs.

    Returns are attributed to the *signal* date, so the series lines up with everything
    the evaluation harness produces for the same alpha.
    """
    config = config or PortfolioConfig()
    costs = costs or CostModel()

    targets = target_weights(signal, config)
    daily_return = close.pct_change().shift(-(gap + 1))  # earned from t+gap to t+gap+1
    adv = costs.dollar_volume(close, volume)

    dates = signal.index
    names = signal.columns
    held = np.zeros(len(names))

    gross_rows, cost_rows, turnover_rows, weight_rows = [], [], [], []
    target_values = targets.to_numpy()
    return_values = daily_return.to_numpy()
    adv_values = adv.to_numpy()

    for i in range(len(dates)):
        target = np.nan_to_num(target_values[i])
        traded, one_way = _apply_turnover_cap(held, target, config.max_turnover)

        trade_size = np.abs(traded - held)
        day_adv = adv_values[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            participation = np.where(day_adv > 0, trade_size * config.capital / day_adv, 0.0)
        spread_cost = trade_size * config.capital * (costs.spread_bps / 1e4)
        impact_cost = (
            trade_size
            * config.capital
            * np.sqrt(np.clip(np.nan_to_num(participation), 0, None))
            * (costs.impact_bps_at_full_adv / 1e4)
        )
        cost_fraction = (spread_cost + impact_cost).sum() / config.capital

        realised = np.nan_to_num(return_values[i])
        gross_rows.append(float(traded @ realised))
        cost_rows.append(float(cost_fraction))
        turnover_rows.append(float(one_way))
        weight_rows.append(traded.copy())

        # Positions drift with the returns they just earned.
        held = traded * (1.0 + realised)

    gross = pd.Series(gross_rows, index=dates, name="gross")
    cost = pd.Series(cost_rows, index=dates, name="cost")
    weights = pd.DataFrame(weight_rows, index=dates, columns=names)
    # The final `gap + 1` rows have no realised return yet.
    valid = daily_return.notna().any(axis=1)

    return BacktestResult(
        returns=(gross - cost).where(valid).rename("net"),
        gross_returns=gross.where(valid),
        costs=cost.where(valid),
        turnover=pd.Series(turnover_rows, index=dates, name="turnover").where(valid),
        weights=weights,
        capacity=capacity_estimate(adv, weights),
    )
