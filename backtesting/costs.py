"""Transaction costs.

Costs are where most paper alphas die, and a backtest that omits them is not optimistic
so much as answering a different question. Two components, both charged on the notional
actually traded:

**Spread** — crossing the bid-ask. A fixed number of basis points per unit traded. Crude,
but for S&P 500 names the spread is narrow and stable enough that the error is small
relative to impact.

**Impact** — the price moves against a large order. Modelled as proportional to the
square root of participation, the standard form in the market-microstructure literature:
cost scales with sqrt(trade / ADV) rather than linearly, so doubling size costs about
1.4x per unit rather than 2x. This is what makes capacity finite, and it is the term that
decides whether a high-turnover signal is tradeable at size.

Every input is known at trade time. ADV is a trailing average, never a forward one — a
cost model that peeks is as invalid as an alpha that does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostModel:
    #: One-way spread cost, in basis points of traded notional.
    spread_bps: float = 2.0
    #: Impact in basis points at 100% participation of average daily volume, for a name
    #: of `reference_annual_vol` volatility. The empirical law is
    #: impact ~ Y * sigma * sqrt(trade / ADV), so the coefficient belongs to a
    #: volatility, not to the market as a whole — a flat charge overcharges quiet
    #: mega-caps and undercharges volatile names, which is exactly where a
    #: cross-sectional signal's tail positions sit.
    impact_bps_at_full_adv: float = 100.0
    #: The volatility the calibration above refers to. Chosen so a typical S&P 500 name
    #: reproduces the previous flat behaviour and the change is a redistribution rather
    #: than a level shift.
    reference_annual_vol: float = 0.25
    #: Annual cost of borrowing the short book, in basis points. General-collateral S&P
    #: 500 names are cheap, but not free, and omitting it flatters every net number.
    borrow_bps_per_year: float = 40.0
    #: Trailing window for the average daily dollar volume estimate.
    adv_window: int = 20

    def dollar_volume(self, close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
        """Trailing average daily dollar volume, using only past sessions."""
        return (close * volume).rolling(self.adv_window, min_periods=self.adv_window).mean()

    def impact_multiplier(self, volatility: pd.DataFrame | None) -> pd.DataFrame | float:
        """Scale the impact coefficient by each name's volatility."""
        if volatility is None:
            return 1.0
        return (volatility / self.reference_annual_vol).clip(lower=0.1, upper=10.0)

    def borrow_charge(self, weights: pd.DataFrame, capital: float) -> pd.Series:
        """Daily financing cost of the short side, in fractions of capital."""
        short_notional = weights.clip(upper=0.0).abs().sum(axis=1)
        return short_notional * (self.borrow_bps_per_year / 1e4) / 252.0

    def charge(
        self, traded_notional: pd.DataFrame, adv: pd.DataFrame, capital: float
    ) -> pd.DataFrame:
        """Cost in dollars for a set of trades.

        `traded_notional` is expressed as a fraction of capital, so it is multiplied up
        before being compared with ADV — participation is a dollar quantity and the
        impact term is meaningless without it.
        """
        traded_dollars = traded_notional.abs() * capital
        spread = traded_dollars * (self.spread_bps / 1e4)

        with np.errstate(divide="ignore", invalid="ignore"):
            participation = (traded_dollars / adv).replace([np.inf, -np.inf], np.nan)
        # Square-root impact: doubling size costs ~1.4x per unit, not 2x.
        impact = (
            traded_dollars
            * np.sqrt(participation.clip(lower=0))
            * (self.impact_bps_at_full_adv / 1e4)
        )
        return spread.add(impact.fillna(0.0), fill_value=0.0)


def capacity_estimate(
    adv: pd.DataFrame, weights: pd.DataFrame, max_participation: float = 0.05
) -> pd.Series:
    """Capital at which the largest position would exceed `max_participation` of ADV.

    A blunt but honest ceiling: whatever the strategy's returns look like, it cannot be
    run at a size where its own trading would dominate the book it trades in.
    """
    gross = weights.abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        per_name = (adv * max_participation / gross).replace([np.inf, -np.inf], np.nan)
    return per_name.min(axis=1).rename("capacity")
