"""Market-wide series the DSL can condition on.

`FEATURES` carried exactly one market series, `vix`, while the ensemble computed
dispersion, the VIX change, sector and seasonality for itself. So the combiner could
condition on cross-sectional dispersion and the search could not — even though `where`
exists to express regime conditioning and `trade_when` was added for it.

Each of these is one column, derivable from panels already in memory, and makes a whole
family of expressions reachable in a single node.

**One implementation, two consumers.** `ensemble/features.py` builds its context frame
from these functions rather than computing its own. Two definitions of "cross-sectional
dispersion" that can drift apart is the `correlation_matrix` duplication in a new place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Names produced here. Each must also be whitelisted in `dsl/registry.py`.
MARKET_SERIES = ("dispersion", "market_return", "market_vol20", "breadth")

#: Trailing window for the market volatility estimate.
VOL_WINDOW = 20


def cross_sectional_dispersion(close: pd.DataFrame) -> pd.Series:
    """Standard deviation of that day's returns across names.

    High dispersion is when a cross-sectional bet has something to bet on; low
    dispersion is when everything moves together and ranking adds little.
    """
    return close.pct_change().std(axis=1).rename("dispersion")


def market_return(close: pd.DataFrame) -> pd.Series:
    """Equal-weighted return of the tradeable universe."""
    return close.pct_change().mean(axis=1).rename("market_return")


def market_volatility(close: pd.DataFrame, window: int = VOL_WINDOW) -> pd.Series:
    """Trailing volatility of the equal-weighted universe, annualised."""
    daily = market_return(close).rolling(window, min_periods=window // 2).std()
    return (daily * np.sqrt(252)).rename("market_vol20")


def breadth(close: pd.DataFrame) -> pd.Series:
    """Share of names up on the day. A different question from the market return: a
    small positive mean with 40% breadth is a handful of names carrying the index."""
    returns = close.pct_change()
    up = (returns > 0).sum(axis=1)
    total = returns.notna().sum(axis=1)
    return (up / total.replace(0, np.nan)).rename("breadth")


def market_context(close: pd.DataFrame, eligible: pd.DataFrame) -> dict[str, pd.Series]:
    """Every market series, from the names that were eligible on both days of a return."""
    close = close.where(eligible)
    return {
        "dispersion": cross_sectional_dispersion(close),
        "market_return": market_return(close),
        "market_vol20": market_volatility(close),
        "breadth": breadth(close),
    }
