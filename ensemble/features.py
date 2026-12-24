"""The market columns and the target the ensemble learns from.

The target is the **cross-sectional rank** of the forward return within its sector, not
the raw return. Three reasons. The alphas are themselves sector-neutral rankings, so the
model should be predicting the same kind of quantity. Raw returns are dominated by
market and sector moves the strategy does not take, which the model would otherwise
spend its capacity fitting. And a single crisis day would otherwise carry the weight of
a hundred ordinary ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.market import market_context
from dsl import Context


def context_frame(ctx: Context, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-date market context, aligned to `index`.

    A booster can weight the alphas by regime, but only if it can see the regime.
    Everything here is knowable on the date it is stamped with: the VIX close, its
    one-day change, the cross-sectional dispersion of that day's returns. Nothing looks
    forward, which the causality tests hold us to.
    """
    vix = ctx.market.get("vix")
    vix = pd.Series(np.nan, index=index) if vix is None else vix.reindex(index)

    # The market series come from `data/market.py`, the same code the DSL reads them
    # from. Computing "cross-sectional dispersion" here as well would be two definitions
    # that can drift apart — the `correlation_matrix` duplication in a new place.
    shared = market_context(ctx.panels["close"], ctx.sectors.notna())
    return pd.DataFrame(
        {
            "vix": vix,
            "vix_change": vix.diff(),
            "dispersion": shared["dispersion"].reindex(index),
            "market_vol20": shared["market_vol20"].reindex(index),
            "breadth": shared["breadth"].reindex(index),
            # Cyclical, not ordinal. As an integer 1..12 a booster reads December and
            # January as the two most distant months, when they are adjacent — so a
            # December/January regime split costs it two thresholds instead of none.
            "month_sin": np.sin(2.0 * np.pi * (index.month - 1) / 12.0),
            "month_cos": np.cos(2.0 * np.pi * (index.month - 1) / 12.0),
        },
        index=index,
    )


def sector_rank(values: pd.DataFrame, sectors: pd.DataFrame, min_names: int = 5) -> pd.DataFrame:
    """Rank within each (date, sector) group, scaled to [0, 1]."""
    out = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for label in pd.unique(sectors.to_numpy().ravel()):
        if pd.isna(label):
            continue
        mask = sectors.eq(label)
        group = values.where(mask)
        thin = group.count(axis=1) < min_names
        ranked = group.rank(axis=1, pct=True).mask(thin)
        out = out.where(~mask, ranked)
    return out
