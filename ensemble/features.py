"""Turning a library of alphas into a supervised learning problem.

Each accepted alpha is one feature; each `(date, asset)` cell is one sample. The
ensemble's job is to learn how to weight the alphas against each other, so it must see
them side by side on the same rows.

The target is the **cross-sectional rank** of the forward return within its sector, not
the raw return. Three reasons. The alphas are themselves sector-neutral rankings, so the
model should be predicting the same kind of quantity. Raw returns are dominated by
market and sector moves the strategy does not take, which the model would otherwise
spend its capacity fitting. And a single crisis day would otherwise carry the weight of
a hundred ordinary ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from dsl import Context


@dataclass(frozen=True)
class DesignMatrix:
    x: pd.DataFrame
    y: pd.Series
    dates: pd.DatetimeIndex
    assets: pd.Index
    feature_names: list[str]

    def __len__(self) -> int:
        return len(self.y)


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


def build_design(
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    horizon: int = 5,
    min_features: int = 1,
) -> DesignMatrix:
    """Stack alpha signals and the ranked forward return into aligned rows.

    Rows missing the target, or carrying fewer than `min_features` alpha values, are
    dropped: a sample the model cannot learn from teaches it nothing, and imputing a
    missing alpha with a constant would invent a signal that was never computed.
    """
    if not signals:
        raise ValueError("no alphas supplied")

    names = sorted(signals)
    target = sector_rank(
        forward_returns(ctx.panels["close"], horizon), ctx.sectors, ctx.min_names_per_sector
    )

    stacked = {n: signals[n].stack(future_stack=True) for n in names}
    x = pd.DataFrame(stacked)[names]
    y = target.stack(future_stack=True).rename("target")

    frame = x.join(y, how="inner")
    keep = frame["target"].notna() & (frame[names].notna().sum(axis=1) >= min_features)
    frame = frame[keep]

    index = frame.index
    return DesignMatrix(
        x=frame[names],
        y=frame["target"],
        dates=pd.DatetimeIndex(index.get_level_values(0)),
        assets=index.get_level_values(1),
        feature_names=names,
    )


def predictions_to_panel(
    predictions: np.ndarray, design: DesignMatrix, ctx: Context
) -> pd.DataFrame:
    """Scatter row-wise predictions back onto the (date x asset) grid."""
    series = pd.Series(predictions, index=pd.MultiIndex.from_arrays([design.dates, design.assets]))
    panel = series.unstack()
    return panel.reindex(index=ctx.index, columns=ctx.columns)
