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

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from data.market import market_context
from dsl import Context


@dataclass(frozen=True)
class DesignMatrix:
    x: pd.DataFrame
    y: pd.Series
    dates: pd.DatetimeIndex
    assets: pd.Index
    feature_names: list[str]
    #: Alpha columns only, excluding the market-context columns. Permutation importance
    #: and the equal-weight baseline both want the alphas rather than everything.
    alpha_names: list[str] = field(default_factory=list)
    #: Sector label per row. The fold score is a *within-sector* daily IC, matching how
    #: every individual alpha is judged, so the grouping has to travel with the rows.
    sectors: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.y)

    @property
    def context_names(self) -> list[str]:
        return [n for n in self.feature_names if n not in set(self.alpha_names)]


#: Columns describing the market rather than any one stock. A booster is exactly the
#: tool for conditioning alpha weights on regime — mean reversion pays in a jumpy tape,
#: momentum in a trending one — and it cannot do that if the only thing it sees is the
#: alphas themselves.
CONTEXT_FEATURES = (
    "vix",
    "vix_change",
    "dispersion",
    "market_vol20",
    "breadth",
    "sector_code",
    # Cyclical rather than ordinal: as 1..12 the booster reads December and January as
    # maximally distant when they are adjacent.
    "month_sin",
    "month_cos",
)


def context_frame(ctx: Context, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-date market context, aligned to `index`.

    Everything here is knowable on the date it is stamped with: the VIX close, its
    one-day change, the cross-sectional dispersion of that day's returns. Nothing looks
    forward, which the causality tests hold us to.
    """
    vix = ctx.market.get("vix")
    vix = pd.Series(np.nan, index=index) if vix is None else vix.reindex(index)

    # The market series come from `data/market.py`, the same code the DSL reads them
    # from. Computing "cross-sectional dispersion" here as well would be two definitions
    # that can drift apart — the `correlation_matrix` duplication in a new place.
    shared = market_context(ctx.panels["close"])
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


def build_design(
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    horizon: int = 5,
    min_features: int = 1,
    with_context: bool = True,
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
    y = cast(pd.Series, target.stack(future_stack=True)).rename("target")

    frame = x.join(y, how="inner")
    keep = frame["target"].notna() & (frame[names].notna().sum(axis=1) >= min_features)
    frame = frame[keep]

    # An alpha whose lookback exceeds the segment evaluates to nothing at all. Keeping
    # the empty column lets it reach the booster, which then tries to compute binning
    # thresholds for a feature with no values and fails deep inside sklearn with an
    # error that names neither the alpha nor the segment.
    names = [n for n in names if frame[n].notna().any()]
    if not names:
        raise ValueError(
            "no alpha has a single value on this segment; the segment is probably "
            "shorter than their lookbacks"
        )

    index = frame.index
    dates = pd.DatetimeIndex(index.get_level_values(0))
    assets = index.get_level_values(1)

    columns = list(names)
    if with_context:
        context = context_frame(ctx, ctx.index).reindex(dates)
        context.index = frame.index
        # Sector as an integer code rather than one column per sector: the booster
        # splits on it happily and the width does not grow with the taxonomy.
        sector_codes = cast(pd.Series, ctx.sectors.stack(future_stack=True)).reindex(frame.index)
        # Stable codes from a sorted label list, not `factorize` order. `factorize`
        # numbers by first appearance, so the same sector gets a different integer on a
        # different segment and a stored model's splits stop meaning what they meant.
        labels = sorted({s for s in sector_codes.dropna().unique()})
        lookup = {label: float(i) for i, label in enumerate(labels)}
        context["sector_code"] = sector_codes.map(lookup).astype(float)
        frame = frame.join(context)
        columns += [c for c in context.columns if c in frame.columns]

    return DesignMatrix(
        x=frame[columns],
        y=frame["target"],
        dates=dates,
        assets=assets,
        feature_names=columns,
        alpha_names=names,
        sectors=(
            sector_codes.to_numpy() if with_context else None  # noqa: F821
        ),
    )


def predictions_to_panel(
    predictions: np.ndarray, design: DesignMatrix, ctx: Context
) -> pd.DataFrame:
    """Scatter row-wise predictions back onto the (date x asset) grid."""
    series = pd.Series(predictions, index=pd.MultiIndex.from_arrays([design.dates, design.assets]))
    panel = series.unstack()
    return panel.reindex(index=ctx.index, columns=ctx.columns)
