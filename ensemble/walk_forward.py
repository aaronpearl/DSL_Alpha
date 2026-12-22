"""Out-of-sample forecasts: every prediction comes from a model fitted strictly earlier."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd

from backtesting.returns import EXECUTION_GAP, forward_returns
from dsl import Context
from dsl.operators import normalize_sector_neutral

from .features import context_frame, sector_rank


def features_asof(
    signals: dict[str, pd.DataFrame], ctx: Context, sector_codes: dict[Any, int]
) -> pd.DataFrame:
    """Feature rows for every cell with at least one signal. Never touches a label."""
    names = sorted(signals)
    frame = pd.DataFrame({n: signals[n].stack(future_stack=True) for n in names})[names]
    frame = frame[frame.notna().any(axis=1)]
    dates = pd.DatetimeIndex(frame.index.get_level_values(0))
    market = context_frame(ctx, ctx.index).reindex(dates)
    market.index = frame.index
    frame = frame.join(market)
    codes = cast(pd.Series, ctx.sectors.stack(future_stack=True)).reindex(frame.index)
    frame["sector_code"] = codes.map(sector_codes).astype(float)  # unknown sector -> NaN
    return frame


def walk_forward_forecast(
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    make_model: Callable[[], Any],
    horizon: int = 5,
    gap: int = EXECUTION_GAP,
    embargo: int = 5,
    min_train: int = 504,
    refit_every: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `(forecast panel, fit log)`.

    A label dated t is only known at t + gap + horizon, so the last usable training date
    is `first_prediction - (gap + horizon) - embargo`. Purging by `horizon` alone is one
    session short.

    Rows in the warm-up prefix of `ctx` prime the market columns and nothing else: they
    are neither trained on nor predicted, and `min_train` counts from the first scored one.
    """
    index = ctx.index
    begin = ctx.warmup
    first = begin + min_train
    if first >= len(index):
        raise ValueError(
            f"{len(index) - begin} sessions is too short: the first {min_train} only train"
        )
    known = cast(pd.Series, ctx.sectors.iloc[begin:first].stack()).unique()
    codes = {s: i for i, s in enumerate(sorted(known))}
    x = features_asof(signals, ctx, codes)
    empty = [name for name in x.columns if x[name].isna().all()]
    if empty:
        raise ValueError(f"no data at all for {', '.join(empty)}")
    ranked = sector_rank(
        forward_returns(ctx.panels["close"], horizon, gap), ctx.sectors, ctx.min_names_per_sector
    )
    y = ranked.stack(future_stack=True).reindex(x.index)
    position = index.get_indexer(x.index.get_level_values(0))

    out = pd.Series(np.nan, index=x.index)
    log = []
    for start in range(first, len(index), refit_every):
        cutoff = start - (gap + horizon) - embargo
        train = (position >= begin) & (position <= cutoff) & y.notna().to_numpy()
        test = (position >= start) & (position < start + refit_every)
        if not train.any():
            raise ValueError(f"nothing to train on before {index[start]:%Y-%m-%d}")
        if not test.any():
            raise ValueError(f"no signal has a value in the block from {index[start]:%Y-%m-%d}")
        # A signal with a long lookback may have no training rows yet. The booster cannot
        # bin an empty column, and a column it never saw may not reach its predictions.
        columns = x.columns[x[train].notna().any()]
        counts = (
            pd.Series(position[train]).map(pd.Series(position[train]).value_counts()).to_numpy()
        )
        model = make_model()
        model.fit(x.loc[train, columns], y[train], sample_weight=1.0 / counts)
        out[test] = model.predict(x.loc[test, columns])
        log.append(
            {
                "first_prediction": index[start],
                "trained_through": index[cutoff],
                "last_label_known": index[cutoff + gap + horizon],
                "train_rows": int(train.sum()),
            }
        )
    panel = out.unstack().reindex(index=index, columns=ctx.columns)
    return normalize_sector_neutral(panel, ctx), pd.DataFrame(log)
