"""Operator implementations.

Every time-series operator uses `min_periods == window`. Partial windows are never
filled: a 20-day mean computed from 6 observations is not a 20-day mean, and letting
one through makes early-history signals quietly different in distribution from the
rest. Warm-up is NaN and stays NaN — nothing is forward-filled across the start of
history, and nothing is `fillna(0)`.

Division by zero yields NaN rather than infinity, so a degenerate value is dropped by
the cross-sectional operators downstream instead of dominating them.

Cross-sectional operators run within `(date, sector)` using the precomputed masks on
the Context: for each sector, mask the panel and reduce along the column axis. That is
roughly eleven vectorised passes over the frame, rather than a groupby per date.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from .context import Context

Series = pd.DataFrame | pd.Series


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _roll(x: Series, window: int):
    return x.rolling(window, min_periods=window)


def _safe_div(a, b):
    """Division with 0 -> NaN rather than +/-inf, aligned on the date axis.

    `DataFrame / Series` aligns the series index against the frame's *columns*, so
    dividing a panel by a per-date statistic silently yields all-NaN unless the axis
    is stated. Every per-date reduction in this module goes through here, so the axis
    is fixed in one place rather than at each call site.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if isinstance(a, pd.DataFrame) and isinstance(b, pd.Series):
            out = a.div(b, axis=0)
        else:
            out = a / b
    return _drop_inf(out)


def _drop_inf(x):
    if isinstance(x, pd.DataFrame | pd.Series):
        return x.replace([np.inf, -np.inf], np.nan)
    return np.nan if np.isinf(x) else x


def broadcast_pair(a, b):
    """Align a panel with a market series or scalar so pandas cannot mis-reindex."""
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.Series):
        b = pd.DataFrame({c: b for c in a.columns}, index=a.index)
    elif isinstance(b, pd.DataFrame) and isinstance(a, pd.Series):
        a = pd.DataFrame({c: a for c in b.columns}, index=b.index)
    return a, b


def _binary(fn: Callable):
    def apply(a, b, **_):
        a, b = broadcast_pair(a, b)
        return fn(a, b)

    return apply


def _valid(x):
    """Where `x` is known. `None` means "scalar, always known" — Const rejects NaN."""
    if isinstance(x, pd.DataFrame | pd.Series):
        return x.notna()
    return None


def _keep_unknown(result, source):
    """Re-impose NaN wherever `source` was unknown, and carry booleans as floats.

    Comparing against an unknown must yield an unknown, not False — otherwise a
    missing price silently becomes a tradeable signal.
    """
    mask = _valid(source)
    out = result.astype(float)
    return out if mask is None else out.where(mask)


def _compare(op: Callable):
    def apply(a, b, **_):
        a, b = broadcast_pair(a, b)
        va, vb = _valid(a), _valid(b)
        mask = va if vb is None else vb if va is None else (va & vb)
        out = op(a, b).astype(float)
        return out if mask is None else out.where(mask)

    return apply


def _as_frame_like(value, reference):
    """Promote a scalar to the shape of `reference`."""
    if isinstance(value, pd.DataFrame | pd.Series):
        return value
    return reference * 0.0 + float(value)


def _select(cond, a, b):
    cond, a = broadcast_pair(cond, a)
    cond, b = broadcast_pair(cond, b)
    a, b = broadcast_pair(a, b)
    a, b = _as_frame_like(a, cond), _as_frame_like(b, cond)
    a, b = broadcast_pair(a, b)
    return a.where(cond > 0, b).where(_valid(cond))


def _as_numpy(x: Series) -> tuple[np.ndarray, bool]:
    """Values as a 2-D array, plus whether the input was a market series."""
    values = x.to_numpy(dtype=float)
    return (values[:, None], True) if values.ndim == 1 else (values, False)


def _restore(values: np.ndarray, like: Series, was_series: bool) -> Series:
    if was_series:
        return pd.Series(values[:, 0], index=like.index, name=like.name)
    return pd.DataFrame(values, index=like.index, columns=like.columns)


def _windowed_reduce(x: Series, window: int, reduce) -> Series:
    """Apply a numpy reduction over every full trailing window.

    Uses a strided view so the reduction happens in C. The previous per-column
    `Series.rolling(...).apply` called back into Python once per window, which made
    `ts_slope` roughly 400x slower than `ts_mean` and dominated any search that used it.
    """
    values, was_series = _as_numpy(x)
    n_rows = values.shape[0]
    out = np.full(values.shape, np.nan)
    if n_rows >= window:
        view = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reduced = reduce(view)
        # min_periods == window: a window holding any gap produces nothing.
        complete = np.isfinite(view).sum(axis=-1) == window
        out[window - 1 :] = np.where(complete, reduced, np.nan)
    return _restore(out, x, was_series)


def _window_position_sums(x: Series, window: int) -> tuple[Series, Series]:
    """Rolling sum of x, and rolling sum of x weighted by position within the window.

    The second is what makes `ts_slope` and `ts_decay_linear` linear-time. Position
    within a sliding window is not itself a rolling quantity, but it decomposes into
    two that are: sum(k*x) over the window equals sum(j*x) minus offset*sum(x), where
    j is the absolute row index and offset is the window's first row.
    """
    index = np.arange(len(x), dtype=float)
    total = x.rolling(window, min_periods=window).sum()
    weighted = (
        (x.mul(index, axis=0) if isinstance(x, pd.DataFrame) else x.mul(index))
        .rolling(window, min_periods=window)
        .sum()
    )
    offset = index - window + 1
    position_sum = (
        weighted.sub(total.mul(offset, axis=0))
        if isinstance(x, pd.DataFrame)
        else weighted.sub(total.mul(offset))
    )
    return total, position_sum


def ts_slope(x: Series, window: int) -> Series:
    """OLS slope against time over the window, in closed form."""
    if window < 2:
        return x * np.nan
    total, position_sum = _window_position_sums(x, window)
    sum_k = window * (window - 1) / 2.0
    sum_k2 = (window - 1) * window * (2 * window - 1) / 6.0
    denominator = window * sum_k2 - sum_k**2
    return (window * position_sum - sum_k * total) / denominator


def ts_decay_linear(x: Series, window: int) -> Series:
    """Weighted mean with linearly decaying weights, oldest 1 ... newest `window`."""
    total, position_sum = _window_position_sums(x, window)
    return (position_sum + total) / (window * (window + 1) / 2.0)


# --------------------------------------------------------------------------
# cross-sectional, within (date, sector)
# --------------------------------------------------------------------------


def _row_rank_pct(group: np.ndarray) -> np.ndarray:
    """Average-rank percentile within each row, NaN preserved.

    pandas' ranking is Cython and handles ties and missing values directly; scipy's
    `nan_policy="omit"` path costs several times more for the same result.
    """
    return pd.DataFrame(group).rank(axis=1, pct=True).to_numpy()


def _nan_mean(group):
    return np.nanmean(group, axis=1, keepdims=True)


def _nan_std(group):
    return np.nanstd(group, axis=1, keepdims=True, ddof=1)


def _by_sector(x: pd.DataFrame, ctx: Context, reduce_group) -> pd.DataFrame:
    """Apply a row-wise reduction independently within each (date, sector) group.

    Runs on raw arrays rather than masked DataFrames. Masking a frame per sector
    churns pandas' block manager badly enough that this function was 97% of total
    evaluation time when written that way, which the genetic algorithm could not afford.
    """
    values = x.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    with warnings.catch_warnings():
        # All-NaN rows are expected; the count guard discards them.
        warnings.simplefilter("ignore", RuntimeWarning)
        for mask in ctx.sector_mask_arrays:
            group = np.where(mask, values, np.nan)
            counts = np.count_nonzero(np.isfinite(group), axis=1)
            result = reduce_group(group)
            # A group too thin to rank carries no cross-sectional information.
            result = np.where((counts >= ctx.min_names_per_sector)[:, None], result, np.nan)
            np.copyto(out, result, where=mask & np.isfinite(result))
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def cs_rank(x, ctx: Context, **_):
    return _by_sector(x, ctx, _row_rank_pct)


def cs_demean(x, ctx: Context, **_):
    return _by_sector(x, ctx, lambda g: g - _nan_mean(g))


def cs_zscore(x, ctx: Context, **_):
    return _by_sector(x, ctx, lambda g: _nan_safe_div(g - _nan_mean(g), _nan_std(g)))


def cs_scale(x, ctx: Context, **_):
    return _by_sector(
        x, ctx, lambda g: _nan_safe_div(g, np.nansum(np.abs(g), axis=1, keepdims=True))
    )


def cs_winsorize(x, ctx: Context, max_std: int, **_):
    def clip(g):
        mean, std = _nan_mean(g), _nan_std(g)
        return np.clip(g, mean - max_std * std, mean + max_std * std)

    return _by_sector(x, ctx, clip)


def _nan_safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return np.where(np.isfinite(out), out, np.nan)


def normalize_sector_neutral(x: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """The alpha root contract: demean then L1-normalise within `(date, sector)`.

    Demeaning is what makes the signal sector-neutral — every group's exposure sums to
    zero on every date. The L1 scaling then gives each sector equal gross weight, so a
    sector is not represented in proportion to how dispersed it happens to be.
    """

    def reduce_group(g):
        centred = g - _nan_mean(g)
        return _nan_safe_div(centred, np.nansum(np.abs(centred), axis=1, keepdims=True))

    return _by_sector(x, ctx, reduce_group)


# --------------------------------------------------------------------------
# dispatch table
# --------------------------------------------------------------------------

IMPLEMENTATIONS: dict[str, Callable] = {
    # --- time series, unary -------------------------------------------------
    "ts_mean": lambda x, window, **_: _roll(x, window).mean(),
    "ts_std": lambda x, window, **_: _roll(x, window).std(),
    "ts_sum": lambda x, window, **_: _roll(x, window).sum(),
    "ts_min": lambda x, window, **_: _roll(x, window).min(),
    "ts_max": lambda x, window, **_: _roll(x, window).max(),
    "ts_median": lambda x, window, **_: _roll(x, window).median(),
    "ts_skew": lambda x, window, **_: _roll(x, window).skew(),
    "ts_kurt": lambda x, window, **_: _roll(x, window).kurt(),
    "ts_rank": lambda x, window, **_: _roll(x, window).rank(pct=True),
    "ts_product": lambda x, window, **_: _windowed_reduce(x, window, lambda v: np.prod(v, axis=-1)),
    "ts_argmax": lambda x, window, **_: _windowed_reduce(
        x, window, lambda v: (window - 1) - np.argmax(v, axis=-1)
    ),
    "ts_argmin": lambda x, window, **_: _windowed_reduce(
        x, window, lambda v: (window - 1) - np.argmin(v, axis=-1)
    ),
    "ts_slope": lambda x, window, **_: ts_slope(x, window),
    "ts_decay_linear": lambda x, window, **_: ts_decay_linear(x, window),
    "ts_zscore": lambda x, window, **_: _drop_inf(
        (x - _roll(x, window).mean()) / _roll(x, window).std()
    ),
    "ts_delay": lambda x, window, **_: x.shift(window),
    "ts_delta": lambda x, window, **_: x - x.shift(window),
    "ts_returns": lambda x, window, **_: _safe_div(x, x.shift(window)) - 1.0,
    # --- time series, binary ------------------------------------------------
    "ts_corr": lambda a, b, window, **_: _drop_inf(
        _roll(broadcast_pair(a, b)[0], window).corr(broadcast_pair(a, b)[1])
    ),
    "ts_cov": lambda a, b, window, **_: _roll(broadcast_pair(a, b)[0], window).cov(
        broadcast_pair(a, b)[1]
    ),
    # --- cross-sectional ----------------------------------------------------
    "cs_rank": cs_rank,
    "cs_zscore": cs_zscore,
    "cs_demean": cs_demean,
    "cs_scale": cs_scale,
    "cs_winsorize": cs_winsorize,
    # --- elementwise, unary -------------------------------------------------
    "abs": lambda x, **_: x.abs(),
    "neg": lambda x, **_: -x,
    "sign": lambda x, **_: np.sign(x),
    "sqrt": lambda x, **_: np.sqrt(x.where(x >= 0)),
    "log": lambda x, **_: np.log(x.where(x > 0)),
    "inverse": lambda x, **_: _safe_div(1.0, x),
    "tanh": lambda x, **_: np.tanh(x),
    "signed_power": lambda x, exponent, **_: np.sign(x) * x.abs() ** exponent,
    # --- elementwise, binary ------------------------------------------------
    "add": _binary(lambda a, b: a + b),
    "sub": _binary(lambda a, b: a - b),
    "mul": _binary(lambda a, b: a * b),
    "div": _binary(_safe_div),
    "maximum": _binary(lambda a, b: np.maximum(a, b)),
    "minimum": _binary(lambda a, b: np.minimum(a, b)),
    # --- comparison ---------------------------------------------------------
    "gt": _compare(lambda a, b: a > b),
    "lt": _compare(lambda a, b: a < b),
    "ge": _compare(lambda a, b: a >= b),
    "le": _compare(lambda a, b: a <= b),
    # --- logical ------------------------------------------------------------
    # Booleans are already 1.0/0.0/NaN, so these are arithmetic and NaN propagates.
    "and": _binary(lambda a, b: a * b),
    "or": _binary(lambda a, b: _keep_unknown(a + b > 0, a + b)),
    "not": lambda x, **_: 1.0 - x,
    # --- selection ----------------------------------------------------------
    "where": lambda cond, a, b, **_: _select(cond, a, b),
}
