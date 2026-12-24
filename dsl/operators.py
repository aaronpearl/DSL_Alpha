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
from typing import Any, cast

import numpy as np
import pandas as pd

from .context import Context

Series = pd.DataFrame | pd.Series


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _roll(x: Series, window: int) -> Any:
    return x.rolling(window, min_periods=window)


def _safe_div(a: Any, b: Any) -> Any:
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


def _drop_inf(x: Any) -> Any:
    if isinstance(x, pd.DataFrame | pd.Series):
        return x.replace([np.inf, -np.inf], np.nan)
    return np.nan if np.isinf(x) else x


def broadcast_pair(a: Any, b: Any) -> tuple[Any, Any]:
    """Align a panel with a market series or scalar so pandas cannot mis-reindex."""
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.Series):
        b = pd.DataFrame({c: b for c in a.columns}, index=a.index)
    elif isinstance(b, pd.DataFrame) and isinstance(a, pd.Series):
        a = pd.DataFrame({c: a for c in b.columns}, index=b.index)
    return a, b


def _binary(fn: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    def apply(a: Any, b: Any, **_: Any) -> Any:
        a, b = broadcast_pair(a, b)
        return fn(a, b)

    return apply


def _valid(x: Any) -> pd.DataFrame | pd.Series | None:
    """Where `x` is known. `None` means "scalar, always known" — Const rejects NaN."""
    if isinstance(x, pd.DataFrame | pd.Series):
        return x.notna()
    return None


def _keep_unknown(result: Any, source: Any) -> Any:
    """Re-impose NaN wherever `source` was unknown, and carry booleans as floats.

    Comparing against an unknown must yield an unknown, not False — otherwise a
    missing price silently becomes a tradeable signal.
    """
    mask = _valid(source)
    out = result.astype(float)
    return out if mask is None else out.where(mask)


def _compare(op: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    def apply(a: Any, b: Any, **_: Any) -> Any:
        a, b = broadcast_pair(a, b)
        va, vb = _valid(a), _valid(b)
        mask = va if vb is None else vb if va is None else (va & vb)
        out = op(a, b).astype(float)
        return out if mask is None else out.where(mask)

    return apply


def _as_frame_like(value: Any, reference: Any) -> Any:
    """Promote a scalar to the shape of `reference`."""
    if isinstance(value, pd.DataFrame | pd.Series):
        return value
    return reference * 0.0 + float(value)


def _select(cond: Any, a: Any, b: Any) -> Any:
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
        series = cast(pd.Series, like)
        return pd.Series(values[:, 0], index=series.index, name=series.name)
    frame = cast(pd.DataFrame, like)
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _windowed_reduce(x: Series, window: int, reduce: Callable[[np.ndarray], np.ndarray]) -> Series:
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


def _nan_mean(group: np.ndarray) -> np.ndarray:
    return np.nanmean(group, axis=1, keepdims=True)


def _nan_std(group: np.ndarray) -> np.ndarray:
    return np.nanstd(group, axis=1, keepdims=True, ddof=1)


def _by_sector(
    x: pd.DataFrame, ctx: Context, reduce_group: Callable[[np.ndarray], np.ndarray]
) -> pd.DataFrame:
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


def cs_rank(x: pd.DataFrame, ctx: Context, **_: Any) -> pd.DataFrame:
    return _by_sector(x, ctx, _row_rank_pct)


def cs_demean(x: pd.DataFrame, ctx: Context, **_: Any) -> pd.DataFrame:
    return _by_sector(x, ctx, lambda g: g - _nan_mean(g))


def cs_zscore(x: pd.DataFrame, ctx: Context, **_: Any) -> pd.DataFrame:
    return _by_sector(x, ctx, lambda g: _nan_safe_div(g - _nan_mean(g), _nan_std(g)))


def cs_scale(x: pd.DataFrame, ctx: Context, **_: Any) -> pd.DataFrame:
    return _by_sector(
        x, ctx, lambda g: _nan_safe_div(g, np.nansum(np.abs(g), axis=1, keepdims=True))
    )


def cs_winsorize(x: pd.DataFrame, ctx: Context, max_std: int, **_: Any) -> pd.DataFrame:
    def clip(g: np.ndarray) -> np.ndarray:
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

    def reduce_group(g: np.ndarray) -> np.ndarray:
        centred = g - _nan_mean(g)
        return _nan_safe_div(centred, np.nansum(np.abs(centred), axis=1, keepdims=True))

    return _by_sector(x, ctx, reduce_group)


# --------------------------------------------------------------------------
# dispatch table
# --------------------------------------------------------------------------


def ts_ewma(x: Series, window: int) -> Series:
    """Exponentially weighted mean, span = `window`, alpha = 2/(window+1).

    `adjust=True` computes a properly normalised weighted average of everything seen so
    far rather than seeding the recursion with an arbitrary first value, so there is no
    seed bias to decay away. `min_periods` blanks the warm-up: without it the first bar
    would be reported as its own mean, which is a real number computed from one
    observation and reads as signal.
    """
    return x.ewm(span=window, adjust=True, min_periods=window).mean()


def ts_dema(x: Series, window: int) -> Series:
    """Double EMA: 2*EMA - EMA(EMA). Same smoothing, roughly half the lag."""
    first = ts_ewma(x, window)
    return 2.0 * first - ts_ewma(first, window)


def ts_tema(x: Series, window: int) -> Series:
    """Triple EMA: 3*E1 - 3*E2 + E3. Less lag again, more overshoot."""
    e1 = ts_ewma(x, window)
    e2 = ts_ewma(e1, window)
    return 3.0 * e1 - 3.0 * e2 + ts_ewma(e2, window)


def ts_hull(x: Series, window: int) -> Series:
    """Hull moving average, built from the linear-weighted mean already in the DSL.

    HMA(n) = WMA(2*WMA(n/2) - WMA(n), sqrt(n)). `ts_decay_linear` *is* the weighted
    moving average, which is why no separate WMA operator is needed.
    """
    half = max(2, int(round(window / 2)))
    root = max(2, int(round(np.sqrt(window))))
    raw = 2.0 * ts_decay_linear(x, half) - ts_decay_linear(x, window)
    return ts_decay_linear(raw, root)


def ts_resid(x: Series, y: Series, window: int) -> Series:
    """Residual of a rolling ordinary least squares of x on y.

    Computed from rolling moments rather than by fitting per window: beta is
    cov(x,y)/var(y) and the intercept follows, so the whole thing is four rolling means
    and no Python loop. A zero-variance window leaves the residual undefined rather than
    dividing by it.
    """
    a, b = broadcast_pair(x, y)
    var = _roll(b, window).var()
    beta = _drop_inf(_roll(a, window).cov(b) / var.where(var > 0))
    intercept = _roll(a, window).mean() - beta * _roll(b, window).mean()
    return a - (intercept + beta * b)


#: Bins used to quantise a window before measuring its entropy. Few enough that each
#: bin is populated at short windows, many enough to distinguish shapes.
ENTROPY_BINS = 5


def _window_entropy(values: np.ndarray) -> np.ndarray:
    """Shannon entropy of each window, in nats, after quantising to ENTROPY_BINS."""
    lo = np.nanmin(values, axis=-1, keepdims=True)
    hi = np.nanmax(values, axis=-1, keepdims=True)
    # A window with no spread puts every observation in one bin, which is entropy zero.
    # Treating it as undefined would report the most orderly case as missing.
    span = np.where(hi > lo, hi - lo, 1.0)
    scaled = (values - lo) / span
    # The maximum lands exactly on the upper edge; fold it into the last bin.
    binned = np.clip((scaled * ENTROPY_BINS).astype(float), 0, ENTROPY_BINS - 1e-9)
    binned = np.where(np.isfinite(scaled), np.floor(binned), np.nan)

    out = np.zeros(values.shape[:-1])
    total = np.count_nonzero(np.isfinite(binned), axis=-1)
    for b in range(ENTROPY_BINS):
        count = np.count_nonzero(binned == b, axis=-1)
        share = np.where(total > 0, count / np.maximum(total, 1), 0.0)
        out -= np.where(share > 0, share * np.log(np.where(share > 0, share, 1.0)), 0.0)
    return np.where(total > 0, out, np.nan)


def ts_entropy(x: Series, window: int) -> Series:
    return _windowed_reduce(x, window, _window_entropy)


def hump(x: pd.DataFrame, ctx: Context, min_move: int, **_: Any) -> pd.DataFrame:
    """Carry yesterday's value forward unless the signal moved unusually far today.

    The threshold is `min_move` multiples of *today's typical move* — the cross-sectional
    mean absolute change across names on that date. Measuring against the typical move
    rather than the typical level is what makes the operator usable anywhere in a tree:
    a percentage of the level is meaningless for a rank in [0, 1], where a 4% band held
    back exactly nothing, while "moved more than twice as much as the average name"
    means the same thing whatever reaches it.

    That scale compares today against yesterday and nothing later, so it stays causal —
    which the operator-wide property test enforces.

    Sequential by nature: today's output depends on today's *output*, not merely on
    today's input. It is the one operator that cannot be a vectorised expression.
    """
    values = x.to_numpy(dtype=float)
    with warnings.catch_warnings():
        # A date where nothing moved, or nothing is defined, has no scale; the guard in
        # the loop turns that into holding nothing.
        warnings.simplefilter("ignore", RuntimeWarning)
        moves = np.abs(np.diff(values, axis=0, prepend=np.nan))
        # The average name is one that may be ranked, today and yesterday.
        eligible = ctx.sectors.notna().to_numpy()
        moves[1:][~(eligible[1:] & eligible[:-1])] = np.nan
        scale = np.nanmean(moves, axis=1) * float(min_move)
    out = np.full(values.shape, np.nan)
    previous = np.full(values.shape[1], np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        limit = scale[i] if np.isfinite(scale[i]) else 0.0
        present = np.isfinite(row)
        # Hold only where there is something to hold and the move was small. A name with
        # no data today is not tradeable today, so it must not inherit yesterday's
        # signal — holding through NaN would resurrect delisted names indefinitely.
        held = present & np.isfinite(previous) & (np.abs(row - previous) <= limit)
        previous = np.where(present & ~held, row, previous)
        out[i] = np.where(present, previous, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def trade_when(cond: Any, alpha: Any, exit_cond: Any, **_: Any) -> pd.DataFrame:
    """Hold `alpha` from an entry until an exit closes it.

    A regime gate with memory. `where` re-decides every day and so churns the book on
    every flicker of the condition; this holds the position until told to leave.

    The state machine, per name, evaluated in this order:

    1. if `exit_cond`, the position closes and stays closed;
    2. else if `cond` and `alpha` is present, a new position opens holding that day's
       `alpha`;
    3. else the previous state persists.

    **Exit wins a tie.** On a day where entry and exit are both true the position closes,
    which is the safer reading of an ambiguous signal.

    The previous implementation formed entries, forward-filled, then blanked exit days —
    but the fill had already crossed the exit, so the pre-exit position reappeared the
    day after *every* exit and persisted to the end of the sample. `exit_cond` was a
    one-day mask rather than an exit. `tests/test_trade_when.py` pins all eight cases.

    Vectorised rather than looped: carry the row index of the most recent entry and of
    the most recent exit, and hold only where the entry is the more recent of the two.
    A running maximum gives both in one pass, so this stays O(dates x names).
    """
    frame = _as_frame_like(alpha, alpha)
    values = frame.to_numpy(dtype=float)
    rows = np.arange(values.shape[0], dtype=np.int64)[:, None]

    def flags(value: Any) -> np.ndarray:
        """The condition as a boolean array shaped like the alpha panel.

        A market-wide condition arrives as a one-dimensional Series and has to be
        broadcast across names. The previous implementation got this free from
        `DataFrame.where`; doing the state machine in numpy means doing it explicitly,
        and omitting it raises on any market-series condition — which is most of them,
        since a regime gate is usually a statement about VIX.
        """
        flag = (_as_frame_like(value, frame) > 0).to_numpy()
        if flag.ndim == 1:
            flag = np.repeat(flag[:, None], values.shape[1], axis=1)
        return flag

    leaving_flags = flags(exit_cond)
    # An entry with no alpha to hold establishes nothing; the prior state continues.
    opens = flags(cond) & ~leaving_flags & np.isfinite(values)
    closes = leaving_flags

    last_open = np.maximum.accumulate(np.where(opens, rows, -1), axis=0)
    last_close = np.maximum.accumulate(np.where(closes, rows, -1), axis=0)

    held = np.take_along_axis(values, np.maximum(last_open, 0), axis=0)
    return pd.DataFrame(
        np.where(last_open > last_close, held, np.nan),
        index=frame.index,
        columns=frame.columns,
    )


def vector_neut(x: pd.DataFrame, v: pd.DataFrame, ctx: Context, **_: Any) -> pd.DataFrame:
    """Project x off v within each (date, sector) group.

    `cs_demean` removes a categorical exposure; a continuous one — beta, size, a
    volatility loading — needs the projection instead, and no combination of the
    categorical operators reproduces it.
    """
    a, b = broadcast_pair(x, v)
    xv = a.to_numpy(dtype=float)
    vv = b.to_numpy(dtype=float)
    out = np.full(xv.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for mask in ctx.sector_mask_arrays:
            gx = np.where(mask, xv, np.nan)
            gv = np.where(mask, vv, np.nan)
            counts = np.count_nonzero(np.isfinite(gx) & np.isfinite(gv), axis=1)
            dot = np.nansum(gx * gv, axis=1)
            norm = np.nansum(gv * gv, axis=1)
            coefficient = np.where(norm > 0, dot / np.where(norm > 0, norm, 1.0), np.nan)
            result = gx - coefficient[:, None] * gv
            result = np.where((counts >= ctx.min_names_per_sector)[:, None], result, np.nan)
            np.copyto(out, result, where=mask & np.isfinite(result))
    return pd.DataFrame(out, index=a.index, columns=a.columns)


IMPLEMENTATIONS: dict[str, Callable[..., Any]] = {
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
    "xor": _binary(lambda a, b: _keep_unknown((a + b) == 1, a + b)),
    # --- selection ----------------------------------------------------------
    "where": lambda cond, a, b, **_: _select(cond, a, b),
    "trade_when": trade_when,
    # --- exponential smoothing ----------------------------------------------
    "ts_ewma": lambda x, window, **_: ts_ewma(x, window),
    "ts_dema": lambda x, window, **_: ts_dema(x, window),
    "ts_tema": lambda x, window, **_: ts_tema(x, window),
    "ts_hull": lambda x, window, **_: ts_hull(x, window),
    # --- residualisation and shape ------------------------------------------
    "ts_resid": lambda a, b, window, **_: ts_resid(a, b, window),
    "ts_entropy": lambda x, window, **_: ts_entropy(x, window),
    "hump": hump,
    "vector_neut": vector_neut,
}
