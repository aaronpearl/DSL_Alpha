"""Forward returns, and the one-day gap that makes them tradeable.

This module is the leakage firewall. Forward returns are owned here and never appear
in the DSL's feature namespace, so no expression can reference its own target.

The timing contract (`docs/CONFORMANCE.md` M6): a signal is computed from data through the
close of day *t*, the position is entered at the close of *t+1*, and the return runs from there. So
the return aligned to a signal on date *t* over horizon *h* is::

    fwd_h[t] = close[t + 1 + h] / close[t + 1] - 1

The `+1` is the whole point. Without it the signal would be paired with a return that
begins at a close it was itself computed from — the single most expensive off-by-one in
quantitative research, because it inflates every downstream number silently and the
backtest still looks plausible.
"""

from __future__ import annotations

import pandas as pd

#: Sessions between observing the signal and being positioned. See `docs/CONFORMANCE.md` M6.
EXECUTION_GAP = 1


def forward_returns(close: pd.DataFrame, horizon: int, gap: int = EXECUTION_GAP) -> pd.DataFrame:
    """Return over `horizon` sessions, beginning `gap` sessions after the signal date.

    The result is indexed by *signal* date, so it lines up directly with an alpha.
    The final `gap + horizon` rows are NaN: those returns have not happened yet.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}")
    entry = close.shift(-gap)
    exit_ = close.shift(-(gap + horizon))
    return (exit_ / entry - 1.0).replace([float("inf"), float("-inf")], pd.NA).astype(float)


def align(signal: pd.DataFrame, fwd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict both frames to cells where each has a value."""
    both = signal.notna() & fwd.notna()
    return signal.where(both), fwd.where(both)


def alpha_returns(signal: pd.DataFrame, forward_1d: pd.DataFrame) -> pd.Series:
    """Daily return of the portfolio the alpha implies.

    The signal is already demeaned and L1-normalised within each sector by the root
    contract, so it *is* a set of long-short weights: they sum to zero per sector and
    have unit gross exposure. The portfolio return is therefore just the weighted sum,
    with no position-sizing assumptions smuggled in.

    `min_count=1` is the whole point of using this rather than reaching for
    `np.nansum`. On a date where the alpha covers nothing — a warm-up date, a date where
    every sector is too thin — nansum returns `0.0`, which `np.isfinite` happily accepts,
    and a fabricated zero return enters whatever consumes this as though it were real.
    Measured on a 252-day-window alpha, 42% of the series was fabricated that way.

    Lives here rather than in `validation/` because both the search and the validation
    layer need it, and `search` may not import `validation`.
    """
    both = signal.notna() & forward_1d.notna()
    return (signal.where(both) * forward_1d.where(both)).sum(axis=1, min_count=1).rename("alpha")
