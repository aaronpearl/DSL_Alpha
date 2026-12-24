"""Point-in-time price adjustment and staleness detection.

Vendor `adjClose` is back-adjusted: the value it reports for 2010 depends on splits and
dividends that happened in 2020. Any operator over price *levels* built on it is
therefore not point-in-time. The rule in `docs/spec/data.md` is that adjustment factors are derived
from raw prices plus the actions dated on or before each bar, and that is what happens
here.

The construction is a forward total-return index. Each day's return uses only that
day's action and the previous close::

    R[t]   = ((close[t] + divCash[t]) * splitFactor[t]) / close[t-1] - 1
    TRI[t] = TRI[t-1] * (1 + R[t])

A no-action day reduces to the plain close-to-close return; a dividend day adds the
cash back; a 2:1 split has `splitFactor == 2` against a halved close and so leaves the
return near zero. Because every term is known at *t*, the whole series is causal, and
unlike a back-adjusted series it never changes when a future action lands.

Open, high and low are scaled by the same per-day factor, so intraday ratios such as
`(close - open) / (high - low)` stay exact while remaining comparable across time.
Volume is divided by the cumulative split factor, expressing it throughout in the share
basis at the start of history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: A price repeated for this many consecutive sessions is not a traded price.
STALE_RUN_DAYS = 5


def total_return_index(raw: pd.DataFrame) -> pd.Series:
    """Causal, dividend- and split-adjusted price series for one symbol."""
    close = pd.to_numeric(raw["close"], errors="coerce")
    div = pd.to_numeric(raw["divCash"], errors="coerce").fillna(0.0)
    split = pd.to_numeric(raw["splitFactor"], errors="coerce").fillna(1.0).replace(0.0, 1.0)

    prev = close.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = ((close + div) * split) / prev - 1.0
    ret = ret.replace([np.inf, -np.inf], np.nan)

    tri = (1.0 + ret.fillna(0.0)).cumprod()
    first = close.dropna()
    if first.empty:
        return pd.Series(np.nan, index=raw.index)
    return tri * float(first.iloc[0])


def adjust_symbol(raw: pd.DataFrame) -> pd.DataFrame:
    """Return point-in-time adjusted OHLCV for one symbol, and the dollars really traded.

    Adjusted close times adjusted volume is not those dollars: every dividend since the first
    session is still in the adjusted price.
    """
    if raw.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "dollar_volume"])

    close = pd.to_numeric(raw["close"], errors="coerce")
    tri = total_return_index(raw)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = (tri / close).replace([np.inf, -np.inf], np.nan)

    split = pd.to_numeric(raw["splitFactor"], errors="coerce").fillna(1.0).replace(0.0, 1.0)
    cumulative_split = split.cumprod()

    out = pd.DataFrame(index=raw.index)
    for field in ("open", "high", "low"):
        out[field] = pd.to_numeric(raw[field], errors="coerce") * factor
    out["close"] = tri
    volume = pd.to_numeric(raw["volume"], errors="coerce")
    out["volume"] = volume / cumulative_split
    out["dollar_volume"] = close * volume
    return out


def stale_mask(raw: pd.DataFrame, stale_run: int = STALE_RUN_DAYS) -> pd.Series:
    """True where the symbol is not really trading on that date.

    Tiingo carries the last close forward indefinitely once a name stops trading — SVB
    is frozen at 106.04 from March 2023 through 2026 — so a zombie never leaves the
    universe and shows exactly zero return and zero volatility every day. A
    mean-reversion or low-volatility alpha would load on that and book the result as
    profit, which is why this is universe construction rather than a data nicety.

    Two signatures are caught: no volume at all, and a close repeated for `stale_run`
    consecutive sessions, which survives the trickle of odd lots that sometimes follows
    a halt.
    """
    if raw.empty:
        return pd.Series(dtype=bool)

    close = pd.to_numeric(raw["close"], errors="coerce")
    volume = pd.to_numeric(raw["volume"], errors="coerce")

    no_volume = volume.fillna(0.0) <= 0
    unchanged = close.eq(close.shift(1)) & close.notna()
    # Length of the current run of unchanged closes, counted causally.
    run = unchanged.astype(int).groupby((~unchanged).cumsum()).cumsum()
    frozen = run >= (stale_run - 1)
    return (no_volume | frozen).fillna(True)
