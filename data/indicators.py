"""Technical indicators, precomputed as panel features.

Why these are features and not operators. Several of them — RSI, ATR, ADX, the whole
Wilder-smoothed family — are *recursive*: today's value depends on yesterday's value of
the indicator itself, not merely on yesterday's price. A genetic algorithm that mutates a
subtree would have to re-run that recursion from the start of history every time, which
is both slow and pointless, since the recursion has no free parameters worth evolving.
The composable, vectorisable transforms stay operators; the stateful ones are computed
once here.

**Cross-sectional adaptation matters more than the formulas.** An indicator's absolute
level is rarely the useful signal when ranking stocks against their sector peers. The
bounded oscillators — RSI, %K, Williams %R, MFI, %b, CMF — are already normalised to a
fixed range and compare across names directly. The unbounded ones would not: OBV is a
running total whose scale depends on a stock's share count, MACD and ATR scale with
price. Those are divided by price or by dollar volume here so that what reaches the DSL
is comparable across the cross-section. `cs_rank` on a raw OBV would rank market
capitalisation.

Everything is causal by construction: Wilder smoothing, EMAs and rolling windows all
reference only the current bar and prior state, and warm-up regions are left NaN rather
than seeded from a future value.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

#: Feature names produced here. Each must also be whitelisted in `dsl/registry.py`.
INDICATOR_FEATURES = (
    "rsi",
    "macd_norm",
    "bollinger_pct_b",
    "bollinger_width",
    "atr_norm",
    "stochastic_k",
    "cci",
    "williams_r",
    "adx",
    "mfi",
    "cmf",
    "ultimate_osc",
    "aroon_osc",
    "donchian_pos",
    "obv_norm",
    "trix",
)


def wilder(x: pd.DataFrame, period: int) -> pd.DataFrame:
    """Wilder's smoothing: alpha = 1/period, seeded with the first `period`-bar mean.

    The recursion inside RSI, ATR and ADX. The seeding is the fiddly part and matters:
    `ewm(adjust=False)` alone starts the recursion from the *first observation*, while
    the published formula starts it from the simple average of the first `period`
    values. The difference decays but is largest exactly where the indicator first
    becomes readable, and it is a fixed offset rather than noise.

    Each column is seeded independently at its own first valid bar, because names join
    the panel on different dates and a shared seed index would silently shift every
    later listing.
    """
    values = x.to_numpy(dtype=float)
    seeded = np.full(values.shape, np.nan)
    rolling_mean = x.rolling(period, min_periods=period).mean().to_numpy()

    for column in range(values.shape[1]):
        ready = np.flatnonzero(np.isfinite(rolling_mean[:, column]))
        if ready.size == 0:
            continue
        start = ready[0]
        seeded[start, column] = rolling_mean[start, column]
        seeded[start + 1 :, column] = values[start + 1 :, column]

    frame = pd.DataFrame(seeded, index=x.index, columns=x.columns)
    return frame.ewm(alpha=1.0 / period, adjust=False, ignore_na=True).mean()


def _true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Max of the three ranges, elementwise. Written with numpy to stay per-cell."""
    previous = close.shift(1)
    stacked = np.stack(
        [
            (high - low).to_numpy(),
            (high - previous).abs().to_numpy(),
            (low - previous).abs().to_numpy(),
        ]
    )
    with warnings.catch_warnings():
        # A bar with no data at all has no true range. Expected on any date before a
        # name lists, and it would otherwise warn once per column per call.
        warnings.simplefilter("ignore", RuntimeWarning)
        largest = np.nanmax(stacked, axis=0)
    return pd.DataFrame(largest, index=close.index, columns=close.columns)


def rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Wilder's RSI, bounded 0-100. Ranks across names without further normalisation."""
    delta = close.diff()
    gain = wilder(delta.clip(lower=0.0), period)
    loss = wilder((-delta).clip(lower=0.0), period)
    rs = gain / loss.where(loss > 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    # An unbroken run of gains gives zero average loss, which is RSI 100, not undefined.
    return out.where(loss > 0, 100.0).where(gain.notna())


def macd_normalised(close: pd.DataFrame, fast: int = 12, slow: int = 26) -> pd.DataFrame:
    """MACD line divided by price. Raw MACD scales with price and cannot be ranked."""
    ema = lambda n: close.ewm(span=n, adjust=True, min_periods=n).mean()  # noqa: E731
    return (ema(fast) - ema(slow)) / close.where(close > 0)


def bollinger(
    close: pd.DataFrame, period: int = 20, n_std: float = 2.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Position within the bands, and band width. Both already scale-free."""
    middle = close.rolling(period, min_periods=period).mean()
    sigma = close.rolling(period, min_periods=period).std(ddof=0)
    upper, lower = middle + n_std * sigma, middle - n_std * sigma
    span = (upper - lower).where(sigma > 0)
    return (close - lower) / span, span / middle.where(middle > 0)


def atr_normalised(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14
) -> pd.DataFrame:
    """Average true range as a fraction of price, so it compares across names."""
    return wilder(_true_range(high, low, close), period) / close.where(close > 0)


def stochastic_k(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14
) -> pd.DataFrame:
    """Where the close sits in its recent range, 0-100. Bounded."""
    highest = high.rolling(period, min_periods=period).max()
    lowest = low.rolling(period, min_periods=period).min()
    span = (highest - lowest).where(highest > lowest)
    return 100.0 * (close - lowest) / span


def cci(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 20
) -> pd.DataFrame:
    typical = (high + low + close) / 3.0
    mean = typical.rolling(period, min_periods=period).mean()
    deviation = (typical - mean).abs().rolling(period, min_periods=period).mean()
    return (typical - mean) / (0.015 * deviation.where(deviation > 0))


def williams_r(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14
) -> pd.DataFrame:
    """Stochastic %K shifted to -100..0. Bounded."""
    return stochastic_k(high, low, close, period) - 100.0


def adx(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14
) -> pd.DataFrame:
    """Trend strength regardless of direction, 0-100. Needs ~150 bars to settle."""
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)

    atr = wilder(_true_range(high, low, close), period)
    plus_di = 100.0 * wilder(plus_dm, period) / atr.where(atr > 0)
    minus_di = 100.0 * wilder(minus_dm, period) / atr.where(atr > 0)

    total = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / total.where(total > 0)
    return wilder(dx, period)


def mfi(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    period: int = 14,
) -> pd.DataFrame:
    """Volume-weighted RSI, bounded 0-100."""
    typical = (high + low + close) / 3.0
    flow = typical * volume
    rising = typical.diff() > 0
    positive = flow.where(rising, 0.0).rolling(period, min_periods=period).sum()
    negative = flow.where(~rising, 0.0).rolling(period, min_periods=period).sum()
    ratio = positive / negative.where(negative > 0)
    return (100.0 - 100.0 / (1.0 + ratio)).where(negative > 0, 100.0).where(positive.notna())


def cmf(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """Chaikin money flow, bounded -1..1."""
    span = (high - low).where(high > low)
    multiplier = ((close - low) - (high - close)) / span
    volume_sum = volume.rolling(period, min_periods=period).sum()
    return (multiplier * volume).rolling(period, min_periods=period).sum() / volume_sum.where(
        volume_sum > 0
    )


def ultimate_oscillator(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Three horizons blended, bounded 0-100. Less prone to single-period whipsaw."""
    previous = close.shift(1)
    lowest = pd.DataFrame(
        np.minimum(low.to_numpy(), previous.to_numpy()), index=low.index, columns=low.columns
    )
    highest = pd.DataFrame(
        np.maximum(high.to_numpy(), previous.to_numpy()), index=high.index, columns=high.columns
    )
    buying = close - lowest
    tr = highest - lowest

    def average(period: int) -> pd.DataFrame:
        denominator = tr.rolling(period, min_periods=period).sum()
        return buying.rolling(period, min_periods=period).sum() / denominator.where(denominator > 0)

    return 100.0 * (4 * average(7) + 2 * average(14) + average(28)) / 7.0


def aroon_oscillator(high: pd.DataFrame, low: pd.DataFrame, period: int = 25) -> pd.DataFrame:
    """How recently the window's high came relative to its low, -100..100."""
    since_high = high.rolling(period + 1, min_periods=period + 1).apply(
        lambda v: float(len(v) - 1 - np.argmax(v)), raw=True
    )
    since_low = low.rolling(period + 1, min_periods=period + 1).apply(
        lambda v: float(len(v) - 1 - np.argmin(v)), raw=True
    )
    return 100.0 * (since_low - since_high) / period


def donchian_position(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 20
) -> pd.DataFrame:
    """Where price sits in its N-day channel, 0-1. Bounded."""
    upper = high.rolling(period, min_periods=period).max()
    lower = low.rolling(period, min_periods=period).min()
    span = (upper - lower).where(upper > lower)
    return (close - lower) / span


def obv_normalised(close: pd.DataFrame, volume: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """On-balance volume, differenced and scaled by turnover.

    Raw OBV is a running total whose level depends on a stock's share count and how long
    it has been listed, so ranking it across names would rank size. What carries
    information is the recent change relative to the volume that produced it.
    """
    direction = pd.DataFrame(
        np.sign(close.diff().to_numpy(dtype=float)), index=close.index, columns=close.columns
    )
    obv = (direction * volume).fillna(0.0).cumsum()
    turnover = volume.rolling(period, min_periods=period).sum()
    return obv.diff(period) / turnover.where(turnover > 0)


def trix(close: pd.DataFrame, period: int = 15) -> pd.DataFrame:
    """Rate of change of a triple-smoothed price. Already scale-free."""
    ema = close
    for _ in range(3):
        ema = ema.ewm(span=period, adjust=True, min_periods=period).mean()
    return ema.pct_change()


def compute(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Every indicator, from a set of adjusted OHLCV panels."""
    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(panels):
        return {}

    high, low, close, volume = (panels[k] for k in ("high", "low", "close", "volume"))
    pct_b, width = bollinger(close)

    out = {
        "rsi": rsi(close),
        "macd_norm": macd_normalised(close),
        "bollinger_pct_b": pct_b,
        "bollinger_width": width,
        "atr_norm": atr_normalised(high, low, close),
        "stochastic_k": stochastic_k(high, low, close),
        "cci": cci(high, low, close),
        "williams_r": williams_r(high, low, close),
        "adx": adx(high, low, close),
        "mfi": mfi(high, low, close, volume),
        "cmf": cmf(high, low, close, volume),
        "ultimate_osc": ultimate_oscillator(high, low, close),
        "aroon_osc": aroon_oscillator(high, low),
        "donchian_pos": donchian_position(high, low, close),
        "obv_norm": obv_normalised(close, volume),
        "trix": trix(close),
    }
    return {name: frame.replace([np.inf, -np.inf], np.nan) for name, frame in out.items()}
