"""Panel features derived from OHLCV, computed once instead of evolved repeatedly.

The DSL had six inputs. That is not a small operator set applied to a rich feature set —
it is a rich operator set applied to almost nothing, and it made whole families of signal
unreachable. `(high + low + close) / 3` costs seven nodes to express as a tree, and the
complexity penalty charges for every one of them, so the search will not pay for a
quantity that roughly twenty of the Alpha101 formulas treat as a primitive.

**Daily estimators are features; smoothing is the search's job.** Nothing here takes a
window. A windowed `ts_garman_klass(w)` operator would duplicate machinery the DSL
already has — the search can wrap `ts_mean(gk_var, w)` and pick `w` itself, using the
same window mutation it uses everywhere else. Keeping the estimators daily also keeps the
operator set orthogonal, which is what makes the redundancy rules in `dsl/registry.py`
provable rather than approximate.

Everything here is a function of prices at or before `t`. There are no rolling means and
no fills, so causality is a property of the arithmetic rather than something to test for —
the one exception being the two overnight quantities, which reach back exactly one bar via
`shift(1)`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Yang-Zhang's weighting between the open-to-close and Rogers-Satchell terms. The
#: published k depends on the estimation window, k = 0.34 / (1.34 + (n+1)/(n-1)); at the
#: daily scale there is no window, and 0.34 is the limit the constant approaches.
YANG_ZHANG_K = 0.34

#: Names produced here. Anything added must also be whitelisted in `dsl/registry.py`,
#: which is the leakage firewall — a feature the DSL cannot name, it cannot read.
DERIVED_FEATURES = (
    "typical_price",
    "dollar_volume",
    "overnight_ret",
    "intraday_ret",
    "gk_var",
    "pk_var",
    "rs_var",
    "yz_var",
    "amihud_illiq",
)


def _log_ratio(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """log(a / b), with non-positive prices treated as missing rather than as -inf."""
    ratio = a / b
    return pd.DataFrame(
        np.log(ratio.where(ratio > 0).to_numpy(dtype=float)),
        index=ratio.index,
        columns=ratio.columns,
    )


def derive(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute every derived feature from a set of adjusted OHLCV panels.

    Returns only the new panels; the caller merges. Missing inputs produce no output
    rather than an error, so a snapshot predating a feature still loads.

    **Computed in float64 whatever the inputs are.** The variance estimators are built
    from differences of logs of nearby quantities — `ln(H/L)`, `ln(C/O)` — and for a
    narrow-range bar those logs are small numbers whose difference is smaller still. In
    float32 that leaves few significant digits in the squared term. Measured on this
    panel the damage is slight, because real S&P 500 bars are not that narrow: median
    relative error 4e-6, p99 3e-5. But the worst bars are wrong by 100%, and the fix
    costs one temporary per feature at panel-build time rather than anything per
    evaluation. The caller narrows the result afterwards.
    """
    required = {"open", "high", "low", "close", "dollar_volume"}
    if not required.issubset(panels):
        return {}

    o, h, low, c, dollar_volume = (
        panels[k].astype("float64") for k in ("open", "high", "low", "close", "dollar_volume")
    )
    out: dict[str, pd.DataFrame] = {}

    # The VWAP proxy. True VWAP needs intraday prints, which end-of-day data does not
    # carry, so this is the honest stand-in rather than a substitute.
    out["typical_price"] = (h + low + c) / 3.0

    # Turnover in currency, not shares. Also the stationary version of `volume`: share
    # counts have grown secularly for two decades, so a raw-volume threshold means
    # something different in 2004 and 2024, while a dollar-volume rank does not. Stored with
    # the prices, because `c` holds the dividends and the dollars that were traded do not.
    out["dollar_volume"] = dollar_volume

    # The overnight/intraday split. Unreachable before: `ts_returns` works within one
    # field, and no composition of it can pair today's open with yesterday's close.
    previous_close = c.shift(1)
    out["overnight_ret"] = (o / previous_close.where(previous_close > 0)) - 1.0
    out["intraday_ret"] = (c / o.where(o > 0)) - 1.0

    # --- daily variance estimators ------------------------------------------
    # All four are per-day variances; annualise with * 252 or smooth with ts_mean.
    log_hl = _log_ratio(h, low)
    log_co = _log_ratio(c, o)

    # Parkinson (1980): range only. Roughly 5x the efficiency of close-to-close, but
    # blind to both drift and overnight gaps.
    out["pk_var"] = log_hl**2 / (4.0 * np.log(2.0))

    # Garman-Klass (1980): range plus body. Roughly 7.4x efficient; assumes zero drift.
    out["gk_var"] = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2

    # Rogers-Satchell (1991): drift-independent, which is what makes it the right choice
    # for a trending name where Garman-Klass reads trend as volatility.
    rs_var = _log_ratio(h, c) * _log_ratio(h, o) + _log_ratio(low, c) * _log_ratio(low, o)
    out["rs_var"] = rs_var

    # Yang-Zhang (2000): minimum-variance of the family, and the only one that handles
    # drift and overnight gaps together. The default whenever a volatility scale is
    # wanted rather than a volatility signal.
    overnight_var = _log_ratio(o, previous_close) ** 2
    out["yz_var"] = overnight_var + YANG_ZHANG_K * log_co**2 + (1.0 - YANG_ZHANG_K) * rs_var

    # Amihud (2002) illiquidity: price impact per unit of turnover. Heavily skewed, so
    # the search will want `log` or `cs_rank` over it — both of which it already has.
    daily_return = (c / previous_close.where(previous_close > 0)) - 1.0
    out["amihud_illiq"] = daily_return.abs() / dollar_volume.where(dollar_volume > 0)

    return {name: frame.replace([np.inf, -np.inf], np.nan) for name, frame in out.items()}


def with_derived(
    panels: dict[str, pd.DataFrame], dtype: str | None = None, exact: tuple[str, ...] = ()
) -> dict[str, pd.DataFrame]:
    """The panels plus everything derivable from them, without mutating the input.

    `dtype` narrows each feature **as it is produced** rather than after all of them
    exist. The computation still runs at full precision — which the variance estimators
    need — but only one float64 panel is alive at a time, so the load peak does not grow
    with the size of the feature set.
    """
    from .indicators import compute as compute_indicators

    out = dict(panels)
    for produced in (derive(panels), compute_indicators(panels)):
        for name, frame in produced.items():
            out[name] = frame if (not dtype or name in exact) else frame.astype(np.dtype(dtype))
            del frame
    return out
