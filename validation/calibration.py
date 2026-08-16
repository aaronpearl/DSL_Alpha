"""Where the acceptance thresholds come from.

`ICIR_SCREEN = 0.02` and `min_abs_icir = 0.03` were round numbers. Round numbers are not
neutral: they encode a belief about how large a chance result is, and that belief was
never checked against this data. A threshold set too low admits noise; set too high it
rejects everything, which is what the library's `0 of 300` looked like.

The honest version is to ask the data what a *worthless* alpha scores here, and put the
bar at the top of that distribution. Two nulls, because they answer different questions:

**Shuffled returns.** Keep the alpha, resample the forward-return panel in contiguous
blocks. The alignment between signal and return is destroyed while the serial structure of
returns — which overlapping 5-day labels induce, and which an i.i.d. shuffle would
wrongly discard — is preserved. This is the null of *no relationship*, holding the alpha's
own autocorrelation fixed.

**Random alphas.** Draw expressions from the generator and score them normally — the null
of *no skill in the search*. That one lives in `search/calibration.py`, because it needs
the generator and this layer may not import `search`.

Measured on this panel, the two agree on the middle of the distribution and disagree at
the tail: median |ICIR| 0.0287 against 0.0289, but p95 of 0.079 against 0.138. The
random-alpha tail is fatter because a drawn expression has real structure, and it is the
stricter and more relevant bar for a search that keeps the best of thousands of draws.

Thresholds calibrated here are recorded with the snapshot and the date they were computed
on, because a threshold without its provenance is another round number.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backtesting.metrics import ic_summary, rank_ic_within_sector
from backtesting.returns import forward_returns
from data.thresholds import Calibration
from dsl import Context

#: Contiguous block length for the return bootstrap, in sessions. Long enough to carry a
#: week of overlapping labels plus the momentum in daily returns.
DEFAULT_BLOCK = 20


def _icir(signal: pd.DataFrame, fwd: pd.DataFrame, sectors: pd.DataFrame, horizon: int) -> float:
    return float(ic_summary(rank_ic_within_sector(signal, fwd, sectors), horizon)["icir"])


def shuffled_return_null(
    signal: pd.DataFrame,
    ctx: Context,
    horizon: int = 5,
    n_iter: int = 200,
    block: int = DEFAULT_BLOCK,
    seed: int = 0,
) -> np.ndarray:
    """|ICIR| of one alpha against block-resampled forward returns.

    Resampling *rows* of the return panel breaks the date alignment the alpha depends on
    while leaving each date's cross-section intact, so the cross-sectional structure the
    IC is computed over is exactly the real one.
    """
    fwd = forward_returns(ctx.panels["close"], horizon)
    values = fwd.to_numpy(dtype=float)
    n = len(values)
    if n < block * 2:
        return np.array([])

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    out = np.empty(n_iter, dtype=float)

    for i in range(n_iter):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        index = (starts[:, None] + offsets).ravel()[:n]
        shuffled = pd.DataFrame(values[index], index=fwd.index, columns=fwd.columns)
        out[i] = abs(_icir(signal, shuffled, ctx.sectors, horizon))
    return out[np.isfinite(out)]


def calibrate(
    samples: np.ndarray,
    statistic: str,
    null: str,
    percentile: float = 95.0,
    **provenance: Any,
) -> Calibration:
    """Turn a null distribution into a recorded threshold."""
    if samples.size == 0:
        raise ValueError(f"no usable samples for {statistic} under {null}")
    return Calibration(
        statistic=statistic,
        percentile=percentile,
        value=float(np.percentile(samples, percentile)),
        n_samples=int(samples.size),
        null=null,
        quantiles={f"p{p}": float(np.percentile(samples, p)) for p in (50, 75, 90, 95, 99)},
        **provenance,
    )
