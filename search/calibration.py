"""What a candidate scores by being drawn rather than by being good.

The null a genetic search actually faces. It makes thousands of draws and keeps the best,
so the bar for "this is not simply a lucky draw" belongs at the top of the distribution of
*draws from this generator on this data* — not at the top of an i.i.d. noise distribution,
which is a much easier thing to beat.

Lives in `search/` rather than `validation/` because it needs the generator, and
`validation` may not import `search`.
"""

from __future__ import annotations

import numpy as np

from backtesting.metrics import ic_summary, rank_ic_within_sector
from backtesting.returns import forward_returns
from dsl import Context, evaluate_alpha

from .generate import random_alpha


def random_alpha_null(
    ctx: Context,
    horizon: int = 5,
    n_iter: int = 300,
    seed: int = 0,
    max_depth: int = 4,
) -> np.ndarray:
    """|ICIR| of expressions drawn from the generator, scored exactly as the search does."""
    fwd = forward_returns(ctx.panels["close"], horizon)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_iter):
        try:
            signal = evaluate_alpha(random_alpha(rng, max_depth=max_depth), ctx)
            value = abs(
                ic_summary(rank_ic_within_sector(signal, fwd, ctx.sectors), horizon)["icir"]
            )
        except Exception:  # noqa: BLE001 - an unevaluable draw is not evidence either way
            continue
        if np.isfinite(value):
            scores.append(value)
    return np.array(scores)
