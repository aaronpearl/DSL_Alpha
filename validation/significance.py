"""Is a signal's daily IC different from zero, and which of many signals' are?

Neighbouring days are not independent: an h-day label overlaps the next one, and a slow
signal bets on much the same names for weeks. A test that treats days as separate draws
calls about a third of slow, worthless signals real. The t-statistic here allows for that
dependence, and the bootstrap beside it resamples whole stretches of days instead of
assuming a distribution. False alarms at several speeds are measured in
`tests/evidence/test_false_alarms.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from scipy.stats import t as student

from backtesting.metrics import ic_lags, ic_tstat, newey_west_dof

#: Mean block lengths of the bootstrap, in sessions. The decision never reads these; an
#: interval that moves a lot between them says the dependence is longer than assumed.
BOOTSTRAP_BLOCKS = (10, 20, 60)
BOOTSTRAP_DRAWS = 2000
#: Share of the signals called real that may be false, on average.
FALSE_DISCOVERY_RATE = 0.10


@dataclass(frozen=True)
class Significance:
    """The evidence that a mean daily IC is not zero."""

    tstat: float
    #: Two-sided.
    p_value: float
    #: 95% interval for the mean IC, by mean block length.
    intervals: dict[int, tuple[float, float]] = field(default_factory=dict)


def significance(ic: pd.Series, horizon: int, seed: int = 0) -> Significance:
    tstat = ic_tstat(ic, horizon)
    return Significance(
        tstat=tstat,
        p_value=float(2.0 * student.sf(abs(tstat), newey_west_dof(ic.count(), ic_lags(horizon)))),
        intervals={block: stationary_bootstrap(ic, block, seed=seed) for block in BOOTSTRAP_BLOCKS},
    )


def stationary_bootstrap(
    ic: pd.Series, mean_block: int, draws: int = BOOTSTRAP_DRAWS, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean, from blocks of random length (Politis and Romano).

    Random lengths keep the resampled series stationary, which fixed blocks do not. The
    series is read as a circle so that the first and last days are drawn as often as the
    others.
    """
    values = ic.dropna().to_numpy(dtype=float)
    n = len(values)
    if n < 2 * mean_block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    begins = rng.random((draws, n)) < 1.0 / mean_block
    begins[:, 0] = True
    days = np.arange(n)
    begun = np.maximum.accumulate(np.where(begins, days, 0), axis=1)
    first = np.take_along_axis(rng.integers(0, n, (draws, n)), begun, axis=1)
    means = values[(first + days - begun) % n].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(low), float(high)


def discoveries(
    p_values: Sequence[float], rate: float = FALSE_DISCOVERY_RATE
) -> tuple[np.ndarray, np.ndarray]:
    """Which of a set of tests to call real: (Benjamini-Hochberg, Benjamini-Yekutieli).

    The first decides. It is right when tests are independent or move together, as signals
    built from the same prices do. The second holds under any dependence and is stricter.
    """
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    if not np.isfinite(p).all():
        raise ValueError("every signal in the set needs a p-value")
    return (
        false_discovery_control(p, method="bh") <= rate,
        false_discovery_control(p, method="by") <= rate,
    )
