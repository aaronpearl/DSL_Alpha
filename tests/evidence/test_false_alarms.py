"""How often a worthless signal is called real, and how often a real one is found.

Simulated panels of 1,100 sessions, 200 names in 10 sectors, scored on overlapping 5-day
returns. A worthless signal is unrelated to every return; what varies is how slowly it
changes, because slow signals are the ones a careless test calls real.
"""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.signal import lfilter
from scipy.stats import norm

from backtesting.metrics import ic_tstat, rank_ic_within_sector
from backtesting.returns import forward_returns
from validation.significance import discoveries, significance, stationary_bootstrap

T, N, SECTORS = 1100, 200, 10
DATES = pd.bdate_range("2004-01-01", periods=T)
SECTOR_PANEL = pd.DataFrame([[f"S{i % SECTORS}" for i in range(N)]] * T, index=DATES)


def daily_ic(seed, persistence, edge=0.0):
    """Daily within-sector IC of one simulated signal; `edge` is its daily return in vols."""
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(T, N)) * np.sqrt(1.0 - persistence**2)
    shocks[0] = rng.normal(size=N)
    signal = lfilter([1.0], [1.0, -persistence], shocks, axis=0)
    moves = rng.normal(size=(T, N))
    moves[2:] += edge * signal[:-2]  # traded at close t+1, first paid on t+2
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(0.015 * moves, axis=0)), index=DATES)
    return rank_ic_within_sector(
        pd.DataFrame(signal, index=DATES), forward_returns(close, 5), SECTOR_PANEL
    )


def share_called_real(persistence, edge, runs):
    p = [significance(daily_ic(seed, persistence, edge), 5).p_value for seed in range(runs)]
    return float(np.mean(np.array(p) < 0.05))


def test_a_slow_worthless_signal_is_seldom_called_real():
    """The quick version. Shuffling days calls about a third of these real."""
    share = share_called_real(0.98, 0.0, runs=60)
    print(f"false alarms at persistence 0.98: {share:.1%} of 60")
    assert share <= 0.12


@pytest.mark.slow
@pytest.mark.parametrize("persistence", [0.0, 0.5, 0.9, 0.98, 0.998])
def test_false_alarms_are_near_five_percent(persistence):
    share = share_called_real(persistence, 0.0, runs=400)
    print(f"\nfalse alarms at persistence {persistence}: {share:.1%} of 400")
    if persistence <= 0.98:  # slower than this is reported, not promised
        assert 0.02 <= share <= 0.09


@pytest.mark.slow
@pytest.mark.parametrize("persistence", [0.9, 0.98, 0.998, 0.9998])
def test_a_real_edge_is_found(persistence):
    share = share_called_real(persistence, 0.01, runs=100)
    ic = np.mean([daily_ic(seed, persistence, 0.01).mean() for seed in range(20)])
    print(f"\nfound at persistence {persistence}: {share:.0%} of 100, mean IC {ic:.4f}")
    assert share >= 0.85


@pytest.mark.parametrize(("horizon", "lags"), [(1, 20), (5, 20), (30, 30)])
def test_the_t_statistic_looks_twenty_days_back(horizon, lags):
    """Fewer lags pass every simulation above at these speeds, and miss slower dependence."""
    ic = daily_ic(1, 0.98).dropna()
    model = sm.OLS(ic.to_numpy(), np.ones(len(ic)))
    expected = model.fit(cov_type="HAC", cov_kwds={"maxlags": lags}).tvalues[0]
    assert ic_tstat(ic, horizon) == pytest.approx(expected, rel=1e-9)


def test_a_short_history_does_not_pass_more_often(monkeypatch):
    """A year of days gives the spread itself only a rough estimate, so luck reaches further.

    The rare p-values matter most: across hundreds of signals they are the ones let in.
    """
    # By module name: `validation.significance` is also the function the package exports.
    module = import_module("validation.significance")
    monkeypatch.setattr(module, "stationary_bootstrap", lambda *a, **k: (0.0, 0.0))
    rng = np.random.default_rng(0)
    # Five-day labels overlap, so a worthless signal's IC is a five-day moving sum of noise.
    shocks = rng.normal(size=(6000, 254))
    overlapping = np.lib.stride_tricks.sliding_window_view(shocks, 5, axis=1).sum(axis=-1)
    p = np.array([significance(pd.Series(row), 5).p_value for row in overlapping])
    print(f"250 days: p < 0.05 in {np.mean(p < 0.05):.1%}, p < 0.01 in {np.mean(p < 0.01):.2%}")
    assert np.mean(p < 0.01) <= 0.015


@pytest.mark.parametrize("block", [10, 20, 60])
def test_the_bootstrap_interval_is_as_wide_as_the_t_statistic_says(block):
    ic = daily_ic(1, 0.9)
    low, high = stationary_bootstrap(ic, block)
    result = significance(ic, 5)
    standard_error = ic.mean() / result.tstat
    assert low < ic.mean() < high
    assert (high - low) / (2 * 1.96 * abs(standard_error)) == pytest.approx(1.0, abs=0.35)
    assert result.intervals[block] == (low, high)


def test_the_bootstrap_keeps_dependence_that_shuffling_would_destroy():
    """On a series that drifts for weeks, single days understate the uncertainty."""
    rng = np.random.default_rng(0)
    slow = pd.Series(lfilter([1.0], [1.0, -0.95], rng.normal(size=T)), index=DATES)
    low, high = stationary_bootstrap(slow, 20)
    naive = 2 * 1.96 * slow.std() / np.sqrt(T)
    assert high - low > 2.5 * naive


def test_the_false_discovery_rate_holds_across_a_set():
    """Of 100 signals 20 are real; at most a tenth of those called real may be false."""
    rng = np.random.default_rng(0)
    false_share, found, strict_found = [], [], []
    for _ in range(300):
        t = rng.normal(size=100)
        t[:20] += 4.0
        bh, by = discoveries(2 * norm.sf(np.abs(t)))
        assert not (by & ~bh).any(), "the stricter rule may not add discoveries"
        false_share.append(bh[20:].sum() / max(bh.sum(), 1))
        found.append(bh[:20].mean())
        strict_found.append(by[:20].mean())
    assert np.mean(false_share) <= 0.10
    assert np.mean(found) > np.mean(strict_found) > 0.5


def test_a_set_with_a_missing_p_value_is_an_error():
    with pytest.raises(ValueError, match="needs a p-value"):
        discoveries([0.01, float("nan")])
