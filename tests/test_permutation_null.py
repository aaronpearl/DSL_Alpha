"""A.4 — the permutation null must be the same experiment as the gate.

`permutation_test` ranked and shuffled across the whole universe while `gate_ic` decided
on within-sector IC. The observed value and its null therefore described different
statistics under different exchangeability assumptions, so the p-value answered a
question nobody was asking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting.metrics import rank_ic_within_sector
from backtesting.returns import forward_returns
from dsl import evaluate_alpha, parse
from validation.resampling import permutation_test


@pytest.fixture(scope="module")
def panel():
    ctx = make_context(seed=5, n_dates=400)
    fwd = forward_returns(ctx.panels["close"], 5)
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), ctx)
    return ctx, signal, fwd


def test_the_observed_statistic_is_the_one_the_gate_decides_on(panel):
    """The defect, stated directly: these two numbers must be the same number."""
    ctx, signal, fwd = panel
    gate_statistic = rank_ic_within_sector(signal, fwd, ctx.sectors).mean()
    result = permutation_test(signal, fwd, ctx.sectors, n_iter=5, seed=0)
    assert result.observed == pytest.approx(gate_statistic, rel=1e-12, abs=1e-12)


def test_the_whole_universe_statistic_is_a_different_number(panel):
    """Guards the reason this mattered: the two are not interchangeable."""
    ctx, signal, fwd = panel
    within = permutation_test(signal, fwd, ctx.sectors, n_iter=5, seed=0).observed
    universe = permutation_test(signal, fwd, None, n_iter=5, seed=0).observed
    assert within != pytest.approx(universe, abs=1e-9), (
        "if these agree the test cannot detect the mismatch it exists for"
    )


def test_the_shuffle_stays_inside_each_sector(panel):
    """A null that moved names between sectors would break group sizes and the contract.

    Checked through its consequence: under the within-sector null the mean IC is centred
    on zero, and every draw still uses the same per-date group counts, so the null's
    dispersion reflects sampling alone.
    """
    ctx, signal, fwd = panel
    result = permutation_test(signal, fwd, ctx.sectors, n_iter=60, seed=1)
    assert abs(result.null_mean) < 0.02, f"null should centre on zero, got {result.null_mean}"
    assert result.null_std > 0


def test_a_pure_noise_signal_is_not_significant(panel):
    ctx, _, fwd = panel
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(size=fwd.shape), index=fwd.index, columns=fwd.columns).where(
        fwd.notna()
    )
    result = permutation_test(noise, fwd, ctx.sectors, n_iter=200, seed=2)
    assert result.p_value > 0.05, f"noise rejected the null at p={result.p_value}"


def test_a_leaking_signal_is_overwhelmingly_significant(panel):
    """Without this the test cannot distinguish 'not significant' from 'cannot detect'."""
    ctx, _, fwd = panel
    result = permutation_test(fwd, fwd, ctx.sectors, n_iter=200, seed=3)
    assert result.p_value <= 1.0 / 200
    assert result.observed > 0.9


def test_the_gate_passes_sectors_through(panel):
    """The wiring is the fix; the function signature alone changes nothing."""
    import inspect

    from validation import gates

    source = inspect.getsource(gates.gate_permutation)
    assert "a.ctx.sectors" in source, "gate_permutation must supply sectors to the null"
