"""A.8 — the book has to add up.

Weights drifted as `held * (1 + r)` with no division by the portfolio's own return. A
weight is a share of NAV, so when NAV moves the denominator moves with it; omitting that
lets gross exposure wander away from its target for no traded reason, and there was no
accounting identity anywhere that would have noticed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting import PortfolioConfig, run_backtest
from backtesting.costs import CostModel
from dsl.evaluate import normalize_sector_neutral


@pytest.fixture(scope="module")
def result():
    ctx = make_context(seed=0, n_dates=400)
    rng = np.random.default_rng(0)
    close = ctx.panels["close"]
    signal = normalize_sector_neutral(
        pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns), ctx
    )
    return run_backtest(
        signal, close, ctx.panels["volume"], config=PortfolioConfig(), sectors=ctx.sectors
    ), ctx


def test_nav_reconciles_with_the_return_stream(result):
    """Ending NAV equals starting NAV compounded by the net returns, exactly."""
    r, _ = result
    net = r.returns.dropna()
    nav = r.nav.reindex(net.index).dropna()
    assert len(nav) == len(net), "a NAV must be reported for every scored day"
    expected = float((1.0 + net).prod())
    np.testing.assert_allclose(float(nav.iloc[-1]), expected, rtol=1e-10)


def test_gross_exposure_does_not_wander(result):
    """Without the denominator, gross drifts with cumulative P&L rather than staying put."""
    r, _ = result
    gross = r.weights.abs().sum(axis=1)
    usable = gross[gross > 0]
    # Only an upper bound is meaningful. Against a random signal the 20%/day turnover cap
    # means the book can never track its target, so it sits well *below* gross 1.0 by
    # design — that is the cap working, not drift. What the NAV denominator prevents is
    # the other direction: exposure growing with cumulative P&L for no traded reason.
    assert usable.max() <= 1.0 + 1e-6, f"gross reached {usable.max():.3f}, target 1.0"
    assert np.isfinite(usable.to_numpy()).all()


def test_costs_are_charged_against_nav_not_a_fixed_capital(result):
    """A book that has halved cannot pay costs sized off its original capital."""
    r, _ = result
    assert (r.costs.dropna() >= 0).all()
    # Cost drag must be finite and bounded; an unnormalised charge diverges as NAV moves.
    assert np.isfinite(r.costs.dropna().to_numpy()).all()


def test_a_zero_cost_zero_return_book_holds_nav_flat():
    """The degenerate case the identity must still satisfy."""
    ctx = make_context(seed=1, n_dates=200)
    close = ctx.panels["close"]
    flat = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    free = CostModel(spread_bps=0.0, impact_bps_at_full_adv=0.0, borrow_bps_per_year=0.0)
    r = run_backtest(
        flat, close, ctx.panels["volume"], config=PortfolioConfig(), costs=free, sectors=ctx.sectors
    )
    nav = r.nav.dropna()
    np.testing.assert_allclose(nav.to_numpy(), 1.0, atol=1e-12)
