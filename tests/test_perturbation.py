"""W11 — perturbation robustness, on bars that could actually exist.

Naive Gaussian noise on raw OHLCV gives `high < low`, negative volume and negative
prices. A robustness score computed on impossible bars measures nothing, and would
flatter precisely the operators that ignore bar structure.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_context

from backtesting.returns import forward_returns
from dsl import parse
from validation.perturbation import assess_perturbation, perturb_panels


@pytest.fixture(scope="module")
def panel():
    ctx = make_context(seed=6, n_dates=400)
    return ctx, forward_returns(ctx.panels["close"], 5)


@pytest.mark.parametrize("distribution", ["gaussian", "heavy"])
@pytest.mark.parametrize("scale", [0.25, 1.0, 3.0])
def test_every_perturbed_bar_is_a_possible_bar(panel, distribution, scale):
    """The requirement the whole module is shaped around."""
    ctx, _ = panel
    out = perturb_panels(ctx.panels, np.random.default_rng(0), scale, distribution)
    assert (out["high"] >= out["low"]).where(out["high"].notna()).all().all()
    assert (out["close"] <= out["high"]).where(out["close"].notna()).all().all()
    assert (out["close"] >= out["low"]).where(out["close"].notna()).all().all()
    assert (out["open"] <= out["high"]).where(out["open"].notna()).all().all()
    assert (out["open"] >= out["low"]).where(out["open"].notna()).all().all()


@pytest.mark.parametrize("scale", [0.5, 3.0])
def test_prices_stay_positive_and_volume_non_negative(panel, scale):
    ctx, _ = panel
    out = perturb_panels(ctx.panels, np.random.default_rng(1), scale)
    assert (out["close"].dropna() > 0).all().all()
    assert (out["volume"].dropna() >= 0).all().all()


def test_missingness_is_preserved_exactly(panel):
    """'Survives noise' and 'survives gaps' are different questions."""
    ctx, _ = panel
    out = perturb_panels(ctx.panels, np.random.default_rng(2), 1.0)
    for name, frame in out.items():
        if name in ctx.panels:
            assert (frame.isna() == ctx.panels[name].isna()).all().all(), name


def test_the_input_panels_are_not_mutated(panel):
    ctx, _ = panel
    before = ctx.panels["close"].copy()
    perturb_panels(ctx.panels, np.random.default_rng(3), 2.0)
    assert (ctx.panels["close"].fillna(-1) == before.fillna(-1)).all().all()


def test_perturbation_is_deterministic_under_a_seed(panel):
    ctx, _ = panel
    a = perturb_panels(ctx.panels, np.random.default_rng(9), 1.0)["close"]
    b = perturb_panels(ctx.panels, np.random.default_rng(9), 1.0)["close"]
    assert (a.fillna(-1) == b.fillna(-1)).all().all()


def test_a_bigger_shock_moves_the_signal_more(panel):
    """Monotone degradation. A fidelity that does not fall with the shock is not
    measuring the shock."""
    ctx, fwd = panel
    report = assess_perturbation(
        parse("ts_returns(close, 5)"), ctx, fwd, scales=(0.25, 1.0), seeds=(0, 1)
    )
    assert report.median_fidelity(0.25) > report.median_fidelity(1.0)
    assert report.sign_flips[0.25] < report.sign_flips[1.0]
    assert report.top_decile_stability[0.25] > report.top_decile_stability[1.0]


def test_zero_shock_leaves_the_signal_alone(panel):
    ctx, fwd = panel
    report = assess_perturbation(parse("ts_returns(close, 5)"), ctx, fwd, scales=(0.0,), seeds=(0,))
    assert report.median_fidelity(0.0) == pytest.approx(1.0, abs=1e-6)
    assert report.sign_flips[0.0] == pytest.approx(0.0, abs=1e-9)


def test_a_distribution_is_reported_not_a_single_number(panel):
    """One draw is not a robustness measurement."""
    ctx, fwd = panel
    report = assess_perturbation(
        parse("ts_returns(close, 5)"), ctx, fwd, scales=(1.0,), seeds=(0, 1, 2, 3)
    )
    assert len(report.fidelity[1.0]) == 4
    assert np.isfinite(report.worst_fidelity(1.0))
    assert report.worst_fidelity(1.0) <= report.median_fidelity(1.0)


def test_heavy_tails_are_at_least_as_damaging_as_gaussian(panel):
    ctx, fwd = panel
    expr = parse("ts_returns(close, 5)")
    gauss = assess_perturbation(expr, ctx, fwd, scales=(1.0,), seeds=(0, 1, 2))
    heavy = assess_perturbation(
        expr, ctx, fwd, scales=(1.0,), seeds=(0, 1, 2), distribution="heavy"
    )
    assert heavy.median_fidelity(1.0) <= gauss.median_fidelity(1.0) + 0.05
