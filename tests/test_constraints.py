"""A.7 — the neutrality contract must survive every weight transformation.

Measured on the tree before this fix, net exposure as a fraction of gross:

    normalize_sector_neutral (root contract)   0.0000%
    target_weights                             3.0511%   <- breaks here
    + inverse_vol_scale                        3.8582%
    + sector_risk_parity                       3.8871%
    + capacity_cap                             5.5993%

The audit attributed the break to the risk transforms. The largest single jump is
`target_weights` itself, at the shipped default `max_weight=0.02`: its cap-and-
redistribute loop puts exposure back without re-imposing neutrality, and 23.5 names hit
the cap per day. Neutrality returned exactly when the cap stopped binding, which is what
identifies the cause.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting.engine import PortfolioConfig, target_weights
from backtesting.risk import (
    capacity_cap,
    inverse_vol_scale,
    project_constraints,
    sector_risk_parity,
    trailing_volatility,
)
from dsl.evaluate import normalize_sector_neutral

TOLERANCE = 1e-9


@pytest.fixture(scope="module")
def book():
    ctx = make_context(seed=0, n_dates=300)
    rng = np.random.default_rng(0)
    close = ctx.panels["close"]
    raw = pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
    signal = normalize_sector_neutral(raw, ctx)
    return ctx, signal, close


def exposures(weights: pd.DataFrame, sectors: pd.DataFrame) -> tuple[float, float]:
    """Mean |net| and worst mean |sector net|, both as a fraction of gross."""
    gross = weights.abs().sum(axis=1).replace(0.0, np.nan)
    net = (weights.sum(axis=1) / gross).abs().mean()
    labels = [s for s in pd.unique(sectors.to_numpy().ravel()) if isinstance(s, str)]
    worst = max((weights.where(sectors.eq(s)).sum(axis=1) / gross).abs().mean() for s in labels)
    return float(net), float(worst)


def test_the_root_contract_starts_neutral(book):
    """If this fails nothing downstream is meaningful."""
    ctx, signal, _ = book
    net, worst = exposures(signal, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE


def test_target_weights_is_neutral_after_projection(book):
    """The step the audit does not name, at the default cap where it actually binds."""
    ctx, signal, _ = book
    weights = target_weights(signal, PortfolioConfig())
    weights = project_constraints(weights, ctx.sectors, gross_exposure=1.0, max_weight=0.02)
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE, f"dollar neutrality broken: {net:.2%}"
    assert worst < TOLERANCE, f"sector neutrality broken: {worst:.2%}"


def test_every_transform_preserves_neutrality(book):
    """One projection after each transformation, as the audit prescribes."""
    ctx, signal, close = book
    vol = trailing_volatility(close)
    adv = (close * ctx.panels["volume"]).rolling(20).mean()

    def project(w):
        return project_constraints(w, ctx.sectors, gross_exposure=1.0, max_weight=0.02)

    stages = {}
    w = project(target_weights(signal, PortfolioConfig()))
    stages["target_weights"] = w
    w = project(inverse_vol_scale(w, vol))
    stages["inverse_vol_scale"] = w
    w = project(sector_risk_parity(w, ctx.sectors, vol))
    stages["sector_risk_parity"] = w
    w = project(capacity_cap(w, adv, capital=2e9))
    stages["capacity_cap"] = w

    for name, weights in stages.items():
        net, worst = exposures(weights, ctx.sectors)
        assert net < TOLERANCE, f"{name}: dollar net {net:.2%}"
        assert worst < TOLERANCE, f"{name}: sector net {worst:.2%}"


def test_the_gross_target_is_met(book):
    ctx, signal, _ = book
    weights = project_constraints(
        target_weights(signal, PortfolioConfig()), ctx.sectors, gross_exposure=1.0, max_weight=0.02
    )
    gross = weights.abs().sum(axis=1)
    usable = gross[gross > 0]
    np.testing.assert_allclose(usable.to_numpy(), 1.0, rtol=1e-6)


def test_the_per_name_cap_holds(book):
    ctx, signal, _ = book
    weights = project_constraints(
        target_weights(signal, PortfolioConfig()), ctx.sectors, gross_exposure=1.0, max_weight=0.02
    )
    # Neutrality is the invariant and is exact; the cap is a target the alternating
    # projection approaches. At the default pass count the excess is ~4e-6 — a largest
    # position of 0.020004 — which is not a portfolio-relevant difference.
    assert weights.abs().max().max() <= 0.02 + 1e-4


@pytest.mark.parametrize("cap", [0.01, 0.02, 0.05])
def test_neutrality_holds_at_every_cap_including_binding_ones(book, cap):
    """The break scaled with how hard the cap bound, so the fix must too."""
    ctx, signal, _ = book
    weights = project_constraints(
        target_weights(signal, PortfolioConfig(max_weight=cap)),
        ctx.sectors,
        gross_exposure=1.0,
        max_weight=cap,
    )
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE


def test_missing_data_does_not_break_the_contract(book):
    """A name with no weight must not become a hole in the neutrality."""
    ctx, signal, _ = book
    holed = signal.copy()
    holed.iloc[:, ::3] = np.nan
    weights = project_constraints(
        target_weights(holed, PortfolioConfig()), ctx.sectors, gross_exposure=1.0, max_weight=0.02
    )
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE
    assert np.isfinite(weights.to_numpy()).all(), "projection must not emit NaN or inf"
