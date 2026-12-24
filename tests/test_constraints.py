"""The signal nets to zero in every sector, and so does the target that the engine makes of it."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting import PortfolioConfig, run_backtest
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


def targets(ctx, signal, cap=0.02):
    config = PortfolioConfig(max_weight=cap)
    panels = ctx.panels["close"], ctx.panels["dollar_volume"]
    out = run_backtest(signal, *panels, config=config, sectors=ctx.sectors).targets
    assert (out != 0).any(axis=1).iloc[60:].all(), "an empty book is neutral and proves nothing"
    return out


def test_the_root_contract_starts_neutral(book):
    """If this fails nothing downstream is meaningful."""
    ctx, signal, _ = book
    net, worst = exposures(signal, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE


@pytest.mark.parametrize("cap", [0.01, 0.02, 0.05])
def test_neutrality_holds_at_every_cap_including_binding_ones(book, cap):
    ctx, signal, _ = book
    weights = targets(ctx, signal, cap)
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE
    assert weights.abs().max().max() <= cap + 1e-12
    assert cap > 0.02 or (weights.abs() > cap - 1e-12).any().any(), "the cap binds"


def test_missing_data_does_not_break_the_contract(book):
    """A name with no weight must not become a hole in the neutrality."""
    ctx, signal, _ = book
    holed = signal.copy()
    holed.iloc[:, ::3] = np.nan
    weights = targets(ctx, holed)
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE
    assert np.isfinite(weights.to_numpy()).all()
    assert (weights.iloc[:, ::3] == 0).all().all()
