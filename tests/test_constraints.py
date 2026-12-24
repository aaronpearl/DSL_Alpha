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


def test_the_engine_sizes_by_risk_within_and_between_sectors():
    """Names that move twice as much get half the weight, and so do whole sectors of them."""
    days = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=80)))
    names = [f"{sector}{side}{i}" for sector in "XY" for side in "ls" for i in range(4)]
    wild = np.array([(2.0 if n[2] in "01" else 1.0) * (2.0 if n[0] == "Y" else 1.0) for n in names])
    steps = np.where(np.arange(80) % 2 == 0, 0.01, -0.01)[:, None] * wild
    close = pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), days, names)
    signal = pd.DataFrame([[1.0 if n[1] == "l" else -1.0 for n in names]] * 80, days, names)
    sectors = pd.DataFrame([[n[0] for n in names]] * 80, days, names)

    def held(**settings):
        config = PortfolioConfig(max_weight=1.0, enforce_capacity=False, **settings)
        book = run_backtest(signal, close, close * 1e9, config=config, sectors=sectors)
        return book.targets.iloc[60].abs()

    plain = held(risk_scaling=False, sector_risk_parity=False)
    np.testing.assert_allclose(plain, 1 / 16)
    names_only = held(sector_risk_parity=False)
    assert names_only["Xl0"] / names_only["Xl2"] == pytest.approx(0.5, rel=0.02)
    sectors_only = held(risk_scaling=False)
    assert sectors_only["Yl0"] / sectors_only["Xl0"] == pytest.approx(0.5, rel=0.02)
    # The settings of the command do both.
    both = held()
    assert both["Xl0"] / both["Xl2"] == pytest.approx(0.5, rel=0.02)
    assert both["Yl0"] / both["Xl0"] == pytest.approx(0.25, rel=0.02)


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
