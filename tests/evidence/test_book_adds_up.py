"""The value of a book is what its reported days earned, and a slow signal trades slowly (EX-02)."""

import numpy as np
import pandas as pd
import pytest

from backtesting import PortfolioConfig, run_backtest
from backtesting.costs import CostModel
from dsl import Context
from research.strategy import trade_configurations
from tests.evidence.test_held_weights import RULES, world


def trade(ctx, signal, horizon=5, terminal_return=0.0):
    return trade_configurations({"one": signal}, signal, ctx, terminal_return, horizon)["ensemble"]


@pytest.mark.parametrize("terminal", [0.0, -0.3])
def test_shares_and_cash_end_at_the_value_that_is_reported(terminal):
    """The same trades in shares and dollars, with nothing taken from the engine but the weights."""
    ctx, signal = world(1)
    book = trade(ctx, signal, terminal_return=terminal)
    close, model = ctx.panels["close"].ffill(), CostModel()
    missing = ctx.panels["close"].isna()
    stops = missing.rolling(5).sum().eq(5) & ~missing.shift(5, fill_value=False).astype(bool)
    volatility = close.where(~missing).pct_change(fill_method=None).rolling(20, min_periods=10)
    yearly = (volatility.std() * 252**0.5).clip(lower=0.05)
    dollars = ctx.panels["dollar_volume"].rolling(20).mean().ffill()

    cash, shares = RULES.capital, np.zeros(len(close.columns))
    for i, day in enumerate(book.returns.dropna().index):
        price = np.nan_to_num(close.iloc[i + 1].to_numpy(), nan=1.0)
        value = cash + shares @ price
        wanted = book.weights.loc[day].to_numpy() * value / price
        traded = np.abs(wanted - shares) * price
        assert traded.sum() / 2 / value == pytest.approx(book.turnover.loc[day], abs=1e-12)
        cash -= (wanted - shares) @ price
        # The engine sizes a trade against the capital it started with.
        size = np.nan_to_num(traded / value * RULES.capital / dollars.loc[day].to_numpy())
        rough = np.clip(np.nan_to_num(yearly.loc[day].to_numpy(), nan=0.25) / 0.25, 0.1, 10)
        paid = {
            "spread": traded.sum() * model.spread_bps / 1e4,
            "impact": (traded * np.sqrt(size) * rough).sum() * model.impact_bps_at_full_adv / 1e4,
            "borrow": -np.clip(wanted * price, None, 0).sum()
            * model.borrow_bps_per_year
            / 1e4
            / 252,
        }
        for kind, amount in paid.items():
            assert amount / value == pytest.approx(book.costs_by_type.loc[day, kind], abs=1e-12)
        cash -= sum(paid.values())
        shares = wanted
        gone = stops.iloc[i + 2].to_numpy()
        cash += (shares * close.iloc[i + 2].to_numpy())[gone].sum() * (1 + terminal)
        shares = np.where(gone, 0.0, shares)
    left = cash + shares @ np.nan_to_num(close.iloc[i + 2].to_numpy())
    assert left / RULES.capital == pytest.approx(book.nav.iloc[-1], rel=1e-10)
    assert book.unresolved["ended"].any() and abs(left / RULES.capital - 1) > 0.001


def test_the_value_covers_exactly_the_days_that_are_reported():
    """A day on which no name has a signal is missing, and its result was still in the value."""
    ctx, signal = world(0)
    signal.iloc[120:123] = np.nan
    book = trade(ctx, signal)
    reported = book.returns.dropna()
    assert reported.index.equals(ctx.index[:120].append(ctx.index[123:-2]))
    assert book.nav.index.equals(reported.index)
    np.testing.assert_allclose(book.nav, (1 + reported).cumprod(), rtol=1e-14)
    for series in (
        book.gross_returns,
        book.costs,
        book.turnover,
        book.costs_by_type.sum(axis=1, min_count=1),
    ):
        assert series.dropna().index.isin(reported.index).all() and len(series) == len(ctx.index)
    assert book.summary()["n_days"] == len(reported)


def test_the_report_gives_the_costs_by_type_and_the_result_at_twice_the_costs():
    ctx, signal = world(0)
    book = trade(ctx, signal)
    pd.testing.assert_series_equal(
        book.costs_by_type.sum(axis=1, min_count=1), book.costs, check_names=False
    )
    model = CostModel()
    double = CostModel(
        spread_bps=2 * model.spread_bps,
        impact_bps_at_full_adv=2 * model.impact_bps_at_full_adv,
        borrow_bps_per_year=2 * model.borrow_bps_per_year,
    )
    panels = ctx.panels["close"], ctx.panels["dollar_volume"]
    pace = PortfolioConfig(trade_fraction=0.2)
    again = run_backtest(signal, *panels, config=pace, costs=double, sectors=ctx.sectors)
    said, real = book.summary(), again.summary()
    assert said["net_sharpe_at_twice_the_costs"] == pytest.approx(real["net_sharpe"], abs=0.02)
    assert said["net_sharpe_at_twice_the_costs"] < said["net_sharpe"]
    report = book.report()
    for part in ("spread", "impact", "borrow", "twice the costs", "effective names", "no price"):
        assert part in report


def test_a_five_day_signal_moves_a_fifth_of_the_way_each_day():
    """Prices stand still, so the way that is left shrinks by a fifth a day. The whole way at once
    is twice the turnover cap, and a fifth of it is not held back."""
    days, names = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=60))), range(40)
    close = pd.DataFrame(100.0, days, names)
    sectors = pd.DataFrame("S", days, names)
    ctx = Context({"close": close, "dollar_volume": close * 1e10}, {}, sectors)
    signal = pd.DataFrame([[1.0, -1.0] * 20] * 60, days, names)
    book = trade(ctx, signal, horizon=5)
    way = [1 - 0.8 ** (k + 1) for k in range(20)]
    # From the first day with twenty days of dollars behind it.
    np.testing.assert_allclose(book.weights[0].iloc[19:39] / 0.02, way, rtol=1e-3)
    assert book.turnover_cap_binding == 0
    assert trade(ctx, signal, horizon=1).weights[0].iloc[19] == pytest.approx(0.01)


def test_the_slow_book_trades_less_and_still_obeys_what_must_happen():
    ctx, signal = world(2)
    slow, fast = (trade(ctx, signal, horizon) for horizon in (5, 1))
    assert slow.turnover.mean() < 0.6 * fast.turnover.mean()
    out = ctx.sectors.isna() & ctx.panels["close"].notna().shift(-1, fill_value=True)
    small = slow.end_weights.shift(1).abs() <= 1e-3  # not too large to sell in a day
    assert (slow.weights.where(out & small, 0.0) == 0).all().all()
