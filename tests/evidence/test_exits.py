"""What becomes of a holding when its name leaves the index or stops trading (DA-02).

Six names in one sector and prices that do not move, so that each number can be worked out by
hand. A signal of day t is traded at the close of t + 1.
"""

import numpy as np
import pandas as pd
import pytest

from backtesting import PortfolioConfig, run_backtest
from backtesting.costs import CostModel
from data.adjust import adjust_symbol, stale_mask
from dsl import Context
from research import strategy

DAYS = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=80)))
NAMES = list("ABCDEF")
#: The day of the event, and A, which it happens to.
H = 50
WIDE = 1e12
#: Sessions without a price after which a stock counts as stopped.
GONE = 5


def world(price, eligible):
    """`price` and `eligible` are the closes of A and the days on which it may be ranked."""
    close = pd.DataFrame(100.0, index=DAYS, columns=NAMES)
    close["A"] = price
    sectors = pd.DataFrame("S", index=DAYS, columns=NAMES)
    sectors["A"] = sectors["A"].where(eligible & np.isfinite(price))
    return Context(
        panels={"close": close, "volume": close * 0 + 1, "dollar_volume": close * 0 + WIDE},
        market={},
        sectors=sectors,
        min_names_per_sector=2,
    )


def trade(ctx, terminal_return=0.0, flip=None):
    """Long A, B and C against D, E and F, and the other way round from day `flip`."""
    signal = pd.DataFrame([[1.0, 1, 1, -1, -1, -1]] * len(DAYS), DAYS, NAMES)
    if flip is not None:
        signal.iloc[flip:] *= -1
    signal = signal.where(ctx.sectors.notna())
    signal = signal.sub(signal.mean(axis=1), axis=0)
    return strategy.trade_configurations({"one": signal}, signal, ctx, terminal_return, 1)[
        "ensemble"
    ]


def always():
    return np.full(len(DAYS), 100.0), np.ones(len(DAYS), dtype=bool)


def cost_of(sizes):
    """Spread and impact of these trades, at the lowest volatility the engine allows."""
    model, sizes = CostModel(), np.abs(np.asarray(sizes))
    impact = model.impact_bps_at_full_adv * np.sqrt(sizes * 1e8 / WIDE) * 0.05 / 0.25
    return float((sizes * (model.spread_bps + impact)).sum() / 1e4)


def borrow(book, row):
    return float(book.weights.iloc[row].clip(upper=0).abs().sum()) * 40 / 1e4 / 252


def test_a_name_that_leaves_the_index_is_sold_whole_at_the_next_close():
    """It rises 3% on the day of the sale, which is earned, and 50% after it, which is not."""
    price, eligible = always()
    eligible[H:] = False
    price[H + 1], price[H + 2 :] = 103.0, 154.5
    book = trade(world(price, eligible))
    weights = book.weights["A"]
    held = weights.iloc[H - 1]
    assert held > 0.01 and (weights.iloc[H:] == 0).all()
    assert book.gross_returns.iloc[H - 1] == pytest.approx(0.03 * held)
    assert book.gross_returns.iloc[H] == pytest.approx(0.0, abs=1e-15)
    after = book.weights.iloc[H - 1] * [1.03, 1, 1, 1, 1, 1] / (1 + book.returns.iloc[H - 1])
    paid = cost_of(book.weights.iloc[H] - after) + borrow(book, H)
    assert book.costs.iloc[H] == pytest.approx(paid) and paid > cost_of([held])
    assert book.turnover.iloc[H] == pytest.approx((book.weights.iloc[H] - after).abs().sum() / 2)
    assert book.unresolved.empty


def test_the_daily_limit_on_trades_does_not_keep_a_name_that_left():
    """Everything else changes side on the same day, so the limit binds."""
    price, eligible = always()
    eligible[H:] = False
    book = trade(world(price, eligible), flip=H)
    assert book.weights["A"].iloc[H - 1] > 0.01 and (book.weights["A"].iloc[H:] == 0).all()
    assert book.turnover.iloc[H] <= PortfolioConfig().max_turnover + 1e-12


@pytest.mark.parametrize("terminal", [0.0, -0.3])
@pytest.mark.parametrize("last_move", [0.20, -0.60], ids=["takeover", "bankruptcy"])
@pytest.mark.parametrize("later", [None, 0.999, 3.0], ids=["silence", "odd-lot", "new-owner"])
def test_a_stock_that_stops_trading_ends_at_the_value_that_was_assumed(last_move, terminal, later):
    """Nobody knows on that day what trades later under its name, so that changes nothing."""
    price, eligible = always()
    price[H], price[H + 1 :] = 100 * (1 + last_move), np.nan
    if later is not None:
        price[H + 1 + GONE :] = price[H] * later
        eligible[H + 1 :] = False
    book = trade(world(price, eligible), terminal)
    weights = book.weights["A"]
    # The last real move, and then the last of the days without a price that are waited for.
    assert book.gross_returns.iloc[H - 2] == pytest.approx(last_move * weights.iloc[H - 2])
    stop = H + GONE - 2
    assert (weights.iloc[H - 1 : stop + 1] > 0.01).all() and (weights.iloc[stop + 1 :] == 0).all()
    assert book.gross_returns.iloc[H - 1 : stop].abs().max() < 1e-15
    assert book.gross_returns.iloc[stop] == pytest.approx(terminal * weights.iloc[stop], abs=1e-15)
    assert book.gross_returns.iloc[stop + 1 : -2].abs().max() < 1e-15
    (row,) = book.unresolved.to_dict("records")
    after = row.pop("later")
    assert np.isnan(after) if later is None else after == pytest.approx(later - 1)
    assert row == {"date": DAYS[H + 1], "name": "A", "weight": weights.iloc[H - 1], "ended": True}


def test_a_known_and_an_assumed_last_return_do_not_add_up():
    signal = pd.DataFrame([[1.0, 1, 1, -1, -1, -1]] * len(DAYS), DAYS, NAMES)
    ctx = world(*always())
    panels = ctx.panels["close"], ctx.panels["dollar_volume"]
    known = {"delisting_returns": signal * 0, "delisting_provenance": "known"}
    with pytest.raises(ValueError, match="a known last return and an assumed one"):
        run_backtest(signal, *panels, **known, terminal_return=-0.3)


def test_a_holding_that_is_halted_for_a_day_is_kept_and_pays_what_the_halt_cost():
    """No price on day H, and 10% less on the next. Nothing can be sold in between."""
    price, eligible = always()
    price[H], price[H + 1 :] = np.nan, 90.0
    book = trade(world(price, eligible), terminal_return=-0.3, flip=H - 1)
    weights = book.weights["A"]
    assert book.gross_returns.iloc[H - 2] == pytest.approx(0.0, abs=1e-15)
    # The signal of H - 1 wants to sell it on day H, and there is no price to sell at.
    kept = weights.iloc[H - 2] / (1 + book.returns.iloc[H - 2])
    assert weights.iloc[H - 1] == pytest.approx(kept) and kept > 0.01
    assert book.gross_returns.iloc[H - 1] == pytest.approx(-0.10 * kept)
    # On day H nobody could rank it, so it is sold at the first price there is.
    assert weights.iloc[H] == 0
    (row,) = book.unresolved.to_dict("records")
    assert row.pop("later") == pytest.approx(-0.10)
    assert row == {"date": DAYS[H], "name": "A", "weight": weights.iloc[H - 2], "ended": False}


def test_the_sale_after_a_halt_pays_for_its_size():
    """Twenty days are needed for the average of its dollars, and the last one known is used."""
    price, eligible = always()
    price[H : H + GONE - 1] = np.nan
    ctx = world(price, eligible)
    ctx.panels["dollar_volume"].loc[ctx.panels["close"]["A"].isna(), "A"] = np.nan
    book = trade(ctx)
    sold = H + GONE - 2
    # The others are weighed again on day H, when A can no longer be ranked.
    assert book.turnover.iloc[H + 1 : sold].max() < 1e-3, "nothing can be sold before"
    trades = book.weights.iloc[sold] - book.weights.iloc[sold - 1] / (
        1 + book.returns.iloc[sold - 1]
    )
    assert trades["A"] < -0.01
    assert book.costs.iloc[sold] == pytest.approx(cost_of(trades) + borrow(book, sold))


def test_a_dead_stock_that_keeps_printing_is_a_stock_that_stopped():
    """The vendor repeats the last close without volume, and the panel holds no price there."""
    bars = pd.DataFrame(
        {name: 100.0 for name in ("open", "high", "low", "close")}, index=DAYS
    ).assign(volume=1e6, divCash=0.0, splitFactor=1.0)
    bars.loc[DAYS[1::2], ["open", "high", "low", "close"]] = 101.0
    bars.loc[DAYS[H:], ["open", "high", "low", "close", "volume"]] = [100.0] * 4 + [0.0]
    price = adjust_symbol(bars)["close"].mask(stale_mask(bars)).to_numpy()
    book = trade(world(price, np.ones(len(DAYS), dtype=bool)), terminal_return=-0.3)
    assert book.unresolved["ended"].tolist() == [True]
    assert book.unresolved["date"].tolist() == [DAYS[H]]
