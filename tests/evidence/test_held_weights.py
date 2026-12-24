"""The weights that are really held obey every limit on the same day (EX-01).

Forty names in four sectors. Many are too thin for a full position, some leave the index, some
have no price for a while, and one changes its sector. The limits are worked out here again.
"""

import numpy as np
import pandas as pd
import pytest

from backtesting import PortfolioConfig
from dsl import Context
from research.strategy import trade_configurations

T, N = 260, 40
DAYS = pd.DatetimeIndex(list(pd.bdate_range("2018-01-01", periods=T)))
NAMES = [f"N{i:02d}" for i in range(N)]
RULES = PortfolioConfig()
TINY = 1e-12


def world(seed, halts=True):
    g = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(g.normal(0, 0.02, (T, N)), axis=0))
    typical = np.exp(g.uniform(np.log(4e6), np.log(4e8), N))
    dollars = typical * g.lognormal(0, 0.5, (T, N))
    sectors = np.tile([f"S{i % 4}" for i in range(N)], (T, 1)).astype(object)
    sectors[150:, 0] = "S1"
    for i in range(1, 7):  # leaves the index
        sectors[g.integers(60, T) :, i] = None
    if halts:
        for i in range(7, 13):
            start = g.integers(60, T - 20)
            close[start : start + g.integers(1, 15), i] = np.nan
        close[g.integers(100, T - 20) :, 13] = np.nan
    dollars[np.isnan(close)] = np.nan
    sectors[np.isnan(close)] = None
    frame = lambda values: pd.DataFrame(values, DAYS, NAMES)  # noqa: E731
    signal = pd.DataFrame(g.normal(size=(T, N)), DAYS, NAMES).ewm(halflife=5).mean()
    panels = {"close": frame(close), "dollar_volume": frame(dollars)}
    ctx = Context(panels, {}, frame(sectors), min_names_per_sector=2)
    # A name that may be ranked and has no signal is bought only to balance its sector.
    signal = signal.where(ctx.sectors.notna()).mask(g.random((T, N)) < 0.05)
    return ctx, signal


def measured(ctx, signal, horizon=1):
    """The book, and what each name could hold and trade on each day, worked out from the data."""
    book = trade_configurations({"one": signal}, signal, ctx, 0.0, horizon)["ensemble"]
    average = ctx.panels["dollar_volume"].rolling(20).mean()
    share = RULES.max_participation / RULES.capital
    most = (average * share).clip(upper=RULES.max_weight).where(ctx.sectors.notna()).fillna(0.0)
    room = average.ffill() * share
    room = room.where(ctx.panels["close"].notna().shift(-1, fill_value=True), 0.0).fillna(0.0)
    before = book.end_weights.shift(1).fillna(0.0)
    return book, most, room, before


def nets(weights, sectors):
    """Net weight of each sector. A name waiting to be sold belongs to the last one it had."""
    last = sectors.ffill()
    return pd.DataFrame(
        {s: weights.where(last == s, 0.0).sum(axis=1) for s in ("S0", "S1", "S2", "S3")}
    )


@pytest.mark.parametrize("seed", range(4))
def test_final_weights_obey_every_limit_after_drift_and_the_turnover_cap(seed):
    obeys_every_limit(seed, horizon=1, gross=0.3)


def test_the_slow_book_of_the_command_obeys_the_same_limits():
    obeys_every_limit(0, horizon=5, gross=0.15)


def obeys_every_limit(seed, horizon, gross):
    ctx, signal = world(seed)
    book, most, room, before = measured(ctx, signal, horizon)
    held, trades = book.weights, book.weights - before
    assert held.abs().sum(axis=1).iloc[60:].mean() > gross, "a book, and not an empty one"
    assert (trades.abs() <= room + TINY).all().all()
    # Above its limit only when it could not be sold faster, and then it is.
    assert (held.abs() <= np.maximum(most, before.abs() - room) + TINY).all().all()

    # Also around names that cannot be sold: the other side of their sector follows them.
    assert (held.where(room == 0) != 0).any().any()
    assert nets(held, ctx.sectors).abs().max().max() < TINY


def halted(names, change):
    """Two names long and two short. `names` have no price on days 50 to 53."""
    days, halt = DAYS[:80], DAYS[50:54]
    close = pd.DataFrame(100.0, days, list("ABCD"))
    signal = pd.DataFrame([[1.0, 1.0, -1.0, -1.0]] * 80, days, list("ABCD"))
    change(close, signal)
    close.loc[halt, names] = np.nan
    sectors = pd.DataFrame("S", days, close.columns).where(close.notna())
    # C and D can carry 1% each, so that A and B stay below the 2% that they may have.
    dollars = pd.DataFrame([[1e12, 1e12, 2e7, 2e7]] * 80, days, close.columns)
    dollars = dollars.where(close.notna())
    ctx = Context({"close": close, "dollar_volume": dollars}, {}, sectors)
    return trade_configurations({"one": signal}, signal, ctx, 0.0, 1)["ensemble"].weights


def test_what_balances_a_holding_is_kept_until_it_can_be_sold():
    """From the first day of the halt no name has a signal."""

    def silence(close, signal):
        signal.iloc[50:] = np.nan

    held = halted(["A"], silence)
    waiting = held.iloc[50:53]
    assert (waiting["A"] > 0.009).all() and (waiting["B"].iloc[1:] == 0).all()
    assert waiting.sum(axis=1).abs().max() < TINY
    assert (held.iloc[53:] == 0).all().all()


def test_the_other_side_grows_when_the_heavy_side_cannot_be_sold():
    """Both shorts are halted while both longs lose a tenth."""

    def fall(close, signal):
        close.iloc[51:, :2] = 90.0

    held = halted(["C", "D"], fall)
    assert held["C"].iloc[51] == pytest.approx(held["C"].iloc[49], rel=0.01)
    assert held.iloc[49:55].sum(axis=1).abs().max() < TINY


@pytest.mark.parametrize("horizon", [1, 5])
def test_a_holding_that_lost_its_other_side_is_balanced_the_same_day(horizon):
    """A is short and halted. B leaves the index, and C may be bought from that day on."""
    days, names = DAYS[:80], list("ABC")
    close = pd.DataFrame(100.0, days, names)
    close.iloc[51:54, 0] = np.nan
    sectors = pd.DataFrame("S", days, names).where(close.notna())
    sectors.iloc[50:, 1] = sectors.iloc[:50, 2] = None
    signal = pd.DataFrame([[-1.0, 1.0, 1.0]] * 80, days, names).where(sectors.notna())
    ctx = Context({"close": close, "dollar_volume": close * 1e10}, {}, sectors)
    book = trade_configurations({"one": signal}, signal, ctx, 0.0, horizon)["ensemble"]
    before, after = book.weights.iloc[49], book.weights.iloc[50]
    assert before["A"] == pytest.approx(-before["B"]) and before["B"] > 0.01
    assert after["B"] == 0 and after["A"] < -0.01 and after["C"] == pytest.approx(-after["A"])


@pytest.mark.parametrize("seed", range(4))
def test_without_halts_every_sector_nets_to_zero_every_day(seed):
    ctx, signal = world(seed, halts=False)
    ctx.panels["dollar_volume"] *= 20  # nothing is too thin to sell in a day
    book, most, _, _ = measured(ctx, signal)
    assert (most < RULES.max_weight).to_numpy()[60:].any()
    assert nets(book.weights, ctx.sectors).abs().max().max() < TINY
    assert (book.weights.abs() <= most + TINY).all().all()
    assert book.turnover.max() <= RULES.max_turnover + TINY


@pytest.mark.parametrize("seed", range(4))
def test_no_target_goes_against_its_own_signal(seed):
    """Balancing a sector by its mean would sell a name with a weak signal to be bought."""
    ctx, signal = world(seed)
    wanted = measured(ctx, signal)[0].targets
    assert (wanted != 0).any(axis=1).iloc[60:].all()
    assert (wanted * signal.fillna(0.0) >= 0).all().all()


def test_what_was_wanted_traded_and_left_at_the_end_of_the_day_is_kept():
    ctx, signal = world(0)
    book, most, _, _ = measured(ctx, signal)
    wanted = book.targets
    assert (wanted.abs() <= most.where(signal.notna(), 0.0) + TINY).all().all()
    assert nets(wanted, ctx.sectors).abs().max().max() < TINY
    moved = ctx.panels["close"].ffill().pct_change().shift(-2).fillna(0.0)
    grown = book.weights * (1 + moved)
    left = grown.div(1 + (book.weights * moved).sum(axis=1) - book.costs.fillna(0.0), axis=0)
    missing = ctx.panels["close"].isna()
    ended = (missing.rolling(5).sum().eq(5) & ~missing.shift(5, fill_value=False)).shift(-2)
    pd.testing.assert_frame_equal(
        book.end_weights.iloc[:-2],
        left.mask(ended == 1, 0.0).iloc[:-2],
        check_exact=False,
        atol=1e-12,
    )
    assert (wanted != book.weights).any().any()
