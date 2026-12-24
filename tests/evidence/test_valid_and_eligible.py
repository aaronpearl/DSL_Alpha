"""A price stays when its name may not be ranked. Everything here goes from the raw store through
the release and `data.publish` to the panel that research loads (DA-01). So do the dollars that
were really traded (DA-03)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import data.panels as builder
from backtesting import PortfolioConfig, forward_returns, run_backtest
from data.factors import FACTOR_COLUMNS
from data.market import market_context
from data.panels_io import SnapshotIntegrityError, load_context
from data.publish import publish_development
from data.tiingo import write_stored
from dsl import evaluate_alpha, parse
from ensemble.features import context_frame
from research.strategy import trade_configurations
from validation.survivorship import analyse

N, JOINS, LEAVES = 640, 300, 600
INDEX = pd.DatetimeIndex(list(pd.bdate_range("2015-01-01", periods=N)))
NAMES = [f"T{i:02d}" for i in range(24)]
JOINER, LEAVER, THIN, PAYER, LATER = *NAMES[:4], "ZZ"
YEAR, WEEK = parse("ts_returns(close, 252)"), parse("ts_returns(close, 5)")


def raw_bars(seed):
    g = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(g.normal(0, 0.01, N)))
    bars = {
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": g.lognormal(13, 0.1, N),
    }
    adjusted = {f"adj{name.capitalize()}": values for name, values in bars.items()}
    return pd.DataFrame(
        {**bars, **adjusted, "divCash": 0.0, "splitFactor": 1.0},
        index=pd.DatetimeIndex(INDEX, name="date"),
    )


@pytest.fixture
def load(tmp_path, monkeypatch):
    """Build, release, publish and load a store of 25 names, after `change(raw)`."""
    membership = pd.DataFrame(
        {"ticker": [*NAMES, LATER], "start_date": INDEX[0], "end_date": pd.NaT}
    ).set_index("ticker")
    membership.loc[JOINER, "start_date"] = INDEX[JOINS]
    membership.loc[LEAVER, "end_date"] = INDEX[LEAVES]
    membership.loc[LATER, "start_date"] = pd.Timestamp("2022-06-01")
    usual = membership.reset_index()
    sectors = pd.Series({name: "AB"[i % 2] for i, name in enumerate([*NAMES, LATER])})
    monkeypatch.setattr(builder, "load_sectors", lambda *a, **k: sectors)
    monkeypatch.setattr(builder, "resolve_all", lambda names: {name: name for name in names})

    def run(change=lambda raw: None, quarantines=None, spells=None):
        """`spells` are the first and last days in the index of the name that joins."""
        membership = usual
        if spells is not None:
            own = pd.DataFrame(spells, columns=["start_date", "end_date"]).assign(ticker=JOINER)
            membership = pd.concat([usual[usual["ticker"] != JOINER], own], ignore_index=True)
        monkeypatch.setattr(builder, "load_membership", lambda *a, **k: membership)
        raw = {name: raw_bars(seed) for seed, name in enumerate([*NAMES, LATER])}
        # Thin on one day in the middle of every window that is looked at below.
        raw[THIN].loc[INDEX[380:400], "volume"] = 1.0
        change(raw)
        if quarantines is not None:
            monkeypatch.setattr(builder, "load_quarantines", lambda *a, **k: quarantines)
        place = tmp_path / str(len(list(tmp_path.iterdir())))
        for name, frame in raw.items():
            write_stored(name, frame, place / "raw")
        panels = builder.build_panels(
            [*NAMES, LATER], cache_dir=place / "raw", vix=pd.Series(20.0, index=INDEX)
        )
        full = builder.save_panels(panels, place / "full")
        pd.DataFrame(0.0, index=INDEX, columns=FACTOR_COLUMNS).to_parquet(place / "factors.parquet")
        membership.to_csv(place / "membership.csv", index=False)
        tables = [place / "factors.parquet", place / "membership.csv"]
        return load_context(publish_development(full, *tables, place / "development"))

    return run


def test_a_name_that_joins_has_its_history_that_day(load):
    signal = evaluate_alpha(YEAR, load())[JOINER]
    assert signal.iloc[:JOINS].isna().all() and signal.iloc[JOINS:].notna().all()


def test_a_name_that_leaves_has_a_real_label_and_is_not_ranked_again(load):
    ctx = load()
    label = forward_returns(ctx.panels["close"], 5)[LEAVER]
    price = raw_bars(NAMES.index(LEAVER))["close"].to_numpy()
    assert label.iloc[LEAVES - 1] == pytest.approx(price[LEAVES + 5] / price[LEAVES] - 1)
    signal = evaluate_alpha(WEEK, ctx)[LEAVER]
    assert signal.iloc[LEAVES - 100 : LEAVES + 1].notna().all()
    assert signal.iloc[LEAVES + 1 :].isna().all()


def test_a_name_that_was_too_thin_for_a_while_keeps_its_long_windows(load):
    ctx = load()
    out = ctx.sectors[THIN].isna()
    assert 10 <= out.iloc[300:].sum() <= 40 and not out.iloc[-200:].any()
    signal = evaluate_alpha(parse("ts_mean(close, 252)"), ctx)[THIN]
    assert signal[out].isna().all() and signal[~out].iloc[252:].notna().all()


def test_a_price_that_is_not_real_stays_blank_also_outside_the_index(load):
    """The joiner is no member yet on any of these days."""

    def spoil(raw):
        raw[JOINER].loc[INDEX[50], "close"] *= 2  # outside its own bar
        raw[JOINER].loc[INDEX[60:63], "volume"] = 0.0  # a dead stock's repeats
        raw[JOINER].loc[INDEX[100:120], "close"] = 100.0
        raw[JOINER].loc[INDEX[100:120], ["high", "low"]] = [101.0, 99.0]

    foreign = pd.DataFrame(
        {"ticker": [JOINER], "start_date": INDEX[200], "end_date": INDEX[209], "reason": "x"}
    )
    close = load(spoil, foreign).panels["close"][JOINER]
    blank = {50, 60, 61, 62, *range(104, 120), *range(200, 210)}
    assert set(np.flatnonzero(close.isna())) == blank


FLOOR = pd.Timestamp("2004-01-01")


@pytest.mark.parametrize(
    ("spells", "blank"),
    [
        # The member left before the file begins, so the file is about another company. The
        # table knows no first day for BEAM, ADCT and APC, and it does for others.
        ([(FLOOR, INDEX[100])], range(N)),
        ([(INDEX[20], INDEX[100])], range(N)),
        # The file begins more than a year after the day the member joined.
        ([(pd.Timestamp("2010-01-04"), INDEX[300])], range(N)),
        # A later member of that name has its history from the day it joins.
        ([(FLOOR, INDEX[100]), (INDEX[400], pd.NaT)], range(400)),
        ([(pd.Timestamp("2010-01-04"), INDEX[300]), (INDEX[400], pd.NaT)], range(400)),
        # An ordinary member that listed late and has left keeps its prices.
        ([(FLOOR, INDEX[300])], range(200)),
    ],
    ids=["gone-floor", "gone", "late-file", "gone-rejoins", "late-file-rejoins", "ordinary"],
)
def test_the_next_holder_of_a_ticker_does_not_lend_its_prices(load, spells, blank):
    """The vendor files every price of a ticker under the company that has it now."""
    late = lambda raw: raw.update({JOINER: raw[JOINER].iloc[200:]})  # noqa: E731
    close = load(late, spells=spells).panels["close"]
    if len(blank) == N:
        assert JOINER not in close
    else:
        assert set(np.flatnonzero(close[JOINER].isna())) == set(blank)


def scale(bars, factor):
    """Other prices and the same dollars, because the liquidity floor looks at every name."""
    for field in ("open", "high", "low", "close"):
        bars[field] *= factor
    bars["volume"] /= factor


def test_market_series_are_about_the_eligible_names(load):
    """A name outside the index moves neither what the DSL reads nor what the model reads."""

    def jump(raw):
        wild = np.where(np.arange(N) % 2, 1.5, 1.0)
        wild[JOINS:] = 1.0
        scale(raw[JOINER], wild)

    calm, wild = load(), load(jump)
    before, after = (ctx.panels["close"][JOINER].iloc[101] for ctx in (calm, wild))
    assert after == pytest.approx(1.5 * before)
    for name, series in calm.market.items():
        pd.testing.assert_series_equal(series, wild.market[name])
    pd.testing.assert_frame_equal(context_frame(calm, calm.index), context_frame(wild, wild.index))
    # The same numbers as when every other price was blank.
    blanked = calm.panels["close"].where(calm.sectors.notna())
    for name, series in market_context(blanked, blanked.notna()).items():
        pd.testing.assert_series_equal(series, calm.market[name])


def test_a_name_outside_the_index_does_not_move_the_threshold_of_hump(load):
    def jump(raw):
        scale(raw[JOINER], np.where(np.arange(N) % 2, 1.5, 1.0))

    held = parse("hump(ts_returns(close, 5), 1)")
    first, second = (evaluate_alpha(held, ctx).drop(columns=JOINER) for ctx in (load(), load(jump)))
    pd.testing.assert_frame_equal(first.iloc[: JOINS - 10], second.iloc[: JOINS - 10])


def test_beta_and_the_share_of_leavers_are_about_the_eligible_names(load):
    calm = load()
    close = calm.panels["close"].copy()
    close[JOINER] = close[JOINER] * np.where(np.arange(N) % 2, 1.5, 1.0)
    close.iloc[JOINS - 2 :] = calm.panels["close"].iloc[JOINS - 2 :]
    signal = evaluate_alpha(WEEK, calm).iloc[: JOINS - 4]
    betas = [
        run_backtest(
            signal,
            prices.iloc[: JOINS - 4],
            calm.panels["dollar_volume"].iloc[: JOINS - 4],
            sectors=calm.sectors.iloc[: JOINS - 4],
        ).beta
        for prices in (calm.panels["close"], close)
    ]
    assert np.isfinite(betas[0]) and betas[0] == betas[1]

    members = pd.DataFrame({"ticker": [LEAVER], "start_date": INDEX[0], "end_date": INDEX[LEAVES]})
    ranked = calm.sectors.notna()
    share = ranked[LEAVER].sum() / ranked.to_numpy().sum()
    assert analyse(calm, members).leaver_cell_share == pytest.approx(share)


def test_later_days_change_nothing_before_them(load):
    """No price, no sector and no market series up to a day may depend on what follows it."""

    def later(raw):
        for seed, bars in enumerate(raw.values()):
            after = bars.index >= INDEX[450]
            scale(bars, np.where(after, np.random.default_rng(seed).uniform(0.5, 2, N), 1.0))
            bars.loc[after, "volume"] *= 3.0 * (seed % 3)

    before, after = load(), load(later)
    for name, frame in {**before.panels, "sectors": before.sectors}.items():
        other = after.sectors if name == "sectors" else after.panels[name]
        pd.testing.assert_frame_equal(frame.iloc[:450], other.iloc[:450])
    for name, series in before.market.items():
        pd.testing.assert_series_equal(series.iloc[:450], after.market[name].iloc[:450])


def test_a_name_that_joins_after_the_development_period_is_not_published(load):
    """It has prices from before. That it will be in the index one day is not known yet."""
    assert list(load().columns) == NAMES


def test_a_snapshot_with_blanked_prices_is_refused(load, monkeypatch):
    monkeypatch.setattr("data.panels_io.SNAPSHOT_SCHEMA_VERSION", 1)
    monkeypatch.setattr("data.publish.SNAPSHOT_SCHEMA_VERSION", 1)
    import data.panels_io as reader

    seen = []
    real = reader.verify_snapshot

    def as_now(snapshot, **kwargs):
        monkeypatch.undo()
        seen.append(snapshot)
        return real(snapshot, **kwargs)

    monkeypatch.setattr(reader, "verify_snapshot", as_now)
    with pytest.raises(SnapshotIntegrityError, match="unsupported snapshot schema 1"):
        load()
    assert seen


def pay(bars, day, dividend):
    """The raw price falls by the dividend and stays there. The holder lost nothing."""
    before = bars["close"].iloc[day - 1]
    fall = (before - dividend) / bars["close"].iloc[day]
    for field in ("open", "high", "low", "close"):
        bars.loc[bars.index[day:], field] *= fall
    bars.loc[bars.index[day], "divCash"] = dividend


def test_a_dividend_day_holds_the_dollars_that_were_paid(load):
    """100 shares at $99 on the day after $100, with $1 paid out: $9,900 changed hands."""
    kept = {}

    def change(raw):
        bars = raw[PAYER]
        scale(bars, 100.0 / bars["close"].iloc[349])
        pay(bars, 350, 1.0)
        bars.loc[INDEX[350], "volume"] = 100.0
        after = INDEX[400:]
        bars.loc[after, ["open", "high", "low", "close"]] /= 2
        bars.loc[after, "volume"] *= 2
        bars.loc[INDEX[400], "splitFactor"] = 2.0
        kept[PAYER] = bars["close"] * bars["volume"]

    panels = load(change).panels
    adjusted = panels["close"][PAYER] * panels["volume"][PAYER]
    assert adjusted.iloc[350] == pytest.approx(10_000)
    assert panels["dollar_volume"][PAYER].iloc[350] == pytest.approx(9_900)
    np.testing.assert_allclose(panels["dollar_volume"][PAYER], kept[PAYER], rtol=1e-6)
    move = panels["close"][PAYER].pct_change().abs().iloc[351]
    assert panels["amihud_illiq"][PAYER].iloc[351] == pytest.approx(move / kept[PAYER].iloc[351])


def test_the_liquidity_floor_and_the_book_use_the_dollars_that_were_paid(load):
    """A payout of 90% leaves a tenth of the dollars. The adjusted price hides that."""
    ctx = load(lambda raw: pay(raw[PAYER], 100, 0.9 * raw[PAYER]["close"].iloc[99]))
    assert ctx.sectors[PAYER].iloc[60:100].notna().all()
    assert ctx.sectors[PAYER].iloc[200:].isna().all()

    # Held all the same, to see what the book takes for its dollars.
    ctx = replace(ctx, sectors=ctx.sectors.assign(**{PAYER: "B"}))
    signal = evaluate_alpha(WEEK, ctx)
    book = trade_configurations({"week": signal}, signal, ctx, 0.0, 1)["ensemble"]
    raw = raw_bars(NAMES.index(PAYER))
    raw.loc[INDEX[100:], "close"] *= 0.1 * raw["close"].iloc[99] / raw["close"].iloc[100]
    real = (raw["close"] * raw["volume"]).rolling(20).mean().iloc[200:]
    limit = PortfolioConfig().max_participation * real / PortfolioConfig().capital
    held = book.weights[PAYER].abs().iloc[200:]
    assert (held <= limit * 1.0001).all()
    # On many days it has reached that limit, so this also notices shares.
    assert (held >= limit * 0.9999).mean() > 0.2
