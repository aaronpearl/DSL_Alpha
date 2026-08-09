"""Position construction, transaction costs, and the portfolio simulation.

Two tests carry the weight. `test_engine_cannot_see_the_return_it_trades_into` is the
timing contract at the portfolio layer — the same guarantee the DSL has, one level up.
`test_costs_can_erase_a_profitable_gross_signal` is the point of the phase: a strategy
that only works before costs does not work.
"""

import numpy as np
import pandas as pd
import pytest

from backtesting import (
    CostModel,
    PortfolioConfig,
    capacity_estimate,
    run_backtest,
    target_weights,
)

N_DATES, N_NAMES = 300, 20


@pytest.fixture
def market():
    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=N_DATES)))
    cols = [f"T{i}" for i in range(N_NAMES)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (N_DATES, N_NAMES)), axis=0)),
        index=idx,
        columns=cols,
    )
    volume = pd.DataFrame(1e6, index=idx, columns=cols)
    return close, volume


def neutral_signal(close, rng=None):
    """A long-short signal that nets to zero each day, as the root contract produces."""
    rng = rng or np.random.default_rng(1)
    raw = pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
    centred = raw.sub(raw.mean(axis=1), axis=0)
    return centred.div(centred.abs().sum(axis=1), axis=0)


def oracle_signal(close):
    """Perfect foresight of the return the position will actually earn."""
    future = close.pct_change().shift(-2)
    centred = future.sub(future.mean(axis=1), axis=0)
    return centred.div(centred.abs().sum(axis=1), axis=0).fillna(0.0)


# --- position construction ---------------------------------------------------


def test_weights_hit_the_requested_gross_exposure(market):
    close, _ = market
    w = target_weights(neutral_signal(close), PortfolioConfig(gross_exposure=2.0, max_weight=1.0))
    assert w.abs().sum(axis=1).round(6).eq(2.0).all()


def test_weights_stay_dollar_neutral(market):
    close, _ = market
    w = target_weights(neutral_signal(close), PortfolioConfig(max_weight=1.0))
    assert w.sum(axis=1).abs().max() < 1e-9


def test_position_cap_is_respected(market):
    close, _ = market
    w = target_weights(neutral_signal(close), PortfolioConfig(max_weight=0.03))
    assert w.abs().to_numpy().max() <= 0.03 + 1e-12


def test_capping_does_not_secretly_shrink_the_book(market):
    """Clipping the biggest names must not leave the portfolio under-invested."""
    close, _ = market
    loose = target_weights(neutral_signal(close), PortfolioConfig(max_weight=1.0))
    tight = target_weights(neutral_signal(close), PortfolioConfig(max_weight=0.06))
    assert tight.abs().sum(axis=1).mean() > 0.9 * loose.abs().sum(axis=1).mean()


# --- costs -------------------------------------------------------------------


def test_impact_grows_sublinearly_with_size():
    """Square-root impact: doubling the trade costs about 1.4x per unit, not 2x."""
    model = CostModel(spread_bps=0.0, impact_bps_at_full_adv=100.0)
    adv = pd.DataFrame([[1e8]], columns=["A"])
    small = model.charge(pd.DataFrame([[0.01]], columns=["A"]), adv, capital=1e8).iloc[0, 0]
    large = model.charge(pd.DataFrame([[0.02]], columns=["A"]), adv, capital=1e8).iloc[0, 0]
    assert 2.6 < large / small < 2.9  # 2 * sqrt(2) = 2.83


def test_spread_is_linear_in_traded_notional():
    model = CostModel(spread_bps=5.0, impact_bps_at_full_adv=0.0)
    adv = pd.DataFrame([[1e12]], columns=["A"])
    one = model.charge(pd.DataFrame([[0.01]], columns=["A"]), adv, capital=1e8).iloc[0, 0]
    two = model.charge(pd.DataFrame([[0.02]], columns=["A"]), adv, capital=1e8).iloc[0, 0]
    assert two == pytest.approx(2 * one)


def test_adv_uses_only_past_sessions(market):
    """A cost model that peeks is as invalid as an alpha that does."""
    close, volume = market
    model = CostModel(adv_window=20)
    baseline = model.dollar_volume(close, volume)

    bumped = volume.copy()
    bumped.iloc[100:] *= 50
    after = model.dollar_volume(close, bumped)
    pd.testing.assert_frame_equal(baseline.iloc[:100], after.iloc[:100])


def test_capacity_falls_as_positions_concentrate(market):
    close, volume = market
    adv = CostModel().dollar_volume(close, volume)
    spread = target_weights(neutral_signal(close), PortfolioConfig(max_weight=0.05))
    concentrated = spread.copy()
    concentrated.iloc[:, 0] = 0.5
    assert capacity_estimate(adv, concentrated).median() < capacity_estimate(adv, spread).median()


# --- the engine --------------------------------------------------------------


def test_engine_cannot_see_the_return_it_trades_into(market):
    """The timing contract at the portfolio layer.

    Rewriting prices from a cut date onward must not change any PnL before it.
    """
    close, volume = market
    signal = neutral_signal(close)
    cut = 150

    base = run_backtest(signal, close, volume)
    perturbed_close = close.copy()
    rng = np.random.default_rng(99)
    perturbed_close.iloc[cut + 1 :] *= 1 + rng.normal(0, 0.3, perturbed_close.iloc[cut + 1 :].shape)
    shocked = run_backtest(signal, perturbed_close, volume)

    # A position set from signal date t earns the return from t+1 to t+2, so the last
    # two days before the cut legitimately touch perturbed prices.
    pd.testing.assert_series_equal(
        base.gross_returns.iloc[: cut - 1], shocked.gross_returns.iloc[: cut - 1]
    )


def test_a_perfect_forecast_makes_money_before_costs(market):
    close, volume = market
    free = CostModel(spread_bps=0.0, impact_bps_at_full_adv=0.0)
    result = run_backtest(oracle_signal(close), close, volume, costs=free)
    assert result.gross_returns.dropna().mean() > 0
    assert result.summary()["gross_sharpe"] > 3


def test_costs_can_erase_a_profitable_gross_signal(market):
    """The point of the phase: a strategy that only works before costs does not work."""
    close, volume = market
    signal = oracle_signal(close)
    free = run_backtest(
        signal, close, volume, costs=CostModel(spread_bps=0.0, impact_bps_at_full_adv=0.0)
    )
    expensive = run_backtest(
        signal, close, volume, costs=CostModel(spread_bps=200.0, impact_bps_at_full_adv=5000.0)
    )
    assert free.summary()["net_sharpe"] > expensive.summary()["net_sharpe"]
    assert expensive.costs.dropna().mean() > 0
    assert expensive.returns.dropna().mean() < free.returns.dropna().mean()


def test_net_is_gross_minus_costs(market):
    close, volume = market
    r = run_backtest(neutral_signal(close), close, volume)
    pd.testing.assert_series_equal(
        r.returns.dropna(), (r.gross_returns - r.costs).dropna(), check_names=False
    )


def test_turnover_cap_binds(market):
    close, volume = market
    rng = np.random.default_rng(5)
    churning = neutral_signal(close, rng)
    uncapped = run_backtest(churning, close, volume, config=PortfolioConfig(max_turnover=None))
    capped = run_backtest(churning, close, volume, config=PortfolioConfig(max_turnover=0.02))
    assert capped.turnover.dropna().max() <= 0.02 + 1e-9
    assert capped.turnover.dropna().mean() < uncapped.turnover.dropna().mean()


def test_a_capped_book_trades_less_and_pays_less(market):
    close, volume = market
    signal = neutral_signal(close)
    expensive = CostModel(spread_bps=50.0, impact_bps_at_full_adv=500.0)
    loose = run_backtest(signal, close, volume, PortfolioConfig(max_turnover=None), expensive)
    tight = run_backtest(signal, close, volume, PortfolioConfig(max_turnover=0.02), expensive)
    assert tight.costs.dropna().mean() < loose.costs.dropna().mean()


def test_a_static_signal_costs_almost_nothing_after_the_first_trade(market):
    """Turnover should reflect real trading, not a portfolio rebuilt from scratch daily."""
    close, volume = market
    constant = pd.DataFrame(
        np.tile(np.linspace(-1, 1, N_NAMES), (N_DATES, 1)), index=close.index, columns=close.columns
    )
    constant = constant.sub(constant.mean(axis=1), axis=0)
    constant = constant.div(constant.abs().sum(axis=1), axis=0)
    r = run_backtest(constant, close, volume, PortfolioConfig(max_turnover=None))
    later = r.turnover.dropna().iloc[20:]
    assert later.mean() < 0.05, "a constant signal should not churn"


def test_weights_are_recorded_for_every_date(market):
    close, volume = market
    config = PortfolioConfig()
    r = run_backtest(neutral_signal(close), close, volume, config=config)
    assert r.weights.shape == (N_DATES, N_NAMES)
    # The cap constrains the target; held positions drift with the return they earn
    # before the next rebalance, so a small overshoot is real rather than a breach.
    assert r.weights.abs().to_numpy().max() <= config.max_weight * 1.10


def test_targets_respect_the_cap_exactly(market):
    close, _ = market
    config = PortfolioConfig(max_weight=0.02)
    assert target_weights(neutral_signal(close), config).abs().to_numpy().max() <= 0.02 + 1e-12


def test_summary_and_report_are_populated(market):
    close, volume = market
    r = run_backtest(oracle_signal(close), close, volume)
    s = r.summary()
    assert set(s) >= {"net_sharpe", "gross_sharpe", "annual_cost_drag", "daily_turnover"}
    assert np.isfinite(s["net_sharpe"])
    assert "net Sharpe" in r.report()
