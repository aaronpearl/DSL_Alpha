"""Position construction, transaction costs, and the portfolio simulation.

Two tests carry the weight. `test_engine_cannot_see_the_return_it_trades_into` is the
timing contract at the portfolio layer — the same guarantee the DSL has, one level up.
`test_costs_can_erase_a_profitable_gross_signal` is the point of the phase: a strategy
that only works before costs does not work.
"""

from dataclasses import replace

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
    baseline = model.average_dollars(close * volume)

    bumped = volume.copy()
    bumped.iloc[100:] *= 50
    after = model.average_dollars(close * bumped)
    pd.testing.assert_frame_equal(baseline.iloc[:100], after.iloc[:100])


def test_capacity_falls_as_positions_concentrate(market):
    close, volume = market
    adv = CostModel().average_dollars(close * volume)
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

    base = run_backtest(signal, close, close * volume)
    perturbed_close = close.copy()
    rng = np.random.default_rng(99)
    perturbed_close.iloc[cut + 1 :] *= 1 + rng.normal(0, 0.3, perturbed_close.iloc[cut + 1 :].shape)
    shocked = run_backtest(signal, perturbed_close, perturbed_close * volume)

    # A position set from signal date t earns the return from t+1 to t+2, so the last
    # two days before the cut legitimately touch perturbed prices.
    pd.testing.assert_series_equal(
        base.gross_returns.iloc[: cut - 1], shocked.gross_returns.iloc[: cut - 1]
    )


def test_a_perfect_forecast_makes_money_before_costs(market):
    close, volume = market
    free = CostModel(spread_bps=0.0, impact_bps_at_full_adv=0.0)
    result = run_backtest(oracle_signal(close), close, close * volume, costs=free)
    assert result.gross_returns.dropna().mean() > 0
    assert result.summary()["gross_sharpe"] > 3


def test_costs_can_erase_a_profitable_gross_signal(market):
    """The point of the phase: a strategy that only works before costs does not work."""
    close, volume = market
    signal = oracle_signal(close)
    free = run_backtest(
        signal, close, close * volume, costs=CostModel(spread_bps=0.0, impact_bps_at_full_adv=0.0)
    )
    expensive = run_backtest(
        signal,
        close,
        close * volume,
        costs=CostModel(spread_bps=200.0, impact_bps_at_full_adv=5000.0),
    )
    assert free.summary()["net_sharpe"] > expensive.summary()["net_sharpe"]
    assert expensive.costs.dropna().mean() > 0
    assert expensive.returns.dropna().mean() < free.returns.dropna().mean()


def test_net_is_gross_minus_costs(market):
    close, volume = market
    r = run_backtest(neutral_signal(close), close, close * volume)
    pd.testing.assert_series_equal(
        r.returns.dropna(), (r.gross_returns - r.costs).dropna(), check_names=False
    )


def test_turnover_cap_binds(market):
    close, volume = market
    rng = np.random.default_rng(5)
    churning = neutral_signal(close, rng)
    uncapped = run_backtest(
        churning, close, close * volume, config=PortfolioConfig(max_turnover=None)
    )
    capped = run_backtest(
        churning, close, close * volume, config=PortfolioConfig(max_turnover=0.02)
    )
    assert capped.turnover.dropna().max() <= 0.02 + 1e-9
    assert capped.turnover.dropna().mean() < uncapped.turnover.dropna().mean()


def test_a_capped_book_trades_less_and_pays_less(market):
    close, volume = market
    signal = neutral_signal(close)
    expensive = CostModel(spread_bps=50.0, impact_bps_at_full_adv=500.0)
    loose = run_backtest(
        signal, close, close * volume, PortfolioConfig(max_turnover=None), expensive
    )
    tight = run_backtest(
        signal, close, close * volume, PortfolioConfig(max_turnover=0.02), expensive
    )
    assert tight.costs.dropna().mean() < loose.costs.dropna().mean()


def test_a_static_signal_costs_almost_nothing_after_the_first_trade(market):
    """Turnover should reflect real trading, not a portfolio rebuilt from scratch daily."""
    close, volume = market
    constant = pd.DataFrame(
        np.tile(np.linspace(-1, 1, N_NAMES), (N_DATES, 1)), index=close.index, columns=close.columns
    )
    constant = constant.sub(constant.mean(axis=1), axis=0)
    constant = constant.div(constant.abs().sum(axis=1), axis=0)
    r = run_backtest(constant, close, close * volume, PortfolioConfig(max_turnover=None))
    later = r.turnover.dropna().iloc[20:]
    assert later.mean() < 0.05, "a constant signal should not churn"


def test_weights_are_recorded_for_every_date(market):
    close, volume = market
    config = PortfolioConfig()
    r = run_backtest(neutral_signal(close), close, close * volume, config=config)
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
    r = run_backtest(oracle_signal(close), close, close * volume)
    s = r.summary()
    assert set(s) >= {"net_sharpe", "gross_sharpe", "annual_cost_drag", "daily_turnover"}
    assert np.isfinite(s["net_sharpe"])
    assert "net Sharpe" in r.report()


def test_delisting_returns_are_never_assumed_silently(market):
    close, volume = market
    result = run_backtest(oracle_signal(close), close, close * volume)
    assert result.delisting_provenance == "not modelled"
    assert result.summary()["annual_delisting_adjustment"] == 0.0


def test_explicit_delisting_returns_require_provenance(market):
    close, volume = market
    delistings = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    with pytest.raises(ValueError, match="provenance"):
        run_backtest(
            oracle_signal(close),
            close,
            close * volume,
            delisting_returns=delistings,
        )


def test_explicit_delisting_adjustment_is_reported(market):
    close, volume = market
    signal = neutral_signal(close)
    delistings = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    delistings.iloc[100, 0] = -0.5
    result = run_backtest(
        signal,
        close,
        close * volume,
        delisting_returns=delistings,
        delisting_provenance="CRSP DLRET extract 2026-08-15",
    )
    assert result.delisting_provenance.startswith("CRSP")
    assert result.delisting_adjustment.abs().sum() > 0


# --- the risk model ----------------------------------------------------------


def _risk_panels(n=300, seed=0):
    """Two names with deliberately different volatilities, in two sectors."""
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n)))
    cols = ["QUIET", "WILD", "MID", "CALM"]
    vols = {"QUIET": 0.005, "WILD": 0.045, "MID": 0.015, "CALM": 0.006}
    close = pd.DataFrame(
        {c: 100 * np.exp(np.cumsum(rng.normal(0, v, n))) for c, v in vols.items()},
        index=idx,
        columns=cols,
    )
    volume = pd.DataFrame(1e7, index=idx, columns=cols)
    sectors = pd.DataFrame([["A", "A", "B", "B"]] * n, index=idx, columns=cols)
    return close, volume, sectors


def test_inverse_vol_scaling_shrinks_the_volatile_name():
    """A unit of signal in a 4.5%-a-day name is not a unit of signal in a 0.5% one."""
    from backtesting.risk import inverse_vol_scale, trailing_volatility

    close, _, _ = _risk_panels()
    signal = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    scaled = inverse_vol_scale(signal, trailing_volatility(close)).dropna()

    assert scaled["WILD"].mean() < scaled["QUIET"].mean()


def test_the_volatility_floor_stops_a_halted_name_exploding():
    """A stock that stopped moving would otherwise divide to an enormous position."""
    from backtesting.risk import MIN_ANNUAL_VOL, trailing_volatility

    close, _, _ = _risk_panels()
    close["QUIET"] = 100.0  # perfectly flat
    assert trailing_volatility(close)["QUIET"].dropna().min() >= MIN_ANNUAL_VOL


def test_sector_risk_parity_moves_gross_toward_the_calmer_sector():
    from backtesting.risk import sector_risk_parity, trailing_volatility

    close, _, sectors = _risk_panels()
    vol = trailing_volatility(close)
    weights = pd.DataFrame(0.25, index=close.index, columns=close.columns)
    weights[["WILD", "MID"]] *= -1  # a real book is long and short

    balanced = sector_risk_parity(weights, sectors, vol).dropna()
    # Sector A holds the wildest name, so it should end up with less gross than B.
    gross_a = balanced[["QUIET", "WILD"]].abs().sum(axis=1)
    gross_b = balanced[["MID", "CALM"]].abs().sum(axis=1)
    assert gross_a.mean() < gross_b.mean()


def test_sector_risk_parity_preserves_total_gross():
    """It reallocates risk between sectors; it must not quietly change leverage."""
    from backtesting.risk import sector_risk_parity, trailing_volatility

    close, _, sectors = _risk_panels()
    weights = pd.DataFrame(0.25, index=close.index, columns=close.columns)
    weights[["WILD", "MID"]] *= -1
    balanced = sector_risk_parity(weights, sectors, trailing_volatility(close))

    before = weights.abs().sum(axis=1)
    after = balanced.abs().sum(axis=1)
    usable = after > 0
    assert np.allclose(after[usable], before[usable], rtol=1e-9)


def test_capacity_is_enforced_not_merely_reported():
    """The estimate existed and nothing acted on it."""
    from backtesting.risk import capacity_cap

    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=10)))
    weights = pd.DataFrame({"A": [0.5] * 10}, index=idx)
    adv = pd.DataFrame({"A": [1e6] * 10}, index=idx)

    capped = capacity_cap(weights, adv, capital=1e8, max_participation=0.05)
    assert (capped["A"] <= 0.05 * 1e6 / 1e8 + 1e-12).all()


def test_beta_is_measured_against_the_universe():
    from backtesting.risk import book_beta

    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    market = pd.Series(rng.normal(0, 0.01, 200), index=idx)

    assert book_beta(2.0 * market, market) == pytest.approx(2.0, rel=1e-6)
    assert book_beta(pd.Series(rng.normal(0, 0.01, 200), index=idx), market) == pytest.approx(
        0.0, abs=0.2
    )


def test_concentration_counts_effective_names():
    from backtesting.risk import concentration

    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=5)))
    spread = pd.DataFrame(0.25, index=idx, columns=list("ABCD"))
    lumpy = pd.DataFrame({"A": [0.97] * 5, "B": [0.01] * 5, "C": [0.01] * 5, "D": [0.01] * 5})
    lumpy.index = idx

    assert concentration(spread)["effective_names"] == pytest.approx(4.0)
    assert concentration(lumpy)["effective_names"] < 1.2


# --- costs the first net number used to be missing ---------------------------


def test_impact_scales_with_the_names_volatility():
    """A flat coefficient overcharges quiet mega-caps and undercharges volatile names —
    which is exactly where a cross-sectional signal's tail positions sit."""
    from backtesting.costs import CostModel
    from backtesting.risk import trailing_volatility

    close, _, _ = _risk_panels()
    multiplier = CostModel().impact_multiplier(trailing_volatility(close)).dropna()
    assert multiplier["WILD"].mean() > multiplier["QUIET"].mean()


def test_no_volatility_leaves_the_impact_charge_unchanged():
    from backtesting.costs import CostModel

    assert CostModel().impact_multiplier(None) == 1.0


def test_the_short_book_is_financed():
    """Omitting borrow flatters every net number."""
    from backtesting.costs import CostModel

    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=252)))
    weights = pd.DataFrame({"A": [0.5] * 252, "B": [-0.5] * 252}, index=idx)

    annual = CostModel().borrow_charge(weights, capital=1e8).sum()
    assert annual == pytest.approx(0.5 * 40 / 1e4, rel=0.02)


def test_a_long_only_book_pays_no_borrow():
    from backtesting.costs import CostModel

    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=10)))
    weights = pd.DataFrame({"A": [0.5] * 10}, index=idx)
    assert CostModel().borrow_charge(weights, capital=1e8).sum() == 0.0


def test_the_backtest_reports_beta_and_concentration():
    from backtesting import PortfolioConfig, run_backtest

    close, volume, sectors = _risk_panels(n=400)
    rng = np.random.default_rng(1)
    signal = pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
    signal = signal.sub(signal.mean(axis=1), axis=0)

    result = run_backtest(signal, close, close * volume, config=PortfolioConfig(), sectors=sectors)
    assert np.isfinite(result.beta)
    assert result.concentration["effective_names"] > 0
    assert 0.0 <= result.turnover_cap_binding <= 1.0
    assert "beta" in result.report()
    for beta, warned in ((0.10, False), (0.11, True), (-0.11, True)):
        assert ("unhedged market exposure" in replace(result, beta=beta).report()) == warned
