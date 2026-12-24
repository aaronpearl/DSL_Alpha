"""Forward-return timing, alpha metrics, and the Monte Carlo / walk-forward tests.

Two tests carry most of the weight. `test_forward_returns_never_overlap_the_signal_date`
guards the one-day gap, an off-by-one that would inflate every downstream number
silently. `test_null_alpha_is_not_significant` calibrates the whole harness: if pure
noise scores as significant, no positive result from this system means anything.
"""

import numpy as np
import pandas as pd
import pytest

from backtesting import (
    alpha_correlation,
    deflated_sharpe_ratio,
    forward_returns,
    ic_half_life,
    ic_summary,
    information_ratio_from_ic,
    max_drawdown,
    monotonicity,
    quantile_labels,
    quantile_returns,
    quantile_turnover,
    rank_autocorrelation,
    rank_ic,
    sharpe,
    signal_half_life,
    spread_series,
)
from backtesting.metrics import (
    decay_profile,
    newey_west_tstat,
    rank_correlations,
    whole_ranks,
)
from dsl import parse
from validation import score, significance, walk_forward

N_DATES, N_NAMES = 400, 60


@pytest.fixture
def close():
    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=N_DATES)))
    cols = [f"T{i}" for i in range(N_NAMES)]
    steps = rng.normal(0.0004, 0.015, (N_DATES, N_NAMES))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=cols)


@pytest.fixture
def noise_signal(close):
    rng = np.random.default_rng(123)
    return pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)


def oracle_signal(close, horizon=5, gap=1):
    """A signal that is exactly the future return — the strongest possible alpha."""
    return forward_returns(close, horizon, gap)


# --- forward returns and the timing contract ---------------------------------


def test_forward_return_matches_the_timing_contract():
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=6)))
    close = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]}, index=idx)
    fwd = forward_returns(close, horizon=1, gap=1)
    # Signal on row 0 -> enter at row 1 (11) -> exit at row 2 (12).
    assert fwd["A"].iloc[0] == pytest.approx(12 / 11 - 1)
    assert fwd["A"].iloc[1] == pytest.approx(13 / 12 - 1)
    assert fwd["A"].iloc[-2:].isna().all()


def test_forward_returns_never_overlap_the_signal_date(close):
    """The decisive guard: the return window must start strictly after the signal.

    With gap=0 the return would begin at the same close the signal was computed from,
    which is the classic look-ahead. The two must differ.
    """
    gapped = forward_returns(close, horizon=1, gap=1)
    ungapped = forward_returns(close, horizon=1, gap=0)
    assert not gapped.iloc[:-3].equals(ungapped.iloc[:-3])
    # And the gapped version equals the ungapped one shifted back a day.
    pd.testing.assert_frame_equal(gapped.iloc[:-3], ungapped.shift(-1).iloc[:-3])


def test_horizon_and_gap_are_validated(close):
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(close, horizon=0)
    with pytest.raises(ValueError, match="gap"):
        forward_returns(close, horizon=1, gap=-1)


# --- IC ----------------------------------------------------------------------


def test_oracle_alpha_scores_near_perfect_ic(close):
    fwd = forward_returns(close, 5)
    ic = rank_ic(oracle_signal(close), fwd, min_names=10)
    assert ic.dropna().mean() > 0.99


def test_inverted_alpha_scores_near_minus_one(close):
    fwd = forward_returns(close, 5)
    ic = rank_ic(-oracle_signal(close), fwd, min_names=10)
    assert ic.dropna().mean() < -0.99


def test_noise_alpha_scores_near_zero(close, noise_signal):
    ic = rank_ic(noise_signal, forward_returns(close, 5), min_names=10)
    assert abs(ic.dropna().mean()) < 0.05


def test_ic_is_nan_when_the_cross_section_is_too_thin(close, noise_signal):
    ic = rank_ic(noise_signal, forward_returns(close, 5), min_names=N_NAMES + 1)
    assert ic.isna().all()


def test_ic_summary_reports_the_expected_fields(close, noise_signal):
    s = ic_summary(rank_ic(noise_signal, forward_returns(close, 5), 10), horizon=5)
    assert set(s) == {"mean", "std", "icir", "icir_ann", "t_stat", "hit_rate", "n_dates"}
    assert 0.0 <= s["hit_rate"] <= 1.0


def test_newey_west_widens_the_error_on_autocorrelated_data():
    """Overlapping returns inflate a naive t-stat; the HAC correction must shrink it."""
    rng = np.random.default_rng(0)
    shocks = rng.normal(size=600)
    overlapping = pd.Series(pd.Series(shocks).rolling(5).mean().dropna().to_numpy() + 0.05)
    naive = overlapping.mean() / (overlapping.std(ddof=1) / np.sqrt(len(overlapping)))
    corrected = newey_west_tstat(overlapping, lags=5)
    assert abs(corrected) < abs(naive)


# --- decay -------------------------------------------------------------------


def test_decay_profile_falls_away_from_the_signal_horizon(close):
    """An oracle for the 5-day return should score best at 5 days."""
    signal = oracle_signal(close, horizon=5)
    profile = decay_profile({h: rank_ic(signal, forward_returns(close, h), 10) for h in (1, 5, 20)})
    assert profile.loc[5, "mean"] > profile.loc[20, "mean"]


def test_ic_half_life_interpolates():
    profile = pd.DataFrame({"mean": [0.10, 0.08, 0.04, 0.01]}, index=[1, 2, 5, 10])
    profile.index.name = "horizon"
    assert 2 <= ic_half_life(profile) <= 5


def test_ic_half_life_is_nan_when_never_halving():
    profile = pd.DataFrame({"mean": [0.10, 0.099]}, index=[1, 2])
    profile.index.name = "horizon"
    assert np.isnan(ic_half_life(profile))


# --- quantiles ---------------------------------------------------------------


def test_quantile_labels_split_the_cross_section_evenly(noise_signal):
    labels = quantile_labels(noise_signal, 5)
    counts = labels.iloc[0].value_counts()
    assert set(counts.index) == {1.0, 2.0, 3.0, 4.0, 5.0}
    assert counts.max() - counts.min() <= 1


def test_oracle_quantiles_are_monotonic(close):
    fwd = forward_returns(close, 5)
    means = quantile_returns(oracle_signal(close), fwd, 5).mean()
    assert monotonicity(means) == pytest.approx(1.0)
    assert means.iloc[-1] > means.iloc[0]


def test_spread_is_positive_for_a_real_signal_and_flat_for_noise(close, noise_signal):
    fwd = forward_returns(close, 5)
    assert spread_series(oracle_signal(close), fwd, 5).mean() > 0
    assert abs(spread_series(noise_signal, fwd, 5).mean()) < 0.002


def test_sharpe_and_drawdown():
    steady = pd.Series([0.01] * 100)
    assert sharpe(steady, periods_per_year=252) > 0
    assert max_drawdown(steady) == pytest.approx(0.0)
    assert max_drawdown(pd.Series([0.1, -0.5, 0.1])) < -0.4


# --- turnover and stability --------------------------------------------------


def test_a_persistent_signal_has_high_rank_autocorrelation(close):
    persistent = close.rolling(20).mean()
    assert rank_autocorrelation(persistent, 1).mean() > 0.95


def test_a_random_signal_has_no_rank_autocorrelation(noise_signal):
    assert abs(rank_autocorrelation(noise_signal, 1).mean()) < 0.1


def test_turnover_is_near_total_for_a_random_signal(noise_signal):
    churn = quantile_turnover(noise_signal, 5).mean()
    assert churn > 0.7


def test_signal_half_life_is_short_for_noise_and_long_when_persistent(close, noise_signal):
    assert signal_half_life(noise_signal, max_lag=10) == 1.0
    assert signal_half_life(close.rolling(60).mean(), max_lag=5) != 1.0


# --- the calibration test ----------------------------------------------------


def test_null_alpha_is_not_significant(close, noise_signal):
    """If noise passes, nothing this system reports can be believed.

    A pure-noise signal must land near zero IC with a p-value that does not reject, and
    bootstrap intervals that straddle zero.
    """
    result = significance(rank_ic(noise_signal, forward_returns(close, 5), 10), 5)
    assert result.p_value > 0.05, "noise was declared significant"
    for block, (low, high) in result.intervals.items():
        assert low < 0 < high, f"the {block}-day interval excluded zero for noise"


def test_a_real_signal_is_significant(close, noise_signal):
    # Noise is added because a perfect forecast has the same IC every day, and no t.
    signal = oracle_signal(close) + 0.1 * noise_signal
    ic = rank_ic(signal, forward_returns(close, 5), 10)
    result = significance(ic, 5)
    assert result.p_value < 1e-6
    assert all(low < ic.mean() < high for low, high in result.intervals.values())


def test_intervals_are_missing_when_the_series_is_too_short():
    result = significance(pd.Series([0.1, 0.2, 0.15]), 5)
    assert np.isnan(list(result.intervals.values())).all()


# --- walk-forward ------------------------------------------------------------


def test_walk_forward_folds_are_ordered_and_disjoint(close, noise_signal):
    result = walk_forward(noise_signal, forward_returns(close, 5), 5, n_folds=3, min_train=100)
    folds = result.folds
    assert len(folds) == 3
    assert (folds["test_start"].diff().dropna() > pd.Timedelta(0)).all()
    assert (folds["test_start"] > folds["train_start"]).all()


def test_walk_forward_retains_a_real_signal_out_of_sample(close):
    result = walk_forward(
        oracle_signal(close), forward_returns(close, 5), 5, n_folds=3, min_train=100
    )
    assert result.mean_oos_ic > 0.9
    assert result.oos_hit_rate == 1.0
    assert result.decay_ratio == pytest.approx(1.0, abs=0.1)


def test_walk_forward_does_not_retain_noise(close, noise_signal):
    result = walk_forward(noise_signal, forward_returns(close, 5), 5, n_folds=4, min_train=100)
    assert abs(result.mean_oos_ic) < 0.05


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_the_earlier_part_of_a_fold_knows_nothing_of_the_later_one(close, horizon):
    """Its last label is known on the session before the test block opens: no later, or it
    leaks, and no earlier, or a session is wasted."""
    signal = close.pct_change(5)

    def folds(prices):
        labels = forward_returns(prices, horizon)
        return walk_forward(signal, labels, horizon, n_folds=3, min_train=100).folds

    before = folds(close)
    for k, start in before["test_start"].items():
        changed = close.copy()
        changed.loc[start:] *= np.linspace(0.5, 2.0, close.shape[1])
        assert folds(changed).loc[k, "is_mean_ic"] == before.loc[k, "is_mean_ic"]
        known = close.index.get_loc(before.loc[k, "train_end"]) + 1 + horizon
        assert known == close.index.get_loc(start) - 1


def test_walk_forward_needs_enough_history(close, noise_signal):
    result = walk_forward(noise_signal, forward_returns(close, 5), 5, n_folds=5, min_train=10_000)
    assert len(result.folds) == 0


# --- redundancy and multiple testing -----------------------------------------


def test_alpha_correlation_is_one_against_itself_and_zero_against_noise(close, noise_signal):
    other = noise_signal.iloc[::-1].set_axis(noise_signal.index)
    assert alpha_correlation(noise_signal, noise_signal, 10) == pytest.approx(1.0)
    assert abs(alpha_correlation(noise_signal, other, 10)) < 0.1


def test_many_correlations_at_once_are_the_ones_of_each_pair():
    """With ties, a flat signal, an empty one, and gaps that differ, agree or leave few names."""
    rng = np.random.default_rng(5)
    values = rng.normal(size=(9, 70, 40))
    values[0] = values[0].round()
    values[1] = -values[0]
    values[2][:, 12:] = np.nan
    values[3][:, :25] = np.nan
    values[4][rng.random((70, 40)) < 0.3] = np.nan
    values[5][::2] = np.nan
    values[6] = 1.0
    values[7] = np.nan
    signals = [pd.DataFrame(rows) for rows in values]
    ranks = [whole_ranks(signal) for signal in signals]
    one_by_one = [[alpha_correlation(a, b, 10) for b in signals] for a in signals]
    together = rank_correlations(ranks, ranks, 10)
    np.testing.assert_allclose(together, one_by_one, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rank_correlations(ranks[:2], ranks[3:], 10), together[:2, 3:])
    assert np.isnan(together[2, 3]) and np.isfinite(together[0, 5])


def test_deflated_sharpe_is_on_the_right_scale():
    """A strong result from a single trial must be believable, not rejected.

    The order-statistic threshold is expressed in units of the sampling dispersion of
    a Sharpe estimate. Comparing it against a raw per-period Sharpe rejects everything
    regardless of merit — a bug the relative comparisons below cannot catch.
    """
    strong_daily_sr = 0.10  # roughly 1.6 annualised
    assert deflated_sharpe_ratio(strong_daily_sr, n_trials=1, n_obs=1706) > 0.95
    assert deflated_sharpe_ratio(strong_daily_sr, n_trials=251, n_obs=1706) > 0.5
    # A marginal result, heavily searched, should not survive.
    assert deflated_sharpe_ratio(0.02, n_trials=50_000, n_obs=1706) < 0.1


def test_deflated_sharpe_accepts_an_explicit_trial_dispersion():
    wide = deflated_sharpe_ratio(0.10, 251, 1706, trial_sr_std=0.05)
    narrow = deflated_sharpe_ratio(0.10, 251, 1706, trial_sr_std=0.005)
    assert narrow > wide, "tightly clustered trials set a lower bar to clear"


def test_deflated_sharpe_falls_as_more_candidates_are_tried():
    single = deflated_sharpe_ratio(0.08, n_trials=1, n_obs=1000)
    many = deflated_sharpe_ratio(0.08, n_trials=10_000, n_obs=1000)
    assert single > many
    assert 0.0 <= many <= 1.0


def test_fundamental_law_scales_with_breadth():
    assert information_ratio_from_ic(0.03, 400) == pytest.approx(0.6)
    assert information_ratio_from_ic(0.03, 100) < information_ratio_from_ic(0.03, 400)


# --- end to end --------------------------------------------------------------


def test_score_reports_every_section(dsl_context):
    report = score(
        parse("cs_rank(ts_returns(close, 5))"),
        dsl_context,
        horizons=(1, 5),
        primary=5,
        walk_forward_folds=2,
    )
    assert report.expression == "cs_rank(ts_returns(close, 5))"
    assert report.complexity == 3
    assert np.isfinite(report.ic["mean"])
    assert report.significance.tstat == pytest.approx(report.ic["t_stat"])
    assert "IC(5d)" in report.summary() and "60-day blocks" in report.summary()


def test_score_respects_the_execution_gap(dsl_context):
    """score() must pair the signal with gapped returns, not same-day ones."""
    close = dsl_context.panels["close"]
    peeking = forward_returns(close, 5, gap=0)  # starts at the signal's own close
    report = score(
        parse("cs_rank(ts_returns(close, 5))"),
        dsl_context,
        horizons=(5,),
        primary=5,
        walk_forward_folds=0,
    )
    signal = __import__("dsl").evaluate_alpha(parse("cs_rank(ts_returns(close, 5))"), dsl_context)
    leaky_ic = rank_ic(signal, peeking, 10).mean()
    assert report.ic["mean"] != pytest.approx(leaky_ic, abs=1e-12)
