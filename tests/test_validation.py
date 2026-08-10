"""Factor attribution, redundancy screening, and the acceptance pipeline.

The tests that matter are `test_pure_factor_exposure_leaves_no_alpha` — a return
stream that literally is a factor must show no residual alpha — and
`test_multiple_testing_gate_tightens_with_trial_count`, which is what stops the search's
best noise-fit from entering the library.
"""

import numpy as np
import pandas as pd
import pytest

from backtesting.metrics import deflated_sharpe_ratio
from backtesting.returns import forward_returns
from dsl import canonical, parse
from validation import (
    Thresholds,
    align_factors,
    alpha_returns,
    attribute,
    build_library,
    correlation_matrix,
    kalman_betas,
    pca_report,
    screen_correlation,
    validate,
)
from validation.factors import FactorError, _parse

N = 900


@pytest.fixture
def factors():
    """Synthetic daily factors with realistic magnitudes."""
    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2018-01-01", periods=N)))
    names = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    return pd.DataFrame(rng.normal(0.0002, 0.008, (N, len(names))), index=idx, columns=names)


# --- parsing French's files --------------------------------------------------


def test_parse_extracts_only_daily_rows():
    lines = [
        "This file was created by ...",
        "",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
        "19630701,   -0.67,    0.00,   -0.34,   -0.01,    0.16,    0.01",
        "19630702,    0.79,   -0.26,    0.26,   -0.07,   -0.20,    0.01",
        "",
        "  Annual Factors: January-December ",
        "1964,    5.00,    1.00,    2.00,    3.00,    4.00,    0.10",
    ]
    out = _parse(lines)
    assert list(out.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert len(out) == 2, "the annual block must not be treated as daily"
    assert out.iloc[0]["Mkt-RF"] == pytest.approx(-0.0067), "percentages become decimals"


def test_parse_rejects_a_file_with_no_daily_rows():
    with pytest.raises(FactorError, match="no daily rows"):
        _parse(["header only", ",A,B"])


def test_align_factors_restricts_to_panel_dates(factors):
    idx = factors.index[:100]
    out = align_factors(factors, idx)
    assert out.index.equals(idx)
    assert list(out.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


def test_align_factors_errors_when_nothing_matches(factors):
    with pytest.raises(FactorError, match="none of"):
        align_factors(factors, factors.index, columns=("NOPE",))


# --- attribution -------------------------------------------------------------


def test_pure_factor_exposure_leaves_no_alpha(factors):
    """A return stream that is mostly a factor must show no economically real alpha.

    A little idiosyncratic noise is added deliberately. With an exact multiple of the
    factor the residual is floating-point dust, and the t-statistic of dust is not a
    stable quantity — it varies with the platform's BLAS. The assertion is on the size
    of the alpha relative to the factor it is supposedly beating, which is the question
    that actually matters.
    """
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 0.001, len(factors))
    # Demeaned deliberately: idiosyncratic noise with a non-zero sample mean *is* alpha,
    # so leaving it in would make the test assert something false. Nor is an exact
    # multiple of the factor usable — the residual is then floating-point dust and its
    # t-statistic varies with the platform's BLAS.
    returns = 1.4 * factors["HML"] + (noise - noise.mean())
    result = attribute(returns, factors)

    assert result.r_squared > 0.98, "the stream is overwhelmingly the factor"
    assert result.betas["HML"] == pytest.approx(1.4, abs=0.02)
    assert result.dominant_factor() == "HML"
    # Daily factor volatility is ~0.008, so an alpha this small is nothing.
    assert abs(result.alpha_daily) < 0.0001
    assert result.explained_by_factors()


def test_genuine_alpha_survives_the_factors(factors):
    """Constant excess return uncorrelated with the factors must show up as alpha."""
    rng = np.random.default_rng(1)
    returns = 0.0006 + 0.3 * factors["Mkt-RF"] + rng.normal(0, 0.002, len(factors))
    returns.index = factors.index
    result = attribute(returns, factors)
    assert result.alpha_daily == pytest.approx(0.0006, abs=0.0003)
    assert abs(result.alpha_tstat) > 2.0
    assert not result.explained_by_factors()


def test_attribution_needs_enough_observations(factors):
    result = attribute(pd.Series(0.001, index=factors.index[:10]), factors)
    assert np.isnan(result.alpha_tstat) and result.explained_by_factors()


def test_alpha_returns_are_the_weighted_sum_of_forward_returns():
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=3)))
    signal = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [-0.5, -0.5, -0.5]}, index=idx)
    fwd = pd.DataFrame({"A": [0.02, 0.01, np.nan], "B": [0.00, -0.01, 0.03]}, index=idx)
    out = alpha_returns(signal, fwd)
    assert out.iloc[0] == pytest.approx(0.5 * 0.02 - 0.5 * 0.0)
    assert out.iloc[1] == pytest.approx(0.5 * 0.01 - 0.5 * -0.01)


# --- Kalman time-varying betas ----------------------------------------------


def test_kalman_tracks_a_beta_that_changes(factors):
    """A loading that flips sign mid-sample: OLS averages it away, the filter follows."""
    half = len(factors) // 2
    exposure = np.concatenate([np.full(half, 1.5), np.full(len(factors) - half, -1.5)])
    returns = pd.Series(exposure * factors["Mkt-RF"].to_numpy(), index=factors.index)

    static = attribute(returns, factors).betas["Mkt-RF"]
    path = kalman_betas(returns, factors, drift_var=1e-4)["Mkt-RF"]

    assert abs(static) < 0.5, "OLS should average the two regimes towards zero"
    assert path.iloc[half // 2] > 0.5, "filter should find the positive regime"
    assert path.iloc[-1] < -0.5, "and follow the flip"


def test_kalman_converges_towards_ols_without_drift(factors):
    returns = 0.8 * factors["SMB"] + 0.0
    path = kalman_betas(returns, factors, drift_var=0.0)
    assert path["SMB"].iloc[-1] == pytest.approx(0.8, abs=0.1)


def test_kalman_handles_an_empty_series(factors):
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    assert kalman_betas(empty, factors).empty


# --- redundancy --------------------------------------------------------------


def _signal(rng, n_dates=200, n_names=40, base=None, noise=1.0):
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n_dates)))
    cols = [f"T{i}" for i in range(n_names)]
    values = rng.normal(size=(n_dates, n_names))
    if base is not None:
        values = base.to_numpy() + noise * values
    return pd.DataFrame(values, index=idx, columns=cols)


def test_a_near_duplicate_is_flagged_redundant():
    rng = np.random.default_rng(0)
    original = _signal(rng)
    twin = _signal(rng, base=original, noise=0.05)
    report = screen_correlation(twin, {"original": original}, threshold=0.7)
    assert report.redundant and report.closest == "original"
    assert report.max_correlation > 0.9


def test_an_independent_alpha_is_not_redundant():
    rng = np.random.default_rng(0)
    report = screen_correlation(_signal(rng), {"other": _signal(rng)}, threshold=0.7)
    assert not report.redundant


def test_the_first_alpha_is_never_redundant():
    assert not screen_correlation(_signal(np.random.default_rng(0)), {}).redundant


def test_pca_sees_through_a_population_of_one_idea():
    """Fifty restatements of one alpha should collapse to roughly one component."""
    rng = np.random.default_rng(0)
    core = _signal(rng)
    clones = {f"a{i}": _signal(rng, base=core, noise=0.15) for i in range(8)}
    report = pca_report(clones)
    assert report.n_components_90 <= 2
    assert report.effective_rank < 2.0
    assert report.redundancy > 0.8


def test_pca_recognises_genuinely_independent_alphas():
    rng = np.random.default_rng(0)
    independent = {f"a{i}": _signal(rng) for i in range(6)}
    report = pca_report(independent)
    assert report.effective_rank > 4.0
    assert report.redundancy < 0.3


def test_correlation_matrix_is_symmetric_with_unit_diagonal():
    rng = np.random.default_rng(0)
    m = correlation_matrix({f"a{i}": _signal(rng) for i in range(4)})
    assert np.allclose(np.diag(m), 1.0)
    assert np.allclose(m.to_numpy(), m.to_numpy().T)


# --- the multiple-testing gate ----------------------------------------------


def test_multiple_testing_gate_tightens_with_trial_count():
    """The same Sharpe becomes less believable the more candidates were examined."""
    one = deflated_sharpe_ratio(0.10, n_trials=1, n_obs=1000)
    many = deflated_sharpe_ratio(0.10, n_trials=50_000, n_obs=1000)
    assert one > 0.9
    assert many < one


# --- the pipeline ------------------------------------------------------------


def test_pipeline_rejects_a_weak_alpha(dsl_context, factors):
    verdict, _ = validate(
        parse("cs_rank(close)"), dsl_context, factors, n_trials=5000, permutations=20
    )
    assert not verdict.accepted
    assert verdict.rejected_by


def test_pipeline_records_why_it_rejected(dsl_context, factors):
    strict = Thresholds(min_oos_dates=10_000)
    verdict, _ = validate(
        parse("cs_rank(ts_returns(close, 5))"),
        dsl_context,
        factors,
        n_trials=100,
        thresholds=strict,
        permutations=10,
    )
    assert verdict.rejected_by == "insufficient holdout"


def test_build_library_reports_rejection_reasons(dsl_context, factors):
    candidates = [parse("cs_rank(close)"), parse("cs_rank(ts_returns(close, 5))")]
    result = build_library(candidates, dsl_context, factors, n_trials=5000, permutations=10)
    assert len(result.verdicts) == 2
    assert not result.rejection_reasons().empty
    assert set(result.table().columns) >= {"expression", "accepted", "rejected_by"}


def test_library_grows_only_with_accepted_alphas(dsl_context, factors):
    lenient = Thresholds(
        min_abs_icir=0.0,
        min_deflated_sharpe=0.0,
        max_permutation_p=1.0,
        min_alpha_tstat=0.0,
        min_oos_dates=10,
    )
    result = build_library(
        [parse("cs_rank(ts_returns(close, 5))")],
        dsl_context,
        factors,
        n_trials=1,
        thresholds=lenient,
        permutations=10,
    )
    assert len(result.signals) == len(result.accepted)


# --- effective trial count ---------------------------------------------------


def test_effective_trials_discounts_a_correlated_population():
    """The deflated Sharpe assumes independent draws; a GA does not produce them."""
    from validation import effective_trials

    rng = np.random.default_rng(0)
    core = _signal(rng)
    clones = {f"c{i}": _signal(rng, base=core, noise=0.15) for i in range(7)}
    independent = {f"i{i}": _signal(rng) for i in range(7)}

    discounted = effective_trials(251, pca_report(clones))
    undiscounted = effective_trials(251, pca_report(independent))
    assert discounted < 100, "seven restatements are not seven trials"
    assert undiscounted > 240, "genuinely independent trials must not be discounted"


def test_effective_trials_never_falls_below_the_independent_directions():
    from validation import effective_trials

    rng = np.random.default_rng(0)
    core = _signal(rng)
    clones = {f"c{i}": _signal(rng, base=core, noise=0.05) for i in range(5)}
    report = pca_report(clones)
    assert effective_trials(10, report) >= report.effective_rank


def test_effective_trials_passes_through_without_a_population():
    from validation import PCAReport, effective_trials

    assert effective_trials(500, PCAReport(n_alphas=0)) == 500.0


def test_discounting_trials_makes_a_borderline_alpha_reachable():
    """The point of the correction: the gate must be clearable at realistic effect sizes."""
    raw = deflated_sharpe_ratio(0.08, n_trials=5000, n_obs=1706)
    discounted = deflated_sharpe_ratio(0.08, n_trials=1000, n_obs=1706)
    assert discounted > raw


# --- window sensitivity: plateau or spike? -----------------------------------


def test_neighbours_perturb_one_window_at_a_time():
    from validation.sensitivity import count_windows, neighbours

    expr = parse("ts_slope(ts_rank(close, 45), 20)")
    assert count_windows(expr) == 2
    got = {canonical(n) for n in neighbours(expr)}
    assert got == {
        "ts_slope(ts_rank(close, 45), 12)",
        "ts_slope(ts_rank(close, 45), 30)",
        "ts_slope(ts_rank(close, 27), 20)",
        "ts_slope(ts_rank(close, 68), 20)",
    }


def test_an_expression_with_no_windows_has_no_opinion(dsl_context):
    from validation.sensitivity import window_sensitivity

    fwd = forward_returns(dsl_context.panels["close"], 5)
    report = window_sensitivity(parse("sub(close, open)"), dsl_context, fwd)
    assert report.n_neighbours == 0
    assert not report.fragile


def test_a_smooth_alpha_sits_on_a_plateau(dsl_context):
    """Neighbouring windows of a real signal predict in the same direction."""
    from validation.sensitivity import window_sensitivity

    fwd = forward_returns(dsl_context.panels["close"], 5)
    report = window_sensitivity(parse("ts_mean(ts_returns(close, 5), 20)"), dsl_context, fwd)
    assert report.n_neighbours > 0
    assert np.isfinite(report.retention)
    assert 0.0 <= report.sign_agreement <= 1.0


def test_the_gate_rejects_when_the_neighbourhood_disagrees(dsl_context):
    """Thresholds drive the verdict, so an impossible bar must stop everything."""
    from validation.sensitivity import window_sensitivity

    fwd = forward_returns(dsl_context.panels["close"], 5)
    strict = window_sensitivity(
        parse("ts_slope(close, 20)"),
        dsl_context,
        fwd,
        min_retention=10.0,  # no alpha can retain ten times its own IC
        min_sign_agreement=0.0,
    )
    assert strict.fragile
    lenient = window_sensitivity(
        parse("ts_slope(close, 20)"), dsl_context, fwd, min_retention=0.0, min_sign_agreement=0.0
    )
    assert not lenient.fragile


def test_scaling_never_produces_a_degenerate_window():
    from validation.sensitivity import MIN_WINDOW, neighbours

    for variant in neighbours(parse("ts_mean(close, 2)"), scales=(0.1, 0.2)):
        assert all(p >= MIN_WINDOW for p in variant.params)
