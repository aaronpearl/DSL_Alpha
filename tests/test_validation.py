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
from data.factors import FACTOR_COLUMNS, FactorError, _parse, factors_on_realization
from dsl import canonical, parse
from validation import (
    Thresholds,
    alpha_returns,
    attribute,
    build_library,
    correlation_matrix,
    kalman_betas,
    pca_report,
    screen_correlation,
    validate,
)

N = 900


@pytest.fixture
def factors():
    """Synthetic daily factors with realistic magnitudes."""
    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2002-01-01", periods=N)))
    draws = rng.normal(0.0002, 0.008, (N, len(FACTOR_COLUMNS)))
    return pd.DataFrame(draws, index=idx, columns=FACTOR_COLUMNS)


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


def test_a_signal_gets_the_factor_row_of_the_session_it_is_paid_on(factors):
    calendar = pd.DatetimeIndex(factors.index)
    out = factors_on_realization(factors, calendar[:100], calendar)
    assert out.index.equals(calendar[:100])
    np.testing.assert_array_equal(out.to_numpy(), factors.iloc[2:102].to_numpy())

    last = factors_on_realization(factors, calendar[-3:], calendar)
    assert last.notna().all(axis=1).tolist() == [True, False, False], "not paid yet"


def test_a_missing_factor_column_is_an_error(factors):
    calendar = pd.DatetimeIndex(factors.index)
    with pytest.raises(FactorError, match="missing.*NOPE"):
        factors_on_realization(factors, calendar, calendar, columns=("HML", "NOPE"))


def test_a_signal_date_off_the_calendar_is_an_error(factors):
    calendar = pd.DatetimeIndex(factors.index)
    with pytest.raises(FactorError, match="calendar"):
        factors_on_realization(factors, calendar, calendar[1:])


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


# --- orientation must not be chosen on the test segment ----------------------


def _oos_setup(seed=11, n_dates=900):
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    ctx = make_context(seed=seed, n_dates=n_dates)
    rng = np.random.default_rng(seed)
    factors = pd.DataFrame(
        rng.normal(0, 0.008, (len(ctx.index), len(FACTOR_COLUMNS))),
        index=ctx.index,
        columns=FACTOR_COLUMNS,
    )
    return ctx, factors


def test_orientation_comes_from_the_in_sample_sign():
    """Flipping the sign to whichever makes the test Sharpe positive is a selection.

    It is one binary degree of freedom chosen on the holdout — mild individually, and
    exactly the class of decision every other gate in this pipeline exists to prevent.
    """
    from validation.pipeline import validate

    ctx, factors = _oos_setup()
    expr = parse("ts_returns(close, 5)")

    positive, _ = validate(expr, ctx, factors, n_trials=10, in_sample_ic=+0.01, permutations=20)
    negative, _ = validate(expr, ctx, factors, n_trials=10, in_sample_ic=-0.01, permutations=20)
    assert positive.orientation == +1.0
    assert negative.orientation == -1.0


def test_an_alpha_that_reverses_out_of_sample_is_rejected_not_flipped():
    """The old code turned this alpha around and scored it as a success."""
    from backtesting.metrics import rank_ic
    from backtesting.returns import forward_returns
    from dsl import evaluate_alpha
    from validation.pipeline import validate

    ctx, factors = _oos_setup()
    expr = parse("ts_returns(close, 5)")
    oos_ic = rank_ic(evaluate_alpha(expr, ctx), forward_returns(ctx.panels["close"], 5)).mean()

    # Claim the opposite sign in sample, so the out-of-sample result contradicts it.
    verdict, _ = validate(
        expr, ctx, factors, n_trials=10, in_sample_ic=-np.sign(oos_ic), permutations=20
    )
    assert verdict.rejected_by == "sign flipped out of sample"
    assert not verdict.accepted
    assert not verdict.sign_agrees


def test_orienting_without_an_in_sample_sign_costs_double_the_trials():
    """If the flip is taken on the test segment anyway, it has to be charged for."""
    from validation.gates import STRICT_GATES
    from validation.pipeline import validate

    ctx, factors = _oos_setup()
    expr = parse("ts_returns(close, 5)")
    # The deflated Sharpe is a Tier-2 question and is absent from the default ordering,
    # so the trial charge only exists on the strict per-alpha path.
    priced, _ = validate(
        expr, ctx, factors, n_trials=100, in_sample_ic=None, permutations=20, gates=STRICT_GATES
    )
    known, _ = validate(
        expr, ctx, factors, n_trials=100, in_sample_ic=+0.01, permutations=20, gates=STRICT_GATES
    )
    assert priced.n_trials_charged == pytest.approx(2 * known.n_trials_charged)


# --- what the multiple-testing gate is charged -------------------------------


def test_trials_are_charged_on_the_segment_actually_tested():
    """Search trials were spent on training data, which costs nothing on a fresh segment.

    What inflates results here is the number of candidates scored *here*, discounted for
    how much they repeat one another.
    """
    from library.validate import charged_trials
    from validation.redundancy import PCAReport

    independent = PCAReport(
        explained_variance_ratio=np.full(50, 1 / 50), n_alphas=50, n_components_90=45
    )
    assert charged_trials(300, independent) == pytest.approx(300, rel=0.05)

    # A population that is really one idea cannot be charged as 300 hypotheses.
    ratios = np.array([0.97] + [0.03 / 49] * 49)
    redundant = PCAReport(explained_variance_ratio=ratios, n_alphas=50, n_components_90=1)
    assert charged_trials(300, redundant) < 60


def test_sharpe_dispersion_is_measured_not_assumed():
    """The deflated Sharpe wants the spread of Sharpes across trials, which we can see."""
    from library.validate import population_sharpe_dispersion

    index = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(0)
    tight = [pd.Series(rng.normal(0, 0.01, 600), index=index) for _ in range(20)]
    spread = [pd.Series(rng.normal(m, 0.01, 600), index=index) for m in rng.normal(0, 0.004, 20)]

    assert population_sharpe_dispersion(spread) > population_sharpe_dispersion(tight)
    assert population_sharpe_dispersion(tight[:1]) is None


def test_a_measured_dispersion_changes_the_verdict():
    """Otherwise passing it through would be decoration."""
    from backtesting.metrics import deflated_sharpe_ratio

    lenient = deflated_sharpe_ratio(0.06, n_trials=500, n_obs=900, trial_sr_std=0.01)
    strict = deflated_sharpe_ratio(0.06, n_trials=500, n_obs=900, trial_sr_std=0.05)
    assert lenient > strict


# --- the walk-forward result is now gated on --------------------------------


def test_an_alpha_that_cannot_hold_its_sign_across_folds_is_rejected():
    from validation.pipeline import Thresholds, validate

    ctx, factors = _oos_setup()
    impossible = Thresholds(min_walk_forward_agreement=1.01)
    verdict, _ = validate(
        parse("ts_returns(close, 5)"),
        ctx,
        factors,
        n_trials=2,
        thresholds=impossible,
        in_sample_ic=+0.01,
        permutations=20,
    )
    assert verdict.rejected_by in {"unstable across folds", "weak out-of-sample ic"}


# --- shrinkage stops noise inflating the independent-idea count -------------


def test_shrinkage_pulls_a_noisy_correlation_matrix_toward_the_identity():
    """Noise spreads the eigenvalue spectrum, which understates redundancy."""
    from validation.redundancy import shrink_correlation

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (40, 40))
    corr = pd.DataFrame(np.corrcoef(noise))
    shrunk = shrink_correlation(corr, n_obs=45)

    off_diagonal = ~np.eye(40, dtype=bool)
    assert (
        np.abs(shrunk.to_numpy()[off_diagonal]).mean()
        < np.abs(corr.to_numpy()[off_diagonal]).mean()
    )
    assert np.allclose(np.diag(shrunk.to_numpy()), 1.0)


def test_shrinkage_is_a_no_op_when_observations_are_plentiful():
    from validation.redundancy import shrink_correlation

    corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]])
    assert shrink_correlation(corr, n_obs=100_000).to_numpy() == pytest.approx(
        corr.to_numpy(), abs=1e-4
    )


# --- thresholds are measured, not chosen -------------------------------------


def test_a_calibration_records_where_it_came_from():
    """A threshold without its provenance is a round number with better manners."""
    from data.thresholds import Calibration
    from validation.calibration import calibrate

    samples = np.array([0.01, 0.02, 0.05, 0.08, 0.12, 0.15])
    c = calibrate(samples, "abs_icir", "test null", snapshot="2026-01-01", segment="train")
    assert isinstance(c, Calibration)
    assert c.value == pytest.approx(np.percentile(samples, 95))
    assert c.null and c.snapshot and c.computed_at
    assert set(c.quantiles) == {"p50", "p75", "p90", "p95", "p99"}


def test_calibrating_on_nothing_is_an_error_not_a_silent_default():
    from validation.calibration import calibrate

    with pytest.raises(ValueError, match="no usable samples"):
        calibrate(np.array([]), "abs_icir", "empty null")


def test_the_recorded_threshold_is_the_one_the_gates_use():
    """Computing a calibration nobody reads is the failure mode this repo has hit four
    times. Assert the wiring, not just the arithmetic."""
    from data.thresholds import calibrated_or_default, is_calibrated
    from validation.pipeline import Thresholds

    if not is_calibrated("abs_icir"):
        pytest.skip("no calibration recorded in this checkout")
    # The search's own screen was removed along with the quantile term it existed to
    # avoid paying for, so the out-of-sample gate is the only reader left.
    assert Thresholds().min_abs_icir == pytest.approx(calibrated_or_default("abs_icir", -1.0))


def test_an_uncalibrated_threshold_falls_back_rather_than_failing():
    from data.thresholds import calibrated_or_default

    assert calibrated_or_default("no_such_statistic", 0.42) == 0.42


def test_the_shuffled_return_null_destroys_the_signal_relationship(dsl_context):
    """If block-resampling the returns left real IC intact, the null would be no null."""
    from dsl import evaluate_alpha
    from validation.calibration import shuffled_return_null

    signal = evaluate_alpha(parse("cs_rank(ts_returns(close, 5))"), dsl_context)
    samples = shuffled_return_null(signal, dsl_context, n_iter=15, seed=0)
    assert samples.size > 0
    assert np.isfinite(samples).all()
    assert (samples >= 0).all(), "the null is on |ICIR|"


# --- what the redundancy is made of ------------------------------------------


def test_redundancy_is_attributed_to_shared_structure(dsl_context):
    """`skeleton_diversity` says how much the population repeats itself, not what it
    repeats. The ts_slope monoculture was found twice by reading a table by eye."""
    from dsl import evaluate_alpha
    from validation.attribution_report import redundancy_attribution, summarise

    family = {
        text: evaluate_alpha(parse(text), dsl_context)
        for text in (
            "cs_rank(ts_slope(close, 60))",
            "cs_rank(ts_slope(high, 60))",
            "cs_rank(ts_slope(low, 60))",
        )
    }
    family["cs_rank(ts_mean(volume, 20))"] = evaluate_alpha(
        parse("cs_rank(ts_mean(volume, 20))"), dsl_context
    )

    attribution = redundancy_attribution(family, threshold=0.7)
    assert not attribution.empty
    tokens = set(attribution.token)
    assert "ts_slope" in tokens, "the shared operator must be named"
    assert "60" in tokens, "and the shared window"
    assert isinstance(summarise(attribution), str)


def test_attribution_is_empty_when_nothing_is_redundant(dsl_context):
    from dsl import evaluate_alpha
    from validation.attribution_report import redundancy_attribution, summarise

    unrelated = {
        text: evaluate_alpha(parse(text), dsl_context)
        for text in ("cs_rank(ts_returns(close, 5))", "cs_rank(ts_mean(rsi, 20))")
    }
    attribution = redundancy_attribution(unrelated, threshold=0.99)
    assert attribution.empty
    assert "nothing to attribute" in summarise(attribution)


# --- two tiers ----------------------------------------------------------------


def test_tier1_does_not_ask_whether_you_would_trade_it_alone():
    """Judging alphas one at a time when the value of a pool is collective is what
    produces a library of thousands and zero acceptances. At a bar of ~2.0 annualised the
    deflated Sharpe asks 'would I trade this alone?', which nobody intends to."""
    from validation.gates import STRICT_GATES, TIER1_GATES, gate_deflated_sharpe

    assert gate_deflated_sharpe not in TIER1_GATES
    assert gate_deflated_sharpe in STRICT_GATES
    assert len(TIER1_GATES) == len(STRICT_GATES) - 1


def test_the_orderings_share_their_gates():
    """Two tiers, one set of checks. Separate implementations would drift."""
    from validation.gates import STRICT_GATES, TIER1_GATES

    assert set(TIER1_GATES) < set(STRICT_GATES)


def test_gates_run_cheapest_first():
    """An alpha failing on coverage must not cost a thousand permutations to find out."""
    from validation.gates import TIER1_GATES, gate_coverage, gate_ic, gate_permutation

    order = list(TIER1_GATES)
    assert order.index(gate_coverage) < order.index(gate_ic)
    assert order.index(gate_ic) < order.index(gate_permutation)


def test_an_ordering_is_data_not_control_flow():
    """The point of the split: a caller chooses the sequence."""
    from validation.gates import TIER1_GATES, gate_coverage

    ctx, factors = _oos_setup()
    only_coverage, _ = validate(
        parse("ts_returns(close, 5)"),
        ctx,
        factors,
        n_trials=10,
        in_sample_ic=+0.01,
        gates=(gate_coverage,),
    )
    # With one cheap gate and nothing else, anything with enough dates is admitted.
    assert only_coverage.accepted or only_coverage.rejected_by == "insufficient holdout"
    assert len(TIER1_GATES) > 1


def test_tier1_admits_more_than_the_strict_path(dsl_context):
    """The whole point of the split — the permissive tier has to be permissive."""
    from validation.gates import STRICT_GATES

    ctx, factors = _oos_setup()
    expr = parse("ts_returns(close, 5)")
    tier1, _ = validate(expr, ctx, factors, n_trials=5000, in_sample_ic=+0.01, permutations=20)
    strict, _ = validate(
        expr, ctx, factors, n_trials=5000, in_sample_ic=+0.01, permutations=20, gates=STRICT_GATES
    )
    # With a large trial count the strict path fails the correction; Tier 1 does not ask.
    if strict.rejected_by == "fails multiple-testing correction":
        assert tier1.rejected_by != "fails multiple-testing correction"
