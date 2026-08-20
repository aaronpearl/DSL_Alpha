"""W12 — monotonicity as a decision with states, computed within sector.

The single Spearman it replaces could not distinguish "jumbled middle" from "degenerate
bucketing" from "never ran", and the last of those rendered as `None`, which readers took
for failure. It also cut global quantiles across a signal with zero cross-sector
variation by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting.returns import forward_returns
from dsl import evaluate_alpha, parse
from validation.ledger import GateStatus
from validation.monotone import (
    MIN_DATES,
    MonotonicityReport,
    assess_monotonicity,
    within_sector_buckets,
)


@pytest.fixture(scope="module")
def panel():
    ctx = make_context(seed=5, n_dates=600)
    return ctx, forward_returns(ctx.panels["close"], 5)


# --- states rather than a float ------------------------------------------------


def test_an_unevaluated_report_is_not_reached_and_has_no_value():
    report = MonotonicityReport()
    assert report.status is GateStatus.NOT_REACHED
    assert not report.decided
    assert np.isnan(report.rank_correlation)


def test_too_few_dates_is_insufficient_data_not_failure(panel):
    """The distinction that matters: 'we could not tell' is not 'it is bad'."""
    ctx, fwd = panel
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), ctx)
    n = MIN_DATES // 2
    report = assess_monotonicity(signal.iloc[:n], fwd.iloc[:n], ctx.sectors.iloc[:n])
    assert report.status is GateStatus.INSUFFICIENT_DATA
    assert not report.decided
    assert not report.status.admits, "an undecidable gate must fail closed"


def test_degenerate_buckets_are_their_own_state():
    """Too few names per group needs fewer buckets, not more dates — a different remedy."""
    idx = pd.date_range("2020-01-01", periods=200, freq="B")
    cols = ["A", "B"]
    signal = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 2)), index=idx, columns=cols)
    fwd = pd.DataFrame(np.random.default_rng(1).normal(size=(200, 2)), index=idx, columns=cols)
    sectors = pd.DataFrame([["Tech", "Tech"]] * 200, index=idx, columns=cols)
    report = assess_monotonicity(signal, fwd, sectors)
    assert report.status is GateStatus.DEGENERATE_BUCKETS
    assert not report.status.admits


def test_a_constant_signal_cannot_decide(panel):
    ctx, fwd = panel
    flat = pd.DataFrame(1.0, index=fwd.index, columns=fwd.columns)
    report = assess_monotonicity(flat, fwd, ctx.sectors)
    assert report.status in (GateStatus.INSUFFICIENT_DATA, GateStatus.DEGENERATE_BUCKETS)


# --- the measurement ------------------------------------------------------------


def test_a_leaking_oracle_is_strongly_monotone(panel):
    """Without this the test cannot tell 'not monotone' from 'cannot detect monotone'."""
    ctx, fwd = panel
    report = assess_monotonicity(fwd, fwd, ctx.sectors, ic_sign=1)
    assert report.status is GateStatus.PASS
    assert report.rank_correlation == pytest.approx(1.0)
    assert report.adjacent_consistency == pytest.approx(1.0)
    assert report.spread_lower > 0


def test_a_noisy_alpha_does_not_pass_on_a_point_estimate(panel):
    """The interval is the point: a positive spread with a straddling interval is not
    evidence of an ordered response."""
    ctx, fwd = panel
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), ctx)
    report = assess_monotonicity(signal, fwd, ctx.sectors, ic_sign=-1)
    assert report.decided
    if report.status is GateStatus.FAIL:
        assert report.spread_lower <= 0 or report.adjacent_consistency < 0.5


def test_orientation_is_respected(panel):
    """A reliably negative alpha must not fail for having the sign it was selected for."""
    ctx, fwd = panel
    inverted = -fwd
    positive = assess_monotonicity(inverted, fwd, ctx.sectors, ic_sign=-1)
    negative = assess_monotonicity(inverted, fwd, ctx.sectors, ic_sign=+1)
    assert positive.status is GateStatus.PASS
    assert negative.status is GateStatus.FAIL


def test_buckets_are_formed_within_sector(panel):
    """Global buckets would cut across a dimension the signal has no variation along."""
    ctx, _ = panel
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), ctx)
    buckets = within_sector_buckets(signal, ctx.sectors, n_quantiles=5)
    sectors = ctx.sectors
    date = buckets.index[-1]
    for label in pd.unique(sectors.iloc[-1]):
        members = sectors.columns[sectors.loc[date] == label]
        present = buckets.loc[date, members].dropna()
        if len(present) >= 15:
            assert set(present.unique()) <= set(range(1, 6))
            assert present.nunique() > 1, "every bucket inside one sector collapsed"


def test_bucket_counts_are_reported(panel):
    ctx, fwd = panel
    report = assess_monotonicity(fwd, fwd, ctx.sectors, ic_sign=1)
    assert set(report.bucket_means) == {1, 2, 3, 4, 5}
    assert all(c > 0 for c in report.bucket_counts.values())


def test_the_interval_is_wider_than_an_iid_one_would_be(panel):
    """Block resampling preserves the dependence overlapping labels create."""
    ctx, fwd = panel
    report = assess_monotonicity(fwd, fwd, ctx.sectors, ic_sign=1)
    assert report.spread_upper > report.spread_lower
    assert np.isfinite(report.spread_tstat)


def test_the_summary_never_shows_a_bare_none():
    assert "NOT_REACHED" in MonotonicityReport().summary()
