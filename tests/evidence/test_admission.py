"""Which signals of a set are let into the pool, on panels whose answer is known.

Everything here goes through `build_library`, the loop behind `python -m library validate`.
Twenty unrelated signals, 200 names, 1,100 sessions. The first few predict; the rest do not.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from data.factors import FACTOR_COLUMNS
from dsl import FEATURES, Context, Type, parse
from validation.attribution import Attribution
from validation.pipeline import Thresholds, Verdict, build_library, decide
from validation.significance import Significance

T, N, SECTORS = 1100, 200, 10
DATES = pd.DatetimeIndex(list(pd.bdate_range("2004-01-01", periods=T)))
NAMES = [f"A{i:03d}" for i in range(N)]
FIELDS = [n for n, kind in FEATURES.items() if kind is Type.PANEL and n not in ("close", "volume")]
FIELDS = FIELDS[:20]


def world(seed, real, edge=0.0075, persistence=0.95):
    """Prices driven by the first `real` signals; `edge` is each one's daily return in vols."""
    rng = np.random.default_rng(seed)
    panels, drift = {}, np.zeros((T, N))
    for i, name in enumerate(FIELDS):
        shocks = rng.normal(size=(T, N)) * np.sqrt(1.0 - persistence**2)
        shocks[0] = rng.normal(size=N)
        values = lfilter([1.0], [1.0, -persistence], shocks, axis=0)
        panels[name] = pd.DataFrame(values, index=DATES, columns=NAMES)
        if i < real:
            drift[2:] += edge * values[:-2]
    moves = 0.015 * (rng.normal(size=(T, N)) + drift)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(moves, axis=0)), index=DATES, columns=NAMES)
    sectors = pd.DataFrame([[f"S{i % SECTORS}" for i in range(N)]] * T, index=DATES, columns=NAMES)
    ctx = Context(
        panels={
            "close": close,
            "volume": pd.DataFrame(1e8, index=DATES, columns=NAMES),
            **panels,
        },
        market={"vix": pd.Series(20.0, index=DATES)},
        sectors=sectors,
    )
    factors = pd.DataFrame(
        rng.normal(0.0, 0.008, (T, len(FACTOR_COLUMNS))), index=DATES, columns=FACTOR_COLUMNS
    )
    return ctx, factors


def admitted(ctx, factors, formulas):
    result = build_library(formulas, ctx, factors, n_trials=1, in_sample_ic=[0.01] * len(formulas))
    print(result.table().drop(columns="expression").round(3).to_string())
    return result


def judged(p_value, others=(), rejected_by=""):
    """The verdict on one candidate, decided together with `others`."""

    def candidate(p, reason=""):
        return Verdict(
            expression="x",
            alpha_hash="x",
            rejected_by=reason,
            significance=Significance(tstat=3.0, p_value=p),
            attribution=Attribution(0.001, 0.25, alpha_tstat=5.0, r_squared=0.0, n_obs=900),
        )

    verdicts = [candidate(p_value), *(candidate(p, rejected_by) for p in others)]
    decide(verdicts, Thresholds())
    return verdicts[0]


SIGNALS = [parse(f"cs_rank({name})") for name in FIELDS]


def test_real_signals_get_in_and_worthless_ones_stay_out():
    ctx, factors = world(seed=0, real=10)
    verdicts = admitted(ctx, factors, SIGNALS).verdicts
    found = sum(v.accepted for v in verdicts[:10])
    false = sum(v.accepted for v in verdicts[10:])
    print(f"found {found} of 10 real signals, let in {false} of 10 worthless ones")
    assert found >= 7
    assert false <= 1


def test_a_restatement_is_measured_but_not_turned_away():
    """Whether two signals say the same is a fact about the pool, not a reason to reject one."""
    ctx, factors = world(seed=0, real=1, edge=0.02)
    twin = parse(f"cs_rank(add({FIELDS[0]}, {FIELDS[0]}))")
    first, second = admitted(ctx, factors, [SIGNALS[0], twin]).verdicts
    assert first.accepted and second.accepted
    assert second.redundancy.max_correlation == pytest.approx(1.0)


def test_the_same_signal_is_harder_to_believe_when_more_were_tried():
    assert judged(0.03).accepted
    alone_among_many = judged(0.03, others=[0.5] * 30)
    assert alone_among_many.rejected_by == "not significant"


def test_candidates_that_failed_early_still_count_as_tried():
    """Otherwise a run full of flipped signs would make the survivors look better."""
    verdict = judged(0.03, others=[0.001] * 30, rejected_by="sign flipped out of sample")
    assert verdict.rejected_by == "not significant"


def test_the_stricter_rule_is_reported_and_does_not_decide():
    verdict = judged(0.05, others=[0.05] * 9)
    assert verdict.accepted and not verdict.strict_discovery


def test_a_missing_factor_result_is_a_rejection():
    verdict = Verdict("x", "x", significance=Significance(tstat=9.0, p_value=1e-9))
    decide([verdict], Thresholds())
    assert verdict.rejected_by == "too few sessions to attribute"


@pytest.mark.slow
def test_at_most_a_tenth_of_the_signals_let_in_are_worthless():
    """Averaged over sets, half real and half not, and over sets with nothing real in them."""
    false_share, found, any_let_in = [], [], []
    for seed in range(40):
        mixed = build(world(seed, real=10))
        false_share.append(sum(mixed[10:]) / max(sum(mixed), 1))
        found.append(sum(mixed[:10]) / 10)
        any_let_in.append(any(build(world(1000 + seed, real=0))))
    print(
        f"\nof the signals let in {np.mean(false_share):.1%} were worthless; "
        f"{np.mean(found):.0%} of the real ones were found; "
        f"{np.mean(any_let_in):.1%} of sets with nothing real let something in"
    )
    assert np.mean(false_share) <= 0.10
    assert np.mean(found) >= 0.60
    assert np.mean(any_let_in) <= 0.10


def build(panel):
    signs = [0.01] * len(SIGNALS)
    verdicts = build_library(SIGNALS, *panel, n_trials=1, in_sample_ic=signs).verdicts
    return [v.accepted for v in verdicts]
