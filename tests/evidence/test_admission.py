"""Which signals of a set are let into the pool, on panels whose answer is known.

Everything here goes through `build_library`, the loop behind `python -m library validate`.
Twenty unrelated signals, 200 names, 1,100 sessions. The first few predict; the rest do not.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from data.factors import FACTOR_COLUMNS
from dsl import FEATURES, Context, Type, canonical, parse
from library.validate import pick_ideas
from validation.attribution import Attribution
from validation.gates import measure_attribution
from validation.pipeline import Thresholds, Verdict, build_library, decide
from validation.significance import Significance, discoveries

T, N, SECTORS = 1100, 200, 10
DATES = pd.DatetimeIndex(list(pd.bdate_range("2004-01-01", periods=T)))
NAMES = [f"A{i:03d}" for i in range(N)]
FIELDS = [n for n, kind in FEATURES.items() if kind is Type.PANEL and n not in ("close", "volume")]
FIELDS = FIELDS[:20]
COPIES = [i < 10 for i in range(20)]


def slow_signal(rng, persistence):
    """One value per name and day, each day mostly the day before."""
    shocks = rng.normal(size=(T, N)) * np.sqrt(1.0 - persistence**2)
    shocks[0] = rng.normal(size=N)
    return lfilter([1.0], [1.0, -persistence], shocks, axis=0)


def market(moves, fields, factors):
    """A context whose prices make these daily moves, and the factor file beside it."""

    def frame(values):
        return pd.DataFrame(values, index=DATES, columns=NAMES)

    ctx = Context(
        panels={
            "close": frame(100.0 * np.exp(np.cumsum(moves, axis=0))),
            "volume": frame(1e8),
            **{name: frame(values) for name, values in fields.items()},
        },
        market={"vix": pd.Series(20.0, index=DATES)},
        sectors=frame([[f"S{i % SECTORS}" for i in range(N)]] * T),
    )
    return ctx, pd.DataFrame(factors, index=DATES, columns=FACTOR_COLUMNS)


def world(seed, real, edge=0.0075, persistence=0.95):
    """Prices driven by the first `real` signals; `edge` is each one's daily return in vols."""
    rng = np.random.default_rng(seed)
    fields, drift = {}, np.zeros((T, N))
    for i, name in enumerate(FIELDS):
        fields[name] = slow_signal(rng, persistence)
        if i < real:
            drift[2:] += edge * fields[name][:-2]
    moves = 0.015 * (rng.normal(size=(T, N)) + drift)
    return market(moves, fields, rng.normal(0.0, 0.008, (T, len(FACTOR_COLUMNS))))


def priced_factor_world(seed):
    """Half the fields copy one characteristic that a known factor pays for; half are noise.

    The copies predict returns and add nothing to the factor, so nothing here should get in.
    """
    rng = np.random.default_rng(seed)
    characteristic, premium = slow_signal(rng, 0.99), rng.normal(0.13, 1.0, T)
    fields = {
        name: slow_signal(rng, 0.95) * (0.4 if copy else 1.0) + (characteristic if copy else 0.0)
        for name, copy in zip(FIELDS, COPIES, strict=True)
    }
    moves = 0.015 * rng.normal(size=(T, N))
    moves[2:] += 0.004 * premium[2:, None] * characteristic[:-2]
    factors = rng.normal(0.0, 0.008, (T, len(FACTOR_COLUMNS)))
    factors[:, 0] = 0.008 * premium
    return market(moves, fields, factors)


def admitted(ctx, factors, formulas):
    result = build_library(formulas, ctx, factors, n_trials=1, in_sample_ic=[0.01] * len(formulas))
    print(result.table().drop(columns="expression").round(3).to_string())
    return result


def candidate(p_value, alpha_t=5.0, reason=""):
    """A measured candidate: how sure its IC is, and how sure the gain beyond the factors."""
    return Verdict(
        expression="x",
        alpha_hash="x",
        rejected_by=reason,
        significance=Significance(tstat=3.0, p_value=p_value),
        attribution=Attribution(0.001, 0.25, alpha_tstat=alpha_t, r_squared=0.0, n_obs=900),
    )


def judged(first, others=(), earlier=()):
    """The verdict on one candidate, decided together with `others`."""
    decide([first, *others], Thresholds(), earlier)
    return first


SIGNALS = [parse(f"cs_rank({name})") for name in FIELDS]
#: Each field again as it was 80 days before, by when it has forgotten its old values.
TWICE = SIGNALS + [parse(f"cs_rank(ts_delay({name}, 80))") for name in FIELDS]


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
    assert judged(candidate(0.03)).accepted
    alone_among_many = judged(candidate(0.03), others=[candidate(0.5) for _ in range(30)])
    assert alone_among_many.rejected_by == "not significant"


def test_candidates_that_failed_early_still_count_as_tried():
    """Otherwise a run full of flipped signs would make the survivors look better."""
    failed = [candidate(0.001, reason="sign flipped out of sample") for _ in range(30)]
    assert judged(candidate(0.03), others=failed).rejected_by == "not significant"


def test_candidates_judged_in_earlier_runs_still_count_as_tried():
    """Otherwise judging them one at a time would let in what judging them together does not."""
    assert judged(candidate(0.03), earlier=[0.5] * 30).rejected_by == "not significant"


def test_signals_the_factors_explain_do_not_make_the_rest_easier_to_believe():
    """Their ICs are real, so counting those as finds would loosen the bar for the others."""
    clones = [candidate(1e-9, alpha_t=0.3) for _ in range(40)]
    worthless = [candidate(0.04, alpha_t=2.1), *(candidate(0.5, alpha_t=0.5) for _ in range(39))]
    decide([*clones, *worthless], Thresholds())
    assert {v.rejected_by for v in clones} == {"explained by known factors"}
    assert {v.rejected_by for v in worthless} == {"not significant"}


def test_a_gain_the_factors_leave_must_be_as_sure_as_the_ic():
    """A t-statistic of 2.1 is enough for one alpha alone and not for one of forty."""
    others = [candidate(0.5) for _ in range(39)]
    verdict = judged(candidate(1e-9, alpha_t=2.1), others)
    assert verdict.rejected_by == "not significant beyond the factors"
    assert judged(candidate(1e-9, alpha_t=2.1)).accepted


def test_a_verdict_says_what_it_was_held_to():
    first = judged(candidate(0.03), others=[candidate(0.5) for _ in range(3)], earlier=[0.9])
    assert (first.decision_p, first.judged_with) == (0.03, 5)
    assert first.p_bar == pytest.approx(0.10 / 5)


def test_the_stricter_rule_is_reported_and_does_not_decide():
    verdict = judged(candidate(0.05), others=[candidate(0.05) for _ in range(9)])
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
        mixed, _ = build(world, seed, real=10)
        false_share.append(sum(mixed[10:]) / max(sum(mixed), 1))
        found.append(sum(mixed[:10]) / 10)
        any_let_in.append(any(build(world, 1000 + seed, real=0)[0]))
    print(
        f"\nof the signals let in {np.mean(false_share):.1%} were worthless; "
        f"{np.mean(found):.0%} of the real ones were found; "
        f"{np.mean(any_let_in):.1%} of sets with nothing real let something in"
    )
    assert np.mean(false_share) <= 0.10
    assert np.mean(found) >= 0.60
    assert np.mean(any_let_in) <= 0.10


@pytest.mark.slow
def test_copies_of_a_known_factor_do_not_let_worthless_signals_in(monkeypatch):
    # Only what decides, for speed. The rest is stored and read by nobody here.
    monkeypatch.setattr("validation.gates.MEASUREMENTS", (measure_attribution,))
    noise_let_in, any_let_in = [], []
    for seed in range(40):
        accepted, _ = build(priced_factor_world, seed, TWICE)
        noise_let_in.append(accepted[~np.array(COPIES * 2)].any())
        any_let_in.append(accepted.any())
    print(
        f"\na worthless signal got in on {np.mean(noise_let_in):.1%} of sets, "
        f"anything at all on {np.mean(any_let_in):.1%}"
    )
    assert np.mean(any_let_in) <= 0.10


def build(make, seed, formulas=SIGNALS, **details):
    """What `library validate` does with these formulas: which of them it lets in.

    The best of each idea is picked on search days, here another draw of the same market, and
    judged on the admission days. A copy gets the answer of its idea.
    """
    stored = pd.DataFrame(
        {"alpha_hash": range(len(formulas)), "expression": [canonical(f) for f in formulas]}
    )
    ideas, _ = pick_ideas(stored, make(seed + 10**6, **details)[0], len(stored), show=False)
    picked = [formulas[idea.row.alpha_hash] for idea in ideas]
    signs = [0.01] * len(picked)
    pool = build_library(picked, *make(seed, **details), n_trials=1, in_sample_ic=signs)
    let_in = np.zeros(len(formulas), dtype=bool)
    for idea, verdict in zip(ideas, pool.verdicts, strict=True):
        let_in[[idea.row.alpha_hash, *(copy.alpha_hash for copy in idea.copies)]] = verdict.accepted
    return let_in, pool.verdicts


@pytest.mark.parametrize("single_bridge", [True, False], ids=["one-blend", "chain"])
def test_weaker_blends_do_not_join_two_distinct_predictors(single_bridge):
    """One common blend in a trio, or a chain without a common match, must keep both leaders."""
    x, y = FIELDS[:2]

    def blend(a, b, weight):
        return parse(f"cs_rank(add({a}, mul({b}, {weight})))")

    if single_bridge:
        leaders = [blend(x, y, 0.3), blend(y, x, 0.3)]
        blends = [blend(x, y, 1.0)]
    else:
        leaders = SIGNALS[:2]
        blends = [blend(x, y, 0.58), blend(y, x, 0.58)]
    _, verdicts = build(world, 73700, [*leaders, *blends], real=2)
    assert [v.expression for v in verdicts] == [canonical(f) for f in leaders]


#: Nothing in here predicts in a world with one real signal, the first field.
FORTY_WORTHLESS = [
    *SIGNALS[1:],
    *TWICE[21:],
    *(parse(f"cs_rank(ts_delay({name}, 160))") for name in FIELDS[1:3]),
]


@pytest.mark.slow
def test_noisy_copies_of_a_real_signal_do_not_help_worthless_ones_in(monkeypatch):
    """Forty blends that resemble the signal, not each other, and were all stronger in training."""
    monkeypatch.setattr("validation.gates.MEASUREMENTS", (measure_attribution,))
    blends = [(name, lag) for lag in (240, 320, 400) for name in FIELDS[1:]][:40]
    copies = [
        parse(f"cs_rank(add({FIELDS[0]}, mul(ts_delay({name}, {lag}), 0.6)))")
        for name, lag in blends
    ]
    sets = {"as one idea": [], "as finds": []}
    found = 0
    for seed in range(73700, 73720):
        formulas = [*copies, SIGNALS[0], *FORTY_WORTHLESS]
        grouped, verdicts = build(world, seed, formulas, real=1)
        assert len(verdicts) == 41, "the family is one idea and the others are forty"
        found += grouped[0]
        sets["as one idea"].append(grouped[41:].sum())
        # The rule before: every blend that is as sure as this one is a find.
        everything = [verdicts[0].decision_p] * 41 + [v.decision_p for v in verdicts[1:]]
        sets["as finds"].append(discoveries(everything)[0][41:].sum())
    for name, let_in in sets.items():
        print(f"{name}: noise in {np.count_nonzero(let_in)} of 20 sets, {sum(let_in)} in all")
    print(f"the real idea was found on {found} of 20 sets")
    assert np.count_nonzero(sets["as one idea"]) <= 2


@pytest.mark.slow
def test_copies_of_a_real_signal_do_not_help_worthless_ones_in(monkeypatch):
    """One real signal and 40 worthless ones, without and with 40 copies of the real one."""
    monkeypatch.setattr("validation.gates.MEASUREMENTS", (measure_attribution,))
    noise = FORTY_WORTHLESS
    copies = [parse(f"cs_rank(mul({FIELDS[0]}, {factor}))") for factor in range(2, 42)]
    sets = {"without copies": [], "copies as one idea": [], "copies as finds": []}
    for seed in range(73700, 73720):
        alone, verdicts = build(world, seed, [SIGNALS[0], *noise], real=1)
        beside, judged_with = build(world, seed, [SIGNALS[0], *copies, *noise], real=1)
        assert len(noise) == 40 and len(verdicts) == len(judged_with) == 41
        sets["without copies"].append(alone[1:].sum())
        sets["copies as one idea"].append(beside[41:].sum())
        # The rule before: every copy is a find, as sure as the signal it copies.
        everything = [verdicts[0].decision_p] * 41 + [v.decision_p for v in verdicts[1:]]
        sets["copies as finds"].append(discoveries(everything)[0][41:].sum())
        np.testing.assert_array_equal(alone, beside[[0, *range(41, 81)]])
    for name, let_in in sets.items():
        print(f"{name}: noise in {np.count_nonzero(let_in)} of 20 sets, {sum(let_in)} in all")
