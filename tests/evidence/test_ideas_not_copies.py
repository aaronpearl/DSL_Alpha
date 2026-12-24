"""One discovery is one independent idea, however many formulas state it.

The rate of false discoveries is shared: every find makes the bar easier for the rest. Forty
copies of one real signal are forty finds, and let worthless signals in beside them.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import make_context

from dsl import canonical, expr_hash, parse
from library.store import recorded_verdicts
from library.validate import validate_library
from research.strategy import build_signals
from search import split_context
from tests.evidence.test_admission import FIELDS, world
from tests.test_library import TWENTY, _record_run, judge_top  # noqa: F401
from validation.attribution import Attribution
from validation.pipeline import Significance, Verdict

STUDY = make_context(seed=0, n_dates=900)
FIRST_JUDGED = split_context(STUDY, purge=5)[2].score_index[0]
LEADER = TWENTY[0]
#: What `LEADER` says, in other words. Every one of them is as sure as it is.
COPIES = [f"mul({LEADER}, {factor})" for factor in range(2, 12)]
INVERTED = f"mul({LEADER}, -1)"


@pytest.fixture
def judge(judge_top):  # noqa: F811
    return judge_top


def newest(conn):
    """The newest verdict on each formula."""
    rows = conn.execute(
        "SELECT a.expression, v.accepted, v.rejected_by "
        "FROM verdict v JOIN alpha a USING (alpha_hash) ORDER BY v.verdict_id"
    ).fetchall()
    return {row["expression"]: row for row in rows}


def tries(conn):
    rows = conn.execute("SELECT trials FROM judgement ORDER BY judgement_id DESC").fetchall()
    return sorted(trial["p"] for trial in rows[0]["trials"])


def traded(conn):
    return len(build_signals(conn, STUDY, 50, FIRST_JUDGED, 5))


def test_copies_are_judged_once_and_change_no_other_verdict(conn, judge, capsys):
    """`library validate` finds them itself: nobody has to run anything first."""
    judge(limit=20)
    alone = tries(conn)
    _record_run(conn, STUDY, [(text, 0.45) for text in COPIES], trials=9)
    capsys.readouterr()
    report = judge(limit=20).set_index("expression")
    assert "first 30 stored formulas are 20 different ideas" in capsys.readouterr().out
    assert tries(conn) == alone, "a copy is no test of its own"
    assert report.formulas.sum() == 30 and report.formulas[LEADER] == 11
    assert set(report.index) == set(TWENTY)
    for text in COPIES:
        row = newest(conn)[text]
        assert (row["accepted"], row["rejected_by"]) == (False, "restates a stronger formula")


def test_the_copy_that_was_best_in_training_speaks_for_the_idea(conn, judge):
    _record_run(conn, STUDY, [(COPIES[0], 0.9)], trials=9)
    report = judge(limit=20).set_index("expression")
    assert COPIES[0] in report.index and LEADER not in report.index


@pytest.mark.parametrize("limit", [5, 2])
def test_noisy_restatements_count_once_even_when_the_original_ranks_last(conn, limit):
    """Each version resembles the original more than it resembles the other versions."""
    ctx, factors = world(seed=73708, real=1)
    copies = [f"cs_rank(add({FIELDS[0]}, mul(ts_delay({name}, 240), 0.6)))" for name in FIELDS[1:4]]
    original, unrelated = (f"cs_rank({name})" for name in (FIELDS[0], FIELDS[4]))
    formulas = [*copies, original, unrelated]
    _record_run(conn, ctx, [(text, 0.9 - i / 10) for i, text in enumerate(formulas)], trials=5)

    report = validate_library(
        conn, ctx, ctx.index[-1], factors, limit=limit, show_progress=False
    ).set_index("expression")
    assert report.formulas.to_dict() == {copies[0]: 4, unrelated: 1}
    assert len(tries(conn)) == 2
    verdicts = newest(conn)
    for text in [*copies[1:], original]:
        assert verdicts[text]["rejected_by"] == "restates a stronger formula"


def test_the_limit_counts_ideas(conn, judge):
    _record_run(conn, STUDY, [(text, 0.8) for text in COPIES], trials=9)
    report = judge(limit=3)
    assert list(report.formulas) == [11, 1, 1]


def test_a_copy_let_in_earlier_is_one_find_with_the_idea_that_leads_now(conn, judge):
    """Judged in two runs, one idea would be two finds and loosen the bar for the others."""
    assert judge(limit=1, first=1e-6).accepted.all()
    assert traded(conn) == 1
    _record_run(conn, STUDY, [(COPIES[0], 0.9)], trials=9)
    judge(limit=1)
    assert tries(conn) == [0.9, 1.0], "the earlier one was tried, and is no second find"
    # The idea was judged again and turned down, so its other wording is not traded either.
    assert newest(conn)[LEADER]["rejected_by"] == "restates a stronger formula"
    assert traded(conn) == 0


def test_one_formula_at_two_horizons_is_one_find(conn, judge):
    judge(limit=1, first=1e-6, horizon=10)
    judge(limit=1, first=1e-6)
    assert tries(conn) == [1e-6, 1.0]
    stored = [(r["horizon"], r["accepted"]) for r in recorded_verdicts(conn)]
    assert stored == [(5, True), (10, True)], "the other horizon keeps its own answer"


def test_a_rejection_on_this_download_does_not_hide_a_newer_accepted_copy(conn, judge, monkeypatch):
    assert not judge(limit=1, first=0.9, on=STUDY).accepted.any()
    refreshed = replace(STUDY, panels={**STUDY.panels, "volume": STUDY.panels["volume"] * 2})
    assert judge(limit=1, first=1e-6, on=refreshed).accepted.all()
    assert traded(conn) == 1
    _record_run(conn, STUDY, [(INVERTED, 0.9)], trials=9, ic_mean=-0.01)
    monkeypatch.setattr("validation.pipeline.measure", certain)
    report = judge(limit=1, on=STUDY)
    assert report.expression.tolist() == [INVERTED]
    assert report.accepted.tolist() == [True]
    assert newest(conn)[LEADER]["rejected_by"] == "restates a stronger formula"
    assert set(build_signals(conn, STUDY, 50, FIRST_JUDGED, 5)) == {expr_hash(parse(INVERTED))[:12]}


def certain(expr, ctx, factors, n_trials, in_sample_ic, **kwargs):
    """Strong measured evidence so the grouping and the decision are isolated."""
    return Verdict(
        expression=canonical(expr),
        alpha_hash=expr_hash(expr),
        orientation=1.0 if in_sample_ic > 0 else -1.0,
        significance=Significance(tstat=8.0, p_value=1e-6),
        attribution=Attribution(0.001, 0.25, alpha_tstat=8.0, r_squared=0.0, n_obs=900),
    )


@pytest.mark.parametrize("first_horizon", [5, 10])
def test_the_limit_does_not_hide_the_common_match_of_earlier_finds(
    conn, monkeypatch, first_horizon
):
    ctx, factors = world(seed=73708, real=1)
    refreshed = replace(ctx, panels={**ctx.panels, "volume": ctx.panels["volume"] * 2})
    copies = [f"cs_rank(add({FIELDS[0]}, mul(ts_delay({name}, 240), 0.6)))" for name in FIELDS[1:4]]
    original, unrelated = (f"cs_rank({name})" for name in (FIELDS[0], FIELDS[4]))

    monkeypatch.setattr("validation.pipeline.measure", certain)

    def run(on, horizon):
        return validate_library(
            conn, on, on.index[-1], factors, limit=1, horizon=horizon, show_progress=False
        )

    _record_run(conn, ctx, [(copies[0], 0.4)], trials=1)
    assert run(ctx, first_horizon).accepted.tolist() == [True]
    _record_run(conn, ctx, [(copies[1], 0.5)], trials=1)
    assert run(refreshed, 10 if first_horizon == 5 else 5).accepted.tolist() == [True]

    _record_run(conn, ctx, [(unrelated, 0.9), (copies[2], 0.3), (original, 0.2)], trials=3)
    assert run(ctx, 5).expression.tolist() == [unrelated]
    assert tries(conn) == [1e-6, 1e-6, 1.0], "the earlier family is one find beside the new one"


def test_a_find_this_study_may_not_offer_is_still_the_same_idea(conn, judge, monkeypatch):
    """A search that ended a day too late for this study found it, and a longer study let it in.

    Its idea is outside the limit now, so nothing else would notice that it is stated twice.
    """
    monkeypatch.setattr("validation.pipeline.measure", certain)
    longer = make_context(seed=0, n_dates=905)
    before = longer.index < split_context(longer, purge=5)[1].score_index[0]
    _record_run(conn, longer, [(COPIES[0], 0.99)], trials=1, trained_on=longer.index[before])
    assert judge(limit=1, on=longer).expression.tolist() == [COPIES[0]]
    assert judge(limit=1).expression.tolist() == [LEADER]
    _record_run(conn, STUDY, [(TWENTY[1], 0.95)], trials=1)
    assert judge(limit=1).expression.tolist() == [TWENTY[1]]
    assert tries(conn) == [1e-6, 1e-6, 1.0]


def noisy(name):
    """The first field of `world`, blended with an old value of another one."""
    return f"cs_rank(add({FIELDS[0]}, mul(ts_delay({name}, 240), 0.6)))"


@pytest.fixture
def two_histories(conn, monkeypatch):
    """`find(formula, score)` lets it in on a shorter history, and today may not offer it.

    `judge(formulas)` is today's run with a limit of one idea. UNRELATED has a p-value of
    0.08, which passes only if one idea too many counts as a find.
    """
    today, factors = world(seed=73708, real=2)

    def cut(panel):
        return panel.iloc[-1080:]

    shorter = replace(
        today,
        panels={name: cut(panel) for name, panel in today.panels.items()},
        market={name: cut(panel) for name, panel in today.market.items()},
        sectors=cut(today.sectors),
    )

    def measure(expr, *args, **kwargs):
        verdict = certain(expr, *args, **kwargs)
        if canonical(expr) == UNRELATED:
            verdict.significance = Significance(tstat=1.75, p_value=0.08)
        return verdict

    monkeypatch.setattr("validation.pipeline.measure", measure)

    def run(on, formulas):
        _record_run(conn, on, formulas, trials=len(formulas))
        return validate_library(
            conn, on, on.index[-1], factors.loc[on.index], limit=1, show_progress=False
        )

    def find(formula, score):
        assert run(shorter, [(formula, score)]).accepted.tolist() == [True]

    return find, lambda formulas: run(today, formulas)


UNRELATED = f"cs_rank({FIELDS[4]})"


def test_earlier_finds_of_one_idea_stay_together_when_one_of_them_states_another(
    conn, two_histories
):
    """The original links two blends of it. A blend that is stored now resembles only it."""
    find, judge = two_histories
    for formula, score in [(noisy(FIELDS[1]), 0.3), (noisy(FIELDS[2]), 0.5)]:
        find(formula, score)
    find(f"cs_rank({FIELDS[0]})", 0.9)
    report = judge([(UNRELATED, 0.9), (noisy(FIELDS[3]), 0.4)])
    assert report.expression.tolist() == [UNRELATED]
    assert tries(conn) == [1e-6, 0.08, 1.0, 1.0]
    assert report.accepted.tolist() == [False]


@pytest.mark.parametrize("judged", [True, False])
def test_an_earlier_find_is_compared_with_every_wording_of_an_idea(conn, two_histories, judged):
    """It copies a formula that is linked to the leader only through the original."""
    find, judge = two_histories
    find(f"mul({noisy(FIELDS[2])}, 2)", 0.9)
    family = [noisy(FIELDS[1]), noisy(FIELDS[2]), noisy(FIELDS[3]), f"cs_rank({FIELDS[0]})"]
    report = judge([(text, 0.8 - i / 10) for i, text in enumerate(family)])
    assert report.formulas.tolist() == [4]
    if not judged:
        assert judge([(UNRELATED, 0.95)]).expression.tolist() == [UNRELATED]
    assert tries(conn) == ([1e-6, 1.0] if judged else [1e-6, 0.08, 1.0])


def test_a_formula_nobody_judged_does_not_split_an_earlier_find(conn, two_histories):
    """The stored blend would take the original for its own idea, and leave the other blend."""
    find, judge = two_histories
    find(noisy(FIELDS[1]), 0.3)
    find(f"cs_rank({FIELDS[0]})", 0.9)
    report = judge([(UNRELATED, 0.9), (noisy(FIELDS[3]), 0.4)])
    assert tries(conn) == [1e-6, 0.08, 1.0]
    assert report.expression.tolist() == [UNRELATED] and report.accepted.tolist() == [False]


def test_an_earlier_find_of_another_idea_is_not_withdrawn(conn, two_histories):
    """Two unrelated signals and a blend towards each: a chain, in which D16 sees two ideas."""
    find, judge = two_histories
    x, y = FIELDS[:2]

    def mostly(a, b):
        return f"cs_rank(add({a}, mul({b}, 0.58)))"

    find(f"cs_rank({y})", 0.5)
    find(mostly(y, x), 0.9)
    report = judge([(f"cs_rank({x})", 0.9), (mostly(x, y), 0.8)])
    assert report.formulas.tolist() == [2]
    assert tries(conn) == [1e-6, 1e-6, 1.0]
    assert newest(conn)[mostly(y, x)]["accepted"]


def test_replacing_prices_from_admission_does_not_change_groups(conn, monkeypatch):
    ctx, factors = world(seed=73708, real=1)
    _, admission, _ = split_context(ctx, purge=5)
    first = admission.score_index[0]
    changed, _ = world(seed=431, real=0)
    panels = {name: panel.copy() for name, panel in ctx.panels.items()}
    for name, panel in panels.items():
        panel.loc[first:] = changed.panels[name].loc[first:]
    copies = [f"cs_rank(add({FIELDS[0]}, mul(ts_delay({name}, 240), 0.6)))" for name in FIELDS[1:4]]
    formulas = [*copies, f"cs_rank({FIELDS[0]})", f"cs_rank({FIELDS[4]})"]
    _record_run(conn, ctx, [(text, 0.9 - i / 10) for i, text in enumerate(formulas)], trials=5)
    monkeypatch.setattr("validation.pipeline.measure", certain)

    def groups(on):
        report = validate_library(conn, on, on.index[-1], factors, limit=2, show_progress=False)
        return report.set_index("expression").formulas.to_dict()

    expected = {copies[0]: 4, formulas[-1]: 1}
    assert groups(ctx) == expected
    assert groups(replace(ctx, panels=panels)) == expected


def test_an_unreadable_previous_find_outside_the_limit_counts_as_a_miss(conn, judge, monkeypatch):
    assert judge(limit=1, first=1e-6).accepted.tolist() == [True]
    conn.execute(
        "UPDATE alpha SET expression = 'gone(close)' WHERE alpha_hash = %s",
        (expr_hash(parse(LEADER)),),
    )
    _record_run(conn, STUDY, [(TWENTY[1], 0.9)], trials=1)
    monkeypatch.setattr("validation.pipeline.measure", certain)
    assert judge(limit=1).expression.tolist() == [TWENTY[1]]
    assert tries(conn) == [1e-6, 1.0]


def test_which_formulas_are_copies_is_asked_of_the_search_days_only(conn, judge, monkeypatch):
    import library.validate as validate

    real, seen = validate.admission_ideas, []

    def watched(rows, searched, *known):
        seen.append(searched.index[-1])
        return real(rows, searched, *known)

    monkeypatch.setattr(validate, "admission_ideas", watched)
    judge(limit=20)
    admission = split_context(STUDY, purge=5)[1]
    assert seen and max(seen) < admission.score_index[0]
