"""One discovery is one independent idea, however many formulas state it.

The rate of false discoveries is shared: every find makes the bar easier for the rest. Forty
copies of one real signal are forty finds, and let worthless signals in beside them.
"""

from __future__ import annotations

import pytest
from conftest import make_context

from library.store import recorded_verdicts
from library.validate import validate_library
from research.strategy import build_signals
from search import split_context
from tests.evidence.test_admission import FIELDS, world
from tests.test_library import TWENTY, _record_run, judge_top  # noqa: F401

STUDY = make_context(seed=0, n_dates=900)
FIRST_JUDGED = split_context(STUDY, purge=5)[2].score_index[0]
LEADER = TWENTY[0]
#: What `LEADER` says, in other words. Every one of them is as sure as it is.
COPIES = [f"mul({LEADER}, {factor})" for factor in range(2, 12)]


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
