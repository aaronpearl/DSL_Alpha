"""Every judgement is kept, and a study uses the newest one that was made for it.

An alpha let in on its own (p = 0.03 against a bar of 0.10) and later turned down among twenty
(bar 0.005) was still traded: acceptances were looked for first. Judging again erased the
first answer, also when the second was for another horizon.
"""

from __future__ import annotations

from dataclasses import replace

import psycopg
import pytest
from conftest import TEST_DSN, make_context

from library import LibraryError, connect
from library.show import accepted
from library.show import main as show
from library.store import one_at_a_time, recorded_verdicts, replay_judgement
from library.validate import candidates
from research.runner import library_seed
from research.strategy import admitted, build_signals
from search import split_context
from tests.test_library import OLD, TWENTY, _record_run, by_hand, judge_top  # noqa: F401

FIRST = TWENTY[0]
STUDY = make_context(seed=0, n_dates=900)
FIRST_JUDGED = split_context(STUDY, purge=5)[2].score_index[0]
ALONE, AMONG_TWENTY = pytest.approx(0.10), pytest.approx(0.10 / 20)


@pytest.fixture
def judge(judge_top):  # noqa: F811
    """`library validate` on twenty stored formulas, of which only the first has p = 0.03."""
    return judge_top


def traded(conn, horizon=5):
    return len(build_signals(conn, STUDY, 10, FIRST_JUDGED, horizon))


def replayed(conn, judgement_id):
    """The bar and the decision for the first alpha, decided again from the tries counted then."""
    row = replay_judgement(conn, judgement_id).set_index("expression").loc[FIRST]
    assert row["replayed_bar"] == pytest.approx(row["p_bar"])
    assert row["replayed"] == row["accepted"]
    return row["replayed_bar"], bool(row["replayed"])


def test_a_later_rejection_is_not_passed_over_for_an_older_acceptance(conn, judge):
    assert judge(limit=1).accepted.all()
    assert traded(conn) == 1
    among = judge(limit=20, as_of="2024-02-01").set_index("expression")
    assert not among.loc[FIRST, "accepted"] and among.loc[FIRST, "p_bar"] == AMONG_TWENTY
    assert traded(conn) == 0
    # Both answers can still be read, and the first is still what it was.
    assert replayed(conn, 1) == (ALONE, True)
    assert replayed(conn, 2) == (AMONG_TWENTY, False)


def test_judging_again_adds_and_another_horizon_is_another_question(conn, judge):
    judge(limit=1)
    judge(limit=1, horizon=10)  # the same snapshot, so this used to replace the first
    judge(limit=20)
    stored = [
        (row["judgement_id"], row["horizon"], row["accepted"])
        for row in recorded_verdicts(conn)
        if row["expression"] == FIRST
    ]
    assert stored == [(3, 5, False), (2, 10, True), (1, 5, True)]
    assert (traded(conn, horizon=5), traded(conn, horizon=10)) == (0, 1)


def test_the_database_refuses_to_change_a_judgement(conn, judge):
    judge(limit=1)
    for change in (
        "UPDATE verdict SET accepted = false",
        "UPDATE judgement SET horizon = 10",
    ):
        with pytest.raises(psycopg.errors.RaiseException, match="rows are only ever added"):
            conn.execute(change)
        conn.rollback()
    refused = conn.execute(
        "SELECT event_object_table AS name, event_manipulation AS change "
        "FROM information_schema.triggers WHERE trigger_name = 'only_added'"
    ).fetchall()
    assert {(row["name"], row["change"]) for row in refused} == {
        (table, change) for table in ("verdict", "judgement") for change in ("UPDATE", "DELETE")
    }


def test_a_judgement_says_what_it_was_made_from(conn, judge):
    judge(limit=20)
    row = conn.execute("SELECT * FROM judgement").fetchone()
    admission = split_context(STUDY, purge=5)[1]
    assert (row["segment"], row["horizon"]) == ("validation", 5)
    assert row["first_session"] == admission.score_index[0].date()
    assert row["last_session"] == admission.score_index[-1].date()
    assert {"thresholds", "false_discovery_rate", "code", "inputs"} <= set(row["settings"])
    assert {"close", "volume", "sectors", "factors", "market vix"} <= set(row["settings"]["inputs"])
    assert len({trial["alpha"] for trial in row["trials"]}) == len(row["trials"]) == 20


def test_another_universe_is_another_snapshot(conn, judge):
    """Same prices, same day, and one name that could not be ranked for a while."""
    fewer = STUDY.sectors.copy()
    fewer.iloc[100:200, 0] = None
    for on in (STUDY, replace(STUDY, sectors=fewer), STUDY):
        judge(limit=1, on=on)
    assert conn.execute("SELECT count(DISTINCT snapshot_id) AS n FROM verdict").fetchone()["n"] == 2


@pytest.mark.parametrize(
    ("sessions", "bar"),
    # The admission days of 950 sessions overlap those of 900. Those of 1,800 do not.
    [(950, pytest.approx(0.10 / 21)), (1800, ALONE)],
)
def test_later_tries_change_a_new_judgement_and_never_an_old_one(
    conn, judge, capsys, monkeypatch, sessions, bar
):
    judge(limit=1)
    judge(limit=20, as_of="2024-02-01", on=make_context(seed=0, n_dates=sessions))
    assert replayed(conn, 1) == (ALONE, True)
    capsys.readouterr()
    again = judge(limit=1)
    assert again.p_bar.tolist() == [bar]
    assert "judgement 3: new, so it counts all" in capsys.readouterr().out

    monkeypatch.setattr("library.show.connect", lambda: conn)
    monkeypatch.setattr("sys.argv", ["show", "--judgement", "1"])
    show()
    said = capsys.readouterr().out
    assert "Judgement 1, replayed from the tries it counted then" in said
    assert "the same decisions" in said


def counted(conn):
    """The p-value of every try the newest judgement shared its bar with."""
    rows = conn.execute("SELECT trials FROM judgement ORDER BY judgement_id DESC").fetchall()
    return sorted(trial["p"] for trial in rows[0]["trials"])


def test_a_test_repeated_on_a_newer_download_is_another_try(conn, judge):
    """Trying until it works: five downloads of the same days, and the best of them passes."""
    for sessions, p in ((900, 0.40), (905, 0.30), (910, 0.20), (915, 0.15), (920, 0.09)):
        on = make_context(seed=0, n_dates=sessions)
        (last,) = judge(limit=1, on=on, first=p).to_dict("records")
    assert counted(conn) == [0.09, 1.0, 1.0, 1.0, 1.0]
    assert last["p_bar"] == pytest.approx(0.10 / 5) and not last["accepted"]
    # The same test on the same data is not a new one.
    judge(limit=1, on=on, first=0.09)
    assert len(counted(conn)) == 5


def test_two_validations_cannot_run_at_once(conn, judge):
    """The second would not count what the first is about to store, and be the newest."""
    other = connect(TEST_DSN)
    try:

        @one_at_a_time
        def first(other):
            with pytest.raises(LibraryError, match="another `library validate` is running"):
                judge(limit=1)
            assert recorded_verdicts(conn) == []

        first(other)
        assert judge(limit=1).accepted.all(), "the first one let go"
        first_again = one_at_a_time(lambda other: "it ran")
        assert first_again(other) == "it ran", "and so did the second"
    finally:
        other.close()


def test_a_verdict_from_before_judgements_is_superseded_and_counted_once(conn, judge):
    judge(limit=20, rest=1e-6)
    by_hand(conn, OLD)
    assert len(accepted(conn)) == 20
    judge(limit=20)
    assert len(counted(conn)) == 20, "the same formulas on the same data"
    assert accepted(conn).empty, "a rejection takes back an older acceptance here too"
    judge(limit=1)
    assert len(counted(conn)) == 20


@pytest.mark.parametrize("earlier", ["a judgement", "before judgements"])
def test_the_p_value_of_a_formula_counts_once(conn, judge, earlier):
    """Twenty on one download and again on a newer one: forty tests, and twenty of them misses."""
    judge(limit=20, on=make_context(seed=0, n_dates=900), first=0.06, rest=1e-6)
    if earlier == "before judgements":
        by_hand(conn, "UPDATE verdict SET judgement_id = NULL")
    judged = judge(limit=20, on=make_context(seed=0, n_dates=905), first=0.06, rest=1e-6)
    assert counted(conn) == [*[1e-6] * 19, 0.06, *[1.0] * 20]
    first = judged.set_index("expression").loc[FIRST]
    assert first.p_bar == pytest.approx(0.10 * 19 / 40) and not first.accepted


def test_a_replay_uses_the_rate_that_was_decided_with(conn, judge, monkeypatch):
    judge(limit=1)
    monkeypatch.setattr("validation.pipeline.FALSE_DISCOVERY_RATE", 0.02)
    assert replayed(conn, 1) == (ALONE, True)


def test_a_later_judgement_does_not_speak_for_an_earlier_study(conn, judge, capsys):
    """It read the days the study is judged on, whether it let the alpha in or turned it down."""
    judge(limit=20, as_of="2024-02-01", on=make_context(seed=0, n_dates=1800), rest=1e-6)
    assert traded(conn) == 0
    assert "leaving out 20, judged on days about to be judged" in capsys.readouterr().out
    judge(limit=1)
    assert traded(conn) == 1


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        ("UPDATE verdict SET segment = 'holdout'", "accepted on the wrong segment"),
        ("UPDATE verdict SET run_id = NULL", "found by no recorded search"),
        ("UPDATE search_run SET offered_before = NULL", "starting formulas nobody recorded"),
        (
            "UPDATE search_run SET offered_before = (SELECT first_session + 1 FROM judgement)",
            "found by a search that read the days that admitted it, or started from them",
        ),
        (OLD, "accepted before judgements were recorded"),
        (OLD + ", judged_through = NULL", "accepted before judgements were recorded"),
    ],
)
def test_a_made_up_verdict_is_refused_by_name(conn, judge, capsys, damage, said):
    judge(limit=1)
    assert traded(conn) == 1
    capsys.readouterr()
    by_hand(conn, damage)
    assert traded(conn) == 0
    out = capsys.readouterr().out
    (row,) = recorded_verdicts(conn)
    assert "leaving out 1, " in out and said in out and row["alpha_hash"][:12] in out


def test_a_refused_verdict_is_not_passed_over_for_an_older_one(conn, judge):
    judge(limit=1)
    judge(limit=1)
    by_hand(conn, "UPDATE verdict SET segment = 'holdout' WHERE judgement_id = 2")
    assert traded(conn) == 0


@pytest.fixture
def move(conn):
    """Move one of the two dates, as nothing can while the database has its rules."""

    def by(table, column, days, judgement_id):
        conn.execute("ALTER TABLE verdict DROP CONSTRAINT verdict_ends_with_its_judgement")
        conn.execute(f"ALTER TABLE {table} DISABLE TRIGGER only_added")
        conn.execute(
            f"UPDATE {table} SET {column} = {column} + %s WHERE judgement_id = %s",
            (days, judgement_id),
        )

    yield by
    conn.rollback()  # and the rules are back


@pytest.mark.parametrize("accepted", [True, False])
def test_the_dates_of_the_judgement_decide_who_may_use_it(conn, judge, capsys, move, accepted):
    """The verdict says it ended before the judged days, and its judgement says it did not."""
    judge(limit=1)
    if not accepted:
        judge(limit=1, first=0.9)
        assert traded(conn) == 0
    newest = recorded_verdicts(conn)[0]
    late = (FIRST_JUDGED.date() - newest["judged_through"]).days
    move("judgement", "last_session", late, newest["judgement_id"])
    capsys.readouterr()
    # A rejection that read the judged days may not displace the acceptance before it either.
    assert traded(conn) == (0 if accepted else 1)
    if accepted:
        assert "judged on days about to be judged" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("table", "column"), [("verdict", "judged_through"), ("judgement", "last_session")]
)
def test_a_verdict_that_disagrees_with_its_judgement_is_refused(
    conn, judge, capsys, move, table, column
):
    """And not passed over for the older acceptance, which has its dates in order."""
    judge(limit=1)
    judge(limit=1)
    move(table, column, -1, judgement_id=2)
    assert traded(conn) == 0
    assert "leaving out 1, its dates are not those of its judgement" in capsys.readouterr().out


@pytest.mark.parametrize("what", ["a verdict", "a copy"])
def test_the_database_refuses_a_verdict_with_other_dates_than_its_judgement(conn, judge, what):
    judge(limit=1)
    (row,) = recorded_verdicts(conn)
    copied = "INSERT INTO verdict (alpha_hash, snapshot_id, segment, accepted, n_trials, "
    copied += "decision_p, p_bar, judged_through, judgement_id, restates) "
    copied += "SELECT %s, snapshot_id, segment, false, 0, decision_p, p_bar, "
    copied += "judged_through - 1, judgement_id, %s FROM verdict"
    other = conn.execute(
        "SELECT alpha_hash FROM alpha WHERE alpha_hash <> %s LIMIT 1", (row["alpha_hash"],)
    ).fetchone()["alpha_hash"]
    with pytest.raises(psycopg.errors.ForeignKeyViolation, match="ends_with_its_judgement"):
        conn.execute(copied, (other, row["alpha_hash"] if what == "a copy" else None))
    conn.rollback()


def test_a_verdict_without_an_end_date_or_a_direction_does_not_count(conn, judge):
    judge(limit=1)
    with pytest.raises(psycopg.errors.CheckViolation, match="verdict_is_complete"):
        by_hand(conn, "UPDATE verdict SET judged_through = NULL")
    conn.rollback()
    (row,) = recorded_verdicts(conn)
    assert admitted([row], 5, FIRST_JUDGED) == [row]
    assert admitted([{**row, "judged_through": None}], 5, FIRST_JUDGED) == []
    by_hand(conn, "UPDATE verdict SET orientation = NULL")
    with pytest.raises(ValueError, match="has no stored direction"):
        traded(conn)


def test_a_formula_whose_origin_nobody_recorded_is_exploratory(conn, capsys):
    """Its search may have started from formulas that later days chose (decision D14)."""
    searched, admission, _ = split_context(STUDY, purge=5)
    before = admission.score_index[0]
    other = "ts_slope(volume, 10)"
    _record_run(conn, STUDY, [(FIRST, 0.9)], trials=9)
    conn.execute("UPDATE search_run SET offered_before = NULL")
    _record_run(conn, STUDY, [(other, 0.1)], trials=9)
    assert candidates(conn, before)["expression"].tolist() == [other]
    said = capsys.readouterr().out
    assert "leaving out 1" in said and "so they are exploratory: " + FIRST in said
    assert len(library_seed(conn, searched, before, 10)) == 1
    # Found again by a search that did record it, the formula counts.
    _record_run(conn, STUDY, [(FIRST, 0.2)], trials=9)
    assert set(candidates(conn, before)["expression"]) == {FIRST, other}
