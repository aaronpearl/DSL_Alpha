"""What a study is offered may not depend on what a later study found.

Two studies share a library. The early one has 900 sessions, the later one twice as many,
so the later one trains on days that judge the early one.
"""

from dataclasses import replace

import numpy as np
import pytest
from conftest import make_context
from test_library import TWINS, _record_run, first_cycle  # noqa: F401

from dsl import canonical, expr_hash, parse
from library import validate
from library.ideas import different_ideas
from library.store import best_in_training
from research.runner import library_fingerprints, library_seed
from search import split_context

STRONG, WEAK = (text for text, _ in TWINS)


@pytest.fixture
def histories(conn):
    """The later study finds the early one's weaker twin far better, the other way round."""
    later = make_context(seed=0, n_dates=1800)
    early = split_context(later, 0.5, purge=0)[0]
    _record_run(conn, early, TWINS, trials=9, ic_mean=0.01)
    return early, later


def offered(conn, study):
    """Everything a study takes from the library before it has judged anything."""
    searched, admission, _ = split_context(study, purge=5)
    before = admission.score_index[0]
    candidates = validate.candidates(conn, before)
    return {
        "seeds": [canonical(e) for e in library_seed(conn, searched, before, 4)],
        "steered from": np.array(library_fingerprints(conn, searched, before, 10)).tolist(),
        "candidates": list(candidates.expression),
        "directions": list(np.sign(candidates.in_sample_ic)),
    }


def test_a_later_study_changes_nothing_for_an_earlier_one(conn, histories):
    early, later = histories
    before = offered(conn, early)
    _record_run(conn, later, [(WEAK, 0.93)], trials=9, ic_mean=-0.01)
    assert offered(conn, early) == before

    # What pruning on the later history left behind until this was worked out at read time:
    # a mark on the formula itself, which every study obeyed.
    conn.execute(
        "UPDATE alpha SET superseded_by = %s WHERE alpha_hash = %s",
        (expr_hash(parse(WEAK)), expr_hash(parse(STRONG))),
    )
    after = offered(conn, early)
    for name in before:
        print(f"{name}: {len(before[name])} before, {len(after[name])} after")
    assert after == before
    assert after["seeds"] == [STRONG]
    assert after["candidates"] == [STRONG, WEAK]
    assert after["directions"] == [1.0, 1.0]
    # The later study does see its own, stronger, evidence.
    assert offered(conn, later)["seeds"] == [WEAK]


def test_a_score_from_later_days_does_not_come_back_through_another_search(conn, histories):
    """The search that stores it may have trained early enough. What it started from did not."""
    early, _ = histories
    before = offered(conn, early)
    admission = split_context(early, purge=5)[1]
    passed_on = "cs_rank(ts_returns(volume, 5))"
    trained_on = early.index[early.index < admission.score_index[0]]
    _record_run(
        conn,
        early,
        [(passed_on, 0.95)],
        trials=9,
        trained_on=trained_on,
        offered_before=admission.score_index[1],
    )
    assert offered(conn, early) == before
    _record_run(conn, early, [(passed_on, 0.95)], trials=9)
    assert offered(conn, early)["seeds"] == [passed_on], "one seed per operator among four"


def test_a_large_family_does_not_crowd_out_the_other_ideas(conn):
    """The number asked for counts ideas. It used to count rows, before copies were grouped."""
    study = make_context(seed=0, n_dates=600)
    searched, admission, _ = split_context(study, purge=5)
    before = admission.score_index[0]
    family = [(f"cs_rank(ts_mean(close, {days}))", 0.9 - days / 1000) for days in range(20, 28)]
    others = [("cs_rank(ts_returns(volume, 5))", 0.2), ("cs_rank(ts_slope(volume, 10))", 0.1)]
    _record_run(conn, study, [*family, *others], trials=99)
    assert len(library_fingerprints(conn, searched, before, 3)) == 3
    assert library_fingerprints(conn, searched, before, 0) == [], "0 lets it rediscover them"
    seeds = [canonical(e) for e in library_seed(conn, searched, before, 3, max_share=1.0)]
    assert seeds == [family[0][0], *(text for text, _ in others)]


def test_a_campaign_tells_copies_apart_on_the_search_days_only(conn, first_cycle):  # noqa: F811
    """Two formulas that agree until the admission days and are opposites from then on."""
    study = make_context(seed=0, n_dates=900)
    later = split_context(study, purge=5)[1].warmup
    price = study.panels["close"].copy()
    price.iloc[later:] = 1 / price.iloc[later:]
    study = replace(study, panels={**study.panels, "open": price})
    _record_run(conn, study, [("cs_rank(close)", 0.3), ("cs_rank(open)", 0.2)], trials=9)
    seeds, steered_from = first_cycle(study)
    assert seeds == ["cs_rank(close)"]
    assert len(steered_from) == 1


def test_only_a_formula_that_cannot_be_read_is_passed_over(conn, monkeypatch, capsys):
    """And by name. Any other failure stops the search, rather than starting it from less."""
    study = make_context(seed=0, n_dates=600)
    searched, admission, _ = split_context(study, purge=5)
    before = admission.score_index[0]
    _record_run(conn, study, [*TWINS, ("cs_rank(volume)", 0.1)], trials=9)
    conn.execute("UPDATE alpha SET expression = 'gone(close)' WHERE expression LIKE '%volume%'")
    assert len(library_seed(conn, searched, before, 10)) == 1
    assert "cannot be read: gone(close) (unknown operator 'gone')" in capsys.readouterr().out

    def out_of_memory(*args):
        raise MemoryError

    monkeypatch.setattr("library.ideas.evaluate_alpha", out_of_memory)
    with pytest.raises(MemoryError):
        library_seed(conn, searched, before, 10)


def test_an_idea_keeps_every_day_in_a_quarter_of_the_memory(conn, histories):
    later = histories[1]
    searched, admission, _ = split_context(later, purge=5)
    rows = best_in_training(conn, admission.score_index[0]).itertuples()
    idea, signal = next(different_ideas(rows, searched))
    assert idea.signal.shape == signal.shape
    assert idea.signal.nbytes <= signal.to_numpy().nbytes / 4
    assert not np.shares_memory(idea.signal, signal.to_numpy())
