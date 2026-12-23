"""What a study is offered may not depend on what a later study found.

Two studies share a library. The early one has 900 sessions, the later one twice as many,
so the later one trains on days that judge the early one.
"""

import numpy as np
import pytest
from conftest import make_context
from test_library import TWINS, _record_run

from dsl import canonical, expr_hash, parse
from library import validate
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
    candidates = validate.candidates(conn, 10, before)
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
