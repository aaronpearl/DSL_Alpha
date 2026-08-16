"""W15 — the benchmark must actually run, and its rows must mean what they claim.

`deploy/benchmark.sh` shipped, was documented, was referenced by the build plan as the
step that replaces every unmeasured cost input — and **had never been executed once.** It
died on its first row with a `TypeError`, because the Python lived in a shell heredoc
where nothing could import it. The person who would have discovered that was paying by
the hour for a rented machine.

So the load-bearing test here is `test_a_row_can_actually_be_measured`. Not "does the
arithmetic work" but *can this script produce a row at all*, which is the question no unit
test was in a position to ask while the code was a string inside a `.sh` file.

The rest guard the two properties that make a row interpretable rather than merely
present: fitnesses must come back in **batch order** (the evaluator returns a dict keyed
by canonical text, and `random_search` zips positionally), and pool start-up must not be
charged to throughput (it made wide pools look worse the wider they got).
"""

from __future__ import annotations

import numpy as np
import pytest

from deploy.benchmark import PoolScorer, Row, measure
from dsl import parse
from search.parallel import ParallelEvaluator


@pytest.fixture
def snapshot(tmp_path, dsl_context):
    """A real on-disk snapshot: the evaluator loads panels from a path, not an object."""
    from tests.test_research_loop import write_snapshot

    return write_snapshot(tmp_path / "2026-01-01", dsl_context)


# --- the test that would have caught the shipped defect -----------------------


def test_a_row_can_actually_be_measured(snapshot):
    """Reachability, end to end. The old script never got this far."""
    row = measure(snapshot, workers=1, budget=4, horizon=5)

    assert row.trials == 4
    assert row.seconds > 0
    assert row.per_second > 0
    assert row.peak_bytes > 0


def test_a_wider_pool_still_produces_a_row(snapshot):
    """Two workers exercise the pool path rather than the in-process fallback."""
    row = measure(snapshot, workers=2, budget=4, horizon=5)

    assert row.workers == 2
    assert row.trials == 4
    assert np.isfinite(row.efficiency)


# --- the protocol mismatch that survived behind the first bug -----------------


def test_the_scorer_returns_fitnesses_in_batch_order(snapshot):
    """`random_search` zips positionally; the evaluator returns a dict keyed by text.

    Passing the evaluator straight through — as the shipped script did — could never have
    worked: the instance is not callable, and iterating its result yields expression
    strings rather than fitnesses. Order is the property that makes the adapter correct
    rather than merely type-compatible.
    """
    evaluator = ParallelEvaluator(snapshot, horizon=5)
    scorer = PoolScorer(evaluator)
    batch = [parse("cs_rank(close)"), parse("cs_rank(ts_returns(close, 5))")]

    scored = scorer(batch)

    assert len(scored) == len(batch)
    # Re-scoring one expression on its own must give the same value as its slot above.
    alone = scorer([batch[1]])
    assert alone[0].value == scored[1].value


def test_the_evaluator_instance_is_not_callable(snapshot):
    """Why the adapter exists at all, asserted rather than remembered."""
    assert not callable(ParallelEvaluator(snapshot, horizon=5))


# --- start-up must not be charged to throughput -------------------------------


def test_start_up_is_not_counted_against_throughput(snapshot):
    """Each worker loads its own panel copy; charging that to the row inverts the sweep.

    Eight workers pay the load eight times and sixty-four pay it sixty-four times, so
    without a warm-up the measurement makes wide pools look worse the wider they get —
    the opposite of what the script is for. At one worker, fully occupied, efficiency
    must land at 1.0; before the warm-up it read 0.55.
    """
    row = measure(snapshot, workers=1, budget=4, horizon=5)
    assert row.efficiency == pytest.approx(1.0, abs=0.15)


def test_efficiency_is_unmeasured_rather_than_zero_without_work():
    """No batch scored means nothing measured. Zero would read as a stalled machine."""
    evaluator = ParallelEvaluator("unused", processes=4)
    assert np.isnan(PoolScorer(evaluator).efficiency)


# --- the column an instance is chosen on --------------------------------------


def test_cost_per_ten_thousand_candidates_is_the_comparison_unit():
    """Wall time flatters the bigger box; this is the column that decides."""
    # 10,000 candidates at 0.1s each is 1,000 s, which at $3.60/hour is exactly $1.
    row = Row(workers=8, trials=100, seconds=10.0, peak_bytes=1, efficiency=1.0)
    assert row.seconds_per_candidate == pytest.approx(0.1)
    assert row.cost_per_10k(3.6) == pytest.approx(1.0)


def test_a_row_renders_every_column_it_promises():
    row = Row(workers=4, trials=40, seconds=8.0, peak_bytes=2 * 1024**3, efficiency=0.75)
    fields = row.tsv().split("\t")
    assert fields[0] == "4"
    assert fields[1] == "40"
    assert fields[5] == "0.75"


def test_an_unmeasured_efficiency_renders_as_absent_not_zero():
    """The same distinction the gate ledger draws: not measured is not the same as zero."""
    row = Row(workers=1, trials=1, seconds=1.0, peak_bytes=1, efficiency=float("nan"))
    assert row.tsv().split("\t")[5] == "-"
