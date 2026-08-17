"""W15 — the benchmark must run, and its rows must mean what they claim.

`deploy/benchmark.sh` shipped, was documented, and was named by the build plan as the step
that replaces every unmeasured cost input — and **had never been executed once.** It died
on its first row with a `TypeError`, because the Python lived in a shell heredoc where
nothing could import it. The person who would have discovered that was paying by the hour.

So the load-bearing tests are `test_a_row_can_actually_be_measured` — can this produce a
row at all — and `test_two_widths_score_an_identical_corpus`, which is the property a
speedup number rests on and which the earlier per-worker budget could not support.
"""

from __future__ import annotations

import numpy as np
import pytest

from deploy.benchmark import (
    PoolScorer,
    Row,
    build_corpus,
    corpus_hash,
    measure,
)
from deploy.memory import MemoryReport, MemorySampler
from dsl import canonical, parse
from search.parallel import ParallelEvaluator


@pytest.fixture
def snapshot(tmp_path, dsl_context):
    """A real on-disk snapshot: the evaluator loads panels from a path, not an object."""
    from tests.test_research_loop import write_snapshot

    return write_snapshot(tmp_path / "2026-01-01", dsl_context)


# --- the test that would have caught the shipped defect -----------------------


def test_a_row_can_actually_be_measured(snapshot):
    """Reachability, end to end. The old script never got this far."""
    row = measure(snapshot, workers=1, corpus_size=4, factors=False)

    assert row.trials == 4
    assert row.seconds > 0
    assert row.per_second > 0
    assert row.corpus, "a row must identify the work it scored"


def test_a_wider_pool_still_produces_a_row(snapshot):
    row = measure(snapshot, workers=2, corpus_size=4, factors=False)
    assert row.workers == 2
    assert np.isfinite(row.efficiency)


# --- fixed corpus: the property a speedup number rests on ---------------------


def test_two_widths_score_an_identical_corpus(snapshot):
    """`fixed` mode must compare machines, not workloads.

    The earlier design budgeted `workers x per_worker`, so wider rows scored *nested*
    corpora. That is statistically defensible — the draws are i.i.d. — but it cannot
    support the claim "these rows scored the same work", and without that claim a change
    in wall time is not attributable to width.
    """
    one = measure(snapshot, workers=1, corpus_size=6, factors=False)
    two = measure(snapshot, workers=2, corpus_size=6, factors=False)

    assert one.corpus == two.corpus, "fixed mode must score identical work at every width"
    assert one.trials == two.trials


def test_a_corpus_is_deterministic_for_a_seed():
    assert corpus_hash(build_corpus(20, seed=7)) == corpus_hash(build_corpus(20, seed=7))


def test_a_different_seed_gives_a_different_corpus():
    assert corpus_hash(build_corpus(20, seed=1)) != corpus_hash(build_corpus(20, seed=2))


def test_a_corpus_contains_no_duplicates():
    """Trials must mean *unique* work.

    A repeated expression is scored once and served from cache the second time, so it
    would look instantaneous and inflate throughput — the benchmark would report the cache
    rather than the machine.
    """
    corpus = build_corpus(50, seed=3)
    canonical_forms = [canonical(e) for e in corpus]
    assert len(set(canonical_forms)) == len(canonical_forms)


def test_the_corpus_hash_ignores_order():
    """The pool returns results out of order and batches split differently by width."""
    corpus = build_corpus(12, seed=5)
    assert corpus_hash(corpus) == corpus_hash(list(reversed(corpus)))


def test_an_impossible_corpus_stops_rather_than_spinning(monkeypatch):
    """A grammar that cannot produce N distinct expressions must terminate, not loop.

    A short corpus is honest; a hang on a metered machine is not. Tested against a
    generator with exactly one reachable expression, because the real grammar is rich
    enough that no plausible request exhausts it — which is precisely why the guard would
    otherwise never be exercised.
    """
    import deploy.benchmark as benchmark

    only = parse("cs_rank(close)")
    monkeypatch.setitem(
        benchmark.GRAMMARS, "productive", (lambda rng, max_depth: only, lambda *a: [only])
    )
    assert len(benchmark.build_corpus(100, seed=0)) == 1


# --- the batch must be able to fill the pool ----------------------------------


@pytest.mark.parametrize("workers", [1, 4, 8, 16, 32, 64, 128])
def test_a_batch_can_reach_every_worker(workers):
    """A fixed batch of 64 capped concurrency at 16 workers, whatever the pool size.

    The evaluator dispatches in chunks, so 64 candidates became 16 schedulable units. A
    32- or 64-worker row measured under that rule reports mostly idle workers — and
    reports it as low efficiency, which reads exactly like "this workload does not scale".
    The benchmark would have argued against buying the machine it was run to justify.
    """
    from deploy.benchmark import BATCH_PER_WORKER

    evaluator = ParallelEvaluator("unused", processes=workers)
    batch = BATCH_PER_WORKER * workers
    chunks = batch // evaluator.chunksize(batch)

    assert chunks >= workers, (
        f"{workers} workers can only receive {chunks} chunks; the row would measure "
        "the batching rule rather than the machine"
    )


@pytest.mark.parametrize("workers", [1, 8, 64])
def test_the_warm_up_reaches_every_worker(workers):
    """Submitting one task per worker leaves most of the pool cold.

    Under chunked dispatch those tasks collapse into `workers / 4` chunks, so three
    quarters of the pool still paid its panel load inside the measured window — the very
    cost the warm-up exists to move outside it.
    """
    from deploy.benchmark import warm_up_size

    evaluator = ParallelEvaluator("unused", processes=workers)
    tasks = warm_up_size(workers)
    chunks = tasks // evaluator.chunksize(tasks)

    assert chunks >= workers, f"warm-up reaches {chunks} of {workers} workers"


def test_chunksize_is_never_zero_or_larger_than_the_batch():
    """Guard the arithmetic itself: `n // (4 * workers)` is zero for small batches."""
    for workers in (1, 8, 64, 256):
        evaluator = ParallelEvaluator("unused", processes=workers)
        for n in (1, 3, 7, 64, 1000):
            size = evaluator.chunksize(n)
            assert 1 <= size <= max(n, 1), f"chunksize({n}) at W={workers} was {size}"


# --- the production objective -------------------------------------------------


def test_the_default_objective_is_the_one_production_uses(snapshot, monkeypatch):
    """Raw IC is a cheaper computation than the factor residual the campaign runs.

    A benchmark quietly scoring the cheaper one would under-price the campaign it exists
    to size, and nothing downstream would show the substitution.
    """
    import deploy.benchmark as benchmark

    seen: dict[str, object] = {}

    def fake_factors(index):
        seen["called"] = True
        return np.zeros((len(index), 3))

    monkeypatch.setattr(benchmark, "factor_matrix", fake_factors)
    row = measure(snapshot, workers=1, corpus_size=2)

    assert seen.get("called"), "factor data must be bound by default"
    assert row.objective == "factor-residual"


def test_raw_ic_is_labelled_when_asked_for(snapshot):
    row = measure(snapshot, workers=1, corpus_size=2, factors=False)
    assert row.objective == "raw-ic"


def test_missing_factor_data_fails_rather_than_degrading(monkeypatch):
    """Silently falling back to raw IC is the failure this check exists to prevent."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(
        "data.factors.fetch_factors", lambda *a, **k: (_ for _ in ()).throw(OSError("no cache"))
    )
    with pytest.raises(OSError):
        benchmark.factor_matrix(np.arange(10))


# --- the protocol mismatch that survived behind the first bug -----------------


def test_the_scorer_returns_fitnesses_in_batch_order(snapshot):
    """Callers zip positionally; the evaluator returns a dict keyed by text.

    Passing the evaluator straight through — as the shipped script did — could never have
    worked: the instance is not callable, and iterating its result yields expression
    strings rather than fitnesses.
    """
    evaluator = ParallelEvaluator(snapshot, horizon=5)
    scorer = PoolScorer(evaluator)
    batch = [parse("cs_rank(close)"), parse("cs_rank(ts_returns(close, 5))")]

    scored = scorer(batch)

    assert len(scored) == len(batch)
    alone = scorer([batch[1]])
    assert alone[0].value == scored[1].value


def test_the_evaluator_instance_is_not_callable(snapshot):
    """Why the adapter exists at all, asserted rather than remembered."""
    assert not callable(ParallelEvaluator(snapshot, horizon=5))


# --- start-up must not be charged to throughput -------------------------------


def test_start_up_is_not_counted_against_throughput(snapshot):
    """Each worker loads its own panel copy; charging that to the row inverts the sweep.

    Eight workers pay the load eight times and sixty-four pay it sixty-four times, so
    without a warm-up wide pools look worse the wider they get — the opposite of what the
    script is for. At one worker, fully occupied, efficiency must land at 1.0; before the
    warm-up it read 0.55.
    """
    row = measure(snapshot, workers=1, corpus_size=4, factors=False)
    assert row.efficiency == pytest.approx(1.0, abs=0.15)


def test_efficiency_is_unmeasured_rather_than_zero_without_work():
    """No batch scored means nothing measured. Zero would read as a stalled machine."""
    assert np.isnan(PoolScorer(ParallelEvaluator("unused", processes=4)).efficiency)


# --- memory, which is what actually sizes the next machine --------------------


def test_memory_is_sampled_live_across_the_process_tree(snapshot):
    """`ru_maxrss` reports the heaviest *single* child, which sizes nothing.

    Added to the parent's peak it is neither the pool total nor a per-worker figure, and
    it is the number a 64-core machine would have been bought on.
    """
    row = measure(snapshot, workers=2, corpus_size=4, factors=False)

    assert row.memory.measured
    assert row.memory.aggregate_peak > 0
    assert row.memory.parent_peak > 0
    assert row.memory.samples > 1, "a background sampler must take more than one reading"


def test_a_short_run_is_still_measured():
    """Shorter than the sampling interval must not report 'not sampled'."""
    with MemorySampler(interval=60.0) as sampler:
        pass
    assert sampler.report.measured


def test_the_fit_check_leaves_headroom():
    """A pool sized to the last byte swaps rather than degrading."""
    report = MemoryReport(aggregate_peak=80 * 1024**3, samples=1)
    assert not report.fits_in(100 * 1024**3), "80 of 100 GiB leaves no room for OS and database"
    assert report.fits_in(200 * 1024**3)


def test_an_unmeasured_report_never_claims_a_fit():
    assert not MemoryReport().fits_in(1024**4)


# --- the column an instance is chosen on --------------------------------------


def test_cost_per_ten_thousand_candidates_is_the_comparison_unit():
    """Wall time flatters the bigger box; this is the column that decides."""
    row = Row(workers=8, trials=100, seconds=10.0, efficiency=1.0)
    assert row.seconds_per_candidate == pytest.approx(0.1)
    # 10,000 candidates at 0.1 s is 1,000 s, which at $3.60/hour is exactly $1.
    assert row.cost_per_10k(3.6) == pytest.approx(1.0)


def test_an_unmeasured_value_renders_as_absent_not_zero():
    """The same distinction the gate ledger draws: not measured is not zero."""
    fields = Row(workers=1, trials=1, seconds=1.0, efficiency=float("nan")).tsv().split("\t")
    assert fields[4] == "-", "unsampled memory must not render as 0.00"
    assert fields[6] == "-", "unmeasured efficiency must not render as 0.00"


# --- inputs are validated before anything expensive starts --------------------


@pytest.mark.parametrize("workers,size", [(0, 10), (-1, 10), (1, 0), (1, -5)])
def test_impossible_inputs_are_refused(snapshot, workers, size):
    with pytest.raises(ValueError):
        measure(snapshot, workers=workers, corpus_size=size, factors=False)


def test_the_cli_refuses_a_negative_rate():
    from deploy.benchmark import main

    with pytest.raises(SystemExit):
        main(["--workers", "1", "--rate", "-1"])
