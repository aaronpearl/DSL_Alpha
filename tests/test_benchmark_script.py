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


# --- the width a machine cannot hold is refused, not attempted ----------------
#
# `measure` passes `processes=workers` straight through, deliberately, so nothing checked
# memory at all. A 64-worker row projects ~225 GiB against a 0.54 GiB context; on a 256 GiB
# box that is `OOMKilled` with no traceback, and it is the *last* row of the sweep, so every
# cheaper row has already been paid for. `MemoryReport.fits_in` existed for this question
# and had no caller — it can only judge a row after it has run, which is too late to guard.


def test_a_width_that_cannot_fit_is_refused_before_the_pool_starts(snapshot, monkeypatch):
    """The guard, at the only moment it is worth anything: before any memory is committed."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context: 4)

    with pytest.raises(benchmark.WidthExceedsMemory) as refused:
        measure(snapshot, workers=8, corpus_size=2, factors=False)

    message = str(refused.value)
    assert "Max feasible width here: 4" in message, "the operator's next question is 'how wide'"
    assert "--force" in message, "a guard with no override freezes the estimate it protects"


def test_a_width_within_the_ceiling_is_not_refused(snapshot, monkeypatch):
    """The guard must not become a cap: the widths that fit still run."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context: 4)
    assert measure(snapshot, workers=4, corpus_size=2, factors=False).workers == 4


def test_force_runs_a_width_the_estimate_refuses(snapshot, monkeypatch):
    """`TRANSIENT_FACTOR` moves with feature count, panel length and objective.

    A guard derived from it that could not be overridden would freeze the constant this
    tool exists to replace with a measurement — so `--force` is load-bearing, not
    politeness.
    """
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context: 1)
    row = measure(snapshot, workers=2, corpus_size=2, factors=False, force=True)
    assert row.workers == 2


def test_an_unknowable_ceiling_does_not_refuse_everything(snapshot, monkeypatch):
    """None means "the machine will not say", which is not the same as "nothing fits"."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context: None)
    assert measure(snapshot, workers=1, corpus_size=2, factors=False).trials == 2


def test_the_refusal_exits_with_a_status_the_sweep_can_read(snapshot, monkeypatch, capsys):
    """Exit 3, not 1: "too wide for this box" is information, "broken" is not.

    `benchmark.sh` skips the row and keeps the ones below it, which are still a scaling
    curve. Aborting the sweep would throw away rows already paid for.
    """
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context: 1)

    with pytest.raises(SystemExit) as exited:
        benchmark.main(["--workers", "4", "--corpus", "2", "--raw-ic", "--snapshot", str(snapshot)])

    assert exited.value.code == benchmark.REFUSED_EXIT
    assert "Max feasible width here: 1" in capsys.readouterr().err


def test_the_ceiling_can_be_asked_for_without_running_a_row(snapshot, monkeypatch, capsys):
    """The caller the rule requires: `benchmark.sh` reads this once to trim the ladder."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context, worker=None: 43)
    benchmark.main(["--ceiling", "--snapshot", str(snapshot)])
    assert capsys.readouterr().out.strip() == "43"


def test_an_unknowable_ceiling_prints_a_word_the_sweep_can_test(snapshot, monkeypatch, capsys):
    """Not 0, which the shell would read as "skip everything"."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(benchmark, "feasible_width", lambda context, worker=None: None)
    benchmark.main(["--ceiling", "--snapshot", str(snapshot)])
    assert capsys.readouterr().out.strip() == "unknown"


def test_workers_is_still_required_for_an_actual_row():
    from deploy.benchmark import main

    with pytest.raises(SystemExit):
        main(["--corpus", "2"])


@pytest.mark.integration
def test_the_sweep_skips_a_width_it_cannot_hold_and_keeps_going(snapshot, tmp_path):
    """The caller, executed. Every other test here reads `benchmark.sh` as *text*.

    The script was shipped, documented, and had never been run once — which is exactly how
    it came to die on its first row with a `TypeError`. Asserting on its source would not
    have caught that then and will not catch a broken skip branch now, so this runs the
    real sweep: one width that fits, one that cannot, and the sweep must finish with both
    accounted for.

    The too-wide width is an absurd number rather than `ceiling + 1`, and the ceiling is
    read out of the script's own output rather than probed beforehand. The first draft did
    it the obvious way and was flaky by construction: `MEMORY_BUDGET` is a share of
    *currently free* memory by design, so two queries a second apart legitimately disagree,
    and `ceiling + 1` stops being too wide the moment something else on the machine exits.

    `FORCE=1` is deliberately *not* exercised here. It was verified by hand — 116 workers
    above a 115 ceiling ran and reported a row — but spawning a pool above the ceiling on a
    CI runner is precisely the failure this guard exists to prevent, and a test that can
    OOM the machine it runs on is not a test. The override's semantics are covered at the
    module level by `test_force_runs_a_width_the_estimate_refuses`.
    """
    import os
    import re
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    # No free memory this side of a petabyte puts the ceiling here, and the row is never
    # run — being skipped is the whole assertion.
    too_wide = 1_000_000_000

    result = subprocess.run(
        [str(root / "deploy" / "benchmark.sh")],
        capture_output=True,
        text=True,
        cwd=root,
        env={
            **os.environ,
            "PYTHON": sys.executable,
            "SNAPSHOT": str(snapshot),
            "WORKERS": f"1 {too_wide}",
            "CORPUS": "2",
            "RAW_IC": "1",
            "RATE": "1.00",
        },
    )

    assert result.returncode == 0, result.stderr
    announced = re.search(r"memory ceiling: (\S+) workers", result.stdout)
    assert announced, "the sweep must say what it can hold before it spends anything"
    if announced.group(1) == "unknown":
        pytest.skip("this machine will not report its memory, so there is no ceiling to exceed")

    rows = [line.split() for line in result.stdout.splitlines() if line[:1].isdigit()]
    by_width = {row[0]: row for row in rows}

    assert by_width[str(too_wide)][1] == "skipped:", "the width that cannot fit must be named"
    # And the row that *does* fit still ran, which is the half a refusal would throw away.
    assert by_width["1"][1] == "2", "the one-worker row scored its two candidates"


# --- the ceiling stops being a projection once a row has measured one -----------
#
# `TRANSIENT_FACTOR = 6.5` was measured on a laptop. The same panel in a Linux container
# peaked at **11.1x** the context — the constant under-predicts by 1.7x there, in the
# direction that kills runs. A guard resting on it is only as portable as it is, so every
# completed row feeds its measured per-worker peak back in.


def test_a_measured_worker_peak_tightens_the_ceiling(snapshot, monkeypatch):
    import deploy.benchmark as benchmark
    from data.panels_io import load_context

    monkeypatch.setattr(benchmark, "available_memory_bytes", lambda: 64 * 1024**3)
    context = load_context(snapshot)

    projected = benchmark.feasible_width(context)
    assert projected is not None

    heavy = benchmark.feasible_width(context, worker_bytes=8 * 1024**3)
    assert heavy < projected, "a worker heavier than the estimate must narrow the ladder"


def test_a_measured_worker_peak_never_loosens_the_ceiling(snapshot, monkeypatch):
    """A narrow row understates what a wide one costs in shared pages.

    So the measurement is allowed to tighten the bound and not to relax it — otherwise the
    one-worker row, which is the cheapest and the first, would licence every width above
    it.
    """
    import deploy.benchmark as benchmark
    from data.panels_io import load_context

    monkeypatch.setattr(benchmark, "available_memory_bytes", lambda: 64 * 1024**3)
    context = load_context(snapshot)

    projected = benchmark.feasible_width(context)
    featherweight = benchmark.feasible_width(context, worker_bytes=1024**2)
    assert featherweight == projected


def test_the_measured_ceiling_is_reachable_from_the_command_line(snapshot, monkeypatch, capsys):
    """The caller: `benchmark.sh` passes each row's `workerGiB` back through this flag."""
    import deploy.benchmark as benchmark

    monkeypatch.setattr(
        benchmark, "feasible_width", lambda context, worker=None: 7 if worker else 9
    )
    benchmark.main(["--ceiling", "--worker-gib", "4.69", "--snapshot", str(snapshot)])
    assert capsys.readouterr().out.strip() == "7"


def test_a_nonsense_worker_peak_is_refused(snapshot):
    from deploy.benchmark import main

    with pytest.raises(SystemExit):
        main(["--ceiling", "--worker-gib", "0", "--snapshot", str(snapshot)])


def test_arguments_are_validated_before_the_disk_is_touched(monkeypatch):
    """`--rate -1` must be a usage error, not `FileNotFoundError: no panel snapshot`.

    Resolving the snapshot before validating made every argument error depend on the
    machine having a built snapshot — true here, false on every CI runner, which is exactly
    where it failed.
    """
    import deploy.benchmark as benchmark

    def absent() -> object:
        raise FileNotFoundError("no panel snapshot")

    monkeypatch.setattr(benchmark, "latest_snapshot", absent)

    for argv in (["--workers", "1", "--rate", "-1"], ["--corpus", "2"]):
        with pytest.raises(SystemExit) as exited:
            benchmark.main(argv)
        assert exited.value.code == 2, argv


def test_the_ceiling_is_computed_from_the_real_snapshot(snapshot):
    """Reachability: unmocked, on a real context, it returns a usable number.

    Every assertion above mocks `feasible_width`, so this is the one that proves the thing
    being mocked exists and works. A guard that only fires against a stub is not a guard.
    """
    from data.panels_io import load_context
    from deploy.benchmark import feasible_width

    ceiling = feasible_width(load_context(snapshot))
    assert ceiling is None or ceiling >= 1


def test_a_row_that_fits_prints_the_cost_and_its_memory(snapshot, capsys):
    """The happy path through `main`, which nothing exercised end to end.

    Every other CLI test here asserts a refusal or a usage error, so the path an operator
    actually takes — a row, its price, and the memory line the next machine is sized from —
    was the one with no coverage at all.
    """
    from deploy.benchmark import main

    main(
        [
            "--workers",
            "1",
            "--corpus",
            "2",
            "--raw-ic",
            "--rate",
            "1.00",
            "--snapshot",
            str(snapshot),
        ]
    )

    captured = capsys.readouterr()
    fields = captured.out.strip().split("\t")
    assert fields[0] == "1" and fields[1] == "2"
    assert float(fields[-1]) > 0, "the $/10k column is what an instance is chosen on"
    assert "memory: aggregate peak" in captured.err
    assert "objective raw-ic" in captured.err
