"""How long everything took — measured, persisted, and readable afterwards.

Timing is the one kind of instrumentation that is dangerous to add carelessly: it touches
the inner loop of the search and the inner loop of validation, and an instrument that
perturbs its subject is worse than no instrument. So the load-bearing tests here are
`test_timing_does_not_change_the_search` and
`test_a_gate_that_never_ran_is_absent_not_zero`.

The second one is the same defect `validation/ledger.py` was written to kill, in a new
place: gates short-circuit, so most gates never run on most candidates, and recording
zero seconds for a gate that was never reached would report the most expensive gates in
the pipeline as the cheapest ones.
"""

import json
import time

import numpy as np
import pytest
from conftest import scoring_for

from dsl import canonical, parse
from search.evolve import evolve
from search.parallel import ParallelEvaluator


@pytest.fixture
def small(make_ctx):
    """A panel long enough to score on and short enough to evolve on repeatedly."""
    return make_ctx(seed=3, n_dates=260)


# --- per generation ----------------------------------------------------------


def test_every_completed_generation_reports_what_it_cost(small):
    """The measurement the whole change exists for: a generation has a price."""
    result = evolve(
        small,
        scoring_for(small),
        generations=3,
        population_size=16,
        seed=1,
        patience=None,
        verbose=False,
    )

    assert not result.history.empty
    for column in ("seconds", "score_seconds", "breed_seconds", "scored", "cached"):
        assert column in result.history, f"{column} missing from the generation history"

    timed = result.history.dropna(subset=["seconds"])
    assert len(timed) == 3, "every generation that bred should carry a timing"
    assert (timed["seconds"] > 0).all()
    assert np.isfinite(timed["seconds"]).all()


def test_the_phases_add_up_to_no_more_than_the_generation(small):
    """Scoring and breeding are disjoint parts of the same wall clock."""
    result = evolve(
        small,
        scoring_for(small),
        generations=2,
        population_size=16,
        seed=2,
        patience=None,
        verbose=False,
    )
    timed = result.history.dropna(subset=["seconds"])
    total = timed["score_seconds"] + timed["breed_seconds"]
    # Equality up to the cost of the bookkeeping between the two phases.
    assert (total <= timed["seconds"] + 1e-6).all()


def test_cache_hits_are_counted_apart_from_fresh_scoring(small):
    """A fast generation full of cache hits is not evidence of a fast machine.

    Replaying a run against its own cache makes almost every candidate free. Without the
    `cached` column those free candidates are indistinguishable from scored ones, and
    every per-candidate cost derived from the run is deflated by however much the search
    happened to repeat itself.
    """
    first = evolve(
        small,
        scoring_for(small),
        generations=3,
        population_size=16,
        seed=3,
        patience=None,
        verbose=False,
    )
    replay = evolve(
        small,
        scoring_for(small),
        generations=3,
        population_size=16,
        seed=3,
        patience=None,
        verbose=False,
        initial_cache=first.cache,
    )

    timed = replay.history.dropna(subset=["seconds"])
    assert timed["cached"].sum() > 0, "a replayed search must hit the cache it was given"
    assert timed["cached"].sum() > timed["scored"].sum(), (
        "replaying the same seed should be mostly cache hits"
    )


def test_the_starting_population_is_timed_apart_from_generation_zero(small):
    """A one-off cost folded into the first generation makes it look permanently slower."""
    result = evolve(
        small,
        scoring_for(small),
        generations=2,
        population_size=16,
        seed=4,
        patience=None,
        verbose=False,
    )
    assert result.setup_seconds > 0
    assert np.isfinite(result.setup_seconds)


def test_a_generation_that_stopped_early_has_no_timing_rather_than_zero(small):
    """The distinction the ledger exists to make, applied to the clock.

    A cycle that stops on stagnation records a history row for the generation it stopped
    in, and that generation never bred. Zero would drag the median seconds-per-generation
    down and make the campaign look cheaper than it was.
    """
    result = evolve(
        small,
        scoring_for(small),
        generations=12,
        population_size=10,
        seed=5,
        patience=1,
        verbose=False,
        seed_population=[parse("cs_rank(close)")] * 10,
    )
    assert result.stopped_because != "generations", "this run was meant to stop early"
    # One row per generation reached, and strictly fewer timings than rows: the
    # generation it stopped in has a record of having happened and no cost attached.
    timed = result.history["seconds"].notna().sum() if "seconds" in result.history else 0
    assert timed < len(result.history)


def test_timing_does_not_change_the_search(small):
    """An instrument that perturbs its subject is worse than no instrument.

    Two runs at the same seed must agree on every result, and the timings are the only
    thing allowed to differ between them.
    """
    first = evolve(
        small,
        scoring_for(small),
        generations=3,
        population_size=16,
        seed=9,
        patience=None,
        verbose=False,
    )
    second = evolve(
        small,
        scoring_for(small),
        generations=3,
        population_size=16,
        seed=9,
        patience=None,
        verbose=False,
    )

    assert [canonical(i.expr) for i in first.best] == [canonical(i.expr) for i in second.best]
    assert [i.value for i in first.best] == [i.value for i in second.best]
    assert first.trials == second.trials
    # Same numbers, different clocks.
    assert not first.history["seconds"].equals(second.history["seconds"])


def test_timings_survive_a_checkpoint(small, tmp_path):
    """A rented box that is interrupted must not lose the cost of what it already did."""
    from research.runner import LoopState, load_checkpoint, save_checkpoint

    result = evolve(
        small,
        scoring_for(small),
        generations=2,
        population_size=12,
        seed=6,
        patience=None,
        verbose=False,
    )
    history = result.history.reset_index().to_dict("records")
    state = LoopState(evolution_history=history)
    save_checkpoint("timed", state, {}, [], tmp_path)

    restored, _ = load_checkpoint("timed", tmp_path)
    seconds = [row["seconds"] for row in restored.evolution_history]
    assert seconds == [row["seconds"] for row in history]
    assert all(value > 0 for value in seconds)

    # And a resumed run keeps them rather than starting the history over.
    resumed = evolve(
        small,
        scoring_for(small),
        generations=3,
        population_size=12,
        seed=6,
        patience=None,
        verbose=False,
        start_generation=2,
        initial_history=restored.evolution_history,
    )
    assert len(resumed.history) == 3
    assert resumed.history["seconds"].notna().sum() >= 2


# --- the pool ----------------------------------------------------------------


def test_the_evaluator_reports_what_each_candidate_cost(tmp_path, dsl_context):
    """Per-candidate cost is what separates a slow machine from an idle pool."""
    from data.panels_io import load_context
    from tests.test_research_loop import write_snapshot

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    scoring = scoring_for(load_context(snapshot))
    with ParallelEvaluator(snapshot, scoring, processes=1) as evaluator:
        scored = evaluator.score([parse("cs_rank(close)"), parse("cs_rank(ts_returns(close, 5))")])

    assert len(scored) == 2
    assert len(evaluator.last_seconds) == 2
    assert all(seconds > 0 for seconds in evaluator.last_seconds)


def test_efficiency_is_the_share_of_the_pool_that_was_busy():
    """The number the build plan assumes is 0.75 and has never measured."""
    evaluator = ParallelEvaluator("unused", None, processes=4)
    evaluator.last_seconds = [1.0, 1.0, 1.0, 1.0]
    # Four seconds of work, one second of wall clock, four workers: fully busy.
    assert evaluator.efficiency(1.0) == pytest.approx(1.0)
    # The same work taking twice as long means the pool was half idle.
    assert evaluator.efficiency(2.0) == pytest.approx(0.5)


def test_efficiency_is_unmeasured_rather_than_zero_without_a_batch():
    """Nothing scored means nothing measured. Zero would read as a stalled machine."""
    evaluator = ParallelEvaluator("unused", None, processes=4)
    assert np.isnan(evaluator.efficiency(1.0))


def test_a_rejected_candidate_is_still_timed(monkeypatch, dsl_context):
    """A rejection that takes four seconds still occupied a worker for four seconds."""
    import search.parallel as parallel

    monkeypatch.setattr(parallel, "_CONTEXT", dsl_context)
    monkeypatch.setattr(parallel, "_SCORING", scoring_for(dsl_context))
    _, fitness, seconds = parallel._score_one("cs_zscore(close)")
    assert fitness.rejected == "redundant root"
    assert seconds > 0


# --- per validation ----------------------------------------------------------


def _validation_setup():
    import sys

    sys.path.insert(0, "tests")
    import pandas as pd
    from conftest import make_context

    from data.factors import FACTOR_COLUMNS

    ctx = make_context(seed=11, n_dates=900)
    rng = np.random.default_rng(11)
    factors = pd.DataFrame(
        rng.normal(0, 0.008, (len(ctx.index), len(FACTOR_COLUMNS))),
        index=ctx.index,
        columns=FACTOR_COLUMNS,
    )
    return ctx, factors


def test_every_gate_that_ran_reports_its_seconds():
    from validation.pipeline import validate

    ctx, factors = _validation_setup()
    verdict, _ = validate(
        parse("ts_returns(close, 5)"),
        ctx,
        factors,
        n_trials=10,
        in_sample_ic=+0.01,
        permutations=20,
    )
    assert verdict.gate_seconds, "a candidate that reached any gate must record its cost"
    assert "prepare" in verdict.gate_seconds
    assert all(seconds >= 0 for seconds in verdict.gate_seconds.values())
    assert verdict.eval_seconds == pytest.approx(sum(verdict.gate_seconds.values()))


def test_a_gate_that_never_ran_is_absent_not_zero():
    """The ledger's distinction, applied to the clock.

    With a single-gate ordering, every other gate in the pipeline was never reached. If
    they appeared at zero seconds, the mean cost of the expensive late gates would be
    computed over candidates that never reached them — which is how a pipeline comes to
    believe its slowest gate is free.
    """
    from validation.gates import gate_coverage
    from validation.pipeline import validate

    ctx, factors = _validation_setup()
    verdict, _ = validate(
        parse("ts_returns(close, 5)"),
        ctx,
        factors,
        n_trials=10,
        in_sample_ic=+0.01,
        gates=(gate_coverage,),
    )
    assert set(verdict.gate_seconds) == {"prepare", "gate_coverage"}
    assert "gate_permutation" not in verdict.gate_seconds


def test_the_timing_table_finds_a_deliberately_slow_gate():
    """A report that cannot find a planted delay is not measuring anything."""
    from validation.pipeline import LibraryResult, Verdict

    result = LibraryResult(
        verdicts=[
            Verdict(
                expression="a",
                alpha_hash="h1",
                gate_seconds={"prepare": 0.01, "gate_slow": 2.0, "gate_ic": 0.02},
            ),
            Verdict(
                expression="b",
                alpha_hash="h2",
                gate_seconds={"prepare": 0.01, "gate_slow": 2.0},
            ),
        ]
    )
    table = result.timing()
    assert table.index[0] == "gate_slow"
    assert table.loc["gate_slow", "calls"] == 2
    assert table.loc["gate_ic", "calls"] == 1, "a gate reached once is charged once"
    assert table.loc["gate_slow", "share"] > 0.9


def test_the_timing_table_is_empty_rather_than_wrong_without_data():
    from validation.pipeline import LibraryResult

    assert LibraryResult().timing().empty


# --- reading it back ---------------------------------------------------------


def test_the_report_prices_a_campaign(tmp_path):
    """Fields nobody reads are indistinguishable from fields nobody wrote."""
    from research.telemetry import EventSink, EventType
    from research.timing import read_events, summarise

    sink = EventSink(tmp_path / "events.jsonl")
    for generation in range(4):
        sink.emit(
            EventType.GENERATION_COMPLETED,
            "campaign",
            generation=generation,
            seconds=10.0,
            score_seconds=8.0,
            breed_seconds=2.0,
            scored=100,
            cached=5,
            efficiency=0.8,
        )

    pace = summarise(read_events(tmp_path / "events.jsonl"))
    assert pace is not None
    assert pace.generations == 4
    assert pace.seconds_median == pytest.approx(10.0)
    assert pace.scored_total == 400
    assert pace.score_share == pytest.approx(0.8)
    assert pace.seconds_per_candidate == pytest.approx(0.1)
    # 10,000 candidates at 0.1s each is 1000s, which at $3.60/hour is exactly $1.
    assert pace.cost_per_10k(3.6) == pytest.approx(1.0)


def test_incomplete_generations_are_dropped_from_the_pace_not_counted_as_instant(tmp_path):
    """A stalled generation reported as zero seconds is a campaign that looks free."""
    from research.telemetry import EventSink, EventType
    from research.timing import read_events, summarise

    sink = EventSink(tmp_path / "events.jsonl")
    sink.emit(EventType.GENERATION_COMPLETED, "c", generation=0, seconds=10.0, scored=100)
    sink.emit(EventType.GENERATION_COMPLETED, "c", generation=1, seconds=None, scored=None)

    pace = summarise(read_events(tmp_path / "events.jsonl"))
    assert pace is not None
    assert pace.generations == 1, "the generation with no timing must not be counted"
    assert pace.seconds_median == pytest.approx(10.0)


def test_the_report_says_so_when_there_is_nothing_to_report(tmp_path, capsys):
    from research.timing import main

    main(["--events", str(tmp_path / "absent.jsonl")])
    assert "no generation events" in capsys.readouterr().out


# --- the run must survive its own telemetry ----------------------------------


def test_a_campaign_emits_generation_timings(tmp_path, dsl_context, monkeypatch):
    """The producer the sink was written for. Reachability, end to end.

    `EventSink` and every generation-level event type existed before this, and nothing in
    `research/` ever emitted one — the exact "capability with no caller" shape this
    repository has shipped four times.
    """
    from research.runner import LoopConfig, run_loop
    from research.telemetry import EventSink
    from tests.test_research_loop import write_snapshot

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    sink = EventSink(tmp_path / "events.jsonl")
    run_loop(
        LoopConfig(
            cycles=1,
            generations_per_cycle=2,
            population_size=10,
            persist_results=False,
            factor_orthogonal=False,
            processes=1,
            patience=None,
        ),
        name="telemetered",
        snapshot=snapshot,
        verbose=False,
        checkpoint_dir=tmp_path / "checkpoints",
        sink=sink,
    )

    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    kinds = [event["type"] for event in events]
    assert "campaign_started" in kinds
    assert "generation_completed" in kinds
    assert "cycle_completed" in kinds
    assert "campaign_completed" in kinds

    generations = [e for e in events if e["type"] == "generation_completed"]
    assert generations, "a campaign that ran generations must report them"
    assert all(e["payload"]["seconds"] > 0 for e in generations)

    cycles = [e for e in events if e["type"] == "cycle_completed"]
    assert cycles[0]["payload"]["seconds"] > 0
    assert cycles[0]["payload"]["generation_seconds"]


def test_a_sink_that_cannot_write_does_not_stop_the_campaign(tmp_path, dsl_context):
    """Telemetry must never be able to damage the run it observes."""
    from research.runner import LoopConfig, run_loop
    from research.telemetry import EventSink
    from tests.test_research_loop import write_snapshot

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)

    class BrokenSink(EventSink):
        def emit(self, *args, **kwargs):
            self.errors.append("disk full")
            return None

    sink = BrokenSink(tmp_path / "events.jsonl")
    state = run_loop(
        LoopConfig(
            cycles=1,
            generations_per_cycle=2,
            population_size=10,
            persist_results=False,
            factor_orthogonal=False,
            processes=1,
            patience=None,
        ),
        name="broken-telemetry",
        snapshot=snapshot,
        verbose=False,
        checkpoint_dir=tmp_path / "checkpoints",
        sink=sink,
    )
    assert state.cycle == 1, "the campaign must complete even though every write failed"
    assert sink.errors


def test_the_cycle_history_records_its_own_duration(tmp_path, dsl_context):
    """Cumulative elapsed cannot answer "how long did that cycle take" after a resume."""
    from research.runner import LoopConfig, run_loop
    from tests.test_research_loop import write_snapshot

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    state = run_loop(
        LoopConfig(
            cycles=1,
            generations_per_cycle=2,
            population_size=10,
            persist_results=False,
            factor_orthogonal=False,
            processes=1,
            patience=None,
        ),
        name="timed-cycle",
        snapshot=snapshot,
        verbose=False,
        checkpoint_dir=tmp_path / "checkpoints",
    )
    row = state.history[0]
    assert row["seconds"] > 0
    assert row["seconds_per_generation"] > 0
    assert row["seconds"] <= row["elapsed"] + 1


def test_the_clock_is_monotonic_not_wall():
    """An NTP correction mid-generation must not be able to produce a negative duration."""
    import inspect

    from search import evolve as evolve_module
    from validation import gates

    for module in (evolve_module, gates):
        source = inspect.getsource(module)
        assert "perf_counter" in source
        assert "time.time()" not in source, f"{module.__name__} must not time with a wall clock"


def test_timing_is_not_a_config_field():
    """A telemetry setting in `LoopConfig` would invalidate every existing checkpoint.

    `checkpoint_metadata` hashes the config, so where the events go would decide which
    runs are resumable. That is a high price for a log path.
    """
    from research.runner import LoopConfig

    names = {field for field in LoopConfig().__dataclass_fields__}
    assert not {"sink", "events", "event_log", "telemetry"} & names


def test_timing_overhead_is_negligible_against_a_scored_candidate():
    """The instrument has to be cheap relative to what it measures.

    A candidate costs seconds; two `perf_counter` calls cost nanoseconds. Asserted rather
    than assumed, because "it's only a timer" is how per-item instrumentation ends up
    dominating a tight loop.
    """
    started = time.perf_counter()
    for _ in range(10_000):
        time.perf_counter()
    per_call = (time.perf_counter() - started) / 10_000
    assert per_call < 1e-5


# --- the batch must be able to fill the pool ----------------------------------


@pytest.mark.parametrize("workers", [1, 4, 8, 16, 32, 64, 128])
def test_a_batch_can_reach_every_worker(workers):
    """The pool is handed chunks, so a chunk that is too large leaves workers idle."""
    evaluator = ParallelEvaluator("unused", None, processes=workers)
    batch = 16 * workers
    assert batch // evaluator.chunksize(batch) >= workers


def test_chunksize_is_never_zero_or_larger_than_the_batch():
    """`n // (4 * workers)` is zero for small batches."""
    for workers in (1, 8, 64, 256):
        evaluator = ParallelEvaluator("unused", None, processes=workers)
        for n in (1, 3, 7, 64, 1000):
            size = evaluator.chunksize(n)
            assert 1 <= size <= n, f"chunksize({n}) at {workers} workers was {size}"
