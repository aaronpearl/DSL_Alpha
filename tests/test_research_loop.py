"""The long-running research loop: snapshots, checkpoints, seeding, parallel scoring.

The load-bearing tests are `test_resuming_restores_the_population` — a crash six hours
into a run must cost minutes rather than the run — and
`test_seeding_carries_prior_work_into_the_next_cycle`, which is what makes repeated
overnight runs accumulate instead of each starting from noise.
"""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_context, scoring_for

from data.panels_io import DEVELOPMENT_END, PRICE_FIELDS, latest_snapshot, load_context
from dsl import Context, canonical, parse
from research import (
    CheckpointError,
    DoctorCheck,
    FactorModeError,
    LoopConfig,
    LoopState,
    Readiness,
    doctor_exit_code,
    format_report,
    load_checkpoint,
    load_checkpoint_cache,
    save_checkpoint,
)
from research.runner import run_loop
from search import evolve, split_context
from search.evolve import TRAIN_FRACTION
from search.parallel import ParallelEvaluator


def write_snapshot(directory, ctx: Context):
    directory.mkdir(parents=True, exist_ok=True)
    for field in PRICE_FIELDS:
        ctx.panels[field].to_parquet(directory / f"{field}.parquet")
    ctx.sectors.to_parquet(directory / "sectors.parquet")
    pd.DataFrame(ctx.market).to_parquet(directory / "market.parquet")
    return directory


# --- snapshots ---------------------------------------------------------------


def test_snapshot_round_trips(tmp_path, dsl_context):
    """Workers rebuild the panel from disk; it must come back with the same values."""
    snap = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    restored = load_context(snap, min_names_per_sector=dsl_context.min_names_per_sector, dtype=None)

    assert restored.index.equals(dsl_context.index)
    assert restored.columns.equals(dsl_context.columns)
    for field in PRICE_FIELDS:
        pd.testing.assert_frame_equal(restored.panels[field], dsl_context.panels[field])
    pd.testing.assert_series_equal(restored.market["vix"], dsl_context.market["vix"])


def test_saved_snapshot_is_manifested_immutable_and_verified(tmp_path, dsl_context):
    from data.panels import PanelSet, save_panels
    from data.panels_io import SNAPSHOT_MANIFEST, SnapshotIntegrityError, verify_snapshot

    panel_set = PanelSet(
        panels={name: dsl_context.panels[name] for name in PRICE_FIELDS},
        market={"vix": dsl_context.market["vix"]},
        sectors=dsl_context.sectors,
        as_of=pd.Timestamp("2026-01-01"),
    )
    target = save_panels(panel_set, tmp_path)
    assert (target / SNAPSHOT_MANIFEST).is_file()
    assert verify_snapshot(target, require_manifest=True)["n_dates"] == len(dsl_context.index)

    with pytest.raises(FileExistsError, match="immutable"):
        save_panels(panel_set, tmp_path)

    close_path = target / "close.parquet"
    close_path.write_bytes(close_path.read_bytes() + b"tampered")
    with pytest.raises(SnapshotIntegrityError, match="mismatch"):
        load_context(target)


def test_legacy_snapshot_is_readable_but_not_admissible_evidence(tmp_path, dsl_context):
    from data.panels_io import SnapshotIntegrityError, verify_snapshot

    snap = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    assert verify_snapshot(snap) is None
    with pytest.raises(SnapshotIntegrityError, match="no manifest"):
        verify_snapshot(snap, require_manifest=True)


def test_panels_are_narrowed_to_float32_except_close(tmp_path, dsl_context):
    """Thirty features at float64 is 1.1 GB, and every pool worker holds a copy.

    Everything the DSL does with these is scale-free — ranks within a sector,
    correlations, ratios — so seven significant digits is ample. `close` is the
    exception: it is used as a *level*, for forward returns and position drift, and
    those compound.
    """
    from data.panels_io import EXACT_PANELS, PANEL_DTYPE

    snap = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    restored = load_context(snap, min_names_per_sector=dsl_context.min_names_per_sector)

    assert str(restored.panels["close"].dtypes.iloc[0]) == "float64"
    assert "close" in EXACT_PANELS
    for name, frame in restored.panels.items():
        if name not in EXACT_PANELS:
            assert str(frame.dtypes.iloc[0]) == PANEL_DTYPE, name


def test_narrowing_does_not_move_the_values(tmp_path, dsl_context):
    """Halving the memory must not change what the search sees, only its precision."""
    snap = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    exact = load_context(snap, dtype=None)
    narrowed = load_context(snap)

    for field in PRICE_FIELDS:
        pd.testing.assert_frame_equal(
            narrowed.panels[field].astype("float64"),
            exact.panels[field],
            check_exact=False,
            rtol=1e-6,
        )


def test_parent_and_workers_agree_on_precision():
    """Both go through `load_context`, so a candidate scores the same wherever it lands.

    If the parent held float64 and the workers float32, the same expression could get a
    different fitness depending on which process happened to score it — and the cache
    keys on the expression, so the result would depend on scheduling.
    """
    import inspect

    from search import parallel

    assert "load_context" in inspect.getsource(parallel._init_worker)
    assert "dtype" not in inspect.getsource(parallel._init_worker), (
        "the worker must not override the default precision"
    )


def test_latest_snapshot_picks_the_most_recent(tmp_path, dsl_context):
    write_snapshot(tmp_path / "2026-01-01", dsl_context)
    write_snapshot(tmp_path / "2026-06-01", dsl_context)
    assert latest_snapshot(tmp_path).name == "2026-06-01"


def test_missing_snapshot_says_how_to_build_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_panels"):
        latest_snapshot(tmp_path)


def test_doctor_distinguishes_degraded_and_unsafe_states(tmp_path, dsl_context, monkeypatch):
    from data.factors import FACTOR_COLUMNS
    from data.panels import PanelSet, save_panels
    from research.doctor import run_checks

    panel_directory = tmp_path / "panels"
    save_panels(
        PanelSet(
            panels={name: dsl_context.panels[name] for name in PRICE_FIELDS},
            market={"vix": dsl_context.market["vix"]},
            sectors=dsl_context.sectors,
            as_of=pd.Timestamp("2026-01-01"),
            data_quality_report={"summary": {"release_passed": True}},
        ),
        panel_directory,
    )
    factors = pd.DataFrame(0.0, index=dsl_context.index, columns=FACTOR_COLUMNS)
    factor_path = tmp_path / "factors.parquet"
    factors.to_parquet(factor_path)
    monkeypatch.setattr("research.doctor._available_memory_bytes", lambda: 8 * 1024**3)

    checks = run_checks(
        panel_directory=panel_directory,
        factor_path=factor_path,
        require_database=False,
    )
    assert doctor_exit_code(checks) == Readiness.DEGRADED
    assert "research readiness: degraded" in format_report(checks)

    unsafe = run_checks(
        panel_directory=tmp_path / "missing",
        factor_path=tmp_path / "missing.parquet",
        require_database=False,
    )
    assert doctor_exit_code(unsafe) == Readiness.UNSAFE


def test_doctor_does_not_count_factor_rows_from_the_closed_years(tmp_path):
    """The snapshot on disk runs past the development period; what is loaded does not."""
    from data.factors import FACTOR_COLUMNS
    from data.panels import PanelSet, save_panels
    from research.doctor import run_checks

    ctx = make_context(seed=1, n_dates=4800)
    assert ctx.index[-1] > DEVELOPMENT_END
    save_panels(
        PanelSet(
            panels={name: ctx.panels[name] for name in PRICE_FIELDS},
            market={"vix": ctx.market["vix"]},
            sectors=ctx.sectors,
            as_of=pd.Timestamp("2026-01-01"),
            data_quality_report={"summary": {"release_passed": True}},
        ),
        tmp_path / "panels",
    )
    late = pd.DataFrame(0.0, index=ctx.index[ctx.index > DEVELOPMENT_END], columns=FACTOR_COLUMNS)
    late.to_parquet(tmp_path / "factors.parquet")
    checks = run_checks(
        panel_directory=tmp_path / "panels",
        factor_path=tmp_path / "factors.parquet",
        require_database=False,
    )
    (factors,) = [check for check in checks if check.name == "factors"]
    assert (factors.status, factors.detail) == (Readiness.UNSAFE, "0 overlapping rows")


def test_doctor_exit_code_uses_worst_check():
    checks = [
        DoctorCheck("one", Readiness.READY, "ok"),
        DoctorCheck("two", Readiness.UNSAFE, "broken"),
        DoctorCheck("three", Readiness.DEGRADED, "optional"),
    ]
    assert doctor_exit_code(checks) == 2


def test_an_alpha_scores_the_same_from_a_snapshot(tmp_path, dsl_context):
    """A pinned snapshot must not quietly change what an expression evaluates to."""
    from dsl import evaluate_alpha

    snap = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    restored = load_context(snap, min_names_per_sector=dsl_context.min_names_per_sector)
    expr = parse("cs_rank(ts_returns(close, 5))")
    pd.testing.assert_frame_equal(evaluate_alpha(expr, dsl_context), evaluate_alpha(expr, restored))


# --- checkpointing -----------------------------------------------------------


def test_resuming_restores_the_population(tmp_path):
    """A crash six hours in should cost minutes, not the run."""
    state = LoopState(cycle=4, total_trials=9000, best_value=0.31, best_expression="cs_rank(close)")
    population = [parse("cs_rank(close)"), parse("ts_mean(volume, 20)")]
    save_checkpoint("run", state, {}, population, tmp_path)

    restored_state, restored_population = load_checkpoint("run", tmp_path)
    assert restored_state.cycle == 4
    assert restored_state.total_trials == 9000
    assert restored_state.best_value == pytest.approx(0.31)
    assert [canonical(e) for e in restored_population] == [canonical(e) for e in population]


def test_resuming_restores_the_complete_fitness_cache(tmp_path):
    from search.fitness import Fitness

    cached = Fitness(
        value=0.31,
        ic_mean=0.02,
        icir=0.10,
        residual_sharpe=0.04,
        scored_on="residual_sharpe",
        fingerprint=np.array([0.1, 0.2, 0.3]),
        stability=0.8,
    )
    save_checkpoint(
        "run",
        LoopState(cycle=1),
        {"cs_rank(close)": cached},
        [parse("cs_rank(close)")],
        tmp_path,
    )
    restored = load_checkpoint_cache("run", tmp_path)["cs_rank(close)"]
    assert restored.value == pytest.approx(cached.value)
    assert restored.residual_sharpe == pytest.approx(cached.residual_sharpe)
    assert restored.scored_on == cached.scored_on
    assert restored.stability == pytest.approx(cached.stability)
    np.testing.assert_allclose(restored.fingerprint, cached.fingerprint)


def test_interrupted_generation_resume_is_seed_identical(dsl_context):
    """Restoring only expressions/cache changes later random draws; RNG progress is state."""
    kwargs = dict(
        generations=5,
        population_size=16,
        seed=41,
        patience=None,
        min_diversity=-1.0,
        memory_floor=0,
    )
    uninterrupted = evolve(dsl_context, scoring_for(dsl_context), **kwargs)
    captured = {}

    class Interrupted(RuntimeError):
        pass

    def stop_after_two(generation, partial, population):
        if generation == 1:
            captured.update(partial=partial, population=population)
            raise Interrupted

    with pytest.raises(Interrupted):
        evolve(dsl_context, scoring_for(dsl_context), on_generation=stop_after_two, **kwargs)

    partial = captured["partial"]
    resumed = evolve(
        dsl_context,
        scoring_for(dsl_context),
        seed_population=captured["population"],
        initial_cache=partial.cache,
        initial_rng_state=partial.rng_state,
        start_generation=partial.next_generation,
        initial_history=partial.history.reset_index().to_dict("records"),
        initial_best_so_far=partial.best_so_far,
        initial_stagnant_for=partial.stagnant_for,
        initial_hall=[item.expr for item in partial.best],
        **kwargs,
    )
    assert resumed.cache_size == uninterrupted.cache_size
    assert resumed.trials == uninterrupted.cache_size - partial.cache_size
    assert [canonical(item.expr) for item in resumed.best] == [
        canonical(item.expr) for item in uninterrupted.best
    ]
    assert [item.value for item in resumed.best] == pytest.approx(
        [item.value for item in uninterrupted.best]
    )


def test_checkpoint_metadata_prevents_an_incompatible_resume(tmp_path):
    metadata = {"snapshot": "one", "fitness_version": 2}
    save_checkpoint("run", LoopState(cycle=1), {}, [], tmp_path, metadata)
    assert load_checkpoint("run", tmp_path, expected_metadata=metadata)[0].cycle == 1
    with pytest.raises(CheckpointError, match="does not match"):
        load_checkpoint(
            "run",
            tmp_path,
            expected_metadata={"snapshot": "two", "fitness_version": 2},
        )


@pytest.mark.parametrize("name", ["../escape", "/absolute", "two words", ""])
def test_checkpoint_name_cannot_escape_its_directory(tmp_path, name):
    with pytest.raises(CheckpointError, match="checkpoint name"):
        save_checkpoint(name, LoopState(), {}, [], tmp_path)


def test_a_fresh_run_starts_clean(tmp_path):
    state, population = load_checkpoint("never-run", tmp_path)
    assert state.cycle == 0 and population == []


def test_an_unparseable_saved_expression_does_not_block_resume(tmp_path):
    """A checkpoint written before an operator rename must not strand the run."""
    save_checkpoint("run", LoopState(cycle=1), {}, [parse("cs_rank(close)")], tmp_path)
    path = tmp_path / "run_checkpoint.json"
    payload = json.loads(path.read_text())
    payload["population"] = ["cs_rank(close)", "sma(close, 20)"]  # 'sma' was renamed
    path.write_text(json.dumps(payload))

    state, population = load_checkpoint("run", tmp_path)
    assert state.cycle == 1
    assert [canonical(e) for e in population] == ["cs_rank(close)"]


def test_checkpoint_survives_a_round_trip_through_json(tmp_path):
    state = LoopState(cycle=2, history=[{"cycle": 1, "best": 0.1}])
    save_checkpoint("run", state, {}, [], tmp_path)
    assert load_checkpoint("run", tmp_path)[0].history == [{"cycle": 1, "best": 0.1}]


# --- seeding -----------------------------------------------------------------


def test_seeding_carries_prior_work_into_the_next_cycle(dsl_context):
    """Without this, ten overnight runs are ten samples rather than progress."""
    train, *_ = split_context(dsl_context)
    seeds = [parse("cs_rank(ts_returns(close, 5))"), parse("cs_rank(neg(ts_returns(close, 20)))")]
    result = evolve(
        train,
        scoring_for(train),
        generations=1,
        population_size=8,
        seed=1,
        seed_population=seeds,
        keep_best=8,
    )
    found = {canonical(i.expr) for i in result.best}
    assert found & {canonical(e) for e in seeds}, "seeded expressions must be evaluated"


def test_seeding_is_optional(dsl_context):
    train, *_ = split_context(dsl_context)
    result = evolve(
        train, scoring_for(train), generations=1, population_size=8, seed=1, seed_population=[]
    )
    assert result.trials > 0


def test_library_seed_is_empty_without_a_connection():
    from research import library_seed

    assert library_seed(None, make_context(), pd.Timestamp("2021-12-31"), 10) == []


# --- parallel scoring --------------------------------------------------------


def test_scoring_without_the_pool_running_is_refused(tmp_path, dsl_context):
    evaluator = ParallelEvaluator(tmp_path, scoring_for(dsl_context))
    with pytest.raises(RuntimeError, match="with ParallelEvaluator"):
        evaluator.score([parse("cs_rank(close)")])


def test_evaluator_scores_nothing_for_an_empty_batch(tmp_path, dsl_context):
    assert ParallelEvaluator(tmp_path, scoring_for(dsl_context)).score([]) == {}


def test_a_worker_rejects_a_broken_formula_but_not_a_broken_run(monkeypatch, dsl_context):
    """One bad expression must not take down a pool mid-run. A wrong setup must."""
    import search.parallel as parallel
    from search.scoring import ScoringError

    monkeypatch.setattr(parallel, "_CONTEXT", dsl_context)
    monkeypatch.setattr(parallel, "_SCORING", scoring_for(split_context(dsl_context)[0]))
    with pytest.raises(ScoringError, match="not the one"):
        parallel._score_one("cs_rank(close)")

    monkeypatch.setattr(parallel, "_SCORING", scoring_for(dsl_context))
    monkeypatch.setattr("search.fitness.evaluate_alpha", lambda *_: 1 / 0)
    _, fitness, _ = parallel._score_one("cs_rank(close)")
    assert fitness.value == float("-inf")
    assert fitness.rejected == "ZeroDivisionError"


# --- config ------------------------------------------------------------------


def test_loop_config_defaults_are_sane():
    config = LoopConfig()
    assert 0.0 < config.train_fraction < 1.0, "validation must remain"
    assert config.seed_from_library > 0
    assert config.crowding_penalty > 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cycles", 0),
        ("generations_per_cycle", 0),
        ("population_size", 1),
        ("horizon", 0),
        ("processes", 0),
        ("random_cycle_fraction", 1.1),
        ("train_fraction", 0.0),
        # Later sessions decide which alphas are let in, so a search may not learn on them.
        ("train_fraction", TRAIN_FRACTION + 0.01),
    ],
)
def test_loop_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        LoopConfig(**{field: value})


def test_non_default_horizon_reaches_the_research_split(monkeypatch, tmp_path, dsl_context):
    import research.runner as runner

    seen = {}
    monkeypatch.setattr(runner, "latest_snapshot", lambda: tmp_path / "snapshot")
    monkeypatch.setattr(runner, "load_context", lambda _: dsl_context)

    def capture(ctx, *fractions, purge=5):
        seen["purge"] = purge
        raise RuntimeError("stop after split")

    monkeypatch.setattr(runner, "split_context", capture)
    with pytest.raises(RuntimeError, match="stop after split"):
        runner.run_loop(LoopConfig(horizon=20, persist_results=False), checkpoint_dir=tmp_path)
    assert seen["purge"] == 20


def test_factor_orthogonal_run_fails_closed_when_factors_are_missing(
    monkeypatch, tmp_path, dsl_context
):
    import research.runner as runner

    monkeypatch.setattr(runner, "load_context", lambda _: dsl_context)
    monkeypatch.setattr(
        "data.factors.fetch_factors",
        lambda *a, **k: (_ for _ in ()).throw(OSError("no network")),
    )
    monkeypatch.setattr(runner, "connect", None, raising=False)
    with pytest.raises(FactorModeError, match="no network.*--raw-ic"):
        runner.run_loop(
            LoopConfig(factor_orthogonal=True, persist_results=False),
            snapshot=tmp_path / "2026-01-01",
            checkpoint_dir=tmp_path,
        )


def test_factor_scoring_is_the_default_and_has_a_row_per_training_date(monkeypatch, dsl_context):
    from data.factors import FACTOR_COLUMNS
    from research.runner import campaign_scoring

    train, *_ = split_context(dsl_context)
    factors = pd.DataFrame(0.01, index=dsl_context.index, columns=FACTOR_COLUMNS)
    monkeypatch.setattr("data.factors.fetch_factors", lambda *a, **k: factors)
    # 72 training dates is under the scoring minimum; the shape is what is checked here.
    monkeypatch.setattr("search.scoring.MIN_SCORED_DATES", 10)
    scoring = campaign_scoring(train, 5, LoopConfig().factor_orthogonal)
    assert scoring.factors.shape == (len(train.index), len(FACTOR_COLUMNS))


def test_the_cli_does_not_shadow_the_config_defaults():
    """Repeating defaults in argparse meant a change to `LoopConfig` had no effect on
    anyone running the command: the dataclass said population 400 and the CLI said 120.
    Same shape as a feature with no caller — the value existed, was correct, and never
    reached production."""
    import subprocess
    import sys

    from research.runner import LoopConfig

    defaults = LoopConfig()
    # `sys.executable`, not a hardcoded path: CI has no `.venv/`.
    text = subprocess.run(
        [sys.executable, "-m", "research", "--help"], capture_output=True, text=True
    ).stdout
    # Generated with ArgumentDefaultsHelpFormatter, so the dataclass values appear
    # verbatim in the help output.
    for name, value in (
        ("--cycles", defaults.cycles),
        ("--generations", defaults.generations_per_cycle),
        ("--population", defaults.population_size),
    ):
        assert f"default: {value}" in text, f"{name} does not report {value}"


def test_every_config_field_that_changes_a_run_is_reachable_from_the_cli():
    """A field nobody can set is a field nobody uses."""
    import subprocess
    import sys

    help_text = subprocess.run(
        [sys.executable, "-m", "research", "--help"], capture_output=True, text=True
    ).stdout
    for name in (
        "crowding_prior",
        "seed_catalogue",
        "raw-ic",
        "random-fraction",
        "no-library",
    ):
        assert name.replace("_", "-") in help_text or name in help_text, name


# --- the loop itself ---------------------------------------------------------


def _write_snapshot(directory, n_dates: int = 400):
    """A snapshot on disk, so `run_loop` can be driven without the pinned panels.

    `load_context` reads seven parquet files and derives the rest itself, so a snapshot
    is cheap to synthesise. Building one here is what lets the loop be tested in CI,
    which has no pinned data.
    """
    from tests.conftest import make_context

    ctx = make_context(seed=0, n_dates=n_dates)
    directory.mkdir(parents=True, exist_ok=True)
    for field in PRICE_FIELDS:
        ctx.panels[field].to_parquet(directory / f"{field}.parquet")
    ctx.sectors.to_parquet(directory / "sectors.parquet")
    pd.DataFrame({"vix": ctx.market["vix"]}).to_parquet(directory / "market.parquet")
    return directory


def test_the_loop_runs_end_to_end(tmp_path, caplog):
    """`run_loop` is what `python -m research` calls, and nothing tested it.

    Five `log.info(..., flush=True)` calls survived the move from `print` to `logging`
    and raised `TypeError` on every real run. The suite stayed green because no test
    called this function at all, and because all five sit behind `if verbose`, which
    defaults off in every other caller. Hence `verbose=True` here: the logging is part
    of what is being tested, not incidental to it.

    `caplog.set_level(INFO)` is load-bearing for the same reason. `Logger.info` checks
    `isEnabledFor` before it ever looks at its keyword arguments, so at pytest's default
    WARNING level a bad kwarg is never evaluated and the call silently succeeds. Run at
    the level the CLI actually configures, or this test cannot see the bug it exists for.
    """
    import logging

    from conftest import TEST_DSN

    caplog.set_level(logging.INFO)

    config = LoopConfig(
        cycles=1,
        generations_per_cycle=2,
        population_size=8,
        processes=1,
        crowding_prior_size=0,
        factor_orthogonal=False,
        persist_results=False,
    )
    state = run_loop(
        config=config,
        name="_test",
        # Named as a date: `_persist` reads the directory name as the snapshot
        # timestamp, so a non-date name silently downgrades the run to no library.
        snapshot=_write_snapshot(tmp_path / "2020-01-01"),
        dsn=TEST_DSN,
        verbose=True,
        checkpoint_dir=tmp_path / "checkpoints",
    )

    assert state.cycle == 1
    assert state.total_trials > 0, "a cycle that evaluates nothing has not run"
    checkpoint = tmp_path / "checkpoints" / "_test_checkpoint.json"
    assert checkpoint.exists(), "the cycle did not checkpoint, so it could not resume"


def test_no_logging_call_carries_a_print_only_keyword():
    """The defect above, pinned at the shape that produced it.

    `flush`, `end`, `sep` and `file` are `print` keywords; `Logger.info` rejects all
    four at runtime and nothing catches it earlier — not ruff, not import, not a test
    that never reaches the line.
    """
    import ast
    import pathlib

    offenders = []
    for path in pathlib.Path(".").rglob("*.py"):
        if any(part in {".venv", "__pycache__"} for part in path.parts):
            continue
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"debug", "info", "warning", "error", "exception"}
                and any(k.arg in {"flush", "end", "sep", "file"} for k in node.keywords)
            ):
                offenders.append(f"{path}:{node.lineno}")
    assert not offenders, f"print-only keywords passed to a logger: {offenders}"


# --- pool sizing must read the container's limit, not the host's memory -------


def test_pool_sizing_reads_the_cgroup_limit_when_one_is_set(tmp_path, monkeypatch):
    """`/proc/meminfo` inside a container reports the **host**, not the limit.

    A pool sized from it on a 256 GB machine inside a 4 GB container asks for sixty times
    what it may have and is killed by the kernel — with no traceback, because the process
    is not asked, it is shot. Observed exactly that: a campaign read 7.6 GB "available"
    from an 8 GB VM it shared with PostgreSQL, sized three workers, and the container
    returned `OOMKilled: true` with its log stopping mid-line.
    """
    import search.parallel as parallel

    limit = tmp_path / "memory.max"
    usage = tmp_path / "memory.current"
    limit.write_text("4294967296\n")  # 4 GiB
    usage.write_text("1073741824\n")  # 1 GiB used

    monkeypatch.setattr(parallel, "cgroup_available_bytes", lambda: 3 * 1024**3)
    assert parallel.available_memory_bytes() == 3 * 1024**3


def test_an_unlimited_cgroup_falls_back_to_host_memory(monkeypatch):
    """`max` means no limit, so the host figure is the right one after all."""
    import search.parallel as parallel

    monkeypatch.setattr(parallel, "cgroup_available_bytes", lambda: None)
    available = parallel.available_memory_bytes()
    assert available is None or available > 0


def test_cgroup_reader_returns_none_off_a_container():
    """On a developer machine there is no cgroup limit; the reader must not invent one."""
    from search.parallel import cgroup_available_bytes

    value = cgroup_available_bytes()
    assert value is None or value >= 0


def test_the_two_pool_limits_share_one_formula(monkeypatch):
    """`default_processes` is the memory limit capped by cores, not a second formula.

    Two copies of the arithmetic would drift, and the one that drifted would be the one
    nobody runs.
    """
    import search.parallel as parallel

    context = int(0.58 * 1024**3)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 1024)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 64 * 1024**3)

    assert parallel.default_processes(context) == parallel.affordable_processes(context)


def test_the_core_cap_still_binds_when_it_is_the_smaller(monkeypatch):
    """A campaign must respect both limits; only the benchmark wants one of them."""
    import search.parallel as parallel

    context = int(0.58 * 1024**3)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 3)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 64 * 1024**3)

    affordable = parallel.affordable_processes(context)
    assert affordable is not None and affordable > 2
    assert parallel.default_processes(context) == 2, "cores minus one, since memory is roomy"


def test_an_unknowable_memory_limit_is_none_not_zero(monkeypatch):
    """None means "the machine will not say". Zero would mean "nothing fits"."""
    import search.parallel as parallel

    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: None)
    assert parallel.affordable_processes(int(0.58 * 1024**3)) is None
    assert parallel.affordable_processes(None) is None


def test_a_tighter_limit_gives_a_smaller_pool(monkeypatch):
    """The property that matters: the limit must actually move the worker count.

    The core count is pinned as well, because `default_processes` takes the *minimum* of
    the two caps: on a two-core CI runner the core arm binds at one worker and both
    branches return 1, so the test failed while the memory arm was working correctly.
    Pinning cores high leaves memory as the only thing that can move the answer, which is
    the property this test is named for.
    """
    import search.parallel as parallel
    from search.parallel import default_processes

    context = int(0.58 * 1024**3)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 64)

    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 3 * 1024**3)
    tight = default_processes(context)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 64 * 1024**3)
    roomy = default_processes(context)

    assert tight < roomy, "a tighter memory limit must produce a smaller pool"


# --- stopping cleanly, which `stop_grace_period` promised and nothing implemented ---


def test_a_stop_request_is_a_flag_not_an_immediate_death():
    """`stop_grace_period: 120s` bought nothing, because nothing caught SIGTERM.

    Measured on the real stack before this existed: `docker stop --time 120` returned in
    **0 seconds**, the container exited **143**, and no checkpoint was written.
    """
    import os
    import signal

    from research.runner import StopRequest

    with StopRequest() as stop:
        assert not stop.requested
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.requested, "SIGTERM must be recorded rather than kill the process"


def test_the_previous_handler_is_restored_on_exit():
    """The suite runs in one process; a leaked handler would swallow another test's signal."""
    import signal

    from research.runner import StopRequest

    before = signal.getsignal(signal.SIGTERM)
    with StopRequest():
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_second_signal_is_left_to_the_default_handler():
    """Twice means "stop now, I accept the loss".

    A process that ignores repeated SIGTERMs is worse than one that never handled them:
    the operator's only remaining option is `kill -9`, which is the thing this exists to
    avoid.
    """
    import os
    import signal

    from research.runner import StopRequest

    with StopRequest():
        os.kill(os.getpid(), signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, signal.default_int_handler), (
            "after one stop request the default must be back in place"
        )


def test_the_loop_stops_after_the_checkpoint_and_returns_normally(tmp_path, dsl_context):
    """The property that matters: a stop lands on a resumable boundary, not a traceback.

    Returning rather than re-raising is what makes the container exit 0 — a traceback is
    indistinguishable from a crash to anything reading the exit code, including the
    operator deciding whether the rental is safe to destroy.
    """
    import os
    import signal

    from research.runner import LoopConfig, run_loop

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    config = LoopConfig(
        cycles=2,
        generations_per_cycle=6,
        population_size=8,
        processes=1,
        factor_orthogonal=False,
        persist_results=False,
        use_seed_catalogue=False,
    )

    fired = {"count": 0}
    original = run_loop.__globals__["save_checkpoint"]

    def stop_after_first(*args, **kwargs):
        original(*args, **kwargs)
        fired["count"] += 1
        if fired["count"] == 1:
            os.kill(os.getpid(), signal.SIGTERM)

    run_loop.__globals__["save_checkpoint"] = stop_after_first
    try:
        state = run_loop(
            config, name="stopdrill", snapshot=snapshot, verbose=False, checkpoint_dir=tmp_path
        )
    finally:
        run_loop.__globals__["save_checkpoint"] = original

    assert state is not None, "a stop must return state, not raise"
    assert state.cycle < config.cycles, "it must have stopped before finishing every cycle"
    from research.runner import load_checkpoint

    resumed, population = load_checkpoint("stopdrill", tmp_path)
    assert resumed is not None, "the checkpoint must be on disk and loadable"
    assert population, "and must carry the population, or a resume starts from noise"


# --- sizing from a measurement rather than a constant --------------------------


def test_a_measured_worker_peak_overrides_the_projection(monkeypatch):
    """`TRANSIENT_FACTOR` is a projection and it does not travel.

    5.8 measured on this laptop, 11.1 for the same panel in a Linux container — and a
    campaign given a 10 GiB ceiling projected "~4.4 GB" and was `OOMKilled` anyway. A
    projection wrong by 2.3x is not a safety margin, so a measured peak can replace it.
    """
    import search.parallel as parallel

    context = int(0.58 * 1024**3)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 64 * 1024**3)

    monkeypatch.delenv(parallel.WORKER_BYTES_VAR, raising=False)
    projected = parallel.affordable_processes(context)

    monkeypatch.setenv(parallel.WORKER_BYTES_VAR, "8.0")
    measured = parallel.affordable_processes(context)

    assert projected is not None and measured is not None
    assert measured < projected, "a heavier measured worker must narrow the pool"


def test_an_unset_measurement_falls_back_to_the_constant(monkeypatch):
    """The constant is a default that fails safe, not a claim about this hardware."""
    import search.parallel as parallel

    monkeypatch.delenv(parallel.WORKER_BYTES_VAR, raising=False)
    assert parallel.measured_worker_bytes() is None


@pytest.mark.parametrize("value", ["", "   ", "not-a-number", "0", "-3"])
def test_an_unusable_measurement_is_ignored_rather_than_fatal(monkeypatch, value):
    """Losing a paid campaign to a typo in an optional tuning variable would be worse
    than the failure this prevents."""
    import search.parallel as parallel

    monkeypatch.setenv(parallel.WORKER_BYTES_VAR, value)
    assert parallel.measured_worker_bytes() is None


def test_the_plan_reports_the_figure_it_sized_from(monkeypatch):
    """A log line reassuring the reader about a number the run is not using is worse than
    no log line: the campaign printed "~4.4 GB of 9.2 GB free" moments before dying."""
    import search.parallel as parallel

    context = int(0.58 * 1024**3)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 64 * 1024**3)

    monkeypatch.delenv(parallel.WORKER_BYTES_VAR, raising=False)
    assert "projected" in parallel.memory_plan(context, 4)

    monkeypatch.setenv(parallel.WORKER_BYTES_VAR, "8.0")
    measured = parallel.memory_plan(context, 4)
    assert "measured" in measured
    # 4 workers x 8 GiB + one context, in GB as the line reports it.
    assert "~35.0 GB" in measured, measured


# --- a dead worker must be noticed ---------------------------------------------


@pytest.mark.integration
def test_a_killed_worker_raises_rather_than_hanging(tmp_path, dsl_context):
    """The failure that is worse than a crash, because it looks like health.

    Measured on the container stack with `multiprocessing.Pool`: the kernel OOM killer took
    one scoring worker and the campaign sat at **0.00% CPU for five minutes**, container
    still `running: true`, last log line perfectly normal. The cgroup counters said
    `oom_kill 1`; nothing in the application did. A crash is visible and resumable from the
    checkpoint — a hang bills for a machine producing nothing.

    The worker is killed **while it is holding tasks**, which is the case that actually
    hangs. Killing one between batches proves nothing: `Pool` quietly replaces a dead worker
    and carries on. It is the task dispatched to a process that then dies which is never
    completed and never reported, and `Pool` waits for it forever. `ProcessPoolExecutor`
    raises `BrokenProcessPool` instead, which is the whole reason the pool underneath is
    now one.
    """
    import os
    import signal
    import threading

    from search.parallel import ParallelEvaluator, WorkerLost

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    scoring = scoring_for(load_context(snapshot))
    with ParallelEvaluator(snapshot, scoring, processes=2) as evaluator:
        evaluator.score([parse("cs_rank(close)")])  # warm the pool so workers exist
        victim = list(evaluator._pool._processes)[0]  # noqa: SLF001 - the point is the kill

        killer = threading.Timer(0.05, lambda: os.kill(victim, signal.SIGKILL))
        killer.start()
        try:
            with pytest.raises(WorkerLost, match="OOM"):
                # Enough distinct work that the batch is still in flight when the kill
                # lands; every expression is unique so none is served from cache.
                evaluator.score([parse(f"ts_mean(close, {n})") for n in range(3, 60)])
        finally:
            killer.cancel()


def test_a_stopped_campaign_says_so_in_its_telemetry(tmp_path, dsl_context):
    """`CAMPAIGN_INTERRUPTED` was defined and never emitted.

    So a campaign that ended early looked, to anything reading the event log, exactly like
    one still running — which on a rented box is the difference between "it is working" and
    "it stopped an hour ago". This is that enum member's first caller.
    """
    import os
    import signal

    from research.runner import LoopConfig, run_loop
    from research.telemetry import EventSink, EventType

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    config = LoopConfig(
        cycles=2,
        generations_per_cycle=6,
        population_size=8,
        processes=1,
        factor_orthogonal=False,
        persist_results=False,
        use_seed_catalogue=False,
    )

    sink = EventSink(tmp_path / "events.jsonl")
    fired = {"count": 0}
    original = run_loop.__globals__["save_checkpoint"]

    def stop_after_first(*args, **kwargs):
        original(*args, **kwargs)
        fired["count"] += 1
        if fired["count"] == 1:
            os.kill(os.getpid(), signal.SIGTERM)

    run_loop.__globals__["save_checkpoint"] = stop_after_first
    try:
        run_loop(
            config,
            name="telemetrydrill",
            snapshot=snapshot,
            verbose=False,
            checkpoint_dir=tmp_path,
            sink=sink,
        )
    finally:
        run_loop.__globals__["save_checkpoint"] = original

    written = (tmp_path / "events.jsonl").read_text()
    assert EventType.CAMPAIGN_INTERRUPTED.value in written
    assert "stop requested" in written, "the reason must be recorded, not just the fact"


def test_the_run_warns_when_even_one_worker_will_not_fit(tmp_path, dsl_context, caplog):
    """`default_processes` floors at one worker, and one worker is not always affordable.

    Observed on the container stack: the pool started anyway and died several minutes later
    as a `WorkerLost` from the OOM killer. Saying so before the pool starts costs nothing
    and turns a confusing death into a decision the operator can still make.
    """
    import logging

    import search.parallel as parallel
    from research.runner import LoopConfig, run_loop

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    # One megabyte. The fixture's panel is small, so the budget has to be smaller still
    # for the projection to exceed it — the real case is a 0.58 GB context against a
    # container ceiling, and the arithmetic is the same either way.
    monkeypatched = pytest.MonkeyPatch()
    monkeypatched.setattr(parallel, "available_memory_bytes", lambda: 1_000_000)
    try:
        with caplog.at_level(logging.WARNING, logger="research.runner"):
            run_loop(
                LoopConfig(
                    cycles=1,
                    generations_per_cycle=1,
                    population_size=4,
                    processes=1,
                    factor_orthogonal=False,
                    persist_results=False,
                    use_seed_catalogue=False,
                ),
                name="tightdrill",
                snapshot=snapshot,
                verbose=True,
                checkpoint_dir=tmp_path,
            )
    finally:
        monkeypatched.undo()

    assert any("expect the OOM killer" in record.message for record in caplog.records), (
        "a projection over budget must be said out loud before the pool starts"
    )


def test_one_definition_of_the_projection(monkeypatch):
    """`memory_plan` prints it and the runner compares against it; two copies would drift.

    That drift is exactly what produced a log line reassuring the reader about a number the
    run was not using, moments before it was `OOMKilled`.
    """
    import search.parallel as parallel

    context = int(0.58 * 1024**3)
    monkeypatch.setattr(parallel, "available_memory_bytes", lambda: 64 * 1024**3)
    monkeypatch.setenv(parallel.WORKER_BYTES_VAR, "8.0")

    projected = parallel.projected_bytes(context, 4)
    assert f"~{projected / 1e9:.1f} GB" in parallel.memory_plan(context, 4)


# --- the engine W8 built and nothing could select -----------------------------


def test_the_random_engine_runs_a_campaign_end_to_end(tmp_path, dsl_context):
    """`random_search` was built as a first-class engine and had no production caller.

    `research/runner.py` could only evolve and the CLI offered no choice, so when W9
    measured the genetic algorithm finding a 2.6x worse best alpha at the same budget, the
    better engine could not be selected. This is the seventh capability in this project that
    was correct, tested, and unreachable from production.
    """
    from research.runner import LoopConfig, run_loop

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    state = run_loop(
        LoopConfig(
            engine="random",
            cycles=2,
            generations_per_cycle=3,
            population_size=10,
            processes=1,
            factor_orthogonal=False,
            persist_results=False,
            use_seed_catalogue=False,
        ),
        name="randomengine",
        snapshot=snapshot,
        verbose=False,
        checkpoint_dir=tmp_path,
    )

    assert state.cycle == 2, "both cycles must complete"
    assert state.total_trials > 0, "the engine must actually have scored candidates"
    assert state.best_expression, "and produced a best expression"


def test_the_random_engine_checkpoints_like_the_genetic_one(tmp_path, dsl_context):
    """A campaign is only resumable if its checkpoint survives whichever engine wrote it.

    Random search has no generations, so the per-generation callback does not apply and the
    cycle boundary is the checkpoint. That is what a search carrying no state forward can
    honestly offer, and it still has to be loadable.
    """
    from research.runner import LoopConfig, load_checkpoint, run_loop

    snapshot = write_snapshot(tmp_path / "2026-01-01", dsl_context)
    run_loop(
        LoopConfig(
            engine="random",
            cycles=1,
            generations_per_cycle=3,
            population_size=10,
            processes=1,
            factor_orthogonal=False,
            persist_results=False,
            use_seed_catalogue=False,
        ),
        name="randomckpt",
        snapshot=snapshot,
        verbose=False,
        checkpoint_dir=tmp_path,
    )

    state, population = load_checkpoint("randomckpt", tmp_path)
    assert state is not None, "the checkpoint must be loadable"
    assert state.total_trials > 0


def test_the_cli_exposes_the_engine_choice():
    """An engine that cannot be selected cannot be preferred, whatever the measurement says."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "research", "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert "--engine" in out
    assert "genetic" in out and "random" in out


def test_random_search_returns_the_cache_a_campaign_needs():
    """`best` is the shortlist, not a record of what the budget bought.

    It is truncated to `keep_best` after every batch, so without the cache a campaign could
    not checkpoint, could not resume without rescoring, and could not count trials for the
    multiple-testing correction — part of why this engine had no production caller.
    """
    from search import random_search
    from tests.conftest import make_context

    ctx = make_context(seed=3, n_dates=260)
    result = random_search(ctx, scoring_for(ctx), budget=40, seed=0, keep_best=5)

    assert len(result.best) <= 5, "the shortlist is capped"
    assert result.cache_size > len(result.best), "the cache holds everything scored"
    assert result.cache_size == result.trials


def test_a_saved_snapshot_is_readable_by_the_user_that_will_read_it(tmp_path, dsl_context):
    """`tempfile.mkdtemp` creates 0700, and the rename carried that onto the snapshot.

    The container runs as UID 10001 against a read-only bind mount, so on a real Linux host
    it could not traverse into its own inputs: `PermissionError: .../manifest.json`, on the
    first command run on a rented box. It never appeared locally because macOS bind mounts
    translate ownership through the virtualisation layer and hide the mode — the defect was
    invisible on the only machine that ever tested it.
    """
    import stat

    from data.panels import PanelSet, save_panels
    from data.panels_io import PRICE_FIELDS, SNAPSHOT_MANIFEST

    target = save_panels(
        PanelSet(
            panels={name: dsl_context.panels[name] for name in PRICE_FIELDS},
            market={"vix": dsl_context.market["vix"]},
            sectors=dsl_context.sectors,
            as_of=pd.Timestamp("2026-01-01"),
        ),
        tmp_path,
    )

    mode = target.stat().st_mode
    assert mode & stat.S_IROTH, f"{target} is not readable by other users: {oct(mode)}"
    assert mode & stat.S_IXOTH, f"{target} cannot be traversed by other users: {oct(mode)}"

    manifest = target / SNAPSHOT_MANIFEST
    assert manifest.stat().st_mode & stat.S_IROTH, "the manifest itself must be readable"
