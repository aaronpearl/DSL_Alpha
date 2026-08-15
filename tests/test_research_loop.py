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

from data.panels_io import PRICE_FIELDS, latest_snapshot, load_context
from dsl import Context, canonical, parse
from research import LoopConfig, LoopState, load_checkpoint, save_checkpoint
from research.runner import run_loop
from search import evolve, split_context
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


def test_a_fresh_run_starts_clean(tmp_path):
    state, population = load_checkpoint("never-run", tmp_path)
    assert state.cycle == 0 and population == []


def test_an_unparseable_saved_expression_does_not_block_resume(tmp_path):
    """A checkpoint written before an operator rename must not strand the run."""
    save_checkpoint("run", LoopState(cycle=1), {}, [parse("cs_rank(close)")], tmp_path)
    path = tmp_path / "run_population.json"
    path.write_text(json.dumps(["cs_rank(close)", "sma(close, 20)"]))  # 'sma' was renamed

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
    train, _, _ = split_context(dsl_context)
    seeds = [parse("cs_rank(ts_returns(close, 5))"), parse("cs_rank(neg(ts_returns(close, 20)))")]
    result = evolve(
        train, generations=1, population_size=8, seed=1, seed_population=seeds, keep_best=8
    )
    found = {canonical(i.expr) for i in result.best}
    assert found & {canonical(e) for e in seeds}, "seeded expressions must be evaluated"


def test_seeding_is_optional(dsl_context):
    train, _, _ = split_context(dsl_context)
    result = evolve(train, generations=1, population_size=8, seed=1, seed_population=[])
    assert result.trials > 0


def test_library_seed_is_empty_without_a_connection():
    from research import library_seed

    assert library_seed(None, 10) == []


# --- parallel scoring --------------------------------------------------------


def test_evaluator_falls_back_in_process_without_a_pool(tmp_path, dsl_context):
    """Outside a context manager the evaluator still works, just serially."""
    import search.parallel as parallel

    train, _, _ = split_context(dsl_context)
    from backtesting.returns import forward_returns

    parallel._CONTEXT = train
    parallel._FORWARD = forward_returns(train.panels["close"], 5)
    parallel._KWARGS = {}

    evaluator = ParallelEvaluator(tmp_path, horizon=5)
    scored = evaluator.score([parse("cs_rank(close)"), parse("cs_rank(ts_returns(close, 5))")])
    assert set(scored) == {"cs_rank(close)", "cs_rank(ts_returns(close, 5))"}
    assert all(np.isfinite(f.value) or f.value == float("-inf") for f in scored.values())


def test_evaluator_scores_nothing_for_an_empty_batch(tmp_path):
    assert ParallelEvaluator(tmp_path).score([]) == {}


def test_a_broken_candidate_does_not_kill_the_batch(tmp_path, dsl_context):
    """One bad expression must not take down a pool mid-run."""
    import search.parallel as parallel

    train, _, _ = split_context(dsl_context)
    parallel._CONTEXT = train
    parallel._FORWARD = None  # forces evaluate_fitness to raise
    parallel._KWARGS = {}

    scored = ParallelEvaluator(tmp_path).score([parse("cs_rank(close)")])
    assert scored["cs_rank(close)"].value == float("-inf")
    assert scored["cs_rank(close)"].rejected


# --- config ------------------------------------------------------------------


def test_loop_config_defaults_are_sane():
    config = LoopConfig()
    assert config.train_fraction + config.validation_fraction < 1.0, "a holdout must remain"
    assert config.seed_from_library > 0
    assert config.crowding_penalty > 0


def test_the_factor_matrix_actually_reaches_the_scorer():
    """Implemented, tested, and never called is the failure mode this repo already had
    once — the whole validation pipeline sat unwired while the library filled up."""
    import inspect

    from research.runner import LoopConfig, run_loop

    assert LoopConfig().factor_orthogonal is True
    source = inspect.getsource(run_loop)
    assert "fitness_kwargs" in source
    assert 'fitness_kwargs["factors"]' in source


def test_an_offline_run_falls_back_rather_than_failing(monkeypatch):
    """The factor file is a network fetch; a search should not depend on one."""
    import research.runner as runner

    monkeypatch.setattr(
        "data.factors.fetch_factors",
        lambda *a, **k: (_ for _ in ()).throw(OSError("no network")),
    )
    assert (
        runner.load_factor_matrix(pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=50)))
        is None
    )


def test_the_factor_matrix_lines_up_with_the_training_dates():
    from research.runner import load_factor_matrix

    index = pd.DatetimeIndex(list(pd.bdate_range("2010-01-04", periods=500)))
    matrix = load_factor_matrix(index)
    if matrix is None:
        pytest.skip("no cached factor returns available")
    assert matrix.shape[0] == len(index)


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
    for name in ("crowding_prior", "seed_catalogue", "raw-ic", "random-fraction"):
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

    from tests.test_library import TEST_DSN

    caplog.set_level(logging.INFO)

    config = LoopConfig(
        cycles=1,
        generations_per_cycle=2,
        population_size=8,
        processes=1,
        crowding_prior_size=0,
    )
    # A test DSN always: with `dsn=None` the loop connects to the working library and
    # writes this run's throwaway alphas into it.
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
    checkpoint = tmp_path / "checkpoints" / "_test_state.json"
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
        if any(part in {".venv", ".agents", "__pycache__"} for part in path.parts):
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
