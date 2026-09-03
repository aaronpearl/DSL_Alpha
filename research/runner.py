"""The research loop: a search that can run for hours and accumulate.

Three things separate a long run from a long sequence of short ones.

**It survives interruption.** State is checkpointed after every generation, and a
resumed run reloads the fitness cache rather than re-paying for candidates it has
already scored. A crash six hours in should cost minutes, not the run.

**It compounds.** Each cycle seeds its population from the best expressions the library
already holds, so time spent searching accumulates instead of restarting from noise.
This is the difference between "run it overnight" and "run it overnight, repeatedly, and
get somewhere".

**It records everything.** Every distinct candidate, its provenance and the gate that
rejected it go to the library. A run whose results live only in a terminal buffer has
taught you nothing you can act on tomorrow.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from data.panels_io import latest_snapshot, load_context
from data.paths import CHECKPOINT_DIR as _CHECKPOINT_DIR
from dsl import Context, Expr, canonical, evaluate_alpha, parse
from search import evolve
from search.evolve import EvolutionResult, split_context
from search.fitness import FITNESS_VERSION, Fitness
from search.random_search import random_search
from search.seeds import seed_expressions

from .telemetry import EventSink, EventType, Severity

if TYPE_CHECKING:
    from library.store import Connection

# Imported rather than defined here: `library/reset.py` clears these, and having it
# reach into `research` for the path put a cycle in the import graph.
CHECKPOINT_DIR = _CHECKPOINT_DIR

log = logging.getLogger(__name__)

CHECKPOINT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")


class CheckpointError(RuntimeError):
    """A checkpoint is unsafe, corrupt, or incompatible with the requested run."""


class FactorModeError(RuntimeError):
    """Factor-orthogonal scoring was requested without usable factor data."""


class GracefulStop(Exception):
    """A stop was requested and the checkpoint for it has been written.

    Not an error: it unwinds the search loop after the current generation has been saved,
    so the campaign ends on a boundary it can resume from.
    """


class StopRequest:
    """Turns SIGTERM into a flag the search loop can act on at a safe point.

    `compose.yaml` set `stop_grace_period: 120s` and this runbook said "SIGTERM must reach
    the process so the atomic checkpoint completes" — and **nothing caught SIGTERM**, so
    Python took the OS default and the process died instantly. Measured on the real stack:
    `docker stop --time 120` returned in **0 seconds** with exit code **143**, and no
    checkpoint was written. The grace period was buying nothing, and both documents
    described a mechanism that did not exist.

    Stopping mid-generation is not made safe by catching the signal — the fitness cache and
    the population have to agree, and that is only true at a generation boundary. So the
    flag is set here and read where the checkpoint is already written, which is the one
    place where stopping costs nothing.

    A second signal is left to the default handler deliberately: an operator pressing it
    twice means "stop now, I accept the loss", and a process that ignores repeated SIGTERMs
    is worse than one that never handled them.
    """

    def __init__(self) -> None:
        self.requested = False
        self._previous: dict[int, Any] = {}

    def _handle(self, signum: int, _frame: Any) -> None:
        self.requested = True
        log.warning(
            f"stop requested ({signal.Signals(signum).name}); "
            "finishing this generation, then checkpointing and exiting"
        )
        # Restore the default so an impatient second signal takes effect immediately.
        signal.signal(signum, self._previous.get(signum, signal.SIG_DFL))

    def __enter__(self) -> StopRequest:
        for signum in (signal.SIGTERM, signal.SIGINT):
            # ValueError off the main thread — a library caller, not a campaign. Installing
            # a handler is not possible there and not wanted; the run simply keeps the
            # behaviour it had before.
            with contextlib.suppress(ValueError):
                self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *exc: object) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()


@dataclass
class LoopConfig:
    #: Fewer, longer cycles at a larger population. The feature set went from 6 to 30 —
    #: a fivefold increase in leaf cardinality and more than that in reachable
    #: expressions — while the population did not move, so the search space grew by
    #: roughly an order of magnitude against unchanged throughput. A population of 120
    #: over a space this size cannot hold more than a handful of distinct lineages, which
    #: is why cycles converge and `patience` fires: the early stop is the loop correctly
    #: detecting that it has run out of ideas at that size.
    cycles: int = 8
    generations_per_cycle: int = 25
    population_size: int = 400
    horizon: int = 5
    seed: int = 0
    max_depth: int = 4
    keep_best: int = 30
    crowding_penalty: float = 0.25
    processes: int | None = None
    #: How many library alphas to seed the next cycle's population with.
    seed_from_library: int = 20
    #: Generations without improvement before a cycle is declared converged.
    patience: int = 4
    #: Population diversity below this also ends a cycle.
    min_diversity: float = 0.05
    #: After a cycle converges, restart from a fresh random population instead of
    #: continuing from the converged one. The hall of fame is kept, so nothing is lost —
    #: only the working population is discarded, which is how the search leaves a local
    #: optimum it has settled into.
    restart_on_convergence: bool = True
    #: Fraction of a restarted population drawn from the library rather than at random.
    #: Zero restarts entirely fresh; a little keeps the best ideas in play across restarts.
    restart_library_fraction: float = 0.1
    #: Share of cycles that begin from a completely fresh random population, ignoring
    #: everything found so far. Seeding every cycle from the best-known alphas is a
    #: feedback loop: the seeds are whatever won last time, so the next cycle starts
    #: inside the same family and confirms it. The first long run ended with 49% of all
    #: candidates rooted in one operator. Most cycles therefore start blind, and the
    #: minority that are seeded exist to refine what blind search turns up.
    random_cycle_fraction: float = 0.75
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    #: Score each candidate on the return stream the known risk premia cannot explain,
    #: rather than on its raw IC. Missing factors are fatal in this mode; raw IC must be
    #: explicitly requested so the degraded scoring semantics are visible in provenance.
    factor_orthogonal: bool = True
    #: Which engine searches. "genetic" evolves a population; "random" draws independently.
    #:
    #: `search/random_search.py` was built as a first-class engine by W8 and had **no
    #: production caller** — the runner could only evolve, and the CLI offered no choice.
    #: That mattered once W9 measured the two: at a fixed budget of distinct trials the
    #: genetic algorithm found no more distinct alphas per trial, a 2.6x worse best alpha,
    #: and a large volume of correlated trials that raises the deflated-Sharpe bar every
    #: real discovery has to clear. Tripling its generations changed the best value not at
    #: all. An engine that cannot be selected cannot be preferred.
    engine: str = "genetic"
    #: How many library alphas the crowding reference set carries. Zero disables it and
    #: restores the behaviour where every cycle could rediscover what the library holds.
    crowding_prior_size: int = 50
    #: Start a seeded cycle from the hand-written catalogue when the library has nothing
    #: to offer, rather than falling back to a blind random population.
    use_seed_catalogue: bool = True
    #: Reproduction. These six had no caller: their `evolve` defaults were live in every
    #: production run while appearing tunable, and `--help` did not mention them.
    #: crossover + mutation must not exceed 1; the remainder is the random-immigrant
    #: share, which at the old 0.6/0.45 defaults was mathematically unreachable.
    crossover_rate: float = 0.50
    mutation_rate: float = 0.30
    #: A fraction of the population, not an absolute count: `elite=16` was 8% of 200 and
    #: 0.8% of 2,000, so selection pressure moved silently with population size.
    elite_fraction: float = 0.02
    tournament_k: int = 3
    #: "productive" samples only productions that can terminate; "retry" is the previous
    #: behaviour, kept so old campaigns reproduce.
    grammar: str = "productive"
    #: Persistence is architectural, so failure is fatal unless an explicitly
    #: non-persistent diagnostic run was requested.
    persist_results: bool = True

    def __post_init__(self) -> None:
        if self.cycles < 1:
            raise ValueError("cycles must be >= 1")
        if self.generations_per_cycle < 1:
            raise ValueError("generations_per_cycle must be >= 1")
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if self.max_depth < 1 or self.keep_best < 1:
            raise ValueError("max_depth and keep_best must be >= 1")
        if self.processes is not None and self.processes < 1:
            raise ValueError("processes must be >= 1")
        for name, value in (
            ("random_cycle_fraction", self.random_cycle_fraction),
            ("restart_library_fraction", self.restart_library_fraction),
            ("train_fraction", self.train_fraction),
            ("validation_fraction", self.validation_fraction),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.train_fraction <= 0 or self.validation_fraction <= 0:
            raise ValueError("train_fraction and validation_fraction must be positive")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train_fraction + validation_fraction must be < 1")


@dataclass
class LoopState:
    cycle: int = 0
    total_trials: int = 0
    best_value: float = float("-inf")
    best_expression: str = ""
    elapsed_seconds: float = 0.0
    accepted: int = 0
    restarts: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    generation_in_cycle: int = 0
    evolution_rng_state: Mapping[str, Any] | None = None
    evolution_history: list[dict[str, Any]] = field(default_factory=list)
    evolution_best_so_far: float = float("-inf")
    evolution_stagnant_for: int = 0
    evolution_hall: list[str] = field(default_factory=list)
    cycle_start_cache_size: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, default=str)


def _checkpoint_paths(name: str, directory: Path) -> tuple[Path, Path, Path, Path]:
    if not CHECKPOINT_NAME.fullmatch(name):
        raise CheckpointError("checkpoint name must contain only letters, numbers, '.', '_' or '-'")
    directory.mkdir(parents=True, exist_ok=True)
    return (
        directory / f"{name}_state.json",
        directory / f"{name}_cache.json",
        directory / f"{name}_population.json",
        directory / f"{name}_metadata.json",
    )


def _checkpoint_bundle(name: str, directory: Path) -> Path:
    _checkpoint_paths(name, directory)  # validates the name and creates the directory
    return directory / f"{name}_checkpoint.json"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary).replace(path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _fitness_payload(fitness: Fitness) -> dict[str, Any]:
    payload = asdict(fitness)
    if fitness.fingerprint is not None:
        payload["fingerprint"] = fitness.fingerprint.tolist()
    return payload


def _fitness_from_payload(payload: dict[str, Any]) -> Fitness:
    allowed = {item.name for item in fields(Fitness)}
    values = {key: value for key, value in payload.items() if key in allowed}
    if values.get("fingerprint") is not None:
        values["fingerprint"] = np.asarray(values["fingerprint"], dtype=float)
    return Fitness(**values)


def save_checkpoint(
    name: str,
    state: LoopState,
    cache: dict[str, Fitness],
    population: list[Expr],
    directory: Path = CHECKPOINT_DIR,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist enough to resume without re-scoring anything already scored."""
    bundle = {
        "schema_version": 1,
        "state": asdict(state),
        "cache": {key: _fitness_payload(value) for key, value in cache.items()},
        "population": [canonical(e) for e in population],
        "metadata": metadata or {"fitness_version": FITNESS_VERSION},
    }
    _atomic_write_text(_checkpoint_bundle(name, directory), json.dumps(bundle, sort_keys=True))


def load_checkpoint(
    name: str,
    directory: Path = CHECKPOINT_DIR,
    expected_metadata: dict[str, Any] | None = None,
) -> tuple[LoopState, list[Expr]]:
    """Resume a run, or start a fresh one when no checkpoint exists."""
    bundle_path = _checkpoint_bundle(name, directory)
    if bundle_path.exists():
        try:
            bundle = json.loads(bundle_path.read_text())
            if bundle.get("schema_version") != 1:
                raise CheckpointError("unsupported checkpoint schema")
            actual_metadata = bundle["metadata"]
            state_payload = bundle["state"]
            population_payload = bundle["population"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CheckpointError(f"invalid checkpoint bundle at {bundle_path}") from exc
        if expected_metadata is not None and actual_metadata != expected_metadata:
            raise CheckpointError("checkpoint does not match this snapshot and configuration")
        state = LoopState(**state_payload)
        population = []
        for expression in population_payload:
            try:
                population.append(parse(expression))
            except Exception:  # noqa: BLE001 - a pre-rename expression is skipped explicitly
                log.warning("skipping unparseable checkpoint expression: %s", expression)
        return state, population

    # Read compatibility for checkpoints written before the atomic bundle schema.
    state_path, _, pop_path, metadata_path = _checkpoint_paths(name, directory)
    if not state_path.exists():
        return LoopState(), []
    if expected_metadata is not None:
        if not metadata_path.exists():
            raise CheckpointError("checkpoint predates compatibility metadata")
        actual = json.loads(metadata_path.read_text())
        if actual != expected_metadata:
            raise CheckpointError("checkpoint does not match this snapshot and configuration")
    state = LoopState(**json.loads(state_path.read_text()))
    population = []
    if pop_path.exists():
        for text in json.loads(pop_path.read_text()):
            try:
                population.append(parse(text))
            except Exception:  # noqa: BLE001 - a stale expression must not block resume
                continue
    return state, population


def load_checkpoint_cache(name: str, directory: Path = CHECKPOINT_DIR) -> dict[str, Fitness]:
    """Restore every memoized score from a generation-level checkpoint."""
    bundle_path = _checkpoint_bundle(name, directory)
    if bundle_path.exists():
        try:
            payload = json.loads(bundle_path.read_text())["cache"]
            return {key: _fitness_from_payload(value) for key, value in payload.items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CheckpointError(f"invalid fitness cache at {bundle_path}") from exc
    _, cache_path, _, _ = _checkpoint_paths(name, directory)
    if not cache_path.exists():
        return {}
    try:
        payload = json.loads(cache_path.read_text())
        return {key: _fitness_from_payload(value) for key, value in payload.items()}
    except (OSError, ValueError, TypeError) as exc:
        raise CheckpointError(f"invalid fitness cache at {cache_path}") from exc


def checkpoint_metadata(config: LoopConfig, snapshot: Path) -> dict[str, Any]:
    """The numerical compatibility boundary for resuming a search."""
    from data.panels_io import snapshot_manifest

    manifest = snapshot_manifest(snapshot)
    return {
        "snapshot": str(snapshot.resolve()),
        "snapshot_files": (manifest or {}).get("files"),
        "config": asdict(config),
        "fitness_version": FITNESS_VERSION,
    }


#: No more than this share of seeds may share a root operator.
MAX_SEED_SHARE_PER_OPERATOR = 0.25


def library_seed(
    conn: Connection | None, limit: int, max_share: float = MAX_SEED_SHARE_PER_OPERATOR
) -> list[Expr]:
    """Best expressions the library holds, spread across operator families.

    Taking the top `limit` by fitness returns one family: the strongest candidates are
    near-duplicates of each other by construction, since that is what a converging
    search produces. Capping how many seeds may share a root operator turns the seed set
    into a survey of what has worked rather than a single lineage repeated.
    """
    if conn is None or limit <= 0:
        return []
    rows = conn.execute(
        """
        SELECT a.expression
        FROM alpha a
        LEFT JOIN verdict v USING (alpha_hash)
        LEFT JOIN search_result r USING (alpha_hash)
        WHERE a.superseded_by IS NULL
        GROUP BY a.expression
        ORDER BY bool_or(coalesce(v.accepted, false)) DESC,
                 max(coalesce(r.fitness, -1e9)) DESC
        LIMIT %s
        """,
        (limit * 20,),
    ).fetchall()

    cap = max(1, int(limit * max_share))
    per_family: dict[str, int] = {}
    seeds: list[Expr] = []
    for row in rows:
        if len(seeds) >= limit:
            break
        text = row["expression"]
        family = text.split("(")[0]
        if per_family.get(family, 0) >= cap:
            continue
        try:
            seeds.append(parse(text))
        except Exception:  # noqa: BLE001 - the library may predate an operator rename
            continue
        per_family[family] = per_family.get(family, 0) + 1
    return seeds


def library_fingerprints(
    conn: Connection | None, ctx: Context, limit: int = 50
) -> list[np.ndarray]:
    """Fingerprints of the strongest alphas the library already holds.

    The crowding reference set used to start empty every generation, so the search knew
    what this generation contained and nothing about what it had already found. With most
    cycles starting from a fresh random population, it was free to walk back into the same
    basin every time — and the diversity metrics could not see it, because they measure
    spread *within* a top-20 and cannot tell that this top-20 is where the last five
    cycles ended up too.

    Computed once per cycle rather than per generation: evaluating fifty alphas over the
    full training panel is not something to repeat every few seconds.
    """
    if conn is None:
        return []
    try:
        from dsl import parse
        from library.show import top_alphas
        from search.fitness import fingerprint

        rows = top_alphas(conn, limit)
    except Exception:  # noqa: BLE001 - a search without a library still runs
        return []

    prints: list[np.ndarray] = []
    for expression in rows.get("expression", []):
        try:
            prints.append(fingerprint(evaluate_alpha(parse(expression), ctx)))
        except Exception:  # noqa: BLE001 - an unevaluable stored alpha is not a crash
            continue
    return prints


def load_factor_matrix(index: pd.DatetimeIndex) -> np.ndarray | None:
    """Fama-French factor returns aligned to the training dates, or None if unavailable.

    Returned as a plain array rather than a frame because it is passed to every worker
    in the pool and then into the inner scoring loop, where a DataFrame lookup per
    candidate would be pure overhead.
    """
    try:
        from data.factors import align_factors, fetch_factors

        aligned = align_factors(fetch_factors(), index)
    except Exception:  # noqa: BLE001 - an offline run is better than no run
        return None
    values = aligned.to_numpy(dtype=float)
    return values if np.isfinite(values).any() else None


def _factor_data_hash(factors: np.ndarray | None) -> str | None:
    if factors is None:
        return None
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(factors).tobytes()).hexdigest()


def _plain(value: Any) -> Any:
    """A numpy scalar as something `json.dumps` will accept, and NaN as None.

    Telemetry serialises with `default=str`, so a `np.float64` NaN would reach the log as
    the string "nan" — which a reader then has to know to treat as missing. `None` says
    "not measured" in a form every consumer already understands.
    """
    if value is None:
        return None
    number = getattr(value, "item", lambda: value)()
    if isinstance(number, float) and not np.isfinite(number):
        return None
    return number


def _generation_seconds(result: EvolutionResult) -> list[float | None]:
    """Per-generation wall times, `None` where a generation never completed.

    A generation that broke out on stagnation or memory has a history row and no timing,
    and it must stay that way: substituting zero would drag the median down and make the
    campaign look faster than it ran.
    """
    if result.history.empty or "seconds" not in result.history:
        return []
    return [_plain(value) for value in result.history["seconds"]]


def _code_version() -> str:
    configured = os.environ.get("DSL_ALPHA_CODE_VERSION")
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_loop(
    config: LoopConfig | None = None,
    name: str = "default",
    snapshot: Path | None = None,
    dsn: str | None = None,
    verbose: bool = True,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    sink: EventSink | None = None,
) -> LoopState:
    """Search repeatedly, checkpointing and persisting as it goes.

    `sink` is where the campaign narrates itself. It is an argument rather than a
    `LoopConfig` field on purpose: `checkpoint_metadata` hashes the config, so a
    telemetry setting living there would invalidate every existing checkpoint the first
    time somebody changed a log path. Where the events go cannot be allowed to alter
    which run is resumable.
    """
    config = config or LoopConfig()
    snapshot = snapshot or latest_snapshot()
    full = load_context(snapshot)
    from data.panels_io import snapshot_manifest

    manifest = snapshot_manifest(snapshot)
    if config.persist_results and not (manifest or {}).get("data_quality", {}).get(
        "release_passed", False
    ):
        raise RuntimeError(
            "persistent research requires a release-passing cross-source data-quality report"
        )
    train, _, _ = split_context(
        full,
        config.train_fraction,
        config.validation_fraction,
        purge=config.horizon,
    )

    conn = None
    if config.persist_results:
        from library import connect, require_current_schema

        conn = connect(dsn) if dsn else connect()
        require_current_schema(conn)

    metadata = checkpoint_metadata(config, snapshot)
    state, population = load_checkpoint(name, checkpoint_dir, expected_metadata=metadata)
    restored_cache = load_checkpoint_cache(name, checkpoint_dir)
    if verbose:
        log.info(
            f"snapshot {snapshot.name}  train {len(train.index)} dates"
            f"  resuming at cycle {state.cycle}",
        )

    from search.parallel import (
        MEMORY_BUDGET,
        ParallelEvaluator,
        available_memory_bytes,
        context_bytes,
        default_processes,
        memory_plan,
        projected_bytes,
    )

    # Each worker holds its own copy of the panel, so the pool's memory is
    # (workers x context). The context grew fivefold when the feature set did.
    per_worker = context_bytes(full)

    fitness_kwargs: dict[str, Any] = {}
    factors = None
    if config.factor_orthogonal:
        factors = load_factor_matrix(train.index)
        if factors is None:
            raise FactorModeError(
                "factor-orthogonal scoring requires cached FF5+MOM data; "
                "refresh the factor cache or pass --raw-ic explicitly"
            )
        fitness_kwargs["factors"] = factors
        if verbose:
            log.info(f"scoring residual of {factors.shape[1]} risk factors")

    evaluator_cm = ParallelEvaluator(
        snapshot,
        horizon=config.horizon,
        train_fraction=config.train_fraction,
        processes=config.processes,
        context_bytes=per_worker,
        fitness_kwargs=fitness_kwargs,
    )
    chosen = config.processes or default_processes(per_worker)
    if verbose:
        log.info(memory_plan(per_worker, chosen))

    # `default_processes` floors at one worker, because a campaign that declines to run is
    # not a useful answer. But one worker is not always affordable, and when it is not the
    # run proceeds straight into the OOM killer — observed here as a `WorkerLost` on a
    # 10 GiB ceiling. Saying so before the pool starts costs nothing and turns a confusing
    # death several minutes in into a decision the operator can make now.
    budget = available_memory_bytes()
    if budget is not None:
        needed = projected_bytes(per_worker, chosen)
        if needed > budget * MEMORY_BUDGET:
            log.warning(
                f"projected {needed / 1e9:.1f} GB exceeds the "
                f"{budget * MEMORY_BUDGET / 1e9:.1f} GB budget of {budget / 1e9:.1f} GB "
                "available; expect the OOM killer. Raise the memory limit, or lower "
                "--population and re-measure with deploy/benchmark.sh"
            )

    started = time.time()
    if sink is not None:
        sink.emit(
            EventType.CAMPAIGN_STARTED,
            name,
            snapshot=snapshot.name,
            cycles=config.cycles,
            population=config.population_size,
            processes=config.processes or default_processes(per_worker),
            resuming_at=state.cycle,
        )
    with evaluator_cm as evaluator, StopRequest() as stop:
        while state.cycle < config.cycles:
            # perf_counter, not time(): a wall clock corrected by NTP mid-cycle can hand
            # back a negative duration, and a negative duration in a cost projection is
            # worse than no measurement at all.
            cycle_started = time.perf_counter()
            # Most cycles start blind. A seeded minority refines what blind search finds.
            cycle_rng = np.random.default_rng(config.seed + state.cycle * 1_000_003)
            explore = cycle_rng.random() < config.random_cycle_fraction
            resuming_cycle = state.generation_in_cycle > 0
            if not resuming_cycle:
                state.cycle_start_cache_size = len(restored_cache)
            seeds = (
                population
                if resuming_cycle
                else (
                    [] if explore else (population or library_seed(conn, config.seed_from_library))
                )
            )
            # A cycle with nothing to seed from starts on the hand-written catalogue
            # rather than blind. The library seeding path fed only on what the search
            # found last time, which is the feedback loop `--random-fraction` exists to
            # break: the seeds are whatever won, so the next cycle confirms it.
            if not explore and not seeds and config.use_seed_catalogue:
                seeds = seed_expressions()
                if verbose:
                    log.info(f"  seeding from the catalogue ({len(seeds)})")
            if verbose:
                mode = "fresh random" if explore else f"seeded ({len(seeds)})"
                log.info(f"\ncycle {state.cycle + 1}/{config.cycles}  start: {mode}")
            if sink is not None:
                sink.emit(
                    EventType.CYCLE_STARTED,
                    name,
                    cycle=state.cycle + 1,
                    mode="explore" if explore else "seeded",
                    seeds=len(seeds),
                )
            prior = library_fingerprints(conn, train, config.crowding_prior_size)
            if verbose and prior:
                log.info(f"  crowding against {len(prior)} library alphas")

            def checkpoint_generation(
                _generation: int, partial: EvolutionResult, working: list[Expr]
            ) -> None:
                state.generation_in_cycle = partial.next_generation
                state.evolution_rng_state = partial.rng_state
                state.evolution_history = cast(
                    list[dict[str, Any]], partial.history.reset_index().to_dict("records")
                )
                state.evolution_best_so_far = partial.best_so_far
                state.evolution_stagnant_for = partial.stagnant_for
                state.evolution_hall = [canonical(item.expr) for item in partial.best]
                if sink is not None and not partial.history.empty:
                    # The row this callback fires on is the generation that just
                    # finished, so its timings are already filled in. Emitting from here
                    # rather than from inside `evolve` keeps the search layer free of any
                    # opinion about where events go.
                    last = partial.history.iloc[-1]
                    sink.emit(
                        EventType.GENERATION_COMPLETED,
                        name,
                        cycle=state.cycle + 1,
                        generation=int(partial.history.index[-1]),
                        **{
                            key: _plain(last.get(key))
                            for key in (
                                "seconds",
                                "score_seconds",
                                "breed_seconds",
                                "scored",
                                "cached",
                                "efficiency",
                                "best",
                                "diversity",
                            )
                        },
                    )
                save_checkpoint(
                    name,
                    state,
                    partial.cache,
                    working,
                    checkpoint_dir,
                    metadata,
                )
                if stop.requested:
                    # After the checkpoint, never before: the fitness cache and the
                    # population only agree at a generation boundary, so this is the one
                    # point where stopping costs nothing beyond the generation itself.
                    raise GracefulStop

            try:
                if config.engine == "random":
                    # One cycle is one independent draw. There are no generations, so the
                    # per-generation checkpoint callback does not apply — the cycle boundary
                    # below is the checkpoint, which is what a search with no state to carry
                    # forward can honestly offer.
                    # `ParallelEvaluator.score` returns a dict keyed by canonical text and
                    # `random_search` wants a list in batch order, so the two protocols meet
                    # here. `deploy/benchmark.py:PoolScorer` adapts the same pair for the
                    # benchmark; three lines is cheaper than a shared abstraction whose only
                    # two users want it in different packages.
                    def _score_batch(batch: list[Expr]) -> list[Fitness]:
                        scored = evaluator.score(batch)
                        return [scored[canonical(e)] for e in batch]

                    rs = random_search(
                        train,
                        forward_returns(train.panels["close"], config.horizon),
                        budget=config.generations_per_cycle * config.population_size,
                        max_depth=config.max_depth,
                        seed=config.seed + state.cycle,
                        keep_best=config.keep_best,
                        grammar=config.grammar,
                        fitness_kwargs=fitness_kwargs,
                        evaluator=_score_batch,
                    )
                    result = EvolutionResult(
                        best=rs.best,
                        history=rs.history,
                        trials=rs.trials,
                        cache={**restored_cache, **rs.cache},
                        stopped_because="budget",
                        generations_run=1,
                    )
                    result.cache_size = len(result.cache)
                else:
                    result = evolve(
                        train,
                        generations=config.generations_per_cycle,
                        population_size=config.population_size,
                        horizon=config.horizon,
                        seed=config.seed + state.cycle,
                        max_depth=config.max_depth,
                        keep_best=config.keep_best,
                        crowding_penalty=config.crowding_penalty,
                        # Six parameters that previously had no caller: their `evolve` defaults
                        # were live in every production run while appearing tunable.
                        crossover_rate=config.crossover_rate,
                        mutation_rate=config.mutation_rate,
                        elite_fraction=config.elite_fraction,
                        tournament_k=config.tournament_k,
                        grammar=config.grammar,
                        evaluator=evaluator,
                        seed_population=seeds,
                        verbose=verbose,
                        patience=config.patience,
                        min_diversity=config.min_diversity,
                        fitness_kwargs=fitness_kwargs,
                        crowding_prior=prior,
                        initial_cache=restored_cache,
                        initial_rng_state=state.evolution_rng_state,
                        start_generation=state.generation_in_cycle,
                        initial_history=state.evolution_history,
                        initial_best_so_far=state.evolution_best_so_far,
                        initial_stagnant_for=state.evolution_stagnant_for,
                        initial_hall=[parse(expression) for expression in state.evolution_hall],
                        on_generation=checkpoint_generation,
                    )
            except GracefulStop:
                # The checkpoint for this generation is already on disk, so returning
                # here loses nothing. Returning rather than re-raising is what makes the
                # container exit 0: a traceback would be indistinguishable from a crash
                # to anything reading the exit code, including the operator deciding
                # whether the rental is safe to destroy.
                if verbose:
                    log.info(
                        f"stopped cleanly at cycle {state.cycle + 1}, "
                        f"generation {state.generation_in_cycle}; resume with the same command"
                    )
                if sink is not None:
                    # First caller `CAMPAIGN_INTERRUPTED` has ever had. It was defined and
                    # never emitted, so a campaign that ended early was indistinguishable
                    # in the telemetry from one still running.
                    sink.emit(
                        EventType.CAMPAIGN_INTERRUPTED,
                        name,
                        cycle=state.cycle + 1,
                        generation=state.generation_in_cycle,
                        reason="stop requested",
                    )
                return state
            restored_cache = result.cache
            result.trials = result.cache_size - state.cycle_start_cache_size
            cycle_seconds = time.perf_counter() - cycle_started

            state.cycle += 1
            state.total_trials = result.cache_size
            state.elapsed_seconds = time.time() - started
            state.generation_in_cycle = 0
            state.evolution_rng_state = None
            state.evolution_history = []
            state.evolution_best_so_far = float("-inf")
            state.evolution_stagnant_for = 0
            state.evolution_hall = []
            state.cycle_start_cache_size = result.cache_size

            cycle_best = result.best[0] if result.best else None
            improved = cycle_best is not None and cycle_best.value > state.best_value
            if cycle_best is not None and improved:
                state.best_value = cycle_best.value
                state.best_expression = canonical(cycle_best.expr)
            # `elapsed` is cumulative across the campaign and `seconds` is this cycle
            # alone. Recording only the first made per-cycle cost a subtraction the
            # reader had to perform, and a resumed run breaks that subtraction outright:
            # the clock restarts while the cumulative figure does not.
            state.history.append(
                {
                    "cycle": state.cycle,
                    "trials": result.trials,
                    "best": state.best_value,
                    "stopped": result.stopped_because,
                    "generations": result.generations_run,
                    "elapsed": round(state.elapsed_seconds),
                    "seconds": round(cycle_seconds, 3),
                    "seconds_per_generation": round(
                        cycle_seconds / max(result.generations_run, 1), 3
                    ),
                    "seconds_per_candidate": (
                        round(cycle_seconds / result.trials, 4) if result.trials else None
                    ),
                }
            )
            if sink is not None:
                sink.emit(
                    EventType.CYCLE_COMPLETED,
                    name,
                    cycle=state.cycle,
                    seconds=round(cycle_seconds, 3),
                    generations=result.generations_run,
                    trials=result.trials,
                    stopped=result.stopped_because,
                    best=_plain(state.best_value),
                    generation_seconds=_generation_seconds(result),
                )
                if result.stopped_because == "memory":
                    # The one stop reason that is about the machine rather than the
                    # search, and the one worth seeing from outside on a rented box:
                    # it means the pool was sized for more memory than the host had.
                    sink.emit(
                        EventType.MEMORY_WARNING,
                        name,
                        severity=Severity.WARNING,
                        cycle=state.cycle,
                        generations_completed=result.generations_run,
                    )

            if result.converged and config.restart_on_convergence:
                # Discard the working population, keep the hall of fame. A converged
                # population only produces variations on what it already found.
                keep = int(config.population_size * config.restart_library_fraction)
                population = [ind.expr for ind in result.best[:keep]]
                state.restarts += 1
                if verbose:
                    log.info(
                        f"  restarting: {result.stopped_because} after "
                        f"{result.generations_run} generations; "
                        f"carrying {len(population)} of the best forward",
                    )
            else:
                population = [ind.expr for ind in result.best[: config.population_size]]
            save_checkpoint(
                name,
                state,
                result.cache,
                population,
                checkpoint_dir,
                metadata,
            )
            if conn is not None:
                _persist(
                    conn,
                    result,
                    train.index,
                    config,
                    snapshot,
                    full,
                    cycle_seed=config.seed + state.cycle - 1,
                    factors=factors,
                    wall_seconds=cycle_seconds,
                )

            if verbose:
                families = Counter(canonical(i.expr).split("(")[0] for i in result.best[:40])
                spread = ", ".join(f"{family} {count}" for family, count in families.most_common(4))
                per_candidate = cycle_seconds / result.trials if result.trials else float("nan")
                log.info(
                    f"cycle {state.cycle}/{config.cycles} done  "
                    f"tried {result.trials} ({state.total_trials} total)  "
                    f"took {cycle_seconds / 60:.1f}m "
                    f"({cycle_seconds / max(result.generations_run, 1):.1f}s/gen, "
                    f"{per_candidate:.2f}s/candidate)  "
                    f"elapsed {state.elapsed_seconds / 60:.0f}m",
                )
                if cycle_best is not None:
                    # This cycle's own result, kept distinct from the running best: a
                    # fresh-random cycle reporting the all-time best reads as though it
                    # rediscovered it, which is the opposite of what happened.
                    log.info(
                        f"  this cycle : {cycle_best.value:+.4f}  {canonical(cycle_best.expr)}",
                    )
                    log.info(f"  families   : {spread}")
                marker = "  <- new best" if improved else ""
                log.info(
                    f"  best ever  : {state.best_value:+.4f}  {state.best_expression}{marker}",
                )
    if sink is not None:
        sink.emit(
            EventType.CAMPAIGN_COMPLETED,
            name,
            cycles=state.cycle,
            trials=state.total_trials,
            elapsed_seconds=round(state.elapsed_seconds, 1),
            best=_plain(state.best_value),
            best_expression=state.best_expression,
        )
        if sink.errors:
            # Telemetry failures are swallowed where they happen so they cannot reach the
            # search loop. Saying nothing at all about them would make an empty event log
            # indistinguishable from a quiet campaign.
            log.warning(f"telemetry dropped {len(sink.errors)} events: {sink.errors[-1]}")
    return state


def _persist(
    conn: Connection,
    result: EvolutionResult,
    train_index: pd.DatetimeIndex,
    config: LoopConfig,
    snapshot: Path,
    ctx: Context,
    *,
    cycle_seed: int,
    factors: np.ndarray | None,
    wall_seconds: float | None = None,
) -> None:
    from library import record_search_run, record_snapshot

    try:
        from data.panels_io import snapshot_manifest

        manifest = snapshot_manifest(snapshot)
        manifest_hash = None
        if manifest is not None:
            import hashlib

            encoded = json.dumps(manifest, sort_keys=True).encode()
            manifest_hash = hashlib.sha256(encoded).hexdigest()
        ref = record_snapshot(
            conn,
            ctx.panels,
            pd.Timestamp(snapshot.name),
            manifest_hash=manifest_hash,
            snapshot_schema_version=(manifest or {}).get("schema_version"),
        )
        record_search_run(
            conn,
            ref,
            result,
            train_index,
            seed=cycle_seed,
            generations=result.generations_run,
            population=config.population_size,
            config=asdict(config),
            factor_data_hash=_factor_data_hash(factors),
            code_version=_code_version(),
            fitness_version=FITNESS_VERSION,
            status="interrupted" if result.stopped_because == "memory" else "complete",
            wall_seconds=wall_seconds,
            generation_seconds=_generation_seconds(result),
        )
    except Exception as exc:
        conn.rollback()
        raise RuntimeError(f"could not persist cycle: {exc}") from exc
