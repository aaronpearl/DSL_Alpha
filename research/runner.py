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

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.panels_io import latest_snapshot, load_context
from data.paths import CHECKPOINT_DIR as _CHECKPOINT_DIR
from dsl import Expr, canonical, evaluate_alpha, parse
from search import evolve
from search.evolve import split_context
from search.fitness import Fitness
from search.seeds import seed_expressions

# Imported rather than defined here: `library/reset.py` clears these, and having it
# reach into `research` for the path put a cycle in the import graph.
CHECKPOINT_DIR = _CHECKPOINT_DIR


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
    keep_best: int = 60
    crowding_penalty: float = 0.25
    processes: int | None = None
    #: How many library alphas to seed the next cycle's population with.
    seed_from_library: int = 30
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
    #: rather than on its raw IC. Without this the search spends thousands of trials
    #: rediscovering momentum — which it did, producing a top twenty that was one idea
    #: printed twenty times. Falls back silently to raw IC if the factor file is
    #: unavailable, since an offline run is better than no run.
    factor_orthogonal: bool = True
    #: How many library alphas the crowding reference set carries. Zero disables it and
    #: restores the behaviour where every cycle could rediscover what the library holds.
    crowding_prior_size: int = 50
    #: Start a seeded cycle from the hand-written catalogue when the library has nothing
    #: to offer, rather than falling back to a blind random population.
    use_seed_catalogue: bool = True


@dataclass
class LoopState:
    cycle: int = 0
    total_trials: int = 0
    best_value: float = float("-inf")
    best_expression: str = ""
    elapsed_seconds: float = 0.0
    accepted: int = 0
    restarts: int = 0
    history: list = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, default=str)


def _checkpoint_paths(name: str, directory: Path) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return (
        directory / f"{name}_state.json",
        directory / f"{name}_cache.json",
        directory / f"{name}_population.json",
    )


def save_checkpoint(
    name: str,
    state: LoopState,
    cache: dict[str, Fitness],
    population: list[Expr],
    directory: Path = CHECKPOINT_DIR,
) -> None:
    """Persist enough to resume without re-scoring anything already scored."""
    state_path, cache_path, pop_path = _checkpoint_paths(name, directory)
    state_path.write_text(state.to_json())
    # Only the scalar fitness is kept: the fingerprint is cheap to recompute and would
    # dominate the file, and a resumed run rebuilds it on first use anyway.
    cache_path.write_text(
        json.dumps({k: {"value": f.value, "icir": f.icir} for k, f in cache.items()})
    )
    pop_path.write_text(json.dumps([canonical(e) for e in population]))


def load_checkpoint(name: str, directory: Path = CHECKPOINT_DIR) -> tuple[LoopState, list[Expr]]:
    """Resume a run, or start a fresh one when no checkpoint exists."""
    state_path, _, pop_path = _checkpoint_paths(name, directory)
    if not state_path.exists():
        return LoopState(), []
    state = LoopState(**json.loads(state_path.read_text()))
    population = []
    if pop_path.exists():
        for text in json.loads(pop_path.read_text()):
            try:
                population.append(parse(text))
            except Exception:  # noqa: BLE001 - a stale expression must not block resume
                continue
    return state, population


#: No more than this share of seeds may share a root operator.
MAX_SEED_SHARE_PER_OPERATOR = 0.25


def library_seed(conn, limit: int, max_share: float = MAX_SEED_SHARE_PER_OPERATOR) -> list[Expr]:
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


def library_fingerprints(conn, ctx, limit: int = 50) -> list:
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

    prints = []
    for expression in rows.get("expression", []):
        try:
            prints.append(fingerprint(evaluate_alpha(parse(expression), ctx)))
        except Exception:  # noqa: BLE001 - an unevaluable stored alpha is not a crash
            continue
    return prints


def context_bytes(ctx) -> int:
    """Roughly how much memory one loaded context occupies.

    Measured rather than assumed, because it grew fivefold when the feature set did.
    """
    return int(sum(panel.memory_usage(deep=True).sum() for panel in ctx.panels.values()))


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


def run_loop(
    config: LoopConfig | None = None,
    name: str = "default",
    snapshot: Path | None = None,
    dsn: str | None = None,
    verbose: bool = True,
    checkpoint_dir: Path = CHECKPOINT_DIR,
) -> LoopState:
    """Search repeatedly, checkpointing and persisting as it goes."""
    config = config or LoopConfig()
    snapshot = snapshot or latest_snapshot()
    full = load_context(snapshot)
    train, _, _ = split_context(full, config.train_fraction, config.validation_fraction)

    conn = None
    try:
        from library import connect, create_schema

        conn = connect(dsn) if dsn else connect()
        create_schema(conn)
    except Exception as exc:  # noqa: BLE001 - the search is useful without a library
        if verbose:
            print(f"library unavailable ({exc}); running without persistence", flush=True)

    state, population = load_checkpoint(name, checkpoint_dir)
    if verbose:
        print(
            f"snapshot {snapshot.name}  train {len(train.index)} dates"
            f"  resuming at cycle {state.cycle}",
            flush=True,
        )

    # Each worker holds its own copy of the panel, so the pool's memory is
    # (workers x context). The context grew fivefold when the feature set did.
    per_worker = context_bytes(full)

    fitness_kwargs: dict = {}
    if config.factor_orthogonal:
        factors = load_factor_matrix(train.index)
        if factors is None:
            if verbose:
                print("factor returns unavailable; scoring raw IC", flush=True)
        else:
            fitness_kwargs["factors"] = factors
            if verbose:
                print(f"scoring residual of {factors.shape[1]} risk factors", flush=True)

    evaluator_cm = None
    try:
        from search.parallel import ParallelEvaluator, default_processes, memory_plan

        evaluator_cm = ParallelEvaluator(
            snapshot,
            horizon=config.horizon,
            train_fraction=config.train_fraction,
            processes=config.processes,
            context_bytes=per_worker,
            fitness_kwargs=fitness_kwargs,
        )
        if verbose:
            chosen = config.processes or default_processes(per_worker)
            print(memory_plan(per_worker, chosen), flush=True)
    except Exception:  # noqa: BLE001 - fall back to in-process scoring
        evaluator_cm = None

    started = time.time()
    with evaluator_cm if evaluator_cm is not None else _NullContext() as evaluator:
        rng = np.random.default_rng(config.seed)
        while state.cycle < config.cycles:
            # Most cycles start blind. A seeded minority refines what blind search finds.
            explore = rng.random() < config.random_cycle_fraction
            seeds = [] if explore else (population or library_seed(conn, config.seed_from_library))
            # A cycle with nothing to seed from starts on the hand-written catalogue
            # rather than blind. The library seeding path fed only on what the search
            # found last time, which is the feedback loop `--random-fraction` exists to
            # break: the seeds are whatever won, so the next cycle confirms it.
            if not explore and not seeds and config.use_seed_catalogue:
                seeds = seed_expressions()
                if verbose:
                    print(f"  seeding from the catalogue ({len(seeds)})", flush=True)
            if verbose:
                mode = "fresh random" if explore else f"seeded ({len(seeds)})"
                print(f"\ncycle {state.cycle + 1}/{config.cycles}  start: {mode}", flush=True)
            prior = library_fingerprints(conn, train, config.crowding_prior_size)
            if verbose and prior:
                print(f"  crowding against {len(prior)} library alphas", flush=True)
            result = evolve(
                train,
                generations=config.generations_per_cycle,
                population_size=config.population_size,
                horizon=config.horizon,
                seed=config.seed + state.cycle,
                max_depth=config.max_depth,
                keep_best=config.keep_best,
                crowding_penalty=config.crowding_penalty,
                evaluator=evaluator if evaluator_cm is not None else None,
                seed_population=seeds,
                verbose=verbose,
                patience=config.patience,
                min_diversity=config.min_diversity,
                fitness_kwargs=fitness_kwargs,
                crowding_prior=prior,
            )

            state.cycle += 1
            state.total_trials += result.trials
            state.elapsed_seconds = time.time() - started

            cycle_best = result.best[0] if result.best else None
            improved = cycle_best is not None and cycle_best.value > state.best_value
            if improved:
                state.best_value = cycle_best.value
                state.best_expression = canonical(cycle_best.expr)
            state.history.append(
                {
                    "cycle": state.cycle,
                    "trials": result.trials,
                    "best": state.best_value,
                    "stopped": result.stopped_because,
                    "generations": result.generations_run,
                    "elapsed": round(state.elapsed_seconds),
                }
            )

            if result.converged and config.restart_on_convergence:
                # Discard the working population, keep the hall of fame. A converged
                # population only produces variations on what it already found.
                keep = int(config.population_size * config.restart_library_fraction)
                population = [ind.expr for ind in result.best[:keep]]
                state.restarts += 1
                if verbose:
                    print(
                        f"  restarting: {result.stopped_because} after "
                        f"{result.generations_run} generations; "
                        f"carrying {len(population)} of the best forward",
                        flush=True,
                    )
            else:
                population = [ind.expr for ind in result.best[: config.population_size]]
            save_checkpoint(name, state, {}, population, checkpoint_dir)
            if conn is not None:
                _persist(conn, result, train.index, config, snapshot, full)

            if verbose:
                families = Counter(canonical(i.expr).split("(")[0] for i in result.best[:40])
                spread = ", ".join(f"{name} {n}" for name, n in families.most_common(4))
                print(
                    f"cycle {state.cycle}/{config.cycles} done  "
                    f"tried {result.trials} ({state.total_trials} total)  "
                    f"elapsed {state.elapsed_seconds / 60:.0f}m",
                    flush=True,
                )
                if cycle_best is not None:
                    # This cycle's own result, kept distinct from the running best: a
                    # fresh-random cycle reporting the all-time best reads as though it
                    # rediscovered it, which is the opposite of what happened.
                    print(
                        f"  this cycle : {cycle_best.value:+.4f}  {canonical(cycle_best.expr)}",
                        flush=True,
                    )
                    print(f"  families   : {spread}", flush=True)
                marker = "  <- new best" if improved else ""
                print(
                    f"  best ever  : {state.best_value:+.4f}  {state.best_expression}{marker}",
                    flush=True,
                )
    return state


def _persist(
    conn, result, train_index: pd.DatetimeIndex, config: LoopConfig, snapshot, ctx
) -> None:
    from library import record_search_run, record_snapshot

    try:
        ref = record_snapshot(conn, ctx.panels, pd.Timestamp(snapshot.name))
        record_search_run(
            conn,
            ref,
            result,
            train_index,
            seed=config.seed,
            generations=config.generations_per_cycle,
            population=config.population_size,
            config={"crowding_penalty": config.crowding_penalty, "horizon": config.horizon},
        )
    except Exception as exc:  # noqa: BLE001 - persistence must not end the run
        print(f"could not persist cycle: {exc}", flush=True)


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
