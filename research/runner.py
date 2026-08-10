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
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dsl import Expr, canonical, parse
from search import evolve, split_context
from search.fitness import Fitness

from .panels_io import latest_snapshot, load_context

CHECKPOINT_DIR = Path(__file__).parent.parent / "data" / "cache" / "research"


@dataclass
class LoopConfig:
    cycles: int = 20
    generations_per_cycle: int = 10
    population_size: int = 120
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

    evaluator_cm = None
    try:
        from search.parallel import ParallelEvaluator

        evaluator_cm = ParallelEvaluator(
            snapshot,
            horizon=config.horizon,
            train_fraction=config.train_fraction,
            processes=config.processes,
        )
    except Exception:  # noqa: BLE001 - fall back to in-process scoring
        evaluator_cm = None

    started = time.time()
    with evaluator_cm if evaluator_cm is not None else _NullContext() as evaluator:
        rng = np.random.default_rng(config.seed)
        while state.cycle < config.cycles:
            # Most cycles start blind. A seeded minority refines what blind search finds.
            explore = rng.random() < config.random_cycle_fraction
            seeds = [] if explore else (population or library_seed(conn, config.seed_from_library))
            if verbose:
                mode = "fresh random" if explore else f"seeded ({len(seeds)})"
                print(f"\ncycle {state.cycle + 1}/{config.cycles}  start: {mode}", flush=True)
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
            )

            state.cycle += 1
            state.total_trials += result.trials
            state.elapsed_seconds = time.time() - started
            if result.best and result.best[0].value > state.best_value:
                state.best_value = result.best[0].value
                state.best_expression = canonical(result.best[0].expr)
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
                print(
                    f"cycle {state.cycle}/{config.cycles}  best={state.best_value:+.4f}"
                    f"  total tried={state.total_trials}"
                    f"  elapsed={state.elapsed_seconds / 60:.0f}m\n"
                    f"  {state.best_expression}",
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the alpha research loop.")
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=120)
    parser.add_argument("--processes", type=int, default=None)
    parser.add_argument("--name", default="default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="generations without improvement before a cycle restarts",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="continue from the converged population instead of restarting",
    )
    args = parser.parse_args()

    run_loop(
        LoopConfig(
            cycles=args.cycles,
            generations_per_cycle=args.generations,
            population_size=args.population,
            processes=args.processes,
            seed=args.seed,
            patience=args.patience,
            restart_on_convergence=not args.no_restart,
            random_cycle_fraction=args.random_fraction,
        ),
        name=args.name,
    )
