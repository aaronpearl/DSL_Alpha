"""Command line entry point: `python -m research`.

The CLI lives here rather than inside `runner` because `python -m research.runner`
imports the package first, which imports `runner`, and Python then warns that the module
is being executed after already being imported. Running the package avoids that.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .doctor import doctor_exit_code, format_report, run_checks
from .logging_setup import configure
from .runner import LoopConfig, run_loop
from .telemetry import EventSink
from .timing import DEFAULT_EVENT_LOG


def main() -> None:
    """Every flag defaults to `None`, so `LoopConfig` is the single source of truth.

    Repeating the defaults here shadowed it: the dataclass said population 400 and this
    said 120, so a change to the dataclass had no effect on anyone running the command.
    That is the same shape as a feature with no caller — the value existed, was correct,
    and never reached production.
    """
    if sys.argv[1:2] == ["strategy"]:
        from .strategy import main as run_strategy

        sys.argv = ["python -m research strategy", *sys.argv[2:]]
        run_strategy()
        return

    if sys.argv[1:2] == ["timing"]:
        from .timing import main as run_timing

        run_timing(sys.argv[2:])
        return

    if sys.argv[1:2] == ["doctor"]:
        doctor_parser = argparse.ArgumentParser(
            prog="python -m research doctor",
            description="Read-only readiness checks for a research run.",
        )
        doctor_parser.add_argument(
            "--no-database",
            action="store_true",
            help="report PostgreSQL as degraded instead of requiring it",
        )
        doctor_args = doctor_parser.parse_args(sys.argv[2:])
        checks = run_checks(require_database=not doctor_args.no_database)
        print(format_report(checks))
        raise SystemExit(doctor_exit_code(checks))

    defaults = LoopConfig()
    parser = argparse.ArgumentParser(
        prog="python -m research",
        description="Run the alpha research loop.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cycles", type=int, default=defaults.cycles, help="search cycles to run")
    parser.add_argument(
        "--generations",
        type=int,
        default=defaults.generations_per_cycle,
        help="generations per cycle, before the convergence checks",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=defaults.population_size,
        help="individuals per generation",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=defaults.processes,
        help="worker processes; unset sizes the pool against free memory",
    )
    parser.add_argument("--name", default="default", help="checkpoint name; keeps runs apart")
    parser.add_argument(
        "--horizon", type=int, default=defaults.horizon, help="forward-return label span, days"
    )
    parser.add_argument(
        "--max-depth", type=int, default=defaults.max_depth, help="deepest expression tree"
    )
    parser.add_argument(
        "--keep-best", type=int, default=defaults.keep_best, help="hall-of-fame size per cycle"
    )
    parser.add_argument(
        "--crowding-penalty",
        type=float,
        default=defaults.crowding_penalty,
        help="diversity pressure during selection; 0 disables it",
    )
    parser.add_argument(
        "--crossover-rate",
        type=float,
        default=defaults.crossover_rate,
        help="share of offspring from crossover",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=defaults.mutation_rate,
        help="share from mutation; the remainder after crossover is random immigrants",
    )
    parser.add_argument(
        "--elite-fraction",
        type=float,
        default=defaults.elite_fraction,
        help="share of the population carried forward unchanged",
    )
    parser.add_argument(
        "--tournament-k",
        type=int,
        default=defaults.tournament_k,
        help="competitors per parent selection",
    )
    parser.add_argument(
        "--grammar",
        choices=("productive", "retry"),
        default=defaults.grammar,
        help="expression generator; 'retry' reproduces pre-W2 campaigns",
    )
    parser.add_argument(
        "--engine",
        choices=("genetic", "random"),
        default=defaults.engine,
        help=(
            "search engine. 'random' draws independently; W9 measured it finding a 2.6x "
            "better best alpha than the genetic algorithm at the same budget of distinct "
            "trials, with no fewer distinct ideas per trial"
        ),
    )
    parser.add_argument("--seed", type=int, default=defaults.seed, help="reproducibility")
    parser.add_argument(
        "--patience",
        type=int,
        default=defaults.patience,
        help="generations without improvement before a cycle is declared converged",
    )
    parser.add_argument(
        "--random-fraction",
        type=float,
        default=defaults.random_cycle_fraction,
        dest="random_fraction",
        help="share of cycles starting from a completely fresh random population",
    )
    parser.add_argument(
        "--min-diversity",
        type=float,
        default=defaults.min_diversity,
        dest="min_diversity",
        help="population diversity below this also ends a cycle",
    )
    parser.add_argument(
        "--crowding-prior",
        type=int,
        default=defaults.crowding_prior_size,
        dest="crowding_prior",
        help="library alphas in the crowding reference set; 0 lets cycles rediscover them",
    )
    parser.add_argument(
        "--no-seed-catalogue",
        action="store_true",
        help="start seeded cycles blind instead of from the hand-written expressions",
    )
    parser.add_argument(
        "--raw-ic",
        action="store_true",
        help="score raw IC instead of the residual the known factors cannot explain",
    )
    parser.add_argument(
        "--no-library",
        action="store_true",
        help="run diagnostically without PostgreSQL persistence",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="continue from the converged population instead of restarting",
    )
    parser.add_argument("--quiet", action="store_true", help="warnings only")
    parser.add_argument(
        "--events",
        type=Path,
        nargs="?",
        const=DEFAULT_EVENT_LOG,
        default=None,
        help=(
            "append structured events, including per-generation timings, to this "
            f"append-only log (default {DEFAULT_EVENT_LOG} when given without a value). "
            "Read them back with `python -m research timing`."
        ),
    )
    args = parser.parse_args()

    path = configure(name=args.name, level=logging.WARNING if args.quiet else logging.INFO)
    if path and not args.quiet:
        logging.getLogger(__name__).info("logging to %s", path)

    run_loop(
        LoopConfig(
            engine=args.engine,
            cycles=args.cycles,
            generations_per_cycle=args.generations,
            population_size=args.population,
            processes=args.processes,
            seed=args.seed,
            patience=args.patience,
            min_diversity=args.min_diversity,
            restart_on_convergence=not args.no_restart,
            random_cycle_fraction=args.random_fraction,
            crowding_prior_size=args.crowding_prior,
            use_seed_catalogue=not args.no_seed_catalogue,
            factor_orthogonal=not args.raw_ic,
            persist_results=not args.no_library,
            horizon=args.horizon,
            max_depth=args.max_depth,
            keep_best=args.keep_best,
            crowding_penalty=args.crowding_penalty,
            crossover_rate=args.crossover_rate,
            mutation_rate=args.mutation_rate,
            elite_fraction=args.elite_fraction,
            tournament_k=args.tournament_k,
            grammar=args.grammar,
        ),
        name=args.name,
        verbose=not args.quiet,
        sink=EventSink(args.events) if args.events else None,
    )


if __name__ == "__main__":
    main()
