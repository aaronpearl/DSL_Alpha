"""Command line entry point: `python -m research`.

The CLI lives here rather than inside `runner` because `python -m research.runner`
imports the package first, which imports `runner`, and Python then warns that the module
is being executed after already being imported. Running the package avoids that.
"""

from __future__ import annotations

import argparse
import logging

from .logging_setup import configure
from .runner import LoopConfig, run_loop


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m research", description="Run the alpha research loop."
    )
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=120)
    parser.add_argument("--processes", type=int, default=None)
    parser.add_argument("--name", default="default", help="checkpoint name; keeps runs apart")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="generations without improvement before a cycle is declared converged",
    )
    parser.add_argument(
        "--random-fraction",
        type=float,
        default=0.75,
        dest="random_fraction",
        help="share of cycles starting from a completely fresh random population",
    )
    parser.add_argument(
        "--min-diversity",
        type=float,
        default=0.05,
        dest="min_diversity",
        help="population diversity below this also ends a cycle",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="continue from the converged population instead of restarting",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    path = configure(name=args.name, level=logging.WARNING if args.quiet else logging.INFO)
    if path and not args.quiet:
        logging.getLogger(__name__).info("logging to %s", path)

    run_loop(
        LoopConfig(
            cycles=args.cycles,
            generations_per_cycle=args.generations,
            population_size=args.population,
            processes=args.processes,
            seed=args.seed,
            patience=args.patience,
            min_diversity=args.min_diversity,
            restart_on_convergence=not args.no_restart,
            random_cycle_fraction=args.random_fraction,
        ),
        name=args.name,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
