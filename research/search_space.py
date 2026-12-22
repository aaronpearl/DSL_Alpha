"""What formulas drawn at random score, as a description of the search space.

Not a pass mark. A formula drawn from prices and volumes is not noise: it often holds a
weak known effect, so the best of a few hundred says how far the generator reaches by
luck, and nothing about whether one signal is real. That is `validation/significance.py`.

    python -m research.search_space --iterations 300
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dsl import Context
from search import split_context
from search.evolve import TRAIN_FRACTION
from search.fitness import evaluate_fitness
from search.generate import random_alpha
from search.scoring import build_scoring


def random_scores(
    ctx: Context, horizon: int = 5, n_iter: int = 300, seed: int = 0, max_depth: int = 4
) -> np.ndarray:
    """|ICIR| of formulas drawn from the generator, for those the search would score."""
    scoring = build_scoring(ctx, "raw_ic", horizon)
    rng = np.random.default_rng(seed)
    drawn = (
        evaluate_fitness(random_alpha(rng, max_depth=max_depth), ctx, scoring)
        for _ in range(n_iter)
    )
    return np.array([abs(fitness.icir) for fitness in drawn if fitness.viable])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m research.search_space",
        description="Print what formulas drawn at random score on the training segment.",
    )
    parser.add_argument("--snapshot", type=Path, default=None, help="defaults to the latest")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--train-fraction", type=float, default=TRAIN_FRACTION)
    parser.add_argument("--iterations", type=int, default=300, help="formulas to draw")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    from data.panels_io import latest_snapshot, load_context

    path = args.snapshot or latest_snapshot()
    train, *_ = split_context(load_context(path), args.train_fraction, purge=args.horizon)
    scores = random_scores(train, args.horizon, args.iterations, args.seed)

    print(f"snapshot {path.name}, training segment, {len(train.index)} sessions")
    print(f"{len(scores)} of {args.iterations} random formulas could be scored")
    if len(scores):
        quantiles = np.percentile(scores, (50, 75, 90, 95, 99))
        for name, value in zip(("p50", "p75", "p90", "p95", "p99"), quantiles, strict=True):
            print(f"  |ICIR| {name}  {value:.4f}")


if __name__ == "__main__":
    main()
