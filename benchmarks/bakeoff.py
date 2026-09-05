"""W9 — does the genetic algorithm beat undirected sampling at the same budget?

The build list has carried this since the search was written and it has never run. That
matters more than it looks: a genetic algorithm is a large, expensive, correlated-trials
machine, and every deflated-Sharpe threshold in the project is harder to clear because of
the trial count it generates. If random sampling finds as many distinct alphas per
candidate, the GA is costing accuracy and compute for nothing.

**What is compared, and why it is not "best score".** A GA will almost always win on best
training score — that is what selection pressure does, and it is exactly what the
overfitting literature warns is uninformative. The question is how many *distinct, viable*
ideas a fixed budget buys, because the ensemble downstream is built from weakly correlated
signals and the fundamental law makes independence the scarce input rather than magnitude.

Both engines take budget in **distinct canonical expressions**, share one grammar, one
fitness configuration and one evaluator, so the only difference is whether selection
pressure is applied between draws.

    python -m benchmarks.bakeoff --budget 300 --seeds 3
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dsl import Context
from search.evolve import Individual, evolve
from search.fitness import similarity
from search.random_search import random_search

#: Correlation above which two signals are the same idea. Matches the threshold the
#: research plan states its gate in, and `library/prune.py`'s default.
DISTINCT_RHO = 0.9


@dataclass
class EngineResult:
    """One engine, one seed."""

    engine: str
    seed: int
    trials: int = 0
    viable: int = 0
    kept: int = 0
    distinct: int = 0
    best_value: float = float("nan")

    @property
    def distinct_per_1k(self) -> float:
        """The comparison unit. Trials are what the multiple-testing correction charges."""
        return self.distinct * 1000.0 / self.trials if self.trials else float("nan")


def count_distinct(individuals: list[Individual], rho: float = DISTINCT_RHO) -> int:
    """How many behaviourally distinct signals a result set contains.

    Greedy: walk the list keeping anything not already represented. Order-dependent by
    construction, which is why both engines are walked in their own ranked order — the
    question is how many distinct ideas each *surfaces*, not how many exist in principle.
    """
    kept: list[np.ndarray] = []
    for ind in individuals:
        fp = ind.fitness.fingerprint
        if fp is None:
            continue
        if all(similarity(fp, seen) < rho for seen in kept):
            kept.append(fp)
    return len(kept)


#: How many of each engine's best candidates the comparison looks at.
#:
#: **Both engines must be truncated to the same number or the comparison is a fiction.**
#: `EvolutionResult.best` is the accumulated hall of fame and grows past `keep_best`, while
#: `RandomSearchResult.best` is exactly `keep_best`. The first run of this bakeoff compared
#: 206 genetic candidates against 60 random ones and reported the genetic algorithm finding
#: "4.09x the distinct alphas per 1,000 trials" — most of which was 3.4x the candidates.
TOP_N = 60


def _summarise(
    engine: str, seed: int, best: list[Individual], trials: int, top_n: int = TOP_N
) -> EngineResult:
    ranked = sorted(best, key=lambda i: i.value, reverse=True)[:top_n]
    viable = [i for i in ranked if i.fitness.viable]
    return EngineResult(
        engine=engine,
        seed=seed,
        trials=trials,
        viable=len(viable),
        kept=len(ranked),
        distinct=count_distinct(ranked),
        best_value=max((i.value for i in ranked), default=float("nan")),
    )


def run_pair(
    ctx: Context,
    fwd: pd.DataFrame,
    budget: int,
    seed: int,
    fitness_kwargs: dict[str, Any] | None = None,
    keep_best: int = 60,
    population: int = 60,
    top_n: int = TOP_N,
) -> list[EngineResult]:
    """Both engines at one seed, on identical data and identical budget.

    `evolve`'s budget is expressed as generations x population; it is converted here so the
    two engines score the same number of distinct expressions. A comparison at unequal
    budget would measure the budget.
    """
    generations = max(1, round(budget / population))
    shared: dict[str, Any] = {"fitness_kwargs": dict(fitness_kwargs or {})}

    ga = evolve(
        ctx,
        generations=generations,
        population_size=population,
        seed=seed,
        keep_best=keep_best,
        **shared,
    )
    rs = random_search(ctx, fwd, budget=budget, seed=seed, keep_best=keep_best, **shared)

    # The common count, not `top_n` directly: truncating each to `top_n` still leaves them
    # unequal whenever either engine returned fewer than that, and an unequal comparison
    # measures the result-set size rather than the engine.
    common = min(top_n, len(ga.best), len(rs.best))
    return [
        _summarise("genetic", seed, ga.best, ga.trials, top_n=common),
        _summarise("random", seed, rs.best, rs.trials, top_n=common),
    ]


@dataclass
class Bakeoff:
    """Every run, plus the aggregate the decision is actually made on."""

    rows: list[EngineResult] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.rows])

    def verdict(self) -> str:
        """One line, stated so it cannot be read as a preference."""
        frame = self.table()
        if frame.empty:
            return "no runs"
        agg = frame.groupby("engine").agg(
            trials=("trials", "mean"),
            distinct=("distinct", "mean"),
            viable=("viable", "mean"),
            best=("best_value", "mean"),
        )
        agg["distinct_per_1k"] = agg["distinct"] * 1000.0 / agg["trials"]
        lines = [agg.to_string(float_format=lambda v: f"{v:.2f}")]

        if {"genetic", "random"} <= set(agg.index):
            ga, rs = agg.loc["genetic"], agg.loc["random"]
            ratio = ga["distinct_per_1k"] / rs["distinct_per_1k"]
            lines.append(
                f"\ngenetic finds {ratio:.2f}x the distinct alphas per 1,000 trials that "
                "random does."
            )
            if ratio < 1.0:
                lines.append(
                    "Random search wins. There is no prize for owning a genetic algorithm, "
                    "and the GA's correlated trials make every deflated-Sharpe threshold "
                    "harder to clear."
                )
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.bakeoff",
        description="Genetic search versus random search at a fixed budget of distinct trials.",
    )
    parser.add_argument("--budget", type=int, default=300, help="distinct expressions per engine")
    parser.add_argument("--seeds", type=int, default=3, help="independent repetitions")
    parser.add_argument("--population", type=int, default=60, help="GA population size")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--snapshot", type=Path, default=None, help="defaults to the latest")
    parser.add_argument("--output", type=Path, default=None, help="write the rows as JSON")
    parser.add_argument(
        "--raw-ic",
        action="store_true",
        help="score raw IC rather than the factor residual production uses",
    )
    args = parser.parse_args(argv)

    if args.budget < 1:
        parser.error("--budget must be at least 1")
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")

    from backtesting.returns import forward_returns
    from data.panels_io import latest_snapshot, load_context
    from search import split_context

    ctx = load_context(args.snapshot or latest_snapshot())
    train, *_ = split_context(ctx, args.train_fraction, purge=args.horizon)
    fwd = forward_returns(train.panels["close"], args.horizon)

    fitness_kwargs: dict[str, Any] = {}
    if not args.raw_ic:
        from research.runner import load_factor_matrix

        factors = load_factor_matrix(train.index)
        if factors is None:
            parser.error("factor data unavailable; pass --raw-ic to score raw IC instead")
        fitness_kwargs["factors"] = factors

    result = Bakeoff()
    for seed in range(args.seeds):
        result.rows.extend(
            run_pair(
                train,
                fwd,
                budget=args.budget,
                seed=seed,
                fitness_kwargs=fitness_kwargs,
                population=args.population,
            )
        )
        print(f"seed {seed} done", flush=True)

    print()
    print(result.table().to_string(index=False))
    print()
    print(result.verdict())

    if args.output:
        args.output.write_text(json.dumps([asdict(r) for r in result.rows], indent=2) + "\n")
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
