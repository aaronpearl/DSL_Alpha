"""The evolutionary loop.

Two structural guarantees matter more than the search mechanics.

**The holdout is never touched.** `split_context` cuts the panel in two by date and the
search only ever receives the in-sample half. Nothing in this module can reach the
later period, so the out-of-sample result in Phase 5 is a genuine test rather than a
number the search already optimised against.

**Every distinct candidate is counted.** The cache doubles as the trial counter, which
is what the deflated Sharpe ratio needs: after examining tens of thousands of
expressions, the benchmark for "good" is not zero but the expected best of that many
draws from noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from dsl import Context, Expr, canonical, expr_hash

from .fitness import Fitness, FitnessCache, evaluate_fitness
from .generate import initial_population, random_alpha
from .operators import crossover, mutate


def split_context(ctx: Context, fraction: float = 0.7) -> tuple[Context, Context]:
    """Split by date into an in-sample search window and an untouched holdout."""
    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    cut = int(len(ctx.index) * fraction)
    if cut < 2 or cut >= len(ctx.index):
        raise ValueError("split leaves one side empty")

    def slice_ctx(lo: int, hi: int) -> Context:
        return Context(
            panels={k: v.iloc[lo:hi] for k, v in ctx.panels.items()},
            market={k: v.iloc[lo:hi] for k, v in ctx.market.items()},
            sectors=ctx.sectors.iloc[lo:hi],
            min_names_per_sector=ctx.min_names_per_sector,
        )

    return slice_ctx(0, cut), slice_ctx(cut, len(ctx.index))


@dataclass
class Individual:
    expr: Expr
    fitness: Fitness

    @property
    def value(self) -> float:
        return self.fitness.value


@dataclass
class EvolutionResult:
    best: list[Individual] = field(default_factory=list)
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    trials: int = 0
    cache_hits: int = 0

    def table(self, top: int = 10) -> pd.DataFrame:
        rows = [
            {
                "expression": canonical(ind.expr),
                "hash": expr_hash(ind.expr)[:12],
                "fitness": ind.value,
                "ic": ind.fitness.ic_mean,
                "icir": ind.fitness.icir,
                "monotonicity": ind.fitness.monotonicity,
                "turnover": ind.fitness.turnover,
                "nodes": ind.fitness.complexity,
            }
            for ind in self.best[:top]
        ]
        return pd.DataFrame(rows)


def tournament(population: list[Individual], rng: np.random.Generator, k: int = 3) -> Individual:
    """Pick the best of `k` random individuals.

    Tournament rather than fitness-proportionate selection because fitness here can be
    negative and unbounded below, which proportionate schemes cannot handle, and because
    tournament pressure is tunable through `k` alone.
    """
    picks = rng.integers(len(population), size=k)
    return max((population[int(i)] for i in picks), key=lambda ind: ind.value)


def evolve(
    ctx: Context,
    generations: int = 20,
    population_size: int = 80,
    horizon: int = 5,
    elite: int = 4,
    crossover_rate: float = 0.6,
    mutation_rate: float = 0.3,
    tournament_k: int = 3,
    seed: int = 0,
    max_depth: int = 4,
    keep_best: int = 25,
    verbose: bool = False,
    fitness_kwargs: dict | None = None,
) -> EvolutionResult:
    """Search expression space for alphas, scoring only on `ctx`.

    `ctx` must already be the in-sample half — see `split_context`. The remainder of
    each generation after elites is filled by crossover, mutation, and a share of fresh
    random trees, which keeps diversity from collapsing onto one lineage.
    """
    rng = np.random.default_rng(seed)
    fwd = forward_returns(ctx.panels["close"], horizon)
    cache = FitnessCache()
    kwargs = fitness_kwargs or {}

    def score(expr: Expr) -> Fitness:
        return cache.get(expr, lambda e: evaluate_fitness(e, ctx, fwd, **kwargs))

    population = [
        Individual(e, score(e)) for e in initial_population(rng, population_size, max_depth)
    ]
    hall: dict[str, Individual] = {}
    rows = []

    for generation in range(generations):
        population.sort(key=lambda ind: ind.value, reverse=True)
        for ind in population[:keep_best]:
            if ind.fitness.viable:
                hall[canonical(ind.expr)] = ind

        viable = [ind for ind in population if ind.fitness.viable]
        rows.append(
            {
                "generation": generation,
                "best": population[0].value,
                "median": float(np.median([i.value for i in viable])) if viable else np.nan,
                "viable": len(viable),
                "distinct_tried": cache.trials,
            }
        )
        if verbose:
            print(
                f"gen {generation:3d}  best={population[0].value:+.4f}  "
                f"viable={len(viable):3d}/{len(population)}  tried={cache.trials}",
                flush=True,
            )

        offspring = list(population[:elite])
        while len(offspring) < population_size:
            draw = rng.random()
            if draw < crossover_rate:
                child = crossover(
                    tournament(population, rng, tournament_k).expr,
                    tournament(population, rng, tournament_k).expr,
                    rng,
                )
            elif draw < crossover_rate + mutation_rate:
                child = mutate(tournament(population, rng, tournament_k).expr, rng)
            else:
                child = random_alpha(rng, max_depth=max_depth)
            offspring.append(Individual(child, score(child)))
        population = offspring

    population.sort(key=lambda ind: ind.value, reverse=True)
    for ind in population[:keep_best]:
        if ind.fitness.viable:
            hall[canonical(ind.expr)] = ind

    best = sorted(hall.values(), key=lambda ind: ind.value, reverse=True)
    return EvolutionResult(
        best=best,
        history=pd.DataFrame(rows).set_index("generation"),
        trials=cache.trials,
        cache_hits=cache.hits,
    )
