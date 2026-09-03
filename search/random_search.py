"""W8 — typed random search as a first-class engine.

The system has never known whether its genetic algorithm beats ordinary random generation
under the same evaluation budget. That is not a rhetorical question here. In the most
recent corrected campaign, **15 of the top 20 stored candidates were a bare feature or a
single operator applied to one** — bare `stochastic_k` and bare `cmf` reached the hall of
fame. If unmodified features rank at the top, crossover and mutation are adding little
over sorting the derived feature set by fitness.

Random search is the control that answers it. Bergstra and Bengio's argument for random
search as a hyperparameter baseline transfers directly: when only some dimensions matter,
undirected sampling is a strong competitor, and any directed method must beat it to have
earned its complexity.

This engine deliberately shares everything with the GP except the proposal mechanism —
same grammar, same evaluator, same fitness, same budget accounting, same ledger. The only
difference is that nothing here looks at a score before proposing the next candidate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dsl import Context, Expr, canonical

from .evolve import DEFAULT_GRAMMAR, GRAMMARS, Individual
from .fitness import Fitness, evaluate_fitness


@dataclass
class RandomSearchResult:
    """What a fixed budget of undirected sampling produced."""

    best: list[Individual] = field(default_factory=list)
    #: Distinct canonical expressions actually scored — the trial count for multiple
    #: testing, and the denominator every per-budget comparison uses.
    trials: int = 0
    #: Proposals discarded because the same canonical form had already been scored.
    duplicates: int = 0
    #: Candidates that scored but were rejected by a hard constraint.
    rejected: int = 0
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Every distinct candidate scored, keyed by canonical text.
    #:
    #: `best` is truncated to `keep_best` after each batch, so it is not a record of what
    #: the budget bought — it is the shortlist. A campaign needs the full set to checkpoint,
    #: to resume without rescoring, and to count trials for the multiple-testing correction,
    #: which is what `evolve` returns and what this engine could not, which is part of why
    #: it had no production caller.
    cache: dict[str, Fitness] = field(default_factory=dict, repr=False)

    @property
    def cache_size(self) -> int:
        return len(self.cache)

    @property
    def viable(self) -> int:
        return sum(1 for i in self.best if i.fitness.viable)


def random_search(
    ctx: Context,
    fwd: pd.DataFrame,
    budget: int = 1000,
    max_depth: int = 4,
    seed: int = 0,
    keep_best: int = 60,
    grammar: str = DEFAULT_GRAMMAR,
    fitness_kwargs: dict[str, Any] | None = None,
    evaluator: Callable[[list[Expr]], list[Fitness]] | None = None,
    report_every: int = 0,
) -> RandomSearchResult:
    """Score `budget` distinct expressions drawn from the grammar, keeping the best.

    `budget` counts **distinct** canonical expressions, not proposals. Counting proposals
    would let a generator look efficient by re-proposing the same formula, and would make
    the trial count — which the deflated Sharpe ratio depends on — an accident of the
    duplicate rate.
    """
    if grammar not in GRAMMARS:
        raise ValueError(f"unknown grammar {grammar!r}; known: {sorted(GRAMMARS)}")
    build_alpha, _ = GRAMMARS[grammar]
    rng = np.random.default_rng(seed)
    kwargs = dict(fitness_kwargs or {})

    seen: set[str] = set()
    cache: dict[str, Fitness] = {}
    scored: list[Individual] = []
    duplicates = rejected = 0
    rows: list[dict[str, object]] = []

    # Proposals are drawn in batches so a parallel evaluator has something to parallelise
    # over. The batch is only a scheduling detail: no candidate influences another.
    batch_size = max(1, min(256, budget))
    while len(seen) < budget:
        wanted = min(batch_size, budget - len(seen))
        batch: list[Expr] = []
        attempts = 0
        while len(batch) < wanted and attempts < wanted * 20:
            attempts += 1
            expr = build_alpha(rng, max_depth=max_depth)
            key = canonical(expr)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            batch.append(expr)
        if not batch:
            # The grammar cannot produce anything new; stopping is honest, and the
            # recorded trial count stays the number actually evaluated.
            break

        results = (
            evaluator(batch)
            if evaluator is not None
            else [evaluate_fitness(e, ctx, fwd, **kwargs) for e in batch]
        )
        for expr, fitness in zip(batch, results, strict=True):
            if fitness.rejected:
                rejected += 1
            cache[canonical(expr)] = fitness
            scored.append(Individual(expr, fitness))

        scored.sort(key=lambda i: i.value, reverse=True)
        del scored[keep_best:]
        if report_every and len(seen) % report_every < batch_size:
            rows.append(
                {
                    "trials": len(seen),
                    "best": scored[0].value if scored else float("nan"),
                    "viable": sum(1 for i in scored if i.fitness.viable),
                }
            )

    return RandomSearchResult(
        best=scored,
        trials=len(seen),
        duplicates=duplicates,
        rejected=rejected,
        history=pd.DataFrame(rows),
        cache=cache,
    )
