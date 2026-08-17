"""The evolutionary loop.

Two structural guarantees matter more than the search mechanics.

**The holdout is never touched.** `split_context` cuts the panel by date and the search
only ever receives the earliest segment. Nothing in this module can reach later periods,
so the out-of-sample result in Phase 5 is a genuine test rather than a number the search
already optimised against.

The default cut is three-way — train, validation, holdout — rather than two. A single
holdout is spent the first time thresholds are adjusted in response to what it showed:
tune against it once and it has become part of the fitting process, silently. The middle
segment absorbs that tuning so the last one can stay untouched until a decision is
actually being made.

**Every distinct candidate is counted.** The cache doubles as the trial counter, which
is what the deflated Sharpe ratio needs: after examining tens of thousands of
expressions, the benchmark for "good" is not zero but the expected best of that many
draws from noise.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import nan
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from dsl import Context, Expr, canonical, expr_hash

from . import grammar as productive_grammar
from .fitness import Fitness, FitnessCache, evaluate_fitness, similarity
from .generate import initial_population as retry_initial_population
from .generate import random_alpha as retry_random_alpha
from .operators import crossover, mutate
from .parallel import MEMORY_FLOOR, memory_is_critical
from .simplify import skeleton

#: Which grammar builds new expressions. "productive" samples only productions that can
#: terminate, so realised operator frequency follows a declared prior instead of falling
#: out of retry statistics — measured deviation from uniform 0.150 against 0.345, with
#: boolean connectives at 2.22% of nodes against 0.30%. "retry" is the previous
#: behaviour, kept so old campaigns stay reproducible and so the change is a comparison
#: rather than a replacement.
#: Typed so callers get a checked signature rather than `Any`. Without the annotation the
#: tuple's members are unknown, so `build_alpha(rng, max_depth=...)` type-checks as calling
#: a function of unknown type — in three separate modules — and a signature change here
#: would be caught by none of them.
GrammarPair = tuple[
    Callable[..., Expr],
    Callable[..., list[Expr]],
]

GRAMMARS: dict[str, GrammarPair] = {
    "productive": (productive_grammar.random_alpha, productive_grammar.initial_population),
    "retry": (retry_random_alpha, retry_initial_population),
}
DEFAULT_GRAMMAR = "productive"

#: train, validation, holdout. The middle segment exists to absorb threshold tuning.
#: Dates dropped from the end of each segment so a forward label cannot straddle the
#: seam. Matches the default 5-day horizon; raise it with the horizon.
DEFAULT_PURGE = 5

DEFAULT_SPLIT = (0.6, 0.2)


def slice_context(ctx: Context, lo: int, hi: int, warmup: int | None = None) -> Context:
    """Rows `[lo, hi)` to score, preceded by `warmup` rows of history to prime operators.

    `warmup=None` takes **all** available history before `lo`. That makes segment
    evaluation identical to continuous evaluation by construction, rather than identical
    to within whatever tolerance a chosen prefix length happens to buy — which for a
    recursive filter is a decaying error with no clean cutoff. Pass an integer to bound
    the prefix when memory matters more than exactness.

    Measured on the pinned 5685 x 823 x 30 snapshot, the prefix costs:

    | segment    | scored | panels before | panels now |
    |------------|-------:|--------------:|-----------:|
    | train      |   3406 |        348 MB |     348 MB |
    | validation |   1132 |        116 MB |     465 MB |
    | holdout    |   1137 |        117 MB |     582 MB |

    The search is unaffected — the first segment has no history to carry, so `train` is
    byte-for-byte what it was. The cost lands on validation and holdout, which are used
    one at a time by an offline command rather than held together in a worker pool.
    """
    start = 0 if warmup is None else max(0, lo - warmup)
    return Context(
        panels={k: v.iloc[start:hi] for k, v in ctx.panels.items()},
        market={k: v.iloc[start:hi] for k, v in ctx.market.items()},
        sectors=ctx.sectors.iloc[start:hi],
        min_names_per_sector=ctx.min_names_per_sector,
        warmup=lo - start,
    )


def split_context(
    ctx: Context,
    *fractions: float,
    purge: int = DEFAULT_PURGE,
    warmup: int | None = None,
) -> tuple[Context, ...]:
    """Cut the panel into consecutive date segments, purged at the seams.

    Each fraction is the share of the whole panel taken by that segment; the final
    segment takes whatever remains. `split_context(ctx, 0.6, 0.2)` gives train,
    validation and holdout; `split_context(ctx, 0.7)` gives the two-way split.

    Segments are contiguous and ordered, so no later data can leak into an earlier one
    — but contiguity alone is not enough. A 5-day forward label computed on the last
    training date is made of prices from the first days of validation, so the search
    can see, through its own target, data it is supposed to be blind to. `purge` drops
    that many dates from the end of every segment but the last, which is the same
    correction `ensemble/cv.py` already applies between folds. It must be at least the
    label horizon; leaving it at 0 reproduces the old, leaky behaviour.
    """
    fractions = fractions or DEFAULT_SPLIT
    if any(f <= 0 for f in fractions) or sum(fractions) >= 1:
        raise ValueError(f"fractions must be positive and sum to < 1, got {fractions}")
    if purge < 0:
        raise ValueError(f"purge must not be negative, got {purge}")

    n = len(ctx.index)
    bounds, cursor = [], 0
    for fraction in fractions:
        cut = cursor + int(n * fraction)
        if cut <= cursor or cut >= n:
            raise ValueError("split leaves a segment empty")
        bounds.append((cursor, cut))
        cursor = cut
    bounds.append((cursor, n))

    # Trim the tail of every segment that is followed by another one. The last segment
    # runs to the end of the panel, where the labels are NaN anyway.
    purged = [(lo, hi - purge) for lo, hi in bounds[:-1]] + [bounds[-1]]
    if any(hi <= lo for lo, hi in purged):
        raise ValueError(f"purge of {purge} dates leaves a segment empty")
    # Every segment after the first carries the history before it as a warm-up prefix.
    # That is not leakage in the other direction: features computed from earlier dates
    # are exactly what a live process would hold on the segment's first day. The purge
    # above still protects the labels, which are what actually run forward.
    return tuple(slice_context(ctx, lo, hi, warmup=warmup) for lo, hi in purged)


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
    #: Why the cycle ended: "generations", "stagnated", "collapsed" or "memory".
    stopped_because: str = "generations"
    generations_run: int = 0
    #: Complete memoized scores, used by generation-level checkpoints.
    cache: dict[str, Fitness] = field(default_factory=dict, repr=False)
    #: Complete cache cardinality, distinct from candidates first scored in this call.
    cache_size: int = 0
    #: State required to continue at the next generation without changing random draws.
    rng_state: Mapping[str, Any] | None = field(default=None, repr=False)
    next_generation: int = 0
    best_so_far: float = float("-inf")
    stagnant_for: int = 0
    #: Seconds spent scoring the starting population, before generation zero. Kept apart
    #: from the per-generation timings because it is a one-off whose size depends on how
    #: much of the seed set the cache already held — folding it into the first generation
    #: would make that generation look permanently slower than the ones after it.
    setup_seconds: float = 0.0

    @property
    def converged(self) -> bool:
        """Whether the cycle ended early because it stopped learning.

        Running out of memory is not convergence — the search was still making
        progress and was interrupted — so a restart on that basis would discard a
        working population for the wrong reason.
        """
        return self.stopped_because in ("stagnated", "collapsed")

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


def shared_fitness(
    population: list[Individual],
    crowding_penalty: float,
    prior: Sequence[np.ndarray] = (),
) -> list[float]:
    """Discount each individual by how much it resembles something already better.

    Without this the search converges: the first real run returned seven top candidates
    whose PCA effective rank was 2.60, and its fitness stopped improving after four
    generations. Selection pressure alone rewards refining one idea, so the population
    spends its budget rediscovering it. Penalising resemblance to higher-ranked
    individuals keeps distinct lineages alive long enough to be explored.

    `prior` is what the **library already holds**. Without it the reference set starts
    empty every generation, so the search knows only what this generation contains and
    nothing about what it has already found — and with three cycles in four starting from
    a fresh random population, it is free to walk back into the same basin every time.
    Structural diversity metrics cannot see that: they measure spread *within* a top-20
    and have no way to notice that this cycle's top-20 is the same region as the last
    five cycles'.

    The penalty applies to *selection only*. Recorded fitness stays untouched, so the
    hall of fame still ranks candidates on their own merit.
    """
    if crowding_penalty <= 0:
        return [ind.value for ind in population]
    shared, seen = [], list(prior)
    for ind in population:
        crowding = max((similarity(ind.fitness.fingerprint, f) for f in seen), default=0.0)
        shared.append(ind.value - crowding_penalty * crowding)
        if ind.fitness.fingerprint is not None:
            seen.append(ind.fitness.fingerprint)
    return shared


def population_diversity(population: list[Individual]) -> float:
    """Mean pairwise dissimilarity of the population, from 0 (identical) to 1.

    Sampled rather than exhaustive: a full pairwise comparison is quadratic in the
    population and this only needs to be accurate enough to notice a collapse.
    """
    prints = [i.fitness.fingerprint for i in population if i.fitness.fingerprint is not None]
    if len(prints) < 2:
        return 1.0
    step = max(1, len(prints) // 16)
    sample = prints[::step]
    pairs = [
        similarity(sample[a], sample[b])
        for a in range(len(sample))
        for b in range(a + 1, len(sample))
    ]
    return 1.0 - float(np.mean(pairs)) if pairs else 1.0


#: How many elites may share one structural skeleton. A numeric similarity threshold
#: alone let cosmetic variants through — the same tree with `close` swapped for `high`
#: and `ts_rank` for `ts_zscore` sits just under it — so this is an exact, thresholdless
#: floor on how many spellings of one shape can hold elite slots at once.
MAX_PER_SKELETON = 3

#: Fingerprint similarity above which two elites are treated as the same bet.
#:
#: Was 0.9, which barely engaged: a full run's top twenty had a *median* pairwise return
#: correlation of 0.64, so almost nothing reached the threshold and the screen passed a
#: population that was one idea wearing different clothes. Measured over six seeds on the
#: real panel, 0.6 takes mean top-ten correlation from 0.454 to 0.350 — lower in five of
#: the six — while mean best fitness is unchanged at 0.115. Diversity here is free.
MAX_ELITE_SIMILARITY = 0.6


def adaptive_similarity(
    population: list[Individual],
    floor: float = MAX_ELITE_SIMILARITY,
    percentile: float = 80.0,
) -> float:
    """A similarity threshold that keeps biting as the population improves.

    A fixed threshold has a short useful life. 0.9 never fired against a population whose
    median pairwise correlation was 0.64; 0.6 fires now, but it was calibrated against
    that same population and goes quiet the moment it succeeds in lowering it.

    The threshold tracks a **high** percentile of the generation's own pairwise
    similarity, so it always catches the most-similar tail wherever that tail happens to
    sit, and `floor` bounds it from above so it can tighten but never loosen past the
    calibrated value.

    A low percentile looks adaptive and is not: setting the threshold at the 25th
    percentile rejects 75% of pairs by construction, whatever the population looks like.
    Measured on a diverse random population that came out at 0.021 — tight enough to
    crowd out anything correlated at all and collapse the elite set to one or two.
    """
    prints = [i.fitness.fingerprint for i in population if i.fitness.fingerprint is not None]
    if len(prints) < 8:
        return floor
    sample = prints[: min(len(prints), 40)]
    pairs = [
        similarity(sample[i], sample[j])
        for i in range(len(sample))
        for j in range(i + 1, len(sample))
    ]
    if not pairs:
        return floor
    return float(min(floor, np.percentile(pairs, percentile)))


def diverse_top(
    population: list[Individual],
    k: int,
    max_similarity: float = MAX_ELITE_SIMILARITY,
    max_per_skeleton: int = MAX_PER_SKELETON,
) -> list[Individual]:
    """The best `k` individuals, skipping ones that duplicate a better choice.

    Elites were previously the top `k` by raw fitness, which quietly undid the crowding
    penalty: selection was discouraged from favouring one family, but the elites carried
    that same family into every subsequent generation regardless. In the first long run
    that produced 719 of 1,460 candidates rooted in a single operator.

    Two screens, because they catch different things. Fingerprint similarity is
    behavioural — it notices two trees that *do* the same thing however they are
    written. The skeleton cap is structural — it notices twenty printings of one shape
    that similarity scores at 0.88 and waves through.

    Greedy rather than optimal — the aim is only to stop one lineage occupying every
    elite slot, and an exact solution would cost more than it is worth.
    """
    chosen: list[Individual] = []
    skipped: list[Individual] = []
    shapes: Counter[str] = Counter()
    for individual in population:
        if len(chosen) >= k:
            break
        fp = individual.fitness.fingerprint
        shape = skeleton(individual.expr)
        crowded = shapes[shape] >= max_per_skeleton or any(
            similarity(fp, c.fitness.fingerprint) > max_similarity for c in chosen
        )
        if crowded:
            skipped.append(individual)
        else:
            chosen.append(individual)
            shapes[shape] += 1

    # Backfill the slots diversity left empty — but both screens are hard, so a
    # population that really is one idea yields fewer elites rather than more copies of
    # it. The generation loop makes up the difference with offspring, which turns a
    # converged population into exploration instead of into more of itself.
    #
    # Only the skeleton cap was hard at first, which left the similarity screen
    # toothless: near-identical signals were skipped and then handed back the same slots
    # a moment later, so long as their trees looked different.
    for individual in skipped:
        if len(chosen) >= k:
            break
        shape = skeleton(individual.expr)
        fp = individual.fitness.fingerprint
        if shapes[shape] >= max_per_skeleton:
            continue
        if any(similarity(fp, c.fitness.fingerprint) > max_similarity for c in chosen):
            continue
        chosen.append(individual)
        shapes[shape] += 1
    return chosen[:k]


def skeleton_diversity(population: list[Individual]) -> float:
    """Distinct structural shapes as a share of the population.

    The early-warning number for monoculture. A top-20 of two skeletons scores 0.10;
    a healthy one scores nearer 0.4 and up.
    """
    if not population:
        return float("nan")
    return len({skeleton(i.expr) for i in population}) / len(population)


#: Population diversity below this raises the mutation rate, above it lowers the rate.
LOW_DIVERSITY = 0.10
HIGH_DIVERSITY = 0.30

#: Above this, two individuals are carrying the same signal and only the better is worth
#: a place in the hall of fame.
DUPLICATE_SIMILARITY = 0.99


def remember(hall: dict[str, Individual], individual: Individual) -> None:
    """Record an individual, unless the hall already holds the same signal.

    The hall feeds the reported top-N, the library and the next cycle's seeds, and it was
    keyed on canonical text alone — so one signal spelled several ways occupied several
    slots. Keeping only the better of a duplicate pair is what makes the top of the list
    a survey of distinct ideas rather than one idea repeated.
    """
    key = canonical(individual.expr)
    if key in hall:
        if individual.value > hall[key].value:
            hall[key] = individual
        return

    fingerprint = individual.fitness.fingerprint
    if fingerprint is not None:
        for existing_key, existing in list(hall.items()):
            if similarity(fingerprint, existing.fitness.fingerprint) < DUPLICATE_SIMILARITY:
                continue
            if individual.value > existing.value:
                del hall[existing_key]
                break
            return
    hall[key] = individual


def tournament(
    population: list[Individual],
    rng: np.random.Generator,
    k: int = 3,
    values: list[float] | None = None,
) -> Individual:
    """Pick the best of `k` random individuals.

    Tournament rather than fitness-proportionate selection because fitness here can be
    negative and unbounded below, which proportionate schemes cannot handle, and because
    tournament pressure is tunable through `k` alone.
    """
    picks = rng.integers(len(population), size=k)
    score = (lambda i: values[i]) if values is not None else (lambda i: population[i].value)
    return population[max((int(i) for i in picks), key=score)]


def evolve(
    ctx: Context,
    generations: int = 20,
    population_size: int = 2000,
    horizon: int = 5,
    elite: int | None = None,
    elite_fraction: float = 0.02,
    crossover_rate: float = 0.50,
    mutation_rate: float = 0.30,
    tournament_k: int = 3,
    seed: int = 0,
    max_depth: int = 4,
    keep_best: int = 25,
    crowding_penalty: float = 0.25,
    verbose: bool = False,
    fitness_kwargs: dict[str, Any] | None = None,
    memory_floor: int = MEMORY_FLOOR,
    crowding_prior: Sequence[np.ndarray] = (),
    evaluator: Any = None,
    seed_population: list[Expr] | None = None,
    on_generation: Callable[[int, EvolutionResult, list[Expr]], None] | None = None,
    initial_cache: dict[str, Fitness] | None = None,
    initial_rng_state: Mapping[str, Any] | None = None,
    start_generation: int = 0,
    initial_history: list[dict[str, Any]] | None = None,
    initial_best_so_far: float = float("-inf"),
    initial_stagnant_for: int = 0,
    initial_hall: list[Expr] | None = None,
    patience: int | None = None,
    min_diversity: float = 0.05,
    grammar: str = DEFAULT_GRAMMAR,
) -> EvolutionResult:
    """Search expression space for alphas, scoring only on `ctx`.

    `ctx` must already be the training segment — see `split_context`. The remainder of
    each generation after elites is filled by crossover, mutation, and a share of fresh
    random trees, which keeps diversity from collapsing onto one lineage.

    `evaluator` scores a whole generation at once, which is what makes a process pool
    worth having. `seed_population` starts the search from known-good expressions rather
    than from noise, so successive runs compound instead of each beginning again.
    `on_generation` is called after every generation with the result so far, for
    checkpointing a run that may last hours.

    The cycle stops early when it has stopped learning: `patience` generations without
    the best fitness improving, or the population's diversity falling below
    `min_diversity`. Both mean the same thing in practice — the search is refining one
    idea rather than exploring — and continuing simply burns evaluations. The caller can
    then restart from a fresh population, which is how a genetic search escapes a local
    optimum it has settled into.
    """
    if start_generation < 0 or start_generation > generations:
        raise ValueError("start_generation must be between zero and generations")
    rng = np.random.default_rng(seed)
    if initial_rng_state is not None:
        rng.bit_generator.state = initial_rng_state
    fwd = forward_returns(ctx.panels["close"], horizon)
    cache = FitnessCache()
    if initial_cache:
        cache.restore(initial_cache)
    initial_trials = cache.trials
    kwargs = dict(fitness_kwargs or {})
    # The factor regression needs a one-day forward panel; derive it once here rather
    # than making every caller remember to supply it alongside the factor matrix.
    if kwargs.get("factors") is not None and "daily_fwd" not in kwargs:
        kwargs["daily_fwd"] = forward_returns(ctx.panels["close"], 1)

    def score(expr: Expr) -> Fitness:
        return cache.get(expr, lambda e: evaluate_fitness(e, ctx, fwd, **kwargs))

    #: What the last `score_batch` cost. A generation's wall time is uninterpretable
    #: without it: a batch that was 90% cache hits is fast because of the cache, not
    #: because the machine is quick, and reading the first as the second is how a
    #: benchmark comes to predict a campaign it has nothing in common with.
    batch: dict[str, float] = {"seconds": 0.0, "scored": 0.0, "cached": 0.0, "efficiency": nan}

    def score_batch(exprs: list[Expr]) -> list[Individual]:
        """Score a generation, using the cache first and the evaluator for the rest."""
        started = perf_counter()
        pending, known = [], {}
        for expr in exprs:
            key = canonical(expr)
            cached = cache.peek(key)
            if cached is None:
                pending.append(expr)
            else:
                known[key] = cached
        batch["scored"] = float(len(pending))
        batch["cached"] = float(len(exprs) - len(pending))
        batch["efficiency"] = nan
        if pending:
            if evaluator is not None:
                fresh = evaluator.score(pending)
                for key, fitness in fresh.items():
                    cache.put(key, fitness)
                known.update(fresh)
                measure = getattr(evaluator, "efficiency", None)
                if callable(measure):
                    batch["efficiency"] = float(measure(perf_counter() - started))
            else:
                for expr in pending:
                    known[canonical(expr)] = score(expr)
        batch["seconds"] = perf_counter() - started
        return [Individual(e, known[canonical(e)]) for e in exprs]

    seeded = list(seed_population or [])
    if not 0.0 <= crossover_rate <= 1.0 or not 0.0 <= mutation_rate <= 1.0:
        raise ValueError(f"rates must lie in [0, 1], got {crossover_rate}, {mutation_rate}")
    if crossover_rate + mutation_rate > 1.0:
        # The old defaults were 0.6 and 0.45. Summing to 1.05, the `else` branch that
        # produces random immigrants was **unreachable** — the search advertised a fresh
        # blood rate it never applied, except in the one adaptive path where mutation was
        # scaled to 0.75x and 6.2% leaked through. Rates are a distribution now, and one
        # that does not sum to at most one is a configuration error rather than a
        # silently truncated draw.
        raise ValueError(
            f"crossover_rate + mutation_rate must not exceed 1, got "
            f"{crossover_rate} + {mutation_rate} = {crossover_rate + mutation_rate}; "
            "the remainder is the random-immigrant share"
        )
    if not 0.0 < elite_fraction <= 0.5:
        raise ValueError(f"elite_fraction must lie in (0, 0.5], got {elite_fraction}")
    if grammar not in GRAMMARS:
        raise ValueError(f"unknown grammar {grammar!r}; known: {sorted(GRAMMARS)}")
    build_alpha, build_population = GRAMMARS[grammar]

    starting = seeded[:population_size]
    if len(starting) < population_size:
        starting += [e for e in build_population(rng, population_size - len(starting), max_depth)]
    population = score_batch(starting)
    setup_seconds = batch["seconds"]
    hall: dict[str, Individual] = {}
    for individual in score_batch(list(initial_hall or [])):
        if individual.fitness.viable:
            remember(hall, individual)
    rows = list(initial_history or [])
    stopped_because = "generations"
    best_so_far = initial_best_so_far
    stagnant_for = initial_stagnant_for
    generation = start_generation - 1

    for generation in range(start_generation, generations):
        generation_started = perf_counter()
        population.sort(key=lambda ind: ind.value, reverse=True)
        for ind in population[:keep_best]:
            if ind.fitness.viable:
                remember(hall, ind)

        if memory_is_critical(memory_floor):
            stopped_because = "memory"
            if verbose:
                print(
                    f"  stopping: free memory below {memory_floor / 1e9:.1f} GB",
                    flush=True,
                )
            break

        viable = [ind for ind in population if ind.fitness.viable]
        diversity = population_diversity(population)
        shapes = skeleton_diversity(population)
        # Mutate harder when the population starts converging on one idea and back off
        # when it is already spread out. Cheaper than a full restart, which throws away
        # a working population that may still have unexplored branches in it.
        # Adaptation moves mutation *within* the budget the immigrant share leaves, so
        # the three branches keep summing to at most one. Clamping to 1 - crossover_rate
        # instead, as this used to, silently ate the immigrant share whenever diversity
        # was low — exactly when fresh blood is most wanted.
        immigrant_floor = 1.0 - crossover_rate - mutation_rate
        effective_mutation = mutation_rate
        if np.isfinite(diversity):
            if diversity < LOW_DIVERSITY:
                effective_mutation = min(
                    1.0 - crossover_rate - immigrant_floor, mutation_rate * 1.5
                )
            elif diversity > HIGH_DIVERSITY:
                effective_mutation = mutation_rate * 0.75
        rows.append(
            {
                "generation": generation,
                "best": population[0].value,
                "median": float(np.median([i.value for i in viable])) if viable else np.nan,
                "viable": len(viable),
                "diversity": diversity,
                "skeletons": shapes,
                "distinct_tried": cache.trials,
            }
        )

        if population[0].value > best_so_far + 1e-9:
            best_so_far = population[0].value
            stagnant_for = 0
        else:
            stagnant_for += 1

        if patience is not None and stagnant_for >= patience:
            stopped_because = "stagnated"
        elif diversity < min_diversity:
            stopped_because = "collapsed"
        if stopped_because != "generations":
            if verbose:
                print(
                    f"  stopping: {stopped_because} "
                    f"(no gain for {stagnant_for} gens, diversity {diversity:.3f})",
                    flush=True,
                )
            break
        if verbose:
            print(
                f"gen {generation:3d}  best={population[0].value:+.4f}  "
                f"viable={len(viable):3d}/{len(population)}  tried={cache.trials}",
                flush=True,
            )

        selection = shared_fitness(population, crowding_penalty, prior=crowding_prior)
        # Elites must leave room for offspring. A default tuned for a large population
        # (40 of 2000) would otherwise consume a small one entirely, and a generation
        # made only of survivors evolves nothing.
        # A fraction, not an absolute count. `elite=16` meant 8% of a 200-population and
        # 0.8% of a 2,000 one, so selection pressure changed silently with population
        # size — and the absolute default was paired with a population the loop never
        # used. `elite` is still accepted as an explicit override for old callers.
        wanted = elite if elite is not None else max(1, round(population_size * elite_fraction))
        n_elite = max(1, min(wanted, population_size // 4))
        # crowding_penalty == 0 disables diversity pressure everywhere, elites included,
        # so the two cannot silently disagree about whether it is switched on.
        threshold = adaptive_similarity(population)
        elites = (
            diverse_top(population, n_elite, max_similarity=threshold)
            if crowding_penalty > 0
            else list(population[:n_elite])
        )
        offspring_exprs: list[Expr] = []
        while len(elites) + len(offspring_exprs) < population_size:
            draw = rng.random()
            if draw < crossover_rate:
                child = crossover(
                    tournament(population, rng, tournament_k, selection).expr,
                    tournament(population, rng, tournament_k, selection).expr,
                    rng,
                )
            elif draw < crossover_rate + effective_mutation:
                child = mutate(tournament(population, rng, tournament_k, selection).expr, rng)
            else:
                child = build_alpha(rng, max_depth=max_depth)
            offspring_exprs.append(child)
        population = elites + score_batch(offspring_exprs)

        # The row for this generation was appended above, before the stopping checks;
        # fill in what it cost now that the work is done. A generation that broke out
        # early keeps a row with no timing on it, which is the truthful record: it never
        # bred, so it has no cost to report. Writing zero there would make the median
        # seconds-per-generation quietly wrong in the direction of optimism.
        finished = perf_counter() - generation_started
        rows[-1].update(
            {
                "seconds": finished,
                "score_seconds": batch["seconds"],
                "breed_seconds": max(finished - batch["seconds"], 0.0),
                "scored": int(batch["scored"]),
                "cached": int(batch["cached"]),
                "efficiency": batch["efficiency"],
            }
        )
        if verbose:
            rate = batch["scored"] / batch["seconds"] if batch["seconds"] > 0 else nan
            efficiency = (
                f"  eff {batch['efficiency']:.2f}" if np.isfinite(batch["efficiency"]) else ""
            )
            print(
                f"          {finished:6.1f}s  ({batch['seconds']:.1f}s scoring, "
                f"{int(batch['scored'])} new, {rate:.1f}/s{efficiency})",
                flush=True,
            )

        if on_generation is not None:
            on_generation(
                generation,
                _result(
                    hall,
                    rows,
                    cache,
                    initial_trials=initial_trials,
                    rng_state=rng.bit_generator.state,
                    next_generation=generation + 1,
                    best_so_far=best_so_far,
                    stagnant_for=stagnant_for,
                    setup_seconds=setup_seconds,
                ),
                [individual.expr for individual in population],
            )

    population.sort(key=lambda ind: ind.value, reverse=True)
    for ind in population[:keep_best]:
        if ind.fitness.viable:
            remember(hall, ind)

    return _result(
        hall,
        rows,
        cache,
        stopped_because,
        generation + 1,
        initial_trials=initial_trials,
        rng_state=rng.bit_generator.state,
        next_generation=generation + 1,
        best_so_far=best_so_far,
        stagnant_for=stagnant_for,
        setup_seconds=setup_seconds,
    )


def _result(
    hall: dict[str, Individual],
    rows: list[dict[str, Any]],
    cache: FitnessCache,
    stopped_because: str = "generations",
    generations_run: int = 0,
    *,
    initial_trials: int = 0,
    rng_state: Mapping[str, Any] | None = None,
    next_generation: int = 0,
    best_so_far: float = float("-inf"),
    stagnant_for: int = 0,
    setup_seconds: float = 0.0,
) -> EvolutionResult:
    return EvolutionResult(
        best=sorted(hall.values(), key=lambda ind: ind.value, reverse=True),
        history=pd.DataFrame(rows).set_index("generation") if rows else pd.DataFrame(),
        trials=cache.trials - initial_trials,
        cache_hits=cache.hits,
        stopped_because=stopped_because,
        generations_run=generations_run,
        cache=cache.snapshot(),
        cache_size=cache.trials,
        rng_state=rng_state,
        next_generation=next_generation,
        best_so_far=best_so_far,
        stagnant_for=stagnant_for,
        setup_seconds=setup_seconds,
    )
