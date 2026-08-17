"""W15 — measure one row of the scaling curve, on the hardware being paid for.

Every cost figure in `docs/BLUEPRINT.md` descends from a per-candidate scoring time and an
assumed parallel efficiency, and until this ran neither had been observed on a rented
machine. This produces both.

**Why this is a module and not a heredoc.** It used to live inside `benchmark.sh` as an
inline `python - <<'PY'` block, where nothing could import it — so nothing tested it, and
it did not work. It constructed `ParallelEvaluator(context, forward_returns, ...)` when
the constructor takes a *snapshot path*, and passed the evaluator itself where a callable
returning a list was expected. Both were fatal, both were invisible, and the script's only
user would have been someone paying by the hour to discover them.

**Two modes, because one figure cannot answer both questions.**

`fixed` scores an identical, hash-verified corpus at every worker count. This is the only
way to read a scaling curve: the rows differ solely in width, so a change in wall time is
a property of the machine. The earlier design budgeted `workers x per_worker`, which made
larger widths score *nested* corpora — statistically defensible, since draws are i.i.d.,
but it cannot support the claim "these rows scored the same work", and that claim is what
a speedup number rests on.

`capacity` scores as much as the width can chew in roughly constant wall time, answering
"what does an hour of this machine buy" without asserting corpus identity.

**Factor-matched by default.** Production scores the residual of the risk factors; a
benchmark scoring raw IC measures a cheaper computation than the campaign it is sizing.
`--raw-ic` opts out explicitly, because a silently different objective is how a cost model
comes to be confidently wrong.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from data.panels_io import latest_snapshot, load_context
from deploy.memory import MemoryReport, MemorySampler
from dsl import Expr, canonical, parse
from search import split_context
from search.evolve import GRAMMARS
from search.fitness import Fitness
from search.parallel import ParallelEvaluator

#: Corpus size for `fixed` mode. Large enough that a wide pool has work to spread and the
#: straggler tail averages out; small enough that the one-worker row finishes.
DEFAULT_CORPUS = 200
#: Distinct candidates per worker in `capacity` mode. Row wall time is roughly
#: `BUDGET_PER_WORKER x t_c` at every width.
DEFAULT_BUDGET_PER_WORKER = 200
#: Candidates handed to the pool at once, **as a multiple of the worker count**.
#:
#: This was a fixed 64, which combined with the evaluator's chunking to cap concurrency:
#: 64 candidates at four per chunk is 16 schedulable units, so a 32- or 64-worker row
#: measured mostly idle workers and reported it as poor scaling. A batch must be able to
#: reach every worker several times over or the row describes the benchmark, not the box.
BATCH_PER_WORKER = 16


def build_corpus(
    size: int, seed: int = 0, max_depth: int = 4, grammar: str = "productive"
) -> list[Expr]:
    """A deterministic, deduplicated corpus of canonical expressions.

    Deduplicated because the trial count must mean *unique* work: a corpus that repeats an
    expression would be scored once and cached, so the second occurrence would look
    instantaneous and inflate throughput.
    """
    build_alpha, _ = GRAMMARS[grammar]
    rng = np.random.default_rng(seed)
    seen: dict[str, Expr] = {}
    # Bounded, because a grammar and depth that cannot produce `size` distinct expressions
    # must stop rather than spin. A short corpus is honest; a hang is not.
    for _ in range(size * 50):
        if len(seen) >= size:
            break
        expr = build_alpha(rng, max_depth=max_depth)
        seen.setdefault(canonical(expr), expr)
    return list(seen.values())


def warm_up_size(workers: int) -> int:
    """How many tasks it takes to be sure every worker has loaded its panel.

    Not `workers`. The evaluator dispatches in chunks, so submitting exactly one task per
    worker leaves most of the pool untouched — the tasks collapse into a handful of chunks
    that a few workers take. Oversubscribing by the chunk factor makes cold start-up land
    outside the measured window where it belongs.
    """
    return max(1, workers * 4)


def corpus_hash(exprs: list[Expr]) -> str:
    """Content identity of a corpus, so two rows can *prove* they scored the same work.

    Order-independent: the pool returns results out of order and batches may be split
    differently at different widths, neither of which changes what was scored.
    """
    digest = hashlib.sha256()
    for text in sorted(canonical(e) for e in exprs):
        digest.update(text.encode())
        digest.update(b"\n")
    return digest.hexdigest()[:16]


@dataclass
class PoolScorer:
    """Adapts `ParallelEvaluator` to a callable returning fitnesses in batch order.

    Two protocols meet here and they do not match: callers want a list of `Fitness` **in
    batch order**, while `ParallelEvaluator.score` is a *method* returning a **dict keyed
    by canonical text**, and the instance is not callable at all. The original benchmark
    passed the evaluator straight through, which could never have worked.

    One named adapter is harder to get wrong than the same assumption repeated at each call
    site — and it is the natural place to accumulate the cost of scoring, which is what the
    efficiency number is computed from.
    """

    evaluator: ParallelEvaluator
    #: Summed across batches, not just the last: `last_seconds` resets per call.
    worker_seconds: float = field(default=0.0)
    wall_seconds: float = field(default=0.0)

    def __call__(self, batch: list[Expr]) -> list[Fitness]:
        started = perf_counter()
        scored = self.evaluator.score(batch)
        self.wall_seconds += perf_counter() - started
        self.worker_seconds += sum(self.evaluator.last_seconds)
        return [scored[canonical(expr)] for expr in batch]

    def reset(self) -> None:
        self.worker_seconds = self.wall_seconds = 0.0

    @property
    def efficiency(self) -> float:
        """Share of the pool that was busy: worker-seconds over available worker-seconds.

        One means every worker was occupied for the whole scoring window. This is the
        number the cost model assumes is 0.75 and had never measured, and it separates
        "this machine is too small" from "this batch is too small to fill the machine".
        """
        if self.wall_seconds <= 0:
            return float("nan")
        return self.worker_seconds / (self.wall_seconds * max(self.evaluator.processes, 1))


@dataclass(frozen=True)
class Row:
    """One point on the scaling curve."""

    workers: int
    trials: int
    seconds: float
    efficiency: float
    corpus: str = ""
    memory: MemoryReport = field(default_factory=MemoryReport)
    viable: int = 0
    objective: str = "factor-residual"

    @property
    def per_second(self) -> float:
        return self.trials / self.seconds if self.seconds > 0 else float("nan")

    @property
    def seconds_per_candidate(self) -> float:
        return self.seconds / self.trials if self.trials else float("nan")

    def cost_per_10k(self, rate: float) -> float:
        """Dollars per 10,000 unique candidates at `rate` an hour — the comparison unit.

        Wall time flatters the wider box by construction. This is the column that says
        whether the extra cores earned their price.
        """
        return (self.seconds_per_candidate * 10_000 / 3600) * rate

    def tsv(self) -> str:
        gib = 1024**3
        return "\t".join(
            (
                str(self.workers),
                str(self.trials),
                f"{self.seconds:.1f}",
                f"{self.per_second:.2f}",
                f"{self.memory.aggregate_peak / gib:.2f}" if self.memory.measured else "-",
                f"{self.memory.worker_peak / gib:.2f}" if self.memory.measured else "-",
                f"{self.efficiency:.2f}" if np.isfinite(self.efficiency) else "-",
                self.corpus or "-",
            )
        )


def factor_matrix(index: pd.DatetimeIndex) -> np.ndarray:
    """Risk factors aligned to the scored dates, as production supplies them.

    Fails rather than degrading: a benchmark that quietly scored raw IC because the factor
    cache was missing would report a cheaper computation than the campaign it is sizing,
    and nothing downstream would show the substitution.
    """
    from data.factors import align_factors, fetch_factors

    aligned = align_factors(fetch_factors(), index)
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).any():
        raise RuntimeError("factor data aligned to no usable rows; refresh the factor cache")
    return values


def measure(
    snapshot: Path,
    workers: int,
    corpus_size: int,
    horizon: int = 5,
    seed: int = 0,
    train_fraction: float = 0.6,
    max_depth: int = 4,
    factors: bool = True,
) -> Row:
    """Score a deterministic corpus on `workers` processes and report what it cost."""
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if corpus_size < 1:
        raise ValueError(f"corpus size must be at least 1, got {corpus_size}")

    context = load_context(snapshot)
    # Split exactly as `search/parallel.py:_init_worker` does — one fraction, take the
    # first segment. Unpacking three raised `ValueError` (one fraction yields two), and
    # merely working is not enough: the parent's forward returns and each worker's must be
    # derived the same way or they score different targets, which nothing here would catch.
    train, *_ = split_context(context, train_fraction, purge=horizon)
    forward_returns(train.panels["close"], horizon)

    fitness_kwargs: dict[str, object] = {}
    objective = "raw-ic"
    if factors:
        fitness_kwargs["factors"] = factor_matrix(train.index)
        objective = "factor-residual"

    corpus = build_corpus(corpus_size, seed=seed, max_depth=max_depth)

    with (
        ParallelEvaluator(
            snapshot,
            horizon=horizon,
            train_fraction=train_fraction,
            processes=workers,
            fitness_kwargs=fitness_kwargs,
        ) as evaluator,
        MemorySampler() as sampler,
    ):
        scorer = PoolScorer(evaluator)
        # Start the pool before the clock. Each worker loads its own panel copy on first
        # use, and charging that to throughput penalises wide pools for being wide — 8
        # workers pay it 8 times, 64 pay it 64 — inverting the comparison this exists to
        # make. Measured at W=1: 5.5 s/candidate with start-up, 2.95 without.
        #
        # Sized to actually reach every worker. Submitting exactly `workers` tasks was not
        # enough: under the evaluator's chunking those became `workers / 4` chunks, so
        # three quarters of the pool was still cold when the clock started and paid its
        # panel load inside the measured window.
        scorer([parse("cs_rank(close)")] * warm_up_size(workers))
        scorer.reset()

        started = perf_counter()
        viable = 0
        batch = max(1, BATCH_PER_WORKER * workers)
        for start in range(0, len(corpus), batch):
            for fitness in scorer(corpus[start : start + batch]):
                viable += bool(fitness.viable)
        elapsed = perf_counter() - started

    return Row(
        workers=workers,
        trials=len(corpus),
        seconds=elapsed,
        efficiency=scorer.efficiency,
        corpus=corpus_hash(corpus),
        memory=sampler.report,
        viable=viable,
        objective=objective,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m deploy.benchmark",
        description="One row of the scaling curve: throughput, memory and pool efficiency.",
    )
    parser.add_argument("--workers", type=int, required=True, help="pool width for this row")
    parser.add_argument(
        "--mode",
        choices=("fixed", "capacity"),
        default="fixed",
        help=(
            "fixed: identical hash-verified corpus at every width, for a scaling curve. "
            "capacity: corpus scales with width for roughly constant wall time, for "
            "candidates-per-hour."
        ),
    )
    parser.add_argument("--corpus", type=int, default=DEFAULT_CORPUS, help="fixed-mode size")
    parser.add_argument(
        "--budget-per-worker", type=int, default=DEFAULT_BUDGET_PER_WORKER, help="capacity mode"
    )
    parser.add_argument("--snapshot", type=Path, default=None, help="defaults to the latest")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--raw-ic",
        action="store_true",
        help="score raw IC instead of the factor residual production uses; a diagnostic",
    )
    parser.add_argument(
        "--rate", type=float, default=None, help="dollars per hour, to price 10k candidates"
    )
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.rate is not None and args.rate < 0:
        parser.error("--rate must not be negative")

    size = args.corpus if args.mode == "fixed" else args.workers * args.budget_per_worker
    row = measure(
        args.snapshot or latest_snapshot(),
        workers=args.workers,
        corpus_size=size,
        horizon=args.horizon,
        seed=args.seed,
        factors=not args.raw_ic,
    )
    line = row.tsv()
    if args.rate is not None:
        line += f"\t{row.cost_per_10k(args.rate):.4f}"
    print(line)
    print(f"# {row.memory.summary()}", file=sys.stderr)
    print(f"# objective {row.objective}, {row.viable}/{row.trials} viable", file=sys.stderr)


if __name__ == "__main__":
    main()
