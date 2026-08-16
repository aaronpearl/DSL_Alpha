"""W15 — measure one row of the scaling curve, on the hardware being paid for.

Every cost figure in `docs/BLUEPRINT_REVIEW_AND_BUILD_PLAN.md` descends from a
per-candidate scoring time and an assumed parallel efficiency, and until this ran neither
had been observed on a rented machine. This produces both.

**Why this is a module and not a heredoc.** It used to live inside `benchmark.sh` as an
inline `python - <<'PY'` block, where nothing could import it — so nothing tested it, and
it did not work. It constructed `ParallelEvaluator(context, forward_returns, ...)` when
the constructor takes a *snapshot path*, and passed the evaluator itself where
`random_search` expects a callable returning a list. Both were fatal, both were invisible,
and the script's only user would have been someone paying by the hour to discover them.
Code that cannot be imported cannot be tested, and code that is not tested rots.

**Why random search rather than the genetic loop.** Every worker count must score
*identical* work. The GA's cache hits, early stopping and convergence all vary with
timing, so the same nominal budget would mean different work at different widths, and the
comparison would measure the search rather than the machine.

**Why the budget scales with worker count.** A fixed corpus makes the narrow rows
enormous: at the measured 2.3 s per candidate, 10,000 candidates at one worker is over six
hours, so the old sweep could not have finished inside the hour its own header promised.
Budgeting `workers x BUDGET_PER_WORKER` makes every row cost about the same wall time —
`BUDGET_PER_WORKER x t_c` seconds regardless of width — and `$/10k candidates` normalises
by trials, so rows stay directly comparable.
"""

from __future__ import annotations

import argparse
import resource
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from backtesting.returns import forward_returns
from data.panels_io import latest_snapshot, load_context
from dsl import Expr, canonical, parse
from search import random_search, split_context
from search.fitness import Fitness
from search.parallel import ParallelEvaluator

#: Distinct candidates per worker. Row wall time is `BUDGET_PER_WORKER x t_c` at every
#: width, so a seven-row sweep at 200 costs roughly 200 x t_c x 7.
DEFAULT_BUDGET_PER_WORKER = 200


@dataclass
class PoolScorer:
    """Adapts `ParallelEvaluator` to the callable `random_search` expects.

    Two protocols meet here and they do not match. `random_search` calls
    `evaluator(batch)` and wants a list of `Fitness` **in batch order**;
    `ParallelEvaluator.score` is a *method* returning a **dict keyed by canonical text**,
    and the instance is not callable at all. The original benchmark passed the evaluator
    straight through, which could never have worked.

    One named adapter is harder to get wrong than the same assumption repeated at each
    call site — and it is the natural place to accumulate the cost of scoring, which is
    what the efficiency number is computed from.
    """

    evaluator: ParallelEvaluator
    #: Summed across batches, not just the last one: `last_seconds` resets per call, and a
    #: search large enough to matter runs several batches.
    worker_seconds: float = field(default=0.0)
    wall_seconds: float = field(default=0.0)

    def __call__(self, batch: list[Expr]) -> list[Fitness]:
        started = perf_counter()
        scored = self.evaluator.score(batch)
        self.wall_seconds += perf_counter() - started
        self.worker_seconds += sum(self.evaluator.last_seconds)
        return [scored[canonical(expr)] for expr in batch]

    @property
    def efficiency(self) -> float:
        """Share of the pool that was busy: worker-seconds over available worker-seconds.

        One means every worker was occupied for the whole scoring window. This is the
        number the build plan assumes is 0.75 and has never measured, and it is what
        separates "this machine is too small" from "this generation is too small to fill
        the machine".
        """
        if self.wall_seconds <= 0:
            return float("nan")
        return self.worker_seconds / (self.wall_seconds * max(self.evaluator.processes, 1))


def peak_rss_bytes() -> int:
    """Peak resident memory of this process and its heaviest worker.

    `RUSAGE_CHILDREN` reports the maximum of any single child rather than the sum, so this
    understates a wide pool. It is still the honest figure available without adding a
    dependency, and the per-worker number is what the sizing rule needs anyway.
    """
    scale = 1 if sys.platform == "darwin" else 1024  # macOS reports bytes, Linux kibibytes
    return scale * (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    )


@dataclass(frozen=True)
class Row:
    """One point on the scaling curve."""

    workers: int
    trials: int
    seconds: float
    peak_bytes: int
    efficiency: float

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
        return "\t".join(
            (
                str(self.workers),
                str(self.trials),
                f"{self.seconds:.1f}",
                f"{self.per_second:.2f}",
                f"{self.peak_bytes / 1024**3:.1f}",
                f"{self.efficiency:.2f}" if np.isfinite(self.efficiency) else "-",
            )
        )


def measure(
    snapshot: Path,
    workers: int,
    budget: int,
    horizon: int = 5,
    seed: int = 0,
    train_fraction: float = 0.6,
    max_depth: int = 4,
) -> Row:
    """Score `budget` distinct candidates on `workers` processes and report the cost."""
    context = load_context(snapshot)
    # Split exactly as `search/parallel.py:_init_worker` does — one fraction, take the
    # first segment. Unpacking three segments here raised `ValueError` (one fraction
    # yields two), and getting it merely *working* is not enough: the parent's forward
    # returns and each worker's must be derived the same way or they score different
    # targets, which no assertion in the benchmark would catch.
    train, *_ = split_context(context, train_fraction, purge=horizon)
    fwd = forward_returns(train.panels["close"], horizon)

    with ParallelEvaluator(
        snapshot,
        horizon=horizon,
        train_fraction=train_fraction,
        processes=workers,
    ) as evaluator:
        scorer = PoolScorer(evaluator)
        # Start the pool before the clock. Each worker loads its own copy of the panel on
        # first use, and charging that to throughput would penalise wide pools for being
        # wide — 8 workers pay the load 8 times, 64 pay it 64 times — which inverts the
        # very comparison this script exists to make. Measured at W=1: 5.5 s/candidate
        # with start-up included against ~2.3 without.
        evaluator.score([parse("cs_rank(close)")] * workers)
        scorer.worker_seconds = scorer.wall_seconds = 0.0
        started = perf_counter()
        result = random_search(
            train,
            fwd,
            budget=budget,
            seed=seed,
            max_depth=max_depth,
            evaluator=scorer,
        )
        elapsed = perf_counter() - started

    return Row(
        workers=workers,
        trials=result.trials,
        seconds=elapsed,
        peak_bytes=peak_rss_bytes(),
        efficiency=scorer.efficiency,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m deploy.benchmark",
        description="One row of the scaling curve: throughput, memory and pool efficiency.",
    )
    parser.add_argument("--workers", type=int, required=True, help="pool width for this row")
    parser.add_argument(
        "--budget-per-worker",
        type=int,
        default=DEFAULT_BUDGET_PER_WORKER,
        help="distinct candidates per worker; row wall time is this times the per-candidate cost",
    )
    parser.add_argument("--snapshot", type=Path, default=None, help="defaults to the latest")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rate", type=float, default=None, help="dollars per hour, to price 10k candidates"
    )
    args = parser.parse_args(argv)

    snapshot = args.snapshot or latest_snapshot()
    row = measure(
        snapshot,
        workers=args.workers,
        budget=args.workers * args.budget_per_worker,
        horizon=args.horizon,
        seed=args.seed,
    )
    line = row.tsv()
    if args.rate is not None:
        line += f"\t{row.cost_per_10k(args.rate):.4f}"
    print(line)


if __name__ == "__main__":
    main()
