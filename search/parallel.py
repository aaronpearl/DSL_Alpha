"""Evaluating candidates across processes.

Fitness evaluation is the whole cost of a search — roughly 1.3 seconds per candidate
against the real panel — and it is embarrassingly parallel: every candidate is scored
independently against the same fixed data. On an 11-core machine that is close to an
order of magnitude more candidates per hour, which for a search is the difference
between exploring a corner of expression space and exploring the space.

Expressions cross the process boundary as canonical text rather than as objects. The
text is the alpha's identity anyway, it pickles trivially, and re-parsing it in the
worker is free next to the evaluation. Each worker loads the pinned panel snapshot once
at start-up, so the panel is never sent over the wire.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any

import pandas as pd

from dsl import Context, Expr, canonical, parse

from .fitness import Fitness, evaluate_fitness

#: Per-worker state, populated once by the initializer.
_CONTEXT: Context | None = None
_FORWARD: pd.DataFrame | None = None
_KWARGS: dict[str, Any] = {}
_DAILY_FORWARD: pd.DataFrame | None = None


#: Share of *currently free* memory the pool may take. Not a share of total: the machine
#: this runs on has other things open, and the number that matters is what is actually
#: spare right now.
MEMORY_BUDGET = 0.60

#: Each worker needs more than one context. Evaluating a tree allocates an intermediate
#: panel per node, and pandas does not return that memory to the OS promptly. Measured
#: against steady-state RSS this multiplier is conservative.
TRANSIENT_FACTOR = 1.8


def total_memory_bytes() -> int | None:
    """Physical RAM, or None where the platform will not say."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def available_memory_bytes() -> int | None:
    """Memory that is actually free right now, not the size of the machine.

    Budgeting against total RAM is what made an earlier attempt at this useless: the
    machine had 19 GB and 9 GB free, and a pool sized against 19 GB swapped the moment
    it started. Reads `MemAvailable` on Linux and `vm_stat` on macOS; falls back to
    total, which is better than nothing but is why the caller should still be able to
    override.
    """
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass

    try:
        import subprocess

        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(out.split("page size of")[1].split("bytes")[0].strip())
        free = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative"):
            for line in out.splitlines():
                if line.startswith(label):
                    free += int(line.split(":")[1].strip().rstrip("."))
        return free * page
    except Exception:  # noqa: BLE001 - any failure falls through to total
        return total_memory_bytes()


def default_processes(context_bytes: int | None = None) -> int:
    """How many workers to run, given that each holds its own copy of the panel.

    Every worker loads the full context — that is the point, since pickling panels per
    task would cost more than it saves — so the pool's memory is roughly
    (workers x context x transients), *on top of* the parent's own copy.

    Sizing by core count alone was safe when the DSL had six features and a context was
    ~225 MB. At thirty features it is not, and getting this wrong does not degrade
    performance gracefully: the machine swaps and then dies.
    """
    cores = max(1, (os.cpu_count() or 2) - 1)
    available = available_memory_bytes()
    if not context_bytes or not available:
        return cores

    # The parent holds a context too, and it is already resident.
    spare = available * MEMORY_BUDGET - context_bytes
    affordable = int(spare // (context_bytes * TRANSIENT_FACTOR))
    return max(1, min(cores, affordable))


#: Free memory below which a run stops rather than continuing into swap. Chosen so the
#: machine stays usable: this is what is left for the OS and everything else open.
MEMORY_FLOOR = 1_500_000_000


def memory_is_critical(floor: int = MEMORY_FLOOR) -> bool:
    """Whether free memory has fallen far enough that continuing risks the machine.

    Sizing the pool at start-up is not enough on a machine somebody is using: they open
    a browser, free memory halves, and a run that was comfortable becomes fatal. This is
    checked between generations, which is frequent enough to react and rare enough to
    cost nothing.
    """
    available = available_memory_bytes()
    return available is not None and available < floor


def memory_plan(context_bytes: int, processes: int) -> str:
    """One line describing what the run intends to occupy, for printing before it does."""
    available = available_memory_bytes() or 0
    projected = context_bytes * (1 + processes * TRANSIENT_FACTOR)
    return (
        f"{processes} workers x {context_bytes / 1e9:.2f} GB "
        f"(+{TRANSIENT_FACTOR:.1f}x transients) + parent "
        f"= ~{projected / 1e9:.1f} GB of {available / 1e9:.1f} GB free"
    )


def _init_worker(
    snapshot: str, horizon: int, train_fraction: float, kwargs: dict[str, Any]
) -> None:
    """Load the panel once per worker, then slice it to the training segment."""
    global _CONTEXT, _FORWARD, _KWARGS
    import warnings

    warnings.filterwarnings("ignore")
    from backtesting.returns import forward_returns
    from data.panels_io import load_context

    from .evolve import split_context

    global _DAILY_FORWARD

    full = load_context(Path(snapshot))
    _CONTEXT = split_context(full, train_fraction, purge=horizon)[0]
    _FORWARD = forward_returns(_CONTEXT.panels["close"], horizon)
    _KWARGS = kwargs
    # The one-day forward panel is needed to build each alpha's return stream for the
    # factor regression. Recomputing it per worker is far cheaper than pickling a panel
    # of this size to every one of them at start-up.
    if kwargs.get("factors") is not None:
        _DAILY_FORWARD = forward_returns(_CONTEXT.panels["close"], 1)


def _score_one(text: str) -> tuple[str, Fitness]:
    try:
        if _CONTEXT is None or _FORWARD is None:
            raise RuntimeError("parallel worker was not initialized")
        kwargs: dict[str, Any] = dict(_KWARGS)
        if _DAILY_FORWARD is not None:
            kwargs["daily_fwd"] = _DAILY_FORWARD
        return text, evaluate_fitness(parse(text), _CONTEXT, _FORWARD, **kwargs)
    except Exception as exc:  # noqa: BLE001 - one bad candidate must not kill the pool
        return text, Fitness(value=float("-inf"), rejected=type(exc).__name__)


class ParallelEvaluator:
    """Scores batches of expressions across a process pool.

    Used as a context manager so the pool is always torn down; a leaked pool of workers
    each holding a copy of the panel is a large amount of memory to lose.

    The pool is spawned, which is the default on macOS, so **any script that constructs
    one must guard its entry point with `if __name__ == "__main__":`**. Without it each
    worker re-imports the calling module, constructs another pool, and the process tree
    grows until the machine gives up. `research.runner` guards its own entry point.
    """

    def __init__(
        self,
        snapshot: Path,
        horizon: int = 5,
        train_fraction: float = 0.6,
        processes: int | None = None,
        context_bytes: int | None = None,
        fitness_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.snapshot = Path(snapshot)
        self.horizon = horizon
        self.train_fraction = train_fraction
        self.processes = processes or default_processes(context_bytes)
        self.fitness_kwargs = fitness_kwargs or {}
        self._pool: Pool | None = None

    def __enter__(self) -> ParallelEvaluator:
        import multiprocessing as mp

        self._pool = mp.get_context("spawn").Pool(
            processes=self.processes,
            initializer=_init_worker,
            initargs=(str(self.snapshot), self.horizon, self.train_fraction, self.fitness_kwargs),
        )
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def score(self, expressions: Sequence[Expr]) -> dict[str, Fitness]:
        """Score a batch, returning fitness keyed by canonical form."""
        if not expressions:
            return {}
        texts = [canonical(e) for e in expressions]
        if self._pool is None:  # fall back to in-process, for tests and small runs
            return dict(_score_one(t) for t in texts)
        # Chunking keeps the dispatch overhead well below the ~1.3s each task costs.
        return dict(self._pool.imap_unordered(_score_one, texts, chunksize=4))
