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
from pathlib import Path

from dsl import Expr, canonical, parse

from .fitness import Fitness, evaluate_fitness

#: Per-worker state, populated once by the initializer.
_CONTEXT = None
_FORWARD = None
_KWARGS: dict = {}
_DAILY_FORWARD = None


#: Share of physical memory the worker pool may occupy. Deliberately modest: the rest
#: has to hold the parent process, the operating system, and whatever the person running
#: this has open at the time. An overcommitted machine swaps, and swapping is far slower
#: than the cores it bought. Raise it with `--processes` if the machine is dedicated.
MEMORY_BUDGET = 0.35


def total_memory_bytes() -> int | None:
    """Physical RAM, or None where the platform will not say."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def default_processes(context_bytes: int | None = None) -> int:
    """How many workers to run, given that each holds its own copy of the panel.

    Every worker loads the full context — that is the point, since pickling panels per
    task would cost more than it saves — so the pool's memory is (workers x context).
    Sizing the pool by core count alone was safe when the DSL had six features and each
    context was ~225 MB. It has thirty now, the context is ~1.1 GB, and ten workers ask
    for 11 GB on a machine that may not have it. Thrashing an overcommitted machine is
    far slower than running fewer workers.
    """
    cores = max(1, (os.cpu_count() or 2) - 1)
    total = total_memory_bytes()
    if not context_bytes or not total:
        return cores
    affordable = int(total * MEMORY_BUDGET // context_bytes)
    return max(1, min(cores, affordable))


def _init_worker(snapshot: str, horizon: int, train_fraction: float, kwargs: dict) -> None:
    """Load the panel once per worker, then slice it to the training segment."""
    global _CONTEXT, _FORWARD, _KWARGS
    import warnings

    warnings.filterwarnings("ignore")
    from backtesting.returns import forward_returns
    from data.panels_io import load_context

    from .evolve import split_context

    global _DAILY_FORWARD

    full = load_context(Path(snapshot))
    _CONTEXT = split_context(full, train_fraction)[0]
    _FORWARD = forward_returns(_CONTEXT.panels["close"], horizon)
    _KWARGS = kwargs
    # The one-day forward panel is needed to build each alpha's return stream for the
    # factor regression. Recomputing it per worker is far cheaper than pickling a panel
    # of this size to every one of them at start-up.
    if kwargs.get("factors") is not None:
        _DAILY_FORWARD = forward_returns(_CONTEXT.panels["close"], 1)


def _score_one(text: str) -> tuple[str, Fitness]:
    try:
        extra = {"daily_fwd": _DAILY_FORWARD} if _DAILY_FORWARD is not None else {}
        return text, evaluate_fitness(parse(text), _CONTEXT, _FORWARD, **_KWARGS, **extra)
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
        fitness_kwargs: dict | None = None,
    ) -> None:
        self.snapshot = Path(snapshot)
        self.horizon = horizon
        self.train_fraction = train_fraction
        self.processes = processes or default_processes(context_bytes)
        self.fitness_kwargs = fitness_kwargs or {}
        self._pool = None

    def __enter__(self) -> ParallelEvaluator:
        import multiprocessing as mp

        self._pool = mp.get_context("spawn").Pool(
            processes=self.processes,
            initializer=_init_worker,
            initargs=(str(self.snapshot), self.horizon, self.train_fraction, self.fitness_kwargs),
        )
        return self

    def __exit__(self, *exc) -> None:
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
