"""Evaluating candidates across processes.

Fitness evaluation is the whole cost of a search — **2.3 seconds per candidate** measured
on the `2026-08-15` panel, single core, raw IC; the factor-orthogonal default costs more
still — and it is embarrassingly parallel: every candidate is scored independently against
the same fixed data. On an 11-core machine that is close to an order of magnitude more
candidates per hour, which for a search is the difference between exploring a corner of
expression space and exploring the space.

The 1.3 s this docstring used to claim was measured on the six-feature panel. The feature
set is now thirty, so every cost estimate derived from the old figure understates by
roughly 1.8x. `score` therefore reports what each candidate actually cost rather than
leaving the number to be assumed again.

Expressions cross the process boundary as canonical text rather than as objects. The
text is the alpha's identity anyway, it pickles trivially, and re-parsing it in the
worker is free next to the evaluation. Each worker loads the pinned panel snapshot once
at start-up, so the panel is never sent over the wire.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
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

#: Each worker needs several contexts' worth of memory. Evaluating a tree allocates an
#: intermediate panel per node, factor-residual scoring adds a daily forward panel and the
#: regression arrays, and pandas does not return that memory to the OS promptly.
#:
#: This was 1.8 and described as "conservative". It is not: `deploy/memory.py` sampled a
#: **3.52 GiB worst worker against a 0.54 GiB context** — a factor near 6.5. The old value
#: was wrong in the dangerous direction, and it showed: a campaign limited to 3 GiB sized
#: one worker, projected 1.6 GiB, and was `OOMKilled` anyway.
#:
#: 6.5 is what has been measured here, not a universal constant — it moves with feature
#: count, panel length and objective. `deploy/benchmark.py` now reports aggregate and
#: per-worker peaks directly, so **size a new machine from a measured row rather than from
#: this number**. It exists so an unmeasured default fails safe rather than fatally.
TRANSIENT_FACTOR = 6.5


class WorkerLost(RuntimeError):
    """A scoring worker died mid-batch.

    Raised rather than waited on. `multiprocessing.Pool`, which this used, does not notice
    a worker that disappears: measured here, the kernel OOM killer took one worker and the
    campaign sat at **0.00% CPU for five minutes** with the container still reporting
    `running: true` and the last log line looking perfectly healthy. The cgroup's own
    counters said `oom_kill 1`; nothing in the application did.

    That is worse than a crash. A crash is visible and the checkpoint resumes from it; a
    hang bills for a rented machine that is producing nothing, and the telemetry a campaign
    writes shows no error at all. `ProcessPoolExecutor` raises `BrokenProcessPool` in that
    situation, which is why the pool underneath is now one.
    """


def total_memory_bytes() -> int | None:
    """Physical RAM, or None where the platform will not say."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def cgroup_available_bytes() -> int | None:
    """Memory this container may still use, or None when it is not limited.

    `/proc/meminfo` inside a container reports the **host's** memory, not the container's
    limit. A pool sized from it on a 256 GB machine inside a 4 GB container asks for
    sixty times what it may have and is killed by the kernel — with no Python traceback,
    because the process is not asked, it is shot. Measured here as exactly that: the
    campaign read 7.6 GB "available" from an 8 GB VM it shared with PostgreSQL, sized
    three workers, and the container came back `OOMKilled: true` with the log simply
    stopping mid-line.

    Reads cgroup v2 first, then v1. `max` means unlimited, in which case the host figure
    is the right one to use after all.
    """
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            with open(limit_path) as handle:
                raw = handle.read().strip()
            if raw == "max":
                return None
            limit = int(raw)
            # cgroup v1 reports a sentinel near 2^63 rather than a word when unlimited.
            if limit >= 1 << 62:
                return None
            with open(usage_path) as handle:
                used = int(handle.read().strip())
        except (OSError, ValueError):
            continue
        return max(limit - used, 0)
    return None


def available_memory_bytes() -> int | None:
    """Memory that is actually free right now, not the size of the machine.

    Budgeting against total RAM is what made an earlier attempt at this useless: the
    machine had 19 GB and 9 GB free, and a pool sized against 19 GB swapped the moment
    it started. Reads the cgroup limit first — inside a container that is the only figure
    that binds — then `MemAvailable` on Linux and `vm_stat` on macOS; falls back to
    total, which is better than nothing but is why the caller should still be able to
    override.
    """
    limited = cgroup_available_bytes()
    if limited is not None:
        return limited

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


def context_bytes(ctx: Context) -> int:
    """Roughly how much memory one loaded context occupies.

    Measured rather than assumed, because it grew fivefold when the feature set did.

    Lives here rather than in `research/runner.py`, where it was, because it is the input
    to the sizing functions below and `deploy/benchmark.py` needs it too — importing the
    whole campaign runner to reach a one-line sum would drag the orchestration layer into
    a measurement tool.
    """
    return int(sum(panel.memory_usage(deep=True).sum() for panel in ctx.panels.values()))


#: Environment variable carrying a **measured** per-worker peak, in GiB.
#:
#: `TRANSIENT_FACTOR` is a projection, and it does not travel. Measured on this laptop it
#: is 5.8; the same panel in a Linux container plateaued at 11.1, and a campaign given a
#: 10 GiB ceiling projected "1 worker x 0.58 GB + parent = ~4.4 GB" and was `OOMKilled`
#: anyway. A projection wrong by 2.3x is not a safety margin.
#:
#: `deploy/benchmark.sh` reports `workerGiB` per row. Setting this from the winning row is
#: how a campaign gets sized by measurement on the machine it runs on instead of by a
#: constant measured somewhere else.
WORKER_BYTES_VAR = "DSL_ALPHA_WORKER_GIB"


def measured_worker_bytes() -> int | None:
    """A per-worker peak measured on this machine, if one has been supplied.

    Unset means fall back to the projection — the constant is a default that fails safe,
    not a claim about this hardware. An unparseable value is ignored rather than fatal:
    losing a campaign to a typo in an optional tuning variable would be a worse failure
    than the one this prevents.
    """
    raw = os.environ.get(WORKER_BYTES_VAR, "").strip()
    if not raw:
        return None
    try:
        gib = float(raw)
    except ValueError:
        return None
    return int(gib * 1024**3) if gib > 0 else None


def worker_bytes(context_bytes: int) -> int:
    """What one worker is expected to occupy: measured if known, projected otherwise."""
    return measured_worker_bytes() or int(context_bytes * TRANSIENT_FACTOR)


def projected_bytes(context_bytes: int, processes: int) -> int:
    """What the whole pool is expected to occupy, parent included.

    One definition, because two copies of this arithmetic is how a log line comes to
    describe a number the run is not using. `memory_plan` prints it and `research.runner`
    compares it against the budget before starting the pool.
    """
    return context_bytes + processes * worker_bytes(context_bytes)


def affordable_processes(context_bytes: int | None = None) -> int | None:
    """How many workers memory alone allows, ignoring the core count.

    Split out of `default_processes` because the two callers want different things and
    silently taking the minimum served only one of them. A campaign must not exceed either
    limit, so it takes the minimum. A *benchmark* deliberately probes past the core count —
    that is a legitimate measurement of a machine — but probing past RAM is not a
    measurement, it is an `OOMKilled` with no traceback and a rented hour already spent.

    Returns None when the machine will not say what it has, which is not the same as zero:
    the caller must decide whether to proceed unguarded rather than be told "none fit".
    """
    available = available_memory_bytes()
    if not context_bytes or not available:
        return None
    # The parent holds a context too, and it is already resident.
    spare = available * MEMORY_BUDGET - context_bytes
    return max(1, int(spare // worker_bytes(context_bytes)))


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
    affordable = affordable_processes(context_bytes)
    if affordable is None:
        return cores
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
    """One line describing what the run intends to occupy, for printing before it does.

    Reports the same per-worker figure the pool was *sized* from, and says which it is.
    Printing the projection while sizing from a measurement — or the reverse — produces a
    log line that reassures the reader about a number the run is not using, which is how a
    campaign came to print "~4.4 GB of 9.2 GB free" moments before being `OOMKilled`.
    """
    available = available_memory_bytes() or 0
    measured = measured_worker_bytes()
    per_worker = worker_bytes(context_bytes)
    basis = (
        f"{per_worker / 1e9:.2f} GB measured"
        if measured
        else f"{TRANSIENT_FACTOR:.1f}x transients projected"
    )
    projected = projected_bytes(context_bytes, processes)
    return (
        f"{processes} workers x {context_bytes / 1e9:.2f} GB context "
        f"({basis}) + parent "
        f"= ~{projected / 1e9:.1f} GB of {available / 1e9:.1f} GB free"
    )


def _init_worker(
    snapshot: str, horizon: int, train_fraction: float, kwargs: dict[str, Any]
) -> None:
    """Load the panel once per worker, then slice it to the training segment."""
    global _CONTEXT, _FORWARD, _KWARGS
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


def _score_one(text: str) -> tuple[str, Fitness, float]:
    """Score one candidate, and report what it cost.

    The third element is the seconds spent inside the worker. It is the only way to
    separate "this machine is slow" from "the pool was idle waiting for one straggler",
    and that distinction is what decides whether more cores would help. A failed
    candidate is timed too — a rejection that takes four seconds still occupies a worker
    for four seconds.
    """
    started = time.perf_counter()
    try:
        if _CONTEXT is None or _FORWARD is None:
            raise RuntimeError("parallel worker was not initialized")
        kwargs: dict[str, Any] = dict(_KWARGS)
        if _DAILY_FORWARD is not None:
            kwargs["daily_fwd"] = _DAILY_FORWARD
        fitness = evaluate_fitness(parse(text), _CONTEXT, _FORWARD, **kwargs)
    except Exception as exc:  # noqa: BLE001 - one bad candidate must not kill the pool
        fitness = Fitness(value=float("-inf"), rejected=type(exc).__name__)
    return text, fitness, time.perf_counter() - started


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
        self._pool: ProcessPoolExecutor | None = None
        #: Seconds each candidate of the most recent batch spent being scored. Read by
        #: the caller immediately after `score`; kept here rather than returned so the
        #: `dict[str, Fitness]` contract every existing caller relies on is unchanged.
        self.last_seconds: list[float] = []

    def __enter__(self) -> ParallelEvaluator:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        self._pool = ProcessPoolExecutor(
            max_workers=self.processes,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(self.snapshot), self.horizon, self.train_fraction, self.fitness_kwargs),
        )
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def score(self, expressions: Sequence[Expr]) -> dict[str, Fitness]:
        """Score a batch, returning fitness keyed by canonical form.

        Per-candidate cost lands in `last_seconds`, which `efficiency` below turns into
        the one number the pool cannot otherwise report: how much of the wall time the
        workers were actually busy for.
        """
        self.last_seconds = []
        if not expressions:
            return {}
        texts = [canonical(e) for e in expressions]
        if self._pool is None:  # fall back to in-process, for tests and small runs
            results = [_score_one(t) for t in texts]
        else:
            try:
                results = list(
                    self._pool.map(_score_one, texts, chunksize=self.chunksize(len(texts)))
                )
            except BrokenProcessPool as broken:
                raise WorkerLost(
                    "a scoring worker died — almost always the kernel OOM killer taking it, "
                    "since each worker holds its own copy of the panel. Lower the pool width "
                    "or raise the memory limit; `deploy/benchmark.sh` reports the per-worker "
                    "peak this machine actually needs."
                ) from broken
        self.last_seconds = [seconds for _, _, seconds in results]
        return {text: fitness for text, fitness, _ in results}

    def chunksize(self, n: int) -> int:
        """Tasks per dispatch, sized so the pool can actually be filled.

        This was a hard-coded 4, which silently capped concurrency: a batch of `n`
        candidates yields `n / 4` schedulable chunks, so a 64-candidate batch could occupy
        **at most 16 workers** no matter how many the pool had. A 64-worker scaling row
        measured under that rule reports the batching rule, not the machine — and reports
        it as poor efficiency, which reads exactly like "this workload does not scale".

        Aiming for roughly four chunks per worker keeps dispatch overhead negligible
        against a candidate costing seconds, while leaving enough chunks for the scheduler
        to even out a slow one. Never zero, and never so large that a chunk cannot be
        handed to every worker.
        """
        workers = max(self.processes, 1)
        return max(1, min(n // (4 * workers) or 1, max(1, n // workers)))

    def efficiency(self, wall_seconds: float) -> float:
        """Share of the pool's capacity the last batch actually used.

        `sum(worker seconds) / (wall seconds x workers)`. One means every worker was busy
        for the whole batch; 0.3 means two thirds of the machine was idle, which on a
        rented 192-core box is the difference between a bargain and a waste. The usual
        cause is a batch too small to fill the pool — a population of 400 spread over 192
        workers gives each of them two candidates, so the slowest single candidate paces
        the entire generation.

        The build plan assumes 0.75. This is where that assumption gets checked.
        """
        if wall_seconds <= 0 or not self.last_seconds:
            return float("nan")
        return sum(self.last_seconds) / (wall_seconds * max(self.processes, 1))
