"""B2 — what the pool actually occupies, sampled while it runs.

`resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` reports the peak of the **single heaviest
child**, not the sum. Added to the parent's peak it produces a number that is neither the
pool total nor a per-worker figure, and it is the number a 64-core machine would have been
sized on — where being wrong means either paying for cores that cannot be fed or watching
the box swap and die.

The two questions a sizing decision asks are different, and one figure cannot answer both:

- **aggregate peak** decides whether this configuration fits in this machine;
- **per-worker distribution** decides how many workers the next machine can hold.

Both need live sampling across the process tree, because peaks are transient — a tree
evaluation allocates intermediate panels that pandas does not return to the OS promptly,
so the moment that matters is rarely the moment anything thought to look.

Sampling is best-effort by construction. Workers are created and destroyed while the
sampler runs, so a process disappearing between enumeration and inspection is normal, not
an error; the sampler skips it and carries on. A measurement tool that can crash the
measurement is worse than no tool.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import psutil

#: How often to sample. Fast enough to catch a transient allocation peak, slow enough that
#: the sampler itself is not a meaningful share of the machine it is measuring.
DEFAULT_INTERVAL_SECONDS = 0.25


@dataclass
class MemoryReport:
    """What the process tree occupied, in bytes."""

    #: Highest total RSS across parent and all live workers, observed at one instant.
    #: This is the figure that decides whether a configuration fits.
    aggregate_peak: int = 0
    #: Highest RSS observed for the parent alone.
    parent_peak: int = 0
    #: Highest RSS observed for any single worker — the per-worker sizing input.
    worker_peak: int = 0
    #: Mean worker RSS at the instant of the aggregate peak, which is the honest
    #: multiplier for "how many of these fit", since workers are not identical.
    worker_mean_at_peak: float = 0.0
    workers_at_peak: int = 0
    samples: int = 0

    @property
    def measured(self) -> bool:
        return self.samples > 0

    def fits_in(self, total_bytes: int, headroom: float = 0.75) -> bool:
        """Whether this configuration fits with room to spare.

        The default leaves a quarter of the machine: the operating system, PostgreSQL and
        page cache all need somewhere to live, and a pool sized to the last byte swaps
        rather than degrading.
        """
        return self.measured and self.aggregate_peak <= total_bytes * headroom

    def summary(self) -> str:
        if not self.measured:
            return "memory: not sampled"
        gib = 1024**3
        return (
            f"memory: aggregate peak {self.aggregate_peak / gib:.2f} GiB "
            f"({self.workers_at_peak} workers), parent {self.parent_peak / gib:.2f} GiB, "
            f"worst worker {self.worker_peak / gib:.2f} GiB, "
            f"mean worker at peak {self.worker_mean_at_peak / gib:.2f} GiB, "
            f"{self.samples} samples"
        )


class MemorySampler:
    """Samples the process tree's resident memory on a background thread.

    Used as a context manager so the thread cannot outlive the measurement, which matters
    because a sampler still running during the next row would attribute one row's memory
    to another.
    """

    def __init__(self, interval: float = DEFAULT_INTERVAL_SECONDS) -> None:
        self.interval = interval
        self.report = MemoryReport()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process()

    def _sample_once(self) -> None:
        try:
            parent = self._process.memory_info().rss
        except psutil.Error:
            return

        worker_rss: list[int] = []
        for child in self._process.children(recursive=True):
            try:
                worker_rss.append(child.memory_info().rss)
            except psutil.Error:
                # The worker exited between enumeration and inspection. Expected during
                # pool teardown, and not a reason to lose the rest of the sample.
                continue

        total = parent + sum(worker_rss)
        report = self.report
        report.samples += 1
        report.parent_peak = max(report.parent_peak, parent)
        if worker_rss:
            report.worker_peak = max(report.worker_peak, max(worker_rss))
        if total > report.aggregate_peak:
            report.aggregate_peak = total
            report.workers_at_peak = len(worker_rss)
            report.worker_mean_at_peak = sum(worker_rss) / len(worker_rss) if worker_rss else 0.0

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample_once()

    def __enter__(self) -> MemorySampler:
        # One sample immediately, so a run shorter than the interval is still measured
        # rather than reported as unmeasured.
        self._sample_once()
        self._thread = threading.Thread(target=self._run, name="memory-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 4)
            self._thread = None
        self._sample_once()
