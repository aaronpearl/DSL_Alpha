"""A progress bar for work that takes long enough to wonder about.

Deliberately dependency-free and deliberately two-mode. On a terminal it redraws one
line in place; when output is redirected it prints a line every few percent instead.
A carriage-return bar written to a log file produces one enormous unreadable line, which
is the usual way progress reporting makes an overnight run harder to debug rather than
easier.
"""

from __future__ import annotations

import sys
import time
from typing import TextIO


def _duration(seconds: float) -> str:
    """Elapsed time, truncated rather than rounded.

    Rounding would show 1h01m40s as "1h02m", which reads as more time having passed
    than actually has.
    """
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class Progress:
    """Report how far through a known quantity of work we are.

    `every` controls the non-terminal cadence, as a fraction of the total, so a piped
    run produces a readable handful of lines rather than one per item.
    """

    def __init__(
        self,
        total: int,
        label: str = "",
        stream: TextIO | None = None,
        width: int = 30,
        every: float = 0.05,
    ) -> None:
        self.total = max(int(total), 0)
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.width = width
        self.every = every
        self.started = time.time()
        self._last_emitted = -1.0
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())

    def update(self, done: int, suffix: str = "") -> None:
        if self.total <= 0:
            return
        fraction = min(max(done / self.total, 0.0), 1.0)
        if not self.interactive and fraction < 1.0 and fraction - self._last_emitted < self.every:
            return
        self._last_emitted = fraction

        elapsed = time.time() - self.started
        # Remaining time is only meaningful once something has actually finished.
        eta = f"  eta {_duration(elapsed / fraction - elapsed)}" if fraction > 0.02 else ""
        filled = int(self.width * fraction)
        bar = "█" * filled + "·" * (self.width - filled)
        line = (
            f"{self.label} [{bar}] {fraction * 100:5.1f}%  "
            f"{done}/{self.total}{'  ' + suffix if suffix else ''}"
            f"  {_duration(elapsed)}{eta}"
        )

        if self.interactive:
            self.stream.write("\r" + line + "\033[K")
        else:
            self.stream.write(line + "\n")
        self.stream.flush()

    def close(self, suffix: str = "") -> None:
        if self.total <= 0:
            return
        self.update(self.total, suffix)
        if self.interactive:
            self.stream.write("\n")
        self.stream.flush()

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
