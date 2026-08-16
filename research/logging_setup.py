"""Logging for a run that lasts hours.

`print` is right for a command that prints a table and exits — `library show` writing to
stdout is output, not logging, and routing it through a logger would make it worse.

It is wrong for the research loop. That runs for hours, unattended, and the questions
asked of its output afterwards are "when did it stop improving", "was that before or
after the memory warning", "what did cycle 6 do" — all of which want timestamps, levels
and a file. Progress on a terminal should still look like progress, so the console
handler stays bare and only the file handler carries the furniture.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from data.paths import CACHE_DIR

LOG_DIR = CACHE_DIR / "logs"

#: Console output keeps the shape a person reading a running search expects. The file
#: gets the detail that only matters when reading it back.
CONSOLE_FORMAT = "%(message)s"
FILE_FORMAT = "%(asctime)s  %(levelname)-7s  %(name)s  %(message)s"


def configure(
    name: str = "research", level: int = logging.INFO, to_file: bool = True
) -> Path | None:
    """Attach handlers to the root logger. Returns the log file path, if any.

    Idempotent: calling it twice does not double every line, which matters because the
    worker pool re-imports the entry point.
    """
    root = logging.getLogger()
    if any(getattr(h, "_dsl_alpha", False) for h in root.handlers):
        return getattr(root, "_dsl_alpha_path", None)

    root.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(CONSOLE_FORMAT))
    setattr(console, "_dsl_alpha", True)  # noqa: B010 -- marker on stdlib handler
    root.addHandler(console)

    path = None
    if to_file:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = LOG_DIR / f"{name}.log"
        handler = logging.FileHandler(path)
        handler.setFormatter(logging.Formatter(FILE_FORMAT))
        setattr(handler, "_dsl_alpha", True)  # noqa: B010 -- marker on stdlib handler
        root.addHandler(handler)

    setattr(root, "_dsl_alpha_path", path)  # noqa: B010 -- marker on stdlib logger
    return path
