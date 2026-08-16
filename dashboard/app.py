"""Application entry point: `uvicorn dashboard.app:app`.

Wires the read-only repository and the event sink from the environment. Both are optional
— the dashboard starts and reports its own degraded state rather than refusing to run,
because a monitoring tool that will not start when the database is down is least available
exactly when something is wrong.
"""

from __future__ import annotations

import os
from pathlib import Path

from research.telemetry import EventSink

from .api import create_app
from .repository import Repository

#: A role with no write privilege. Read-only by grant, not by convention.
READONLY_DSN = os.environ.get("DSL_ALPHA_READONLY_DSN")
EVENT_LOG = Path(os.environ.get("DSL_ALPHA_EVENT_LOG", "data/cache/logs/events.jsonl"))


def _repository() -> Repository | None:
    if not READONLY_DSN:
        return None
    try:
        from library.store import connect

        return Repository(connect(READONLY_DSN))
    except Exception:  # noqa: BLE001 - degrade rather than refuse to start
        return None


app = create_app(_repository(), EventSink(EVENT_LOG))
