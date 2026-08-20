"""W16 — structured events, so a campaign can be watched without being disturbed.

The terminal is currently the only view of a running search. That is fine for a
ten-minute smoke run and useless for a campaign that lasts hours on a rented box you are
not sitting in front of. It also means a scrolled-away line is gone.

Two properties matter more than the schema.

**Telemetry must never be able to damage a run.** Writes are bounded and failures are
swallowed *at the boundary* — a full disk, a closed pipe or a database outage produces a
recorded warning and no exception into the search loop. The inverse mistake, letting an
observability layer take down the thing it observes, is the more common one.

**The consumer is not the producer.** Events go to an append-only sink; the dashboard
reads it. Killing the reader cannot affect the writer, which is what makes the read-only
dashboard safe to restart mid-campaign.

Redaction is applied at construction, not at render. A DSN or an API token that reaches
the sink has leaked regardless of who eventually reads it.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

#: Bumped when the payload shape changes in a way a reader must know about.
SCHEMA_VERSION = 1

#: Bytes a single event payload may occupy. An event large enough to matter to disk is a
#: log line pretending to be telemetry.
MAX_PAYLOAD_BYTES = 8192


class Severity(Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class EventType(Enum):
    CAMPAIGN_STARTED = "campaign_started"
    CAMPAIGN_COMPLETED = "campaign_completed"
    CAMPAIGN_INTERRUPTED = "campaign_interrupted"
    CAMPAIGN_FAILED = "campaign_failed"
    CYCLE_STARTED = "cycle_started"
    CYCLE_COMPLETED = "cycle_completed"
    GENERATION_COMPLETED = "generation_completed"
    CHECKPOINT_WRITTEN = "checkpoint_written"
    RESTART_TRIGGERED = "restart_triggered"
    MEMORY_WARNING = "memory_warning"
    PERSISTENCE_WARNING = "persistence_warning"
    VALIDATION_STARTED = "validation_started"
    VALIDATION_COMPLETED = "validation_completed"
    RESOURCE_SAMPLE = "resource_sample"


#: Patterns redacted before an event is written. Applied at construction rather than at
#: render: a secret that reaches the sink has leaked whoever reads it.
_REDACTIONS = (
    re.compile(r"(://[^:/@\s]+:)[^@\s]+@"),
    re.compile(r"(?i)(password\s*=\s*)\S+"),
    re.compile(r"(?i)(token|api[_-]?key|secret)([\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+"),
)

#: Field names whose *value* is redacted whole, whatever it looks like.
#:
#: Pattern matching alone is not enough: it needs the name and the value in one string,
#: and a payload like `{"api_key": "sk-abc123"}` has them in separate objects. Measured —
#: the DSN was caught and the bare token was written to disk untouched.
_SECRET_FIELDS = re.compile(
    r"(?i)(password|passwd|secret|token|api[_-]?key|dsn|credential|authorization)"
)


def redact(value: Any) -> Any:
    """Strip credentials from anything about to be persisted."""
    if isinstance(value, str):
        out = value
        for pattern in _REDACTIONS:
            out = pattern.sub(
                lambda m: (
                    m.group(1) + "***" if m.lastindex == 1 else f"{m.group(1)}{m.group(2)}***"
                ),
                out,
            )
        return out
    if isinstance(value, dict):
        return {
            k: "***" if isinstance(k, str) and _SECRET_FIELDS.search(k) else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return type(value)(redact(v) for v in value)
    return value


@dataclass(frozen=True)
class Event:
    """One thing that happened, with enough coordinates to place it."""

    event_id: int
    type: EventType
    campaign: str
    severity: Severity = Severity.INFO
    cycle: int | None = None
    generation: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    schema_version: int = SCHEMA_VERSION
    redacted: bool = True

    def to_json(self) -> str:
        body = {
            **asdict(self),
            "type": self.type.value,
            "severity": self.severity.value,
        }
        text = json.dumps(body, separators=(",", ":"), default=str)
        if len(text) > MAX_PAYLOAD_BYTES:
            trimmed = {**body, "payload": {"truncated": True, "bytes": len(text)}}
            text = json.dumps(trimmed, separators=(",", ":"), default=str)
        return text


class EventSink:
    """Append-only JSON-lines sink, safe to write from a running search.

    Every write is wrapped: a failure records itself in `errors` and returns. The search
    loop cannot be interrupted by the thing watching it, which is the only property that
    makes telemetry acceptable inside a scoring loop at all.
    """

    def __init__(self, path: Path, max_bytes: int = 64 * 1024 * 1024) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._next_id = 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._next_id = sum(1 for _ in self.path.open()) + 1

    def emit(
        self,
        type: EventType,
        campaign: str,
        *,
        severity: Severity = Severity.INFO,
        cycle: int | None = None,
        generation: int | None = None,
        **payload: Any,
    ) -> Event | None:
        """Write one event. Returns it, or None if writing failed."""
        with self._lock:
            event = Event(
                event_id=self._next_id,
                type=type,
                campaign=campaign,
                severity=severity,
                cycle=cycle,
                generation=generation,
                payload=redact(payload),
            )
            try:
                if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                    # Bounded: telemetry must not fill the disk the campaign is writing
                    # its checkpoints to.
                    self.errors.append("sink full; dropping events")
                    return None
                with self.path.open("a") as handle:
                    handle.write(event.to_json() + "\n")
            except Exception as exc:  # noqa: BLE001 - telemetry must never raise upward
                self.errors.append(f"{type.value}: {type_name(exc)}: {exc}")
                return None
            self._next_id += 1
            return event

    def read(self, after: int = 0) -> Iterator[dict[str, Any]]:
        """Events with an id greater than `after`, for a reader catching up."""
        if not self.path.exists():
            return
        with self.path.open() as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a partial final line during a concurrent write
                if record.get("event_id", 0) > after:
                    yield record


def type_name(exc: BaseException) -> str:
    return type(exc).__name__
