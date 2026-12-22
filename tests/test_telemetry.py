"""W16 — telemetry that cannot damage the run it observes, and cannot leak.

Two properties matter more than the schema: a full disk or a closed pipe must not raise
into the search loop, and a secret must be stripped at construction rather than at render
— once it reaches the sink it has leaked whoever eventually reads it.
"""

from __future__ import annotations

import json

import pytest

from research.telemetry import (
    MAX_PAYLOAD_BYTES,
    EventSink,
    EventType,
    Severity,
    redact,
)
from research.timing import read_events


@pytest.fixture
def sink(tmp_path):
    return EventSink(tmp_path / "events.jsonl")


def written(sink):
    return [json.loads(line) for line in sink.path.read_text().splitlines()]


# --- redaction -----------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["password", "api_key", "api-key", "TOKEN", "secret", "dsn", "credential", "Authorization"],
)
def test_a_secret_named_field_is_redacted_whole(field):
    """Pattern matching alone missed these: the name and value are separate objects.

    Measured before this existed — a DSN embedded in a string was caught and a bare
    `api_key` value was written to disk untouched.
    """
    assert redact({field: "sk-live-abc123"})[field] == "***"


def test_a_dsn_inside_a_string_is_redacted():
    out = redact("connecting to postgresql://user:hunter2@host/db now")
    assert "hunter2" not in out


def test_nested_structures_are_redacted():
    payload = {"config": {"TIINGO_TOKEN": "tok_9"}, "list": [{"password": "p"}]}
    text = json.dumps(redact(payload))
    assert "tok_9" not in text and '"p"' not in text


def test_benign_values_survive():
    assert redact({"population": 800, "note": "population=800"}) == {
        "population": 800,
        "note": "population=800",
    }


def test_secrets_never_reach_the_file(sink):
    sink.emit(
        EventType.CAMPAIGN_STARTED,
        "c1",
        dsn="postgresql://u:hunter2@h/db",
        api_key="sk-abc123",
    )
    text = sink.path.read_text()
    assert "hunter2" not in text and "sk-abc123" not in text


# --- the run must be safe from the telemetry -----------------------------------


def test_a_write_failure_does_not_raise(tmp_path, monkeypatch):
    """The inverse mistake — observability taking down what it observes — is the common one."""
    sink = EventSink(tmp_path / "events.jsonl")

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("pathlib.Path.open", explode)
    assert sink.emit(EventType.GENERATION_COMPLETED, "c1") is None
    assert sink.errors, "a swallowed failure must still be recorded"


def test_the_sink_is_bounded(tmp_path):
    """Telemetry must not fill the disk the campaign writes its checkpoints to."""
    sink = EventSink(tmp_path / "events.jsonl", max_bytes=200)
    for i in range(50):
        sink.emit(EventType.GENERATION_COMPLETED, "c1", generation=i, best=0.1)
    assert sink.path.stat().st_size < 5000
    assert any("full" in e for e in sink.errors)


def test_an_enormous_payload_is_truncated_not_written(sink):
    sink.emit(EventType.GENERATION_COMPLETED, "c1", blob="x" * (MAX_PAYLOAD_BYTES * 2))
    line = sink.path.read_text()
    assert len(line) < MAX_PAYLOAD_BYTES * 2
    assert json.loads(line)["payload"]["truncated"] is True


# --- the reader ----------------------------------------------------------------


def test_event_ids_increase(sink):
    for i in range(5):
        sink.emit(EventType.GENERATION_COMPLETED, "c1", generation=i)
    assert [e["event_id"] for e in written(sink)] == [1, 2, 3, 4, 5]


def test_a_new_sink_continues_the_id_sequence(tmp_path):
    path = tmp_path / "events.jsonl"
    EventSink(path).emit(EventType.CAMPAIGN_STARTED, "c1")
    assert EventSink(path).emit(EventType.CYCLE_STARTED, "c1").event_id == 2


def test_a_partial_final_line_does_not_break_the_reader(sink):
    sink.emit(EventType.CAMPAIGN_STARTED, "c1")
    with sink.path.open("a") as handle:
        handle.write('{"event_id": 2, "type": "trunc')
    assert len(read_events(sink.path, "campaign_started")) == 1


def test_events_carry_their_coordinates_and_schema(sink):
    event = sink.emit(
        EventType.GENERATION_COMPLETED, "c1", cycle=2, generation=7, severity=Severity.WARNING
    )
    assert (event.cycle, event.generation) == (2, 7)
    assert event.schema_version >= 1
    (record,) = written(sink)
    assert record["type"] == "generation_completed"
    assert record["severity"] == "warning"
