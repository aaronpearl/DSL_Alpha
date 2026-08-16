"""W17/W18 — a dashboard that cannot change anything, and cannot be made to scan the table.

The design refuses control deliberately. The one destructive operation this system has —
claiming the holdout — must never be one click away, and a monitoring application that
cannot mutate cannot corrupt the campaign it is watching.
"""

from __future__ import annotations

import json

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dashboard.api import create_app  # noqa: E402
from dashboard.repository import (  # noqa: E402
    MAX_LIMIT,
    SORTABLE,
    QueryRefused,
    Repository,
    check_limit,
    check_sort,
)
from research.telemetry import EventSink, EventType  # noqa: E402


class FakeConnection:
    """Records what it was asked, and refuses to pretend it can write."""

    def __init__(self, rows: list[dict] | None = None) -> None:
        self.rows = rows or []
        self.statements: list[str] = []

    def execute(self, sql: str, params: tuple = ()):
        self.statements.append(sql)
        if "INSERT" in sql.upper() or "UPDATE" in sql.upper() or "DELETE" in sql.upper():
            raise PermissionError("read-only role")
        self.last_params = params
        return self

    def fetchall(self):
        return self.rows


@pytest.fixture
def client(tmp_path):
    rows = [
        {
            "alpha_hash": f"{i:04d}",
            "expression": f"ts_returns(close, {i})",
            "complexity": 2,
            "fitness": 0.05 - i * 0.001,
            "icir": -0.15,
            "turnover": 0.2,
            "scored_on": "icir",
        }
        for i in range(5)
    ]
    sink = EventSink(tmp_path / "events.jsonl")
    app = create_app(Repository(FakeConnection(rows)), sink)
    return TestClient(app), sink


# --- the property the design rests on -------------------------------------------


def test_no_mutation_route_exists():
    """Not an omission — the design. A stop button implies identity, sessions and CSRF."""
    app = create_app()
    methods = {m for route in app.routes for m in getattr(route, "methods", set())}
    assert methods <= {"GET", "HEAD"}, f"mutating methods exposed: {methods - {'GET', 'HEAD'}}"


def test_the_repository_never_issues_a_write():
    connection = FakeConnection([])
    repo = Repository(connection)
    repo.summary()
    repo.alphas()
    repo.rejection_summary()
    repo.pace()
    joined = " ".join(connection.statements).upper()
    for verb in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE"):
        assert verb not in joined, verb


def test_every_query_sets_a_statement_timeout():
    """A slow read must never become a lock the writer waits behind."""
    connection = FakeConnection([])
    Repository(connection).alphas()
    assert any("statement_timeout" in s for s in connection.statements)


# --- bounds and allowlists ------------------------------------------------------


@pytest.mark.parametrize("limit", [0, -1, MAX_LIMIT + 1])
def test_out_of_range_limits_are_refused(limit):
    with pytest.raises(QueryRefused):
        check_limit(limit)


def test_a_sort_column_outside_the_allowlist_is_refused():
    """A sort column cannot be parameterised, so it is allowlisted rather than escaped."""
    with pytest.raises(QueryRefused, match="not a sortable column"):
        check_sort("fitness; DROP TABLE alpha")


@pytest.mark.parametrize("column", sorted(SORTABLE))
def test_allowlisted_columns_pass(column):
    assert check_sort(column) == column


def test_the_api_refuses_a_bad_sort_without_echoing_it(client):
    api, _ = client
    response = api.get("/api/v1/alphas", params={"sort": "1; DROP TABLE alpha"})
    assert response.status_code == 400
    assert "DROP TABLE" not in response.text, "the error must not echo the probe back"


def test_the_api_enforces_the_maximum_page_size(client):
    api, _ = client
    assert api.get("/api/v1/alphas", params={"limit": MAX_LIMIT + 1}).status_code == 422


# --- behaviour ------------------------------------------------------------------


def test_health_works_without_a_database():
    api = TestClient(create_app())
    body = api.get("/api/v1/health").json()
    assert body["status"] == "ok" and body["database"] is False


def test_endpoints_degrade_rather_than_crash_without_a_database():
    api = TestClient(create_app())
    assert api.get("/api/v1/summary").status_code == 503


def test_alphas_are_returned_and_paginated(client):
    api, _ = client
    body = api.get("/api/v1/alphas", params={"limit": 3}).json()
    assert len(body["items"]) == 3
    assert body["limit"] == 3


def test_the_pace_route_reports_what_runs_cost(client):
    """The one campaign question a log cannot answer: is it getting more expensive?"""
    api, _ = client
    rows = [
        {
            "run_id": 3,
            "seed": 0,
            "generations": 25,
            "population": 400,
            "distinct_trials": 8000,
            "wall_seconds": 3600.0,
            "status": "complete",
            "created_at": "2026-08-16",
            "seconds_per_candidate": 0.45,
        }
    ]
    app = create_app(Repository(FakeConnection(rows)))
    body = TestClient(app).get("/api/v1/pace").json()
    assert body["items"][0]["seconds_per_candidate"] == 0.45


def test_a_missing_alpha_is_a_404(client):
    api, _ = client
    app = create_app(Repository(FakeConnection([])))
    assert TestClient(app).get("/api/v1/alphas/nope").status_code == 404


def test_the_page_renders_and_does_not_use_inner_html(client):
    """A stored expression is untrusted text; it must reach the DOM as text."""
    api, _ = client
    page = api.get("/").text
    assert "research dashboard" in page.lower()
    # Assignment, not the word: the page comments on why it avoids innerHTML.
    assert ".innerHTML" not in page.replace("never innerHTML", ""), (
        "expressions must be inserted as text nodes"
    )
    assert "createTextNode" in page
    assert "Read-only" in page


# --- events ---------------------------------------------------------------------


def test_the_stream_ends_when_bounded(client):
    """An unbounded generator cannot end from the inside, which makes it unkillable from
    a harness and dependent on the client in production."""
    api, sink = client
    sink.emit(EventType.CAMPAIGN_STARTED, "c1")
    with api.stream("GET", "/api/v1/events/stream", params={"max_seconds": 0}) as response:
        lines = list(response.iter_lines())
    assert any(line.startswith("retry:") for line in lines)


def test_the_event_stream_replays_from_a_cursor(client):
    api, sink = client
    for i in range(3):
        sink.emit(EventType.GENERATION_COMPLETED, "c1", generation=i)

    params = {"last_event_id": 1, "max_seconds": 2}
    with api.stream("GET", "/api/v1/events/stream", params=params) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        seen = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                seen.append(json.loads(line[6:]))
            if len(seen) >= 2:
                break
    assert [e["event_id"] for e in seen] == [2, 3], "replay must resume after the cursor"


def test_the_stream_declares_a_retry_interval(client):
    api, sink = client
    sink.emit(EventType.CAMPAIGN_STARTED, "c1")
    with api.stream("GET", "/api/v1/events/stream", params={"max_seconds": 1}) as response:
        first = next(response.iter_lines())
    assert first.startswith("retry:")
