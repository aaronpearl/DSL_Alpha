"""W18 — the read-only HTTP surface.

**There is no POST, PUT, PATCH or DELETE route in this module, and a test asserts it.**
That is the design, not an omission: the one destructive operation this system has —
claiming the holdout — must never be reachable by a click, and a monitoring application
that cannot mutate cannot corrupt a campaign it is watching.

Server-rendered fragments rather than a single-page app. The workload is paginated tables
and a live event feed, which HTML over the wire serves well, and it avoids a Node build
for a private single-user tool.

Server-sent events rather than WebSockets: the traffic is one-way, and SSE brings
reconnection and a `Last-Event-ID` replay contract for free. Events are committed to the
sink before they are published, so a reconnecting client cannot observe a generation the
writer has not finished recording.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from research.telemetry import EventSink

from .repository import DEFAULT_LIMIT, MAX_LIMIT, SORTABLE, QueryRefused, Repository

#: Seconds between heartbeat comments on an idle event stream, so an intermediary does
#: not treat a quiet campaign as a dead connection.
HEARTBEAT_SECONDS = 15
#: Milliseconds a disconnected client should wait before retrying.
RETRY_MS = 5000
#: Poll interval on the sink. Short enough that a generation appears promptly, long
#: enough that following a quiet campaign costs nothing.
POLL_SECONDS = 0.25

TEMPLATES = Path(__file__).parent / "templates"


def create_app(repository: Repository | None = None, sink: EventSink | None = None) -> FastAPI:
    """Build the application. Both dependencies are injected so tests need no server."""
    app = FastAPI(title="DSL Alpha research dashboard", docs_url=None, redoc_url=None)
    app.state.repository = repository
    app.state.sink = sink

    def repo() -> Repository:
        if app.state.repository is None:
            raise HTTPException(status_code=503, detail={"code": "no_database"})
        return app.state.repository

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "database": app.state.repository is not None}

    @app.get("/api/v1/summary")
    def summary() -> dict[str, Any]:
        return repo().summary()

    @app.get("/api/v1/alphas")
    def alphas(
        limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
        sort: str = "fitness",
        descending: bool = True,
        # An opaque cursor, not a float: the sort key may be text or a timestamp, and the
        # cursor carries the alpha-hash tie-break alongside the value.
        after: str | None = None,
    ) -> dict[str, Any]:
        try:
            page = repo().alphas(limit=limit, sort=sort, descending=descending, after=after)
        except QueryRefused:
            # The response names the allowlist and never the input. Echoing a rejected
            # value back is how an error page becomes a reflection primitive, and the
            # caller already knows what it sent.
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "refused",
                    "message": "unsupported sort column",
                    "sortable": sorted(SORTABLE),
                },
            ) from None
        return {"items": page.items, "next_cursor": page.next_cursor, "limit": page.limit}

    @app.get("/api/v1/alphas/{alpha_hash}")
    def alpha(alpha_hash: str) -> dict[str, Any]:
        found = repo().alpha(alpha_hash)
        if found is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        return found

    @app.get("/api/v1/validation-funnel")
    def validation_funnel() -> dict[str, Any]:
        return {"items": repo().rejection_summary()}

    @app.get("/api/v1/pace")
    def pace(limit: int = Query(20, ge=1, le=MAX_LIMIT)) -> dict[str, Any]:
        """What recent runs cost. The answer to "is this rental worth extending?"."""
        return {"items": repo().pace(limit=limit)}

    @app.get("/api/v1/events/stream")
    async def events(
        request: Request,
        last_event_id: int = 0,
        max_seconds: float | None = None,
    ) -> StreamingResponse:
        """Replay from `last_event_id`, then follow.

        `max_seconds` bounds the stream. An unbounded generator has no way to end from the
        inside, which makes it unkillable from a test harness and dependent on the client
        for termination in production — so the loop also polls `request.is_disconnected()`
        and stops when the reader has gone.
        """

        async def stream() -> AsyncIterator[bytes]:
            yield f"retry: {RETRY_MS}\n\n".encode()
            cursor = last_event_id
            idle = 0.0
            elapsed = 0.0
            while True:
                published = False
                if app.state.sink is not None:
                    for record in app.state.sink.read(after=cursor):
                        cursor = record["event_id"]
                        payload = json.dumps(record, separators=(",", ":"))
                        yield f"id: {cursor}\nevent: {record['type']}\ndata: {payload}\n\n".encode()
                        published = True
                idle = 0.0 if published else idle + POLL_SECONDS
                if idle >= HEARTBEAT_SECONDS:
                    yield b": heartbeat\n\n"
                    idle = 0.0
                if max_seconds is not None and elapsed >= max_seconds:
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(POLL_SECONDS)
                elapsed += POLL_SECONDS

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (TEMPLATES / "index.html").read_text()

    return app
