"""W17 — the read-only data layer.

Every query here is bounded, parameterised, and sorted by an allowlisted column. Those
three properties are not general good practice, they are the specific defences this
application needs:

- **Bounded**, because the alpha table is expected to reach millions of rows and a
  dashboard that can ask for all of them is a way to make the database unavailable to the
  campaign writing to it.
- **Parameterised**, because the alternative is string interpolation into SQL.
- **Allowlisted sort**, because a sort column is the one part of a query that cannot be
  parameterised, and is therefore the injection vector that survives otherwise careful code.

The connection uses a role with no write privilege, and a statement timeout. Read-only by
convention is a comment; read-only by grant is a guarantee, and the test asserts the grant
rather than the comment.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any

#: Public sort key mapped to the SQL expression it means. Anything else is rejected rather
#: than escaped — an allowlist fails closed on a name nobody anticipated.
#:
#: A **map**, not a set, because the previous version interpolated `s.{name}` from a set of
#: bare names and three of the eight did not exist in the queried relation: `complexity`
#: and `created_at` belong to `alpha`, and `oos_icir`/`oos_ic_mean` live on `verdict`,
#: which this query does not join. Sorting by any of them raised a SQL error rather than
#: sorting, and the allowlist — meant to be the safety property — was what made the
#: mismatch invisible, because every name in it looked approved.
#:
#: Out-of-sample columns are absent deliberately: adding them means joining `verdict` and
#: choosing a segment, which is a different query with different semantics, not a sort key.
SORTABLE: dict[str, str] = {
    "fitness": "s.fitness",
    "icir": "s.icir",
    "turnover": "s.turnover",
    "complexity": "a.complexity",
    "alpha_hash": "a.alpha_hash",
    "scored_on": "s.scored_on",
}

#: Default and maximum page sizes. The maximum is what stops one request scanning the
#: table; the default is what stops every request doing it by accident.
DEFAULT_LIMIT = 50
MAX_LIMIT = 500

#: Milliseconds a dashboard query may run before PostgreSQL cancels it. A slow query on
#: the reader must never become a lock the writer waits behind.
STATEMENT_TIMEOUT_MS = 5000


class QueryRefused(Exception):
    """The request asked for something outside the allowlist or the bounds."""


@dataclass(frozen=True)
class Page:
    """One page of results, with the cursor needed for the next."""

    items: list[dict[str, Any]]
    next_cursor: str | None = None
    limit: int = DEFAULT_LIMIT


def check_limit(limit: int) -> int:
    if limit < 1:
        raise QueryRefused(f"limit must be positive, got {limit}")
    if limit > MAX_LIMIT:
        raise QueryRefused(f"limit {limit} exceeds the maximum of {MAX_LIMIT}")
    return limit


def check_sort(column: str) -> str:
    """Translate a public sort key into its SQL expression, or refuse it."""
    if column not in SORTABLE:
        raise QueryRefused(
            f"{column!r} is not a sortable column. A sort column cannot be parameterised, "
            f"so it is allowlisted rather than escaped. Known: {sorted(SORTABLE)}"
        )
    return SORTABLE[column]


def encode_cursor(sort_value: Any, alpha_hash: str) -> str:
    """An opaque cursor carrying both halves of the ordering.

    Two defects made the previous `after: float` cursor wrong rather than merely limited.
    It could not represent a text or timestamp sort key at all, so those columns silently
    could not paginate. And it omitted the tie-break: the query orders by
    `(sort value, alpha_hash)` while the cursor remembered only the first, so a page
    boundary landing inside a run of equal values would **skip or repeat rows** — the
    failure keyset pagination exists to avoid.

    Opaque because a client that parses a cursor becomes a client that depends on the
    ordering's internals.
    """
    payload = json.dumps([sort_value, alpha_hash], default=str)
    return base64.urlsafe_b64encode(payload.encode()).decode()


def decode_cursor(cursor: str) -> tuple[Any, str]:
    try:
        sort_value, alpha_hash = json.loads(base64.urlsafe_b64decode(cursor.encode()))
    except (ValueError, TypeError, binascii.Error) as exc:
        raise QueryRefused("cursor is not a cursor this API issued") from exc
    if not isinstance(alpha_hash, str):
        raise QueryRefused("cursor is malformed")
    return sort_value, alpha_hash


class Repository:
    """Bounded read-only access to the alpha library.

    Takes an already-open connection rather than making one, so the caller decides which
    role is used and a test can supply one that provably cannot write.
    """

    def __init__(self, connection: Any, statement_timeout_ms: int = STATEMENT_TIMEOUT_MS) -> None:
        self._connection = connection
        self._timeout = statement_timeout_ms

    def _run(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        self._connection.execute(f"SET LOCAL statement_timeout = {int(self._timeout)}")
        rows = self._connection.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        """Campaign-level counts. Cheap enough to poll."""
        rows = self._run(
            """
            SELECT
              (SELECT count(*) FROM alpha)                          AS alphas,
              (SELECT count(*) FROM search_run)                     AS runs,
              (SELECT count(*) FROM verdict WHERE accepted)         AS accepted,
              (SELECT count(*) FROM verdict)                        AS validated
            """
        )
        return rows[0] if rows else {}

    def alphas(
        self,
        limit: int = DEFAULT_LIMIT,
        sort: str = "fitness",
        descending: bool = True,
        after: str | None = None,
    ) -> Page:
        """A page of stored alphas, best first.

        Keyset pagination rather than OFFSET: an offset scan gets linearly slower down the
        table, which on a million rows turns page 500 into an outage.

        The ordering is `(sort value, alpha_hash)` and the cursor carries **both**, so a
        page boundary falling inside a run of equal sort values neither skips nor repeats
        a row. Rows whose sort value is NULL sort last and are not addressable by cursor;
        a null has no position in an ordering.
        """
        limit = check_limit(limit)
        expression = check_sort(sort)
        direction = "DESC" if descending else "ASC"
        comparison = "<" if descending else ">"

        where: str = ""
        params: tuple[Any, ...] = ()
        if after is not None:
            sort_value, alpha_hash = decode_cursor(after)
            # Row-value comparison, so the tie-break is part of the seek rather than
            # something the caller has to re-apply.
            where = f"WHERE ({expression}, a.alpha_hash) {comparison} (%s, %s)"
            params = (sort_value, alpha_hash)

        rows = self._run(
            f"""
            SELECT a.alpha_hash, a.expression, a.complexity,
                   s.fitness, s.icir, s.turnover, s.scored_on
            FROM search_result s
            JOIN alpha a ON a.alpha_hash = s.alpha_hash
            {where}
            ORDER BY {expression} {direction} NULLS LAST, a.alpha_hash {direction}
            LIMIT %s
            """,
            (*params, limit + 1),
        )
        has_more = len(rows) > limit
        items = rows[:limit]
        cursor = None
        if has_more and items:
            last = items[-1]
            # The sort key's public name is not always a selected column name, so the
            # cursor value comes from the row by the key the caller asked to sort on.
            cursor = encode_cursor(last.get(sort), last["alpha_hash"])
        return Page(items=items, next_cursor=cursor, limit=limit)

    def alpha(self, alpha_hash: str) -> dict[str, Any] | None:
        rows = self._run(
            "SELECT alpha_hash, expression, complexity FROM alpha WHERE alpha_hash = %s",
            (alpha_hash,),
        )
        return rows[0] if rows else None

    def pace(self, limit: int = 20) -> list[dict[str, Any]]:
        """What recent runs cost, newest first.

        The one campaign question a dashboard can answer that a log cannot: whether the
        run is getting slower. `wall_seconds / distinct_trials` is the per-candidate cost
        the instance was chosen on, so a drift in it is either the machine degrading or
        the search finding harder candidates, and both are worth seeing before the rental
        ends rather than after.
        """
        return self._run(
            """
            SELECT run_id, seed, generations, population, distinct_trials,
                   wall_seconds, status, created_at,
                   CASE WHEN distinct_trials > 0
                        THEN wall_seconds / distinct_trials END AS seconds_per_candidate
            FROM search_run
            ORDER BY run_id DESC
            LIMIT %s
            """,
            (check_limit(limit),),
        )

    def rejection_summary(self) -> list[dict[str, Any]]:
        """Why candidates stopped, as counts. The funnel's raw material."""
        return self._run(
            """
            SELECT rejected_by, count(*) AS n
            FROM verdict
            WHERE NOT accepted
            GROUP BY rejected_by
            ORDER BY n DESC
            LIMIT %s
            """,
            (MAX_LIMIT,),
        )
