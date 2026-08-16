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

from dataclasses import dataclass
from typing import Any

#: Columns a caller may sort by. Anything else is rejected rather than escaped — an
#: allowlist fails closed on a name nobody anticipated.
SORTABLE = frozenset(
    {
        "fitness",
        "icir",
        "turnover",
        "complexity",
        "created_at",
        "alpha_hash",
        "oos_icir",
        "oos_ic_mean",
    }
)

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
    if column not in SORTABLE:
        raise QueryRefused(
            f"{column!r} is not a sortable column. A sort column cannot be parameterised, "
            f"so it is allowlisted rather than escaped. Known: {sorted(SORTABLE)}"
        )
    return column


class Repository:
    """Bounded read-only access to the alpha library.

    Takes an already-open connection rather than making one, so the caller decides which
    role is used and a test can supply one that provably cannot write.
    """

    def __init__(self, connection: Any, statement_timeout_ms: int = STATEMENT_TIMEOUT_MS) -> None:
        self._connection = connection
        self._timeout = statement_timeout_ms

    def _run(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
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
        after: float | None = None,
    ) -> Page:
        """A page of stored alphas, newest-best first.

        Keyset pagination rather than OFFSET: an offset scan gets linearly slower down the
        table, which on a million rows turns page 500 into an outage.
        """
        limit = check_limit(limit)
        column = check_sort(sort)
        direction = "DESC" if descending else "ASC"
        comparison = "<" if descending else ">"

        where, params = "", ()
        if after is not None:
            where = f"WHERE s.{column} {comparison} %s"
            params = (after,)

        rows = self._run(
            f"""
            SELECT a.alpha_hash, a.expression, a.complexity,
                   s.fitness, s.icir, s.turnover, s.scored_on
            FROM search_result s
            JOIN alpha a ON a.alpha_hash = s.alpha_hash
            {where}
            ORDER BY s.{column} {direction}, a.alpha_hash
            LIMIT %s
            """,
            (*params, limit + 1),
        )
        has_more = len(rows) > limit
        items = rows[:limit]
        cursor = str(items[-1][column]) if has_more and items else None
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
