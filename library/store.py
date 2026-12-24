"""The PostgreSQL alpha library.

Persistence is what makes the research cumulative: a search run is expensive, and
without a library each one starts from nothing and rediscovers the same expressions.

Three properties the store is built to guarantee.

**Identity is the expression.** An alpha's primary key is the canonical hash from the
DSL's representation layer, so the same expression found by two runs is one alpha with
two provenance records rather than two alphas.

**No metric without its data.** Every evaluation references a snapshot of the panel it
was measured on. Tiingo restates history whenever a corporate action lands, so a number
recorded against "the data" and not against *a specific* version of it cannot be
reproduced, and an irreproducible metric is not evidence.

**Rejections are kept.** A library of successes cannot tell you which gate is doing the
work or where the search is wasting itself.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, cast

import numpy as np
import pandas as pd
import psycopg
from psycopg.rows import dict_row

from dsl import Expr

if TYPE_CHECKING:
    from search.evolve import EvolutionResult
    from validation.pipeline import Verdict

DBRow = dict[str, Any]
Connection = psycopg.Connection[DBRow]

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
MIGRATIONS_PATH = Path(__file__).parent / "migrations"

#: Environment variable naming a file whose contents are the database password.
#:
#: A password written into `DSL_ALPHA_DSN` is visible in the process table and in any log
#: line that prints the DSN before redaction. The file is read at connection time and passed
#: as a separate libpq parameter, so it never becomes part of a string anything else echoes.
PASSWORD_FILE_VAR = "DSL_ALPHA_PASSWORD_FILE"

#: Why a stored formula that no longer parses is rejected.
CANNOT_BE_READ = "cannot be read"
#: Why one is rejected that may be the idea of a stronger formula, for all anybody can tell.
CANNOT_BE_COMPARED = "cannot be compared"


class LibraryError(Exception):
    """The library could not be reached or written."""


def default_dsn() -> str:
    """The configured DSN, resolved when asked rather than when imported.

    Binding this at import made the environment variable unsettable by anything that ran
    later — a test, a CLI flag, an entrypoint — while still *appearing* configurable.
    """
    return os.environ.get("DSL_ALPHA_DSN", "postgresql:///dsl_alpha")


def _password_from_file() -> str | None:
    """The secret named by `DSL_ALPHA_PASSWORD_FILE`, or None when unset.

    A missing or empty file is an error rather than a silent fallback to no password:
    falling back produces an authentication failure whose message points at the database
    instead of at the misconfigured secret, which is a long way to walk for a typo.
    """
    path = os.environ.get(PASSWORD_FILE_VAR)
    if not path:
        return None
    secret = Path(path)
    try:
        value = secret.read_text().strip()
    except OSError as exc:
        raise LibraryError(f"cannot read {PASSWORD_FILE_VAR} at {secret}: {exc.strerror}") from exc
    if not value:
        raise LibraryError(f"{PASSWORD_FILE_VAR} at {secret} is empty")
    return value


def connect(dsn: str | None = None) -> Connection:
    """Open a connection, taking the password from a secret file when one is configured."""
    dsn = default_dsn() if dsn is None else dsn
    parameters: dict[str, Any] = {}
    password = _password_from_file()
    if password is not None:
        parameters["password"] = password
    try:
        return cast(
            Connection,
            psycopg.connect(dsn, row_factory=dict_row, autocommit=False, **parameters),
        )
    except psycopg.Error as exc:
        raise LibraryError(
            f"cannot connect to {_redact_dsn(dsn)}: {_redact_dsn(str(exc))}"
        ) from exc


def _redact_dsn(dsn: str) -> str:
    """Remove credentials before a connection string reaches an exception or log."""
    redacted = re.sub(r"(://[^:/@\s]+:)[^@\s]+@", r"\1***@", dsn)
    redacted = re.sub(r"(?i)(password\s*=\s*)[^\s]+", r"\1***", redacted)
    return redacted


def create_schema(conn: Connection) -> None:
    """Create the baseline schema and apply every ordered migration exactly once."""
    try:
        require_reserve_record(conn)
        conn.execute(SCHEMA_PATH.read_text())
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migration (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        applied = {row["version"] for row in conn.execute("SELECT version FROM schema_migration")}
        for path in sorted(MIGRATIONS_PATH.glob("[0-9][0-9][0-9]_*.sql")):
            version = int(path.name.split("_", 1)[0])
            if version in applied:
                continue
            check_before(conn, version)
            conn.execute(path.read_text())
            conn.execute(
                "INSERT INTO schema_migration (version, name) VALUES (%s, %s)",
                (version, path.name),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def require_reserve_record(conn: Connection) -> None:
    """Refuse a library that lost its record of who opened the old reserve, and when."""
    if schema_version(conn) >= 8 and not has_table(conn, "holdout_access"):
        raise LibraryError(
            "an earlier form of migration 008 ran here and dropped the old record of the "
            "reserve; restore the backup from before it"
        )


def has_table(conn: Connection, name: str) -> bool:
    row = conn.execute("SELECT to_regclass(%s) IS NOT NULL AS found", (name,)).fetchone()
    return bool(row and row["found"])


def check_before(conn: Connection, version: int) -> None:
    """Run what a migration asks of the old rows. It reads only, and names what is wrong."""
    path = MIGRATIONS_PATH / f"before_{version:03d}.sql"
    if not path.exists():
        return
    try:
        conn.execute(path.read_text())
    except psycopg.errors.RaiseException as exc:
        raise LibraryError(str(exc.diag.message_primary)) from exc


def schema_version(conn: Connection) -> int:
    """The last migration applied, or 0 for a database that was never set up."""
    if not has_table(conn, "schema_migration"):
        return 0
    row = conn.execute(
        "SELECT coalesce(max(version), 0) AS version FROM schema_migration"
    ).fetchone()
    if row is None:
        raise LibraryError("schema version query returned no row")
    return int(row["version"])


def required_schema_version() -> int:
    """Latest migration tracked by this checkout, without touching the database."""
    versions = [int(path.name.split("_", 1)[0]) for path in MIGRATIONS_PATH.glob("[0-9]*.sql")]
    return max(versions, default=0)


def require_current_schema(conn: Connection) -> int:
    """Fail closed when the application role sees an old schema."""
    actual = schema_version(conn)
    required = required_schema_version()
    if actual != required:
        raise LibraryError(
            f"database schema is version {actual}, expected {required}; "
            "run `python -m library migrate`"
        )
    require_reserve_record(conn)
    return actual


def require_unexposed(conn: Connection, sessions: pd.Index) -> None:
    """Refuse a panel that holds a session from a period already on record as looked at.

    The record is kept by date, so the same sessions in a newer download are refused too. A
    period without a last date has no end.
    """
    for period in conn.execute(
        "SELECT first_date, last_date, purpose FROM exposed_dates ORDER BY first_date, last_date"
    ):
        inside = sessions[sessions >= pd.Timestamp(period["first_date"])]
        if period["last_date"] is not None:
            inside = inside[inside <= pd.Timestamp(period["last_date"])]
        if len(inside):
            raise LibraryError(
                f"{inside[0]:%Y-%m-%d} to {inside[-1]:%Y-%m-%d} are closed: {period['purpose']}"
            )


def panel_fingerprint(panels: dict[str, pd.DataFrame]) -> str:
    """Content hash of a panel set.

    Two snapshots taken on different days can hold identical data, and identical
    snapshots taken before and after a restatement can hold different data. Hashing the
    contents rather than trusting the as-of date is what makes a stored metric
    verifiable rather than merely labelled.
    """
    digest = hashlib.sha256()
    for name in sorted(panels):
        frame = panels[name]
        digest.update(name.encode())
        digest.update(np.asarray(pd.util.hash_pandas_object(frame.index).values).tobytes())
        digest.update(",".join(map(str, frame.columns)).encode())
        digest.update(
            np.asarray(pd.util.hash_pandas_object(frame.stack(future_stack=True)).values).tobytes()
        )
    return digest.hexdigest()


@dataclass(frozen=True)
class SnapshotRef:
    snapshot_id: int
    as_of: pd.Timestamp
    content_hash: str


def record_snapshot(
    conn: Connection,
    panels: dict[str, pd.DataFrame],
    as_of: pd.Timestamp,
    *,
    manifest_hash: str | None = None,
    snapshot_schema_version: int | None = None,
) -> SnapshotRef:
    """Register a panel version, or return the existing row for identical content.

    `panels` holds the sectors too: they alone say who could be ranked on which day.
    """
    close = panels["close"]
    require_unexposed(conn, close.index)
    content_hash = panel_fingerprint(panels)
    row = conn.execute(
        """
        INSERT INTO data_snapshot
            (as_of, start_date, end_date, n_dates, n_tickers, content_hash,
             manifest_hash, snapshot_schema_version)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (as_of, content_hash) DO UPDATE SET
            as_of = EXCLUDED.as_of,
            manifest_hash = coalesce(EXCLUDED.manifest_hash, data_snapshot.manifest_hash),
            snapshot_schema_version = coalesce(
                EXCLUDED.snapshot_schema_version, data_snapshot.snapshot_schema_version
            )
        RETURNING snapshot_id, as_of, content_hash
        """,
        (
            as_of.date(),
            close.index.min().date(),
            close.index.max().date(),
            len(close.index),
            len(close.columns),
            content_hash,
            manifest_hash,
            snapshot_schema_version,
        ),
    ).fetchone()
    conn.commit()
    if row is None:
        raise LibraryError("snapshot insert returned no row")
    return SnapshotRef(row["snapshot_id"], pd.Timestamp(row["as_of"]), row["content_hash"])


def record_alpha(conn: Connection, expr: Expr) -> str:
    """Insert an alpha if new; return its hash either way."""
    from dsl import canonical, expr_hash, max_lookback, size

    alpha_hash = expr_hash(expr)
    conn.execute(
        """
        INSERT INTO alpha (alpha_hash, expression, complexity, lookback)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (alpha_hash) DO NOTHING
        """,
        (alpha_hash, canonical(expr), size(expr), max_lookback(expr)),
    )
    return alpha_hash


def record_search_run(
    conn: Connection,
    snapshot: SnapshotRef,
    result: EvolutionResult,
    train_index: pd.DatetimeIndex,
    seed: int,
    generations: int,
    population: int,
    offered_before: pd.Timestamp,
    config: dict[str, Any] | None = None,
    factor_data_hash: str | None = None,
    code_version: str | None = None,
    fitness_version: int | None = None,
    status: str = "complete",
    wall_seconds: float | None = None,
    generation_seconds: list[float | None] | None = None,
) -> int:
    """Persist a search run and every candidate it kept, and what it cost to find them.

    `offered_before` is the `before` that its stored seeds were chosen with. Nothing the search
    knew is from that day or later.
    """
    if fitness_version is None:
        raise LibraryError("fitness_version is required for every search run")
    run = conn.execute(
        """
        INSERT INTO search_run
            (snapshot_id, seed, generations, population, distinct_trials,
             train_start, train_end, config, factor_data_hash, code_version,
             fitness_version, status, offered_before)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'running', %s)
        RETURNING run_id
        """,
        (
            snapshot.snapshot_id,
            seed,
            generations,
            population,
            result.trials,
            train_index.min().date(),
            train_index.max().date(),
            json.dumps(config or {}),
            factor_data_hash,
            code_version,
            fitness_version,
            offered_before.date(),
        ),
    ).fetchone()
    if run is None:
        raise LibraryError("search run insert returned no row")
    run_id = run["run_id"]
    conn.commit()  # Keep an observable running row if the process is interrupted.
    try:
        for individual in result.best:
            alpha_hash = record_alpha(conn, individual.expr)
            f = individual.fitness
            conn.execute(
                """
                INSERT INTO search_result
                    (run_id, alpha_hash, fitness, ic_mean, icir, monotonicity, turnover,
                     residual_sharpe, scored_on, fitness_version, stability, sign_stable)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id, alpha_hash) DO NOTHING
                """,
                (
                    run_id,
                    alpha_hash,
                    _f(f.value),
                    _f(f.ic_mean),
                    _f(f.icir),
                    _f(f.monotonicity),
                    _f(f.turnover),
                    _f(f.residual_sharpe),
                    f.scored_on,
                    f.fitness_version,
                    _f(f.stability),
                    f.sign_stable,
                ),
            )
        # Cost, recorded with the run that incurred it. Kept out of the initial INSERT
        # because a run only knows what it cost once it is over, and the row is committed
        # early on purpose so an interrupted process still leaves something observable.
        conn.execute(
            """
            UPDATE search_run
            SET status = %s, finished_at = now(),
                wall_seconds = %s, seconds_per_generation = %s
            WHERE run_id = %s
            """,
            (status, _f(wall_seconds), json.dumps(generation_seconds or []), run_id),
        )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        conn.execute(
            """
            UPDATE search_run
            SET status = 'failed', finished_at = now(), error = %s
            WHERE run_id = %s
            """,
            (type(exc).__name__, run_id),
        )
        conn.commit()
        raise
    return run_id


def record_evaluation(
    conn: Connection,
    alpha_hash: str,
    snapshot: SnapshotRef,
    segment: str,
    horizon: int,
    index: pd.DatetimeIndex,
    metrics: dict[str, Any],
    *,
    commit: bool = True,
) -> None:
    """Store one alpha's metrics on one segment of one snapshot."""
    if segment not in ("train", "validation"):
        raise LibraryError(f"unknown segment {segment!r}")
    conn.execute(
        """
        INSERT INTO evaluation
            (alpha_hash, snapshot_id, segment, horizon, start_date, end_date,
             ic_mean, icir, ic_tstat, spread_sharpe, turnover, coverage, n_dates,
             ic_universe)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (alpha_hash, snapshot_id, segment, horizon) DO UPDATE SET
            start_date = EXCLUDED.start_date, end_date = EXCLUDED.end_date,
            ic_mean = EXCLUDED.ic_mean, icir = EXCLUDED.icir,
            ic_tstat = EXCLUDED.ic_tstat, spread_sharpe = EXCLUDED.spread_sharpe,
            turnover = EXCLUDED.turnover, coverage = EXCLUDED.coverage,
            n_dates = EXCLUDED.n_dates, ic_universe = EXCLUDED.ic_universe
        """,
        (
            alpha_hash,
            snapshot.snapshot_id,
            segment,
            horizon,
            index.min().date(),
            index.max().date(),
            _f(metrics.get("ic_mean")),
            _f(metrics.get("icir")),
            _f(metrics.get("ic_tstat")),
            _f(metrics.get("spread_sharpe")),
            _f(metrics.get("turnover")),
            _f(metrics.get("coverage")),
            _i(metrics.get("n_dates")),
            _f(metrics.get("ic_universe")),
        ),
    )
    if commit:
        conn.commit()


def record_judgement(
    conn: Connection,
    snapshot: SnapshotRef,
    horizon: int,
    days: pd.DatetimeIndex,
    settings: dict[str, Any],
    trials: Sequence[dict[str, Any]],
) -> int:
    """Open a judgement of the admission days. Left uncommitted: it is whole or it is not there.

    `trials` holds every test the bar was shared with, as `{alpha, horizon, p}`.
    """
    row = conn.execute(
        """
        INSERT INTO judgement
            (snapshot_id, segment, horizon, first_session, last_session, settings, trials)
        VALUES (%s, 'validation', %s, %s, %s, %s, %s)
        RETURNING judgement_id
        """,
        (
            snapshot.snapshot_id,
            horizon,
            days.min().date(),
            days.max().date(),
            json.dumps(settings),
            json.dumps(list(trials)),
        ),
    ).fetchone()
    if row is None:
        raise LibraryError("judgement insert returned no row")
    return int(row["judgement_id"])


def record_verdict(
    conn: Connection,
    verdict: Verdict,
    snapshot: SnapshotRef,
    n_trials: int,
    judgement_id: int,
    run_id: int | None,
) -> None:
    """Add one decision of a judgement, including the gate that stopped it.

    `run_id` is the search that found the formula and gave it its direction.
    """
    from dsl import parse

    # A stored formula that cannot be read has its row already, and no tree to hash.
    readable = verdict.rejected_by != CANNOT_BE_READ
    alpha_hash = record_alpha(conn, parse(verdict.expression)) if readable else verdict.alpha_hash
    attribution = verdict.attribution
    redundancy = verdict.redundancy
    significance = verdict.significance
    intervals = {
        block: [_f(low), _f(high)]
        for block, (low, high) in (significance.intervals if significance else {}).items()
    }
    sensitivity = getattr(verdict, "sensitivity", None)
    conn.execute(
        """
        INSERT INTO verdict
            (alpha_hash, snapshot_id, segment, run_id, accepted, rejected_by, n_trials, oos_icir,
             deflated_sharpe, alpha_tstat, factor_r2, dominant_factor, max_correlation,
             notes, window_retention, window_sign_agreement,
             walk_forward_agreement, spread_sharpe, n_trials_charged,
             orientation, sign_agrees, walk_forward_decay, monotonicity, eval_seconds,
             ic_tstat, p_value, ic_intervals, strict_discovery, attributed_sessions,
             factor_days_lost, decision_p, p_bar, judged_with, judged_through, judgement_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            alpha_hash,
            snapshot.snapshot_id,
            "validation",
            run_id,
            verdict.accepted,
            verdict.rejected_by,
            n_trials,
            _f(verdict.oos_icir),
            _f(verdict.deflated_sharpe),
            _f(attribution.alpha_tstat) if attribution else None,
            _f(attribution.r_squared) if attribution else None,
            attribution.dominant_factor() if attribution else None,
            _f(redundancy.max_correlation) if redundancy else None,
            verdict.notes,
            _f(sensitivity.retention) if sensitivity else None,
            _f(sensitivity.sign_agreement) if sensitivity else None,
            _f(getattr(verdict, "walk_forward_agreement", None)),
            _f(getattr(verdict, "spread_sharpe", None)),
            _f(getattr(verdict, "n_trials_charged", None)),
            _f(getattr(verdict, "orientation", None)),
            getattr(verdict, "sign_agrees", None),
            _f(getattr(verdict, "walk_forward_decay", None)),
            _f(getattr(verdict, "monotonicity", None)),
            _f(getattr(verdict, "eval_seconds", None)),
            _f(significance.tstat) if significance else None,
            _f(significance.p_value) if significance else None,
            json.dumps(intervals) if intervals else None,
            verdict.strict_discovery,
            attribution.n_obs if attribution else None,
            attribution.n_missing_factors if attribution else None,
            _f(verdict.decision_p),
            _f(verdict.p_bar),
            verdict.judged_with or None,
            verdict.judged_through,
            judgement_id,
        ),
    )


def record_copy(
    conn: Connection,
    alpha_hash: str,
    restates: str,
    snapshot: SnapshotRef,
    judgement_id: int,
    judged_through: date,
) -> None:
    """Say that a judgement answered for this formula through the one that it restates."""
    conn.execute(
        """
        INSERT INTO verdict (alpha_hash, snapshot_id, segment, accepted, rejected_by, n_trials,
                             judged_through, judgement_id, restates)
        VALUES (%s, %s, 'validation', false, 'restates a stronger formula', 0, %s, %s, %s)
        """,
        (alpha_hash, snapshot.snapshot_id, judged_through, judgement_id, restates),
    )


def best_in_training(conn: Connection, before: pd.Timestamp) -> pd.DataFrame:
    """Stored alphas by their best score from a search that knew nothing from `before` on.

    Whatever picks stored alphas to work on picks them here: a score from later days would
    bring those days into the choice. An alpha that only later searches scored is absent. So
    is one from a search that was itself offered formulas from later days, or that did not
    record what it was offered (decision D14).

    There is no limit: a family of near-copies can hold any number of the first rows, so a
    caller that wants a number of ideas counts ideas.

    `in_sample_ic` and `run_id` come from the same run as the fitness. The IC is signed, so an
    average over runs that disagree about the sign is a direction nobody measured.
    """
    return pd.DataFrame(
        conn.execute(
            """
            WITH ranked AS (
                SELECT a.alpha_hash, a.expression, r.fitness, r.run_id,
                       r.ic_mean AS in_sample_ic,
                       row_number() OVER (
                           PARTITION BY a.alpha_hash
                           ORDER BY r.fitness DESC NULLS LAST, r.run_id DESC
                       ) AS rank
                FROM alpha a JOIN search_result r USING (alpha_hash)
                             JOIN search_run s USING (run_id)
                WHERE s.offered_before <= %s
            )
            SELECT alpha_hash, expression, fitness, in_sample_ic, run_id
            FROM ranked
            WHERE rank = 1
            ORDER BY fitness DESC NULLS LAST, alpha_hash
            """,
            (before.date(),),
        ).fetchall(),
        columns=["alpha_hash", "expression", "fitness", "in_sample_ic", "run_id"],
    )


def one_at_a_time[**P, T](
    judge: Callable[Concatenate[Connection, P], T],
) -> Callable[Concatenate[Connection, P], T]:
    """Refuse to judge while another run is judging.

    A run counts the tries stored before it starts. One that finished in the meantime would
    go uncounted, and the run that missed it would be the newest, so it would decide.
    """
    key = "hashtext('library validate')"

    @functools.wraps(judge)
    def alone(conn: Connection, /, *args: P.args, **kwargs: P.kwargs) -> T:
        row = conn.execute(f"SELECT pg_try_advisory_lock({key}) AS held").fetchone()
        conn.commit()
        if row is None or not row["held"]:
            raise LibraryError("another `library validate` is running; run it again afterwards")
        try:
            return judge(conn, *args, **kwargs)
        finally:
            conn.rollback()
            conn.execute(f"SELECT pg_advisory_unlock({key})")
            conn.commit()

    return alone


def tried_on(
    conn: Connection,
    snapshot: SnapshotRef,
    inputs: dict[str, str],
    horizon: int,
    days: pd.DatetimeIndex,
    now: Sequence[str],
    first_judged: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Every other test already made on any of these admission days, as `{alpha, horizon, p}`.

    A test is one formula at one horizon on one set of inputs. Repeating it is not a new try;
    repeating it on a newer download is. The formulas `now` are being tested on `inputs`, so
    only what was tried besides that is returned. Tests made by later studies count too.

    A formula counts with one p-value, from this snapshot if it has one and else from the
    latest. Its other tests count as misses, because the same luck may be in all of them. So
    does a verdict without a p-value, and one that read `first_judged` or later: the days that
    judge the book may not lower the bar.
    """
    rows = conn.execute(
        """
        SELECT v.alpha_hash AS alpha, j.horizon, j.settings -> 'inputs' AS inputs,
               s.content_hash,
               CASE WHEN coalesce(j.last_session, v.judged_through) < %s
                    THEN coalesce(v.decision_p, 1) ELSE 1 END AS p
        FROM verdict v JOIN data_snapshot s USING (snapshot_id)
                       LEFT JOIN judgement j USING (judgement_id)
        WHERE v.segment = 'validation' AND v.restates IS NULL
          AND (j.judgement_id IS NULL OR (j.first_session <= %s AND j.last_session >= %s))
        ORDER BY (j.horizon IS NULL), (v.snapshot_id = %s) DESC, v.verdict_id DESC
        """,
        (first_judged.date(), days.max().date(), days.min().date(), snapshot.snapshot_id),
    ).fetchall()
    # A verdict from before judgements does not say its horizon. It is the same test as any
    # other of that formula on that data.
    judged = {(row["alpha"], row["content_hash"]) for row in rows if row["horizon"] is not None}
    judged |= {(alpha, snapshot.content_hash) for alpha in now}
    done = {(alpha, horizon, json.dumps(inputs, sort_keys=True)) for alpha in now}
    has_a_p = {(alpha, horizon) for alpha in now}
    tries: list[dict[str, Any]] = []
    for row in rows:
        alpha, at = row["alpha"], row["horizon"]
        if at is None and (alpha, row["content_hash"]) in judged:
            continue
        data = row["content_hash"] if at is None else json.dumps(row["inputs"], sort_keys=True)
        if (alpha, at, data) in done:
            continue
        done.add((alpha, at, data))
        # At an unknown horizon, which may be any of those that already have one.
        counted = alpha in {name for name, _ in has_a_p} if at is None else (alpha, at) in has_a_p
        p = 1.0 if counted else float(row["p"])
        has_a_p.add((alpha, at))
        tries.append({"alpha": alpha, "horizon": at, "p": p})
    return tries


def recorded_verdicts(conn: Connection) -> list[dict[str, Any]]:
    """Every verdict with the judgement and the search behind it, newest judgement first.

    Acceptances and rejections alike: whoever wants what was accepted has to see first
    whether a newer judgement took it back.
    """
    return conn.execute(
        """
        SELECT a.alpha_hash, a.expression, v.accepted, v.orientation, v.segment,
               v.judged_through, v.judgement_id, j.horizon, j.first_session, j.last_session,
               s.offered_before
        FROM verdict v JOIN alpha a USING (alpha_hash)
                       LEFT JOIN judgement j USING (judgement_id)
                       LEFT JOIN search_run s ON s.run_id = v.run_id
        ORDER BY v.judgement_id DESC NULLS LAST, v.verdict_id
        """
    ).fetchall()


def replay_judgement(conn: Connection, judgement_id: int) -> pd.DataFrame:
    """Decide an old judgement again, from the tries it counted and nothing since.

    This reproduces what was decided then. It is not a new judgement, which counts every try
    made up to now and so can have a stricter bar, and nothing is stored.
    """
    from validation.pipeline import shared_bar

    judgement = conn.execute(
        "SELECT trials, settings FROM judgement WHERE judgement_id = %s", (judgement_id,)
    ).fetchone()
    if judgement is None:
        raise LibraryError(f"there is no judgement {judgement_id}")
    rate = judgement["settings"]["false_discovery_rate"]
    bar = shared_bar([trial["p"] for trial in judgement["trials"]], rate)
    frame = pd.DataFrame(
        conn.execute(
            "SELECT a.expression, v.decision_p, v.p_bar, v.accepted, v.rejected_by "
            "FROM verdict v JOIN alpha a USING (alpha_hash) "
            "WHERE v.judgement_id = %s AND v.restates IS NULL ORDER BY v.verdict_id",
            (judgement_id,),
        ).fetchall()
    )
    frame["replayed_bar"] = bar
    frame["replayed"] = frame["decision_p"] <= bar
    return frame


#: The latest verdict on each alpha at each horizon. Older ones stay in the table. One from
#: before judgements does not say its horizon, so any judgement of that alpha is later.
LATEST_VERDICTS = """
    SELECT DISTINCT ON (v.alpha_hash, j.horizon) v.*, j.horizon
    FROM verdict v LEFT JOIN judgement j USING (judgement_id)
    WHERE v.judgement_id IS NOT NULL OR NOT EXISTS (
        SELECT 1 FROM verdict newer
        WHERE newer.alpha_hash = v.alpha_hash AND newer.judgement_id IS NOT NULL
    )
    ORDER BY v.alpha_hash, j.horizon, v.verdict_id DESC
"""


def rejection_summary(conn: Connection) -> pd.DataFrame:
    """Which gate is doing the work — the reason rejections are kept at all."""
    return pd.DataFrame(
        conn.execute(
            f"""
            SELECT rejected_by, count(*) AS n
            FROM ({LATEST_VERDICTS}) v WHERE NOT accepted
            GROUP BY rejected_by ORDER BY n DESC
            """
        ).fetchall()
    )


def _f(value: Any) -> float | None:
    """NaN is absent, not a number — SQL should see NULL."""
    if value is None:
        return None
    value = float(value)
    return None if value != value or value in (float("inf"), float("-inf")) else value


def _i(value: Any) -> int | None:
    return None if value is None or value != value else int(value)
