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

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
DEFAULT_DSN = os.environ.get("DSL_ALPHA_DSN", "postgresql:///dsl_alpha")


class LibraryError(Exception):
    """The library could not be reached or written."""


def connect(dsn: str = DEFAULT_DSN) -> psycopg.Connection:
    try:
        return psycopg.connect(dsn, row_factory=dict_row, autocommit=False)
    except psycopg.Error as exc:
        raise LibraryError(f"cannot connect to {dsn}: {exc}") from exc


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_PATH.read_text())
    conn.commit()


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
        digest.update(pd.util.hash_pandas_object(frame.index).values.tobytes())
        digest.update(",".join(map(str, frame.columns)).encode())
        digest.update(pd.util.hash_pandas_object(frame.stack(future_stack=True)).values.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SnapshotRef:
    snapshot_id: int
    as_of: pd.Timestamp
    content_hash: str


def record_snapshot(
    conn: psycopg.Connection, panels: dict[str, pd.DataFrame], as_of: pd.Timestamp
) -> SnapshotRef:
    """Register a panel version, or return the existing row for identical content."""
    close = panels["close"]
    content_hash = panel_fingerprint(panels)
    row = conn.execute(
        """
        INSERT INTO data_snapshot (as_of, start_date, end_date, n_dates, n_tickers, content_hash)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (as_of, content_hash) DO UPDATE SET as_of = EXCLUDED.as_of
        RETURNING snapshot_id, as_of, content_hash
        """,
        (
            as_of.date(),
            close.index.min().date(),
            close.index.max().date(),
            len(close.index),
            len(close.columns),
            content_hash,
        ),
    ).fetchone()
    conn.commit()
    return SnapshotRef(row["snapshot_id"], pd.Timestamp(row["as_of"]), row["content_hash"])


def record_alpha(conn: psycopg.Connection, expr) -> str:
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
    conn: psycopg.Connection,
    snapshot: SnapshotRef,
    result,
    train_index: pd.DatetimeIndex,
    seed: int,
    generations: int,
    population: int,
    config: dict | None = None,
) -> int:
    """Persist a search run and every candidate it kept."""
    import json

    run = conn.execute(
        """
        INSERT INTO search_run
            (snapshot_id, seed, generations, population, distinct_trials,
             train_start, train_end, config)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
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
        ),
    ).fetchone()
    run_id = run["run_id"]

    for individual in result.best:
        alpha_hash = record_alpha(conn, individual.expr)
        f = individual.fitness
        conn.execute(
            """
            INSERT INTO search_result
                (run_id, alpha_hash, fitness, ic_mean, icir, monotonicity, turnover)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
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
            ),
        )
    conn.commit()
    return run_id


def record_evaluation(
    conn: psycopg.Connection,
    alpha_hash: str,
    snapshot: SnapshotRef,
    segment: str,
    horizon: int,
    index: pd.DatetimeIndex,
    metrics: dict,
) -> None:
    """Store one alpha's metrics on one segment of one snapshot."""
    if segment not in ("train", "validation", "holdout"):
        raise LibraryError(f"unknown segment {segment!r}")
    conn.execute(
        """
        INSERT INTO evaluation
            (alpha_hash, snapshot_id, segment, horizon, start_date, end_date,
             ic_mean, icir, ic_tstat, spread_sharpe, turnover, coverage, n_dates)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (alpha_hash, snapshot_id, segment, horizon) DO UPDATE SET
            ic_mean = EXCLUDED.ic_mean, icir = EXCLUDED.icir,
            ic_tstat = EXCLUDED.ic_tstat, spread_sharpe = EXCLUDED.spread_sharpe,
            turnover = EXCLUDED.turnover, coverage = EXCLUDED.coverage,
            n_dates = EXCLUDED.n_dates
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
        ),
    )
    conn.commit()


def record_verdict(
    conn: psycopg.Connection,
    verdict,
    snapshot: SnapshotRef,
    n_trials: int,
    run_id: int | None = None,
) -> None:
    """Store an acceptance decision, including the gate that stopped it."""
    from dsl import parse

    alpha_hash = record_alpha(conn, parse(verdict.expression))
    attribution = verdict.attribution
    redundancy = verdict.redundancy
    sensitivity = getattr(verdict, "sensitivity", None)
    conn.execute(
        """
        INSERT INTO verdict
            (alpha_hash, snapshot_id, run_id, accepted, rejected_by, n_trials, oos_icir,
             deflated_sharpe, permutation_p, alpha_tstat, factor_r2, dominant_factor,
             max_correlation, notes, window_retention, window_sign_agreement,
             walk_forward_agreement, spread_sharpe, n_trials_charged,
             orientation, sign_agrees, walk_forward_decay)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s)
        ON CONFLICT (alpha_hash, snapshot_id) DO UPDATE SET
            accepted = EXCLUDED.accepted, rejected_by = EXCLUDED.rejected_by,
            n_trials = EXCLUDED.n_trials,
            oos_icir = EXCLUDED.oos_icir, deflated_sharpe = EXCLUDED.deflated_sharpe,
            permutation_p = EXCLUDED.permutation_p, alpha_tstat = EXCLUDED.alpha_tstat,
            factor_r2 = EXCLUDED.factor_r2, dominant_factor = EXCLUDED.dominant_factor,
            max_correlation = EXCLUDED.max_correlation, notes = EXCLUDED.notes,
            window_retention = EXCLUDED.window_retention,
            window_sign_agreement = EXCLUDED.window_sign_agreement,
            walk_forward_agreement = EXCLUDED.walk_forward_agreement,
            spread_sharpe = EXCLUDED.spread_sharpe,
            n_trials_charged = EXCLUDED.n_trials_charged,
            orientation = EXCLUDED.orientation, sign_agrees = EXCLUDED.sign_agrees,
            walk_forward_decay = EXCLUDED.walk_forward_decay
        """,
        (
            alpha_hash,
            snapshot.snapshot_id,
            run_id,
            verdict.accepted,
            verdict.rejected_by,
            n_trials,
            _f(verdict.oos_icir),
            _f(verdict.deflated_sharpe),
            _f(verdict.permutation_p),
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
        ),
    )
    conn.commit()


def accepted_alphas(conn: psycopg.Connection, snapshot_id: int | None = None) -> pd.DataFrame:
    """Every alpha the pipeline has accepted, most recent first."""
    sql = """
        SELECT a.alpha_hash, a.expression, a.complexity, a.lookback,
               v.oos_icir, v.deflated_sharpe, v.permutation_p, v.alpha_tstat,
               v.factor_r2, v.dominant_factor, v.n_trials, v.created_at
        FROM verdict v JOIN alpha a USING (alpha_hash)
        WHERE v.accepted
    """
    params: tuple = ()
    if snapshot_id is not None:
        sql += " AND v.snapshot_id = %s"
        params = (snapshot_id,)
    return pd.DataFrame(conn.execute(sql + " ORDER BY v.created_at DESC", params).fetchall())


def rejection_summary(conn: psycopg.Connection) -> pd.DataFrame:
    """Which gate is doing the work — the reason rejections are kept at all."""
    return pd.DataFrame(
        conn.execute(
            """
            SELECT rejected_by, count(*) AS n
            FROM verdict WHERE NOT accepted
            GROUP BY rejected_by ORDER BY n DESC
            """
        ).fetchall()
    )


def _f(value) -> float | None:
    """NaN is absent, not a number — SQL should see NULL."""
    if value is None:
        return None
    value = float(value)
    return None if value != value or value in (float("inf"), float("-inf")) else value


def _i(value) -> int | None:
    return None if value is None or value != value else int(value)
