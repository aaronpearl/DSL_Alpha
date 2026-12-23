"""Reading the alpha library from the command line.

    python -m library.show                 top alphas by search fitness
    python -m library.show --accepted      only those that cleared validation
    python -m library.show --rejections    which gate is stopping candidates
    python -m library.show --runs          search runs and their trial counts
    python -m library.show --alpha <hash>  everything known about one alpha
    python -m library.show --judgement <n> decide one old judgement again from its own tries

A search that ran overnight is worth little if its results are only readable by writing
SQL, so this exists to make the library browsable at the point of use.
"""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from .store import LATEST_VERDICTS, Connection, connect, replay_judgement

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)
pd.set_option("display.float_format", lambda v: f"{v:+.4f}")


def top_alphas(conn: Connection, limit: int = 20) -> pd.DataFrame:
    """Best candidates by one coherent winning search row.

    Monotonicity is a validation metric, not a search term. It is therefore read from
    the latest validation verdict; legacy verdicts created before migration 006 show
    it as missing rather than fabricating it from unrelated search aggregates.
    """
    return pd.DataFrame(
        conn.execute(
            """
            WITH winning_result AS (
                SELECT DISTINCT ON (r.alpha_hash)
                       r.alpha_hash, r.fitness, r.icir, r.turnover, r.run_id
                FROM search_result r
                ORDER BY r.alpha_hash, r.fitness DESC NULLS LAST, r.run_id DESC
            ), run_counts AS (
                SELECT alpha_hash, count(DISTINCT run_id) AS runs
                FROM search_result GROUP BY alpha_hash
            ), latest_validation AS (
                SELECT DISTINCT ON (alpha_hash) alpha_hash, monotonicity
                FROM verdict
                WHERE segment = 'validation' AND restates IS NULL
                ORDER BY alpha_hash, created_at DESC, verdict_id DESC
            )
            SELECT a.expression, a.complexity AS nodes, a.lookback,
                   w.fitness, w.icir,
                   v.monotonicity AS validation_monotonicity,
                   w.turnover, c.runs
            FROM winning_result w
            JOIN alpha a USING (alpha_hash)
            JOIN run_counts c USING (alpha_hash)
            LEFT JOIN latest_validation v USING (alpha_hash)
            ORDER BY w.fitness DESC NULLS LAST
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def accepted(conn: Connection, limit: int = 50) -> pd.DataFrame:
    """Alphas whose latest verdict accepted them."""
    return pd.DataFrame(
        conn.execute(
            f"""
            SELECT a.expression, v.horizon, v.oos_icir, v.ic_tstat, v.p_value,
                   v.strict_discovery, v.alpha_tstat, v.factor_r2, v.dominant_factor,
                   v.max_correlation, v.judgement_id, v.created_at::date AS accepted_on
            FROM ({LATEST_VERDICTS}) v JOIN alpha a USING (alpha_hash)
            WHERE v.accepted
            ORDER BY v.oos_icir DESC NULLS LAST
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def rejections(conn: Connection) -> pd.DataFrame:
    """Which gate is doing the work — kept precisely so this question is answerable."""
    return pd.DataFrame(
        conn.execute(
            f"""
            SELECT rejected_by, count(*) AS n,
                   round(avg(oos_icir)::numeric, 4) AS mean_oos_icir
            FROM ({LATEST_VERDICTS}) v WHERE NOT accepted
            GROUP BY rejected_by ORDER BY n DESC
            """
        ).fetchall()
    )


def runs(conn: Connection, limit: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        conn.execute(
            """
            SELECT run_id, created_at::date AS ran_on, generations, population,
                   distinct_trials, train_start, train_end
            FROM search_run ORDER BY run_id DESC LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def one_alpha(conn: Connection, prefix: str) -> dict[str, Any]:
    """Everything the library knows about a single alpha, matched on a hash prefix."""
    row = conn.execute(
        "SELECT * FROM alpha WHERE alpha_hash LIKE %s LIMIT 1", (f"{prefix}%",)
    ).fetchone()
    if row is None:
        return {}
    alpha_hash = row["alpha_hash"]
    return {
        "alpha": row,
        "evaluations": pd.DataFrame(
            conn.execute(
                "SELECT segment, horizon, ic_mean, icir, ic_tstat, n_dates "
                "FROM evaluation WHERE alpha_hash = %s ORDER BY segment",
                (alpha_hash,),
            ).fetchall()
        ),
        "verdicts": pd.DataFrame(
            conn.execute(
                "SELECT v.judgement_id, j.horizon, accepted, rejected_by, restates, "
                "oos_icir, ic_tstat, "
                "p_value, ic_intervals, decision_p, p_bar, judged_with, judged_through, "
                "strict_discovery, alpha_tstat, attributed_sessions, factor_days_lost, "
                "max_correlation, monotonicity, window_retention, walk_forward_agreement "
                "FROM verdict v LEFT JOIN judgement j USING (judgement_id) "
                "WHERE alpha_hash = %s ORDER BY v.verdict_id",
                (alpha_hash,),
            ).fetchall()
        ),
    }


def _show(title: str, frame: pd.DataFrame) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print("  (nothing yet)" if frame.empty else frame.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse the alpha library.")
    parser.add_argument("--accepted", action="store_true", help="only validated alphas")
    parser.add_argument("--rejections", action="store_true", help="rejection reasons")
    parser.add_argument("--runs", action="store_true", help="search run history")
    parser.add_argument("--alpha", help="hash prefix of one alpha")
    parser.add_argument(
        "--judgement", type=int, help="replay one judgement from the tries it counted"
    )
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    conn = connect()
    if args.alpha:
        found = one_alpha(conn, args.alpha)
        if not found:
            print(f"no alpha matching {args.alpha!r}")
            return
        row = found["alpha"]
        print(f"\n{row['expression']}")
        print(
            f"  hash {row['alpha_hash'][:16]}  nodes {row['complexity']}  "
            f"lookback {row['lookback']}  first seen {row['first_seen']:%Y-%m-%d}"
        )
        _show("Evaluations", found["evaluations"])
        _show("Verdicts", found["verdicts"])
        return

    if args.judgement is not None:
        replayed = replay_judgement(conn, args.judgement)
        _show(f"Judgement {args.judgement}, replayed from the tries it counted then", replayed)
        same = (replayed["replayed"] == replayed["accepted"]).all()
        print(f"\n  {'the same decisions' if same else 'NOT the decisions that were stored'}")
    elif args.accepted:
        _show("Accepted alphas", accepted(conn, args.limit))
    elif args.rejections:
        _show("Why candidates were rejected", rejections(conn))
    elif args.runs:
        _show("Search runs", runs(conn, args.limit))
    else:
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM alpha) AS alphas, "
            f"(SELECT count(*) FROM ({LATEST_VERDICTS}) v WHERE accepted) AS accepted, "
            "(SELECT count(*) FROM search_run) AS runs"
        ).fetchone()
        if counts is None:
            raise RuntimeError("library counts query returned no row")
        print(
            f"\nlibrary: {counts['alphas']} alphas, "
            f"{counts['accepted']} accepted, {counts['runs']} search runs"
        )
        _show(f"Top {args.limit} by search fitness", top_alphas(conn, args.limit))
        print("\n  --accepted for validated alphas, --rejections for what stopped the rest")


if __name__ == "__main__":
    main()
