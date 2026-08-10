"""Reading the alpha library from the command line.

    python -m library.show                 top alphas by search fitness
    python -m library.show --accepted      only those that cleared validation
    python -m library.show --rejections    which gate is stopping candidates
    python -m library.show --runs          search runs and their trial counts
    python -m library.show --alpha <hash>  everything known about one alpha

A search that ran overnight is worth little if its results are only readable by writing
SQL, so this exists to make the library browsable at the point of use.
"""

from __future__ import annotations

import argparse

import pandas as pd

from .store import connect

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)
pd.set_option("display.float_format", lambda v: f"{v:+.4f}")


def top_alphas(conn, limit: int = 20) -> pd.DataFrame:
    """Best candidates any search has produced, by in-sample fitness."""
    return pd.DataFrame(
        conn.execute(
            """
            SELECT a.expression, a.complexity AS nodes, a.lookback,
                   max(r.fitness) AS fitness, max(r.icir) AS icir,
                   max(r.monotonicity) AS monotonicity, min(r.turnover) AS turnover,
                   count(DISTINCT r.run_id) AS runs
            FROM search_result r JOIN alpha a USING (alpha_hash)
            WHERE a.superseded_by IS NULL
            GROUP BY a.expression, a.complexity, a.lookback
            ORDER BY max(r.fitness) DESC NULLS LAST
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def accepted(conn, limit: int = 50) -> pd.DataFrame:
    """Alphas that cleared every validation gate."""
    return pd.DataFrame(
        conn.execute(
            """
            SELECT a.expression, v.oos_icir, v.deflated_sharpe, v.permutation_p,
                   v.alpha_tstat, v.factor_r2, v.dominant_factor, v.n_trials,
                   v.created_at::date AS accepted_on
            FROM verdict v JOIN alpha a USING (alpha_hash)
            WHERE v.accepted
            ORDER BY v.oos_icir DESC NULLS LAST
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def rejections(conn) -> pd.DataFrame:
    """Which gate is doing the work — kept precisely so this question is answerable."""
    return pd.DataFrame(
        conn.execute(
            """
            SELECT rejected_by, count(*) AS n,
                   round(avg(oos_icir)::numeric, 4) AS mean_oos_icir
            FROM verdict WHERE NOT accepted
            GROUP BY rejected_by ORDER BY n DESC
            """
        ).fetchall()
    )


def runs(conn, limit: int = 20) -> pd.DataFrame:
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


def one_alpha(conn, prefix: str) -> dict:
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
                "SELECT segment, horizon, ic_mean, icir, spread_sharpe, n_dates "
                "FROM evaluation WHERE alpha_hash = %s ORDER BY segment",
                (alpha_hash,),
            ).fetchall()
        ),
        "verdicts": pd.DataFrame(
            conn.execute(
                "SELECT accepted, rejected_by, oos_icir, deflated_sharpe, n_trials "
                "FROM verdict WHERE alpha_hash = %s",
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

    if args.accepted:
        _show("Accepted alphas", accepted(conn, args.limit))
    elif args.rejections:
        _show("Why candidates were rejected", rejections(conn))
    elif args.runs:
        _show("Search runs", runs(conn, args.limit))
    else:
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM alpha WHERE superseded_by IS NULL) AS alphas, "
            "(SELECT count(*) FROM alpha WHERE superseded_by IS NOT NULL) AS superseded, "
            "(SELECT count(*) FROM verdict WHERE accepted) AS accepted, "
            "(SELECT count(*) FROM search_run) AS runs"
        ).fetchone()
        print(
            f"\nlibrary: {counts['alphas']} live alphas "
            f"({counts['superseded']} superseded as duplicates), "
            f"{counts['accepted']} accepted, {counts['runs']} search runs"
        )
        _show(f"Top {args.limit} by search fitness", top_alphas(conn, args.limit))
        print("\n  --accepted for validated alphas, --rejections for what stopped the rest")


if __name__ == "__main__":
    main()
