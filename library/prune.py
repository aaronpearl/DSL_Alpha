"""Removing alphas that merely restate one another.

A converging search produces families: the top candidates are near-duplicates by
construction, differing only in a window or a price field. A library full of them looks
larger than it is, seeds the next search back into the same corner, and hands the
ensemble collinearity to overfit.

Pruning keeps the better of any correlated pair. "Better" is the out-of-sample verdict
where one exists and search fitness otherwise, so a validated alpha is never displaced
by an unvalidated one that merely scored well in-sample. That ordering only does its job
once `python -m library validate` has run: with no verdicts every alpha ties at zero and
the tie is broken by in-sample fitness, which is the quantity most inflated by the search
that selected it. Validate first, then prune.

**Superseded alphas are marked, not deleted.** The deflated Sharpe ratio needs to know
how many candidates were examined — that is the whole basis of the multiple-testing
correction. Deleting the losers of each comparison would shrink the recorded trial count
and make every surviving alpha look more significant than it is, which is precisely the
error the correction exists to prevent. Marking removes them from seeding, listing and
the ensemble while keeping the count honest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backtesting.metrics import alpha_correlation
from dsl import Context, evaluate_alpha, parse

from .progress import Progress
from .store import Connection

#: Above this absolute rank correlation, two alphas are the same idea.
DEFAULT_THRESHOLD = 0.8

ADD_COLUMN = """
ALTER TABLE alpha ADD COLUMN IF NOT EXISTS superseded_by TEXT
    REFERENCES alpha (alpha_hash);
"""


@dataclass(frozen=True)
class PruneReport:
    considered: int = 0
    superseded: int = 0
    kept: int = 0
    pairs: pd.DataFrame = None  # type: ignore[assignment]

    def summary(self) -> str:
        return (
            f"considered {self.considered} alphas, kept {self.kept}, superseded {self.superseded}"
        )


def ensure_column(conn: Connection) -> None:
    conn.execute(ADD_COLUMN)
    conn.commit()


def candidates(conn: Connection, limit: int = 500) -> pd.DataFrame:
    """Live alphas, best first. Already-superseded ones are not reconsidered.

    A verdict that does not say which days it read may have read the ones that judge the
    book, so it does not help an alpha to be kept.
    """
    return pd.DataFrame(
        conn.execute(
            """
            SELECT a.alpha_hash, a.expression,
                   coalesce(max(v.oos_icir), 0) AS oos_icir,
                   bool_or(coalesce(v.accepted, false)) AS accepted,
                   max(coalesce(r.fitness, -1e9)) AS fitness
            FROM alpha a
            LEFT JOIN verdict v
                   ON v.alpha_hash = a.alpha_hash AND v.judged_through IS NOT NULL
            LEFT JOIN search_result r ON r.alpha_hash = a.alpha_hash
            WHERE a.superseded_by IS NULL
            GROUP BY a.alpha_hash, a.expression
            ORDER BY bool_or(coalesce(v.accepted, false)) DESC,
                     abs(coalesce(max(v.oos_icir), 0)) DESC,
                     max(coalesce(r.fitness, -1e9)) DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def prune_correlated(
    conn: Connection,
    ctx: Context,
    threshold: float = DEFAULT_THRESHOLD,
    limit: int = 500,
    apply: bool = True,
    show_progress: bool = False,
) -> PruneReport:
    """Mark every alpha too similar to a better one already kept.

    Candidates are walked best-first, so the survivor of each comparison is always the
    stronger of the two. Correlation is absolute: an inverted alpha is the same idea with
    the sign flipped, which the search treats as equivalent and so must this.
    """
    ensure_column(conn)
    frame = candidates(conn, limit)
    if frame.empty:
        return PruneReport(pairs=pd.DataFrame())

    kept: list[tuple[str, pd.DataFrame]] = []
    superseded: list[dict[str, Any]] = []
    # Each candidate is evaluated against the whole panel and compared with everything
    # kept so far, so this is slow enough to be worth reporting on.
    bar = Progress(len(frame), label="pruning") if show_progress else None

    for position, row in enumerate(frame.itertuples(), start=1):
        if bar is not None:
            bar.update(position, f"kept {len(kept)}, superseded {len(superseded)}")
        try:
            expression = str(row.expression)
            signal = evaluate_alpha(parse(expression), ctx)
        except Exception:  # noqa: BLE001 - an unevaluable alpha is left alone
            continue

        clash = None
        for keeper_hash, keeper_signal in kept:
            correlation = abs(alpha_correlation(signal, keeper_signal))
            if np.isfinite(correlation) and correlation >= threshold:
                clash = (keeper_hash, correlation)
                break

        if clash is None:
            kept.append((str(row.alpha_hash), signal))
        else:
            superseded.append(
                {
                    "alpha_hash": str(row.alpha_hash),
                    "expression": expression,
                    "superseded_by": clash[0],
                    "correlation": clash[1],
                }
            )

    if bar is not None:
        bar.close(f"kept {len(kept)}, superseded {len(superseded)}")

    if apply and superseded:
        for entry in superseded:
            conn.execute(
                "UPDATE alpha SET superseded_by = %s WHERE alpha_hash = %s",
                (entry["superseded_by"], entry["alpha_hash"]),
            )
        conn.commit()

    return PruneReport(
        considered=len(frame),
        superseded=len(superseded),
        kept=len(kept),
        pairs=pd.DataFrame(superseded),
    )


def main() -> None:
    import argparse

    from data.panels_io import latest_snapshot, load_context

    from .store import connect

    parser = argparse.ArgumentParser(description="Remove alphas that restate one another.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--limit", type=int, default=500, help="how many alphas to consider")
    parser.add_argument(
        "--dry-run", action="store_true", help="report what would be superseded, change nothing"
    )
    parser.add_argument("--quiet", action="store_true", help="no progress bar")
    args = parser.parse_args()

    conn = connect()
    print("loading panels...", flush=True)
    ctx = load_context(latest_snapshot())
    report = prune_correlated(
        conn,
        ctx,
        threshold=args.threshold,
        limit=args.limit,
        apply=not args.dry_run,
        show_progress=not args.quiet,
    )
    print(("would supersede — " if args.dry_run else "") + report.summary())
    if not report.pairs.empty:
        pd.set_option("display.max_colwidth", 60)
        print(report.pairs.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
