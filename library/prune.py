"""Removing alphas that merely restate one another.

A converging search produces families: the top candidates are near-duplicates by
construction, differing only in a window or a price field. A library full of them looks
larger than it is, seeds the next search back into the same corner, and hands the
ensemble collinearity to overfit.

Pruning keeps the better of any correlated pair, and "better" is the training score. A
verdict does not count, and neither does any later price: the next search starts from what
pruning keeps, and it would then be admitted on the days that chose where it started.

**Superseded alphas are marked, not deleted.** The deflated Sharpe ratio needs to know
how many candidates were examined — that is the whole basis of the multiple-testing
correction. Deleting the losers of each comparison would shrink the recorded trial count
and make every surviving alpha look more significant than it is, which is precisely the
error the correction exists to prevent. Marking removes them from seeding, listing and
validation while keeping the count honest. An alpha already accepted stays accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backtesting.metrics import alpha_correlation
from dsl import Context, evaluate_alpha, parse
from search.evolve import split_context

from .progress import Progress
from .store import Connection, best_in_training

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
    searched, admission, _ = split_context(ctx)
    frame = best_in_training(conn, admission.score_index[0], limit)
    if frame.empty:
        return PruneReport(pairs=pd.DataFrame())

    kept: list[tuple[str, pd.DataFrame]] = []
    superseded: list[dict[str, Any]] = []
    # Each candidate is evaluated on every search day and compared with everything
    # kept so far, so this is slow enough to be worth reporting on.
    bar = Progress(len(frame), label="pruning") if show_progress else None

    for position, row in enumerate(frame.itertuples(), start=1):
        if bar is not None:
            bar.update(position, f"kept {len(kept)}, superseded {len(superseded)}")
        try:
            expression = str(row.expression)
            signal = evaluate_alpha(parse(expression), searched)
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
