"""Emptying the library.

Two things have to go together. Clearing the database while leaving the research
checkpoints in place does not reset anything: the next run resumes mid-cycle from the
population it had saved, and immediately writes those same alphas back. Clearing the
checkpoints without the database leaves the search seeding itself from a library it is
supposed to have forgotten.

Destructive and irreversible, so it asks first unless told not to.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from research.runner import CHECKPOINT_DIR

from .store import connect

#: Order matters: children before parents, so foreign keys stay satisfied.
TABLES = (
    "alpha_correlation",
    "verdict",
    "evaluation",
    "search_result",
    "search_run",
    "alpha",
    "data_snapshot",
)


def counts(conn) -> dict[str, int]:
    out = {}
    for table in TABLES:
        try:
            out[table] = conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]
        except Exception:  # noqa: BLE001 - a table that does not exist has nothing in it
            conn.rollback()
            out[table] = 0
    return out


def reset_database(conn) -> None:
    conn.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
    conn.commit()


def reset_checkpoints(directory: Path = CHECKPOINT_DIR) -> int:
    """Remove saved run state so the next run starts from cycle zero."""
    if not directory.exists():
        return 0
    removed = len(list(directory.glob("*.json")))
    shutil.rmtree(directory)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m library reset", description="Empty the alpha library."
    )
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="leave research checkpoints alone (the next run will resume mid-cycle)",
    )
    args = parser.parse_args()

    conn = connect()
    before = counts(conn)
    total = sum(before.values())
    checkpoints = len(list(CHECKPOINT_DIR.glob("*.json"))) if CHECKPOINT_DIR.exists() else 0

    print("\nthis will permanently delete:")
    for table, n in before.items():
        if n:
            print(f"  {table:20} {n:>8,} rows")
    if not args.keep_checkpoints and checkpoints:
        print(f"  {'research checkpoints':20} {checkpoints:>8,} files")
    if total == 0 and not checkpoints:
        print("  (nothing — the library is already empty)")
        return

    if not args.yes:
        reply = input("\ntype 'reset' to confirm: ").strip()
        if reply != "reset":
            print("cancelled; nothing was changed")
            return

    reset_database(conn)
    removed = 0 if args.keep_checkpoints else reset_checkpoints()
    print(f"\nlibrary emptied ({total:,} rows removed, {removed} checkpoint files)")
    if args.keep_checkpoints:
        print("checkpoints kept — the next run resumes mid-cycle and will refill the library")


if __name__ == "__main__":
    main()
