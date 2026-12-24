"""Emptying the library.

Two things have to go together. Clearing the database while leaving the research
checkpoints in place does not reset anything: the next run resumes mid-cycle from the
population it had saved, and immediately writes those same alphas back. Clearing the
checkpoints without the database leaves the search seeding itself from a library it is
supposed to have forgotten.

Destructive and irreversible, so it works only on a database made for tests, and asks
first unless told not to.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import psycopg
from psycopg import sql

from data.paths import CHECKPOINT_DIR

from .store import Connection, LibraryError, connect

#: Order matters: children before parents, so foreign keys stay satisfied. `exposed_dates`
#: is absent on purpose: what has been looked at stays on record.
TABLES = (
    "alpha_correlation",
    "verdict",
    "judgement",
    "evaluation",
    "search_result",
    "search_run",
    "alpha",
    "data_snapshot",
)


def counts(conn: Connection) -> dict[str, int]:
    out: dict[str, int] = {}
    for table in TABLES:
        try:
            query = sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table))
            row = conn.execute(query).fetchone()
            out[table] = int(row["n"]) if row is not None else 0
        except psycopg.errors.UndefinedTable:
            conn.rollback()
            out[table] = 0
    return out


def require_test_database(conn: Connection) -> None:
    """The working library is evidence. Only a database made for tests may be emptied."""
    if not conn.info.dbname.endswith("_test"):
        raise LibraryError(f"{conn.info.dbname} is not a test database; it is never emptied")


def reset_database(conn: Connection) -> None:
    require_test_database(conn)
    tables = sql.SQL(", ").join(sql.Identifier(table) for table in TABLES)
    conn.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(tables))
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
    require_test_database(conn)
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
