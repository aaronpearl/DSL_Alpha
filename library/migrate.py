"""Apply ordered schema migrations."""

from __future__ import annotations

import argparse

from .store import (
    Connection,
    LibraryError,
    check_before,
    connect,
    create_schema,
    required_schema_version,
    schema_version,
)

#: What a migration may not lose. The counts are for comparing before and after.
COUNTED = ("alpha", "data_snapshot", "evaluation", "holdout_access", "search_run", "verdict")


def check(conn: Connection) -> list[str]:
    """What a migration would do here. PostgreSQL itself refuses any write while this runs."""
    conn.rollback()
    conn.execute("SET TRANSACTION READ ONLY")
    try:
        version, required = schema_version(conn), required_schema_version()
        if version == 0:
            return ["this database was never set up; a migration would create every table"]
        audit = conn.execute("SELECT to_regclass('holdout_access') AS found").fetchone()
        if version >= 8 and (audit is None or audit["found"] is None):
            raise LibraryError(
                "an earlier form of migration 008 ran here and dropped the old record of the "
                "reserve; restore the backup from before it"
            )
        for pending in range(version + 1, required + 1):
            check_before(conn, pending)
        counts = [
            conn.execute(f"SELECT '{table}' AS name, count(*) AS n FROM {table}").fetchone()
            for table in COUNTED
        ]
        rows = ", ".join(f"{row['name']} {row['n']}" for row in counts if row)
        waiting = f"{version + 1} to {required} can be applied" if version < required else "current"
        return [f"schema version {version}: {waiting}", f"rows: {rows}"]
    finally:
        conn.rollback()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m library migrate",
        description="Apply ordered PostgreSQL schema migrations.",
    )
    parser.add_argument("--dsn", help="database address; defaults to DSL_ALPHA_DSN")
    parser.add_argument(
        "--check",
        action="store_true",
        help="only read: say whether the migrations can be applied, and change nothing",
    )
    args = parser.parse_args()
    connection = connect(args.dsn) if args.dsn else connect()
    try:
        if args.check:
            print("\n".join([*check(connection), "nothing was changed"]))
            return
        create_schema(connection)
        print(f"database schema is now version {schema_version(connection)}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
