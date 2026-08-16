"""Apply ordered schema migrations using the database-owner connection."""

from __future__ import annotations

import argparse

from .store import connect, create_schema, schema_version


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m library migrate",
        description="Apply ordered PostgreSQL schema migrations.",
    )
    parser.add_argument("--dsn", help="migration-owner DSN; defaults to DSL_ALPHA_DSN")
    args = parser.parse_args()
    connection = connect(args.dsn) if args.dsn else connect()
    try:
        create_schema(connection)
        print(f"database schema is now version {schema_version(connection)}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
