"""Provision the database roles the services actually connect as.

`least_privilege.sql` described a policy that nothing applied, and the dashboard's DSN
named `dslalpha_reader` — a role no code created. Bringing up that service would have
failed on a missing role, which is the same shape as every other capability in this
repository that was written, documented and never wired to a caller.

The dashboard's read-only guarantee has to be a **grant**. Its route table exposes only
GET and HEAD, but that is a claim about the code as written; a grant is enforced by the
database whatever the code does, including code somebody adds later.

Passwords come from the same mounted-secret mechanism `library.store` uses, so a
credential never reaches a command line, `docker inspect`, or the process table.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from psycopg import sql

from .store import Connection, LibraryError, connect

#: Environment variable naming the file holding the reader's password.
READER_PASSWORD_FILE = "DSL_ALPHA_READER_PASSWORD_FILE"
READER_ROLE = "dslalpha_reader"


def read_password(path: Path) -> str:
    try:
        value = path.read_text().strip()
    except OSError as exc:
        raise LibraryError(f"cannot read {path}: {exc.strerror}") from exc
    if not value:
        raise LibraryError(f"{path} is empty")
    return value


def provision_reader(conn: Connection, password: str) -> None:
    """Create or update the read-only role and grant it SELECT on everything.

    Idempotent, because provisioning runs again whenever the stack is rebuilt and a
    command that fails the second time is a command nobody runs.

    `ALTER DEFAULT PRIVILEGES` matters as much as the grant: without it a table created by
    a later migration is invisible to the dashboard, which then reports an empty campaign
    rather than an error — the most misleading failure available to a monitoring tool.
    """
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READER_ROLE,)).fetchone()

    # `CREATE ROLE` and `ALTER ROLE` do not accept parameter placeholders — PostgreSQL
    # rejects `PASSWORD $1` outright — so the password has to be a literal in the
    # statement text. `sql.Literal` quotes and escapes it properly; an f-string here would
    # be an injection vector reachable from a file on disk.
    role = sql.Identifier(READER_ROLE)
    secret = sql.Literal(password)
    if exists:
        conn.execute(sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(role, secret))
    else:
        conn.execute(sql.SQL("CREATE ROLE {} LOGIN NOINHERIT PASSWORD {}").format(role, secret))

    # The database name comes from the connection, never a literal. Hardcoding
    # `dsl_alpha` meant this died with `InvalidCatalogName` against the test database and
    # would have broken any deployment that names its database anything else — found only
    # because the role test connects for real instead of reading the SQL.
    row = conn.execute("SELECT current_database()").fetchone()
    if row is None:
        raise LibraryError("could not determine the current database")
    database = sql.Identifier(str(row["current_database"]))
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(database, role))

    for statement in (
        "GRANT USAGE ON SCHEMA public TO {}",
        "GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}",
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {}",
        # Belt and braces: revoke anything an earlier policy may have granted. A role that
        # is read-only only because nobody granted it more is not a read-only role.
        "REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON ALL TABLES IN SCHEMA public FROM {}",
        "REVOKE CREATE ON SCHEMA public FROM {}",
    ):
        conn.execute(sql.SQL(statement).format(role))
    conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m library roles",
        description="Create the read-only dashboard role and grant it SELECT.",
    )
    parser.add_argument(
        "--reader-password-file",
        type=Path,
        default=Path(os.environ.get(READER_PASSWORD_FILE, "secrets/dashboard_password")),
        help="file holding the reader's password; never passed on the command line",
    )
    args = parser.parse_args()

    connection = connect()
    try:
        provision_reader(connection, read_password(args.reader_password_file))
        print(f"role {READER_ROLE} provisioned read-only")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
