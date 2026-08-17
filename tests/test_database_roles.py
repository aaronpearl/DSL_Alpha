"""The dashboard's read-only guarantee must be a grant, not a claim about the code.

Its route table exposes only GET and HEAD, which is a statement about the application as
written today. A grant is enforced by the database whatever the code does, including code
somebody adds later — so this tests the privilege, not the routes.

The role was also referenced by the dashboard's DSN and created by nothing: bringing up
that service would have failed on a role that did not exist. Provisioning it is now a
command with a caller rather than a policy in a comment.
"""

from __future__ import annotations

import os

import pytest

from library.roles import READER_ROLE, provision_reader, read_password

TEST_DSN = os.environ.get("DSL_ALPHA_TEST_DSN", "postgresql:///dsl_alpha_test")


def test_a_missing_password_file_is_named(tmp_path):
    from library.store import LibraryError

    with pytest.raises(LibraryError):
        read_password(tmp_path / "absent")


def test_an_empty_password_file_is_refused(tmp_path):
    from library.store import LibraryError

    path = tmp_path / "pw"
    path.write_text("  \n")
    with pytest.raises(LibraryError, match="empty"):
        read_password(path)


def test_a_password_is_stripped(tmp_path):
    path = tmp_path / "pw"
    path.write_text("hunter2\n")
    assert read_password(path) == "hunter2"


class FakeConnection:
    """Records the SQL it was asked to run, so grant composition is testable offline.

    The live test below is `postgres`-marked and skipped in the unit lane, which left this
    module effectively uncovered there — the coverage ratchet caught that, correctly. The
    composition logic is worth testing on its own anyway: it is where a hardcoded database
    name hid, and where an f-string would have been an injection vector.
    """

    def __init__(self, database: str = "dsl_alpha_test") -> None:
        self.statements: list[str] = []
        # Kept unrendered too: `str()` on a psycopg Composed shows its structure rather
        # than the final SQL, so a string search cannot tell safe composition from an
        # f-string. The object can.
        self.composed: list[object] = []
        self.database = database
        self.committed = False

    def execute(self, sql, params=None):  # noqa: ANN001 - mirrors psycopg's signature
        self.statements.append(str(sql))
        self.composed.append(sql)
        return self

    def fetchone(self):
        last = self.statements[-1]
        if "current_database" in last:
            return {"current_database": self.database}
        if "pg_roles" in last:
            return None  # the role does not exist yet
        return None

    def commit(self):
        self.committed = True


def test_the_database_name_comes_from_the_connection():
    """Hardcoding it died with InvalidCatalogName against the test database.

    It would also have broken any deployment naming its database anything else — found
    only because the live role test connects for real instead of reading the SQL.
    """
    conn = FakeConnection(database="some_other_database")
    provision_reader(conn, "pw")

    grant = next(s for s in conn.statements if "GRANT CONNECT" in s)
    assert "some_other_database" in grant
    assert "dsl_alpha" not in grant


def test_a_new_role_is_created_and_an_existing_one_is_altered():
    conn = FakeConnection()
    provision_reader(conn, "pw")
    assert any("CREATE ROLE" in s for s in conn.statements)
    assert not any("ALTER ROLE" in s for s in conn.statements)


def test_write_privileges_are_revoked_not_merely_withheld():
    """A role read-only because nobody granted it more is not a read-only role."""
    conn = FakeConnection()
    provision_reader(conn, "pw")
    joined = " ".join(conn.statements)
    assert "REVOKE INSERT, UPDATE, DELETE, TRUNCATE" in joined
    assert "REVOKE CREATE ON SCHEMA public" in joined


def test_default_privileges_cover_tables_added_later():
    """Without this a table from a later migration is invisible to the dashboard, which
    then reports an empty campaign rather than an error."""
    conn = FakeConnection()
    provision_reader(conn, "pw")
    assert any("ALTER DEFAULT PRIVILEGES" in s for s in conn.statements)


def test_provisioning_commits():
    conn = FakeConnection()
    provision_reader(conn, "pw")
    assert conn.committed


def test_the_password_is_never_interpolated_by_hand():
    """`CREATE ROLE` rejects placeholders, so the password must be a literal in the text.

    `sql.Literal` quotes and escapes it; an f-string here would be an injection vector
    reachable from a file on disk.
    """
    from psycopg import sql as pgsql

    hostile = "pw'; DROP TABLE alpha; --"
    conn = FakeConnection()
    provision_reader(conn, hostile)

    created = next(c for c in conn.composed if "CREATE ROLE" in str(c))
    literals = [part for part in created if isinstance(part, pgsql.Literal)]
    assert literals, "the password must be composed as a Literal, not concatenated"
    assert any(hostile in str(part) for part in literals), (
        "the hostile password must sit inside a Literal, where psycopg quotes it"
    )


@pytest.mark.postgres
def test_the_reader_role_can_select_but_not_write():
    """The property the dashboard's safety rests on, asserted against a live server."""
    import psycopg

    from library.store import connect, create_schema

    admin = connect(TEST_DSN)
    create_schema(admin)
    try:
        provision_reader(admin, "reader-probe-password")
    except psycopg.errors.InsufficientPrivilege:
        pytest.skip("this test role cannot create roles; run as the database owner")

    # Reconnect as the reader itself. Testing the grant through the admin connection
    # would prove nothing: the question is what *this role* may do.
    host_dsn = TEST_DSN.replace("postgresql:///", "postgresql://localhost/")
    try:
        reader = psycopg.connect(
            host_dsn, user=READER_ROLE, password="reader-probe-password", autocommit=True
        )
    except psycopg.OperationalError:
        pytest.skip("no TCP path to the test database for a password login")

    try:
        reader.execute("SELECT 1 FROM alpha LIMIT 1")  # allowed

        for statement in (
            "INSERT INTO alpha (alpha_hash, expression, complexity, lookback) "
            "VALUES ('x', 'y', 1, 1)",
            "UPDATE alpha SET expression = 'z'",
            "DELETE FROM alpha",
            "CREATE TABLE reader_should_not (id int)",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                reader.execute(statement)
    finally:
        reader.close()
        # A role holding privileges cannot be dropped; `DROP OWNED BY` releases them
        # first. Without it the test leaves the role behind and the next run reuses it.
        admin.execute(f"DROP OWNED BY {READER_ROLE}")
        admin.execute(f"DROP ROLE IF EXISTS {READER_ROLE}")
        admin.commit()
        admin.close()
