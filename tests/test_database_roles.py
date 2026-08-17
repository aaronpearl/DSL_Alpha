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
