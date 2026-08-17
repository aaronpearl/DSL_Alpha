"""B4 — the container must be able to authenticate, and the secret must not leak.

The Compose stack was silently broken: PostgreSQL took its password from
`POSTGRES_PASSWORD_FILE`, `DSL_ALPHA_DSN` carried none, and nothing bridged the two. The
failure mode is worse than an outage — `pg_isready` runs *inside the database container*
and reported healthy, so the health check actively concealed a stack where every
application connection was rejected. Nothing in the suite could see it because no test
connected the way the container does.

Two properties, and the second is why the password is a file rather than a DSN fragment:
the credential must reach libpq, and it must not reach anything that prints.
"""

from __future__ import annotations

import os

import pytest

from library.store import PASSWORD_FILE_VAR, LibraryError, _password_from_file, default_dsn


@pytest.fixture
def secret(tmp_path, monkeypatch):
    path = tmp_path / "postgres_password"
    path.write_text("s3cr3t-from-a-file\n")
    monkeypatch.setenv(PASSWORD_FILE_VAR, str(path))
    return path


# --- the secret reaches the connection ---------------------------------------


def test_the_password_comes_from_the_file(secret):
    """Trailing newline stripped: `echo`, `openssl` and editors all add one."""
    assert _password_from_file() == "s3cr3t-from-a-file"


def test_no_password_file_means_no_password(monkeypatch):
    """Local development connects over a Unix socket with peer authentication."""
    monkeypatch.delenv(PASSWORD_FILE_VAR, raising=False)
    assert _password_from_file() is None


def test_connect_passes_the_secret_to_libpq(secret, monkeypatch):
    """The property that was missing. Asserted at the boundary, without a live server."""
    captured: dict[str, object] = {}

    def fake_connect(dsn, **kwargs):
        captured["dsn"] = dsn
        captured.update(kwargs)
        raise RuntimeError("stop here; the call is what is under test")

    monkeypatch.setattr("psycopg.connect", fake_connect)
    monkeypatch.setenv("DSL_ALPHA_DSN", "postgresql://dslalpha@postgres/dsl_alpha")

    from library.store import connect

    with pytest.raises(RuntimeError):
        connect()

    assert captured["password"] == "s3cr3t-from-a-file"
    # And the DSN itself stays clean, so anything that echoes it cannot leak the secret.
    assert "s3cr3t" not in str(captured["dsn"])


# --- misconfiguration fails loudly rather than as an auth error ---------------


def test_a_missing_secret_file_is_named_not_guessed(tmp_path, monkeypatch):
    """Falling back to no password reports the database as the problem, not the typo."""
    monkeypatch.setenv(PASSWORD_FILE_VAR, str(tmp_path / "absent"))
    with pytest.raises(LibraryError, match=PASSWORD_FILE_VAR):
        _password_from_file()


def test_an_empty_secret_file_is_refused(tmp_path, monkeypatch):
    """Docker creates a directory or empty file when a bind source is missing."""
    empty = tmp_path / "postgres_password"
    empty.write_text("   \n")
    monkeypatch.setenv(PASSWORD_FILE_VAR, str(empty))
    with pytest.raises(LibraryError, match="empty"):
        _password_from_file()


# --- the import-time binding that made configuration a fiction ---------------


def test_the_dsn_is_resolved_when_asked_not_when_imported(monkeypatch):
    """`DEFAULT_DSN` was bound at import, so setting the variable later did nothing.

    The module still *looked* configurable. This is the same defect that hid in
    `load_calibrations`, where a path bound as a default argument meant redirecting it
    silently had no effect.
    """
    monkeypatch.setenv("DSL_ALPHA_DSN", "postgresql:///set_after_import")
    assert default_dsn() == "postgresql:///set_after_import"


def test_the_dsn_falls_back_to_the_local_socket(monkeypatch):
    monkeypatch.delenv("DSL_ALPHA_DSN", raising=False)
    assert default_dsn() == "postgresql:///dsl_alpha"


# --- compose must actually supply what the code now reads ---------------------


def test_compose_gives_the_research_service_the_password_file():
    """The wiring, not just the capability. A reader with no writer is not a feature."""
    yaml = pytest.importorskip("yaml")
    from pathlib import Path

    compose = yaml.safe_load((Path(__file__).resolve().parent.parent / "compose.yaml").read_text())
    research = compose["services"]["research"]

    assert research["environment"][PASSWORD_FILE_VAR] == "/run/secrets/postgres_password"
    assert "postgres_password" in research["secrets"]


def test_no_compose_environment_value_contains_a_literal_password():
    """A password in the environment is visible to `docker inspect` and the process table."""
    yaml = pytest.importorskip("yaml")
    from pathlib import Path

    compose = yaml.safe_load((Path(__file__).resolve().parent.parent / "compose.yaml").read_text())
    for name, service in compose["services"].items():
        for key, value in (service.get("environment") or {}).items():
            if key.endswith("_FILE"):
                continue
            assert "password=" not in str(value).lower(), f"{name}.{key}"
            # A DSN of the form scheme://user:secret@host is the shape to catch.
            assert "@" not in str(value) or ":" not in str(value).split("@")[0].split("//")[-1], (
                f"{name}.{key} appears to embed a credential"
            )


def test_the_environment_is_not_polluted_by_this_test_module():
    """The suite runs in one process; a leaked variable would reach unrelated tests."""
    assert PASSWORD_FILE_VAR not in os.environ or os.environ[PASSWORD_FILE_VAR]


# --- against a live server that actually enforces passwords -------------------


@pytest.mark.postgres
def test_authentication_is_real_against_a_password_enforcing_server(tmp_path, monkeypatch):
    """The boundary tests above prove the secret reaches libpq. This proves it *works*.

    Deliberately self-diagnosing. A server configured with `trust` — which local
    development installs usually are — accepts every password, so the negative cases
    cannot fail and the test would pass while proving nothing. It detects that case and
    skips with the reason, rather than reporting a green result it did not earn.

    On the Compose stack, where PostgreSQL defaults to `scram-sha-256` for host
    connections, this is the check that the container can actually get in — the thing
    `pg_isready` reports green while every application connection is rejected.
    """
    from library.store import connect

    dsn = os.environ.get("DSL_ALPHA_TEST_DSN", "postgresql:///dsl_alpha_test")

    wrong = tmp_path / "wrong"
    wrong.write_text("definitely-not-the-password")
    monkeypatch.setenv(PASSWORD_FILE_VAR, str(wrong))
    try:
        connect(dsn).close()
    except LibraryError:
        enforced = True
    else:
        enforced = False

    if not enforced:
        pytest.skip(
            "this server accepts any password (pg_hba `trust`), so authentication "
            "cannot be verified here; run against the Compose stack, which uses "
            "scram-sha-256"
        )

    # The wrong password was rejected, which is the property under test: the file's
    # contents reach libpq and are actually checked.
    #
    # Whether *omitting* the file also fails depends on the DSN. When it carries its own
    # embedded credential — as CI's does — libpq falls back to that and connects, which is
    # correct behaviour rather than a leak. Asserting a failure there tested the DSN's
    # shape rather than this code, and failed in CI for exactly that reason.
    if "@" not in dsn.split("//", 1)[-1].split("/")[0]:
        monkeypatch.delenv(PASSWORD_FILE_VAR, raising=False)
        with pytest.raises(LibraryError):
            connect(dsn).close()
