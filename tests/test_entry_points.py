"""The command-line surfaces, which had no tests at all.

Four modules carried **zero** coverage: `library/__main__.py`, `library/migrate.py`,
`search/calibration.py`, and most of `research/logging_setup.py`. That is not a
percentage problem. `migrate` applies schema changes with the owner role, `reset` empties
the library, and the dispatcher decides which of them runs — so the untested surface was
the destructive one, and the repository has already lost a library once to a command that
pointed at the wrong database.

`run_loop` had the same shape earlier: no test, and five `log.info(..., flush=True)` calls
reached a release and broke every run. An entry point is the one place where a trivial
mistake reaches a user immediately.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

# --- the dispatcher decides which destructive command runs --------------------


@pytest.fixture
def dispatch(monkeypatch):
    """Run `python -m library <argv>` and report which subcommand was invoked."""
    import library.__main__ as entry

    def run(argv: list[str]) -> str | None:
        called: dict[str, bool] = {}
        for name in ("show", "prune", "validate", "reset", "migrate"):
            module = __import__(f"library.{name}", fromlist=["main"])
            monkeypatch.setattr(
                module, "main", lambda n=name: called.__setitem__(n, True), raising=False
            )
        monkeypatch.setattr(sys, "argv", ["python -m library", *argv])
        entry.main()
        return next(iter(called), None)

    return run


@pytest.mark.parametrize("command", ["show", "prune", "validate", "reset", "migrate"])
def test_each_command_reaches_its_own_module(dispatch, command):
    assert dispatch([command]) == command


def test_an_unknown_command_runs_nothing(dispatch, capsys):
    """It must not fall through to a default — the default would be destructive."""
    assert dispatch(["destroy-everything"]) is None
    assert "unknown command" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["-h"], ["--help"]])
def test_help_runs_nothing(dispatch, argv, capsys):
    assert dispatch(argv) is None
    assert "python -m library" in capsys.readouterr().out


def test_the_subcommand_keeps_its_own_arguments(monkeypatch):
    """`prune --dry-run` must not lose `--dry-run` on the way through the dispatcher."""
    import library.__main__ as entry
    import library.prune as prune

    seen: dict[str, list[str]] = {}
    monkeypatch.setattr(prune, "main", lambda: seen.__setitem__("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["python -m library", "prune", "--dry-run"])
    entry.main()

    assert seen["argv"][1:] == ["--dry-run"]
    assert seen["argv"][0] == "python -m library prune", "argparse prints prog on error"


# --- migrate runs schema changes with the owner role --------------------------


def test_migrate_applies_the_schema_and_reports_the_version(monkeypatch, capsys):
    import library.migrate as migrate

    events: list[str] = []

    class FakeConnection:
        def close(self):
            events.append("closed")

    monkeypatch.setattr(migrate, "connect", lambda *a: FakeConnection())
    monkeypatch.setattr(migrate, "create_schema", lambda c: events.append("migrated"))
    monkeypatch.setattr(migrate, "schema_version", lambda c: 7)
    monkeypatch.setattr(sys, "argv", ["migrate"])

    migrate.main()

    assert events == ["migrated", "closed"]
    assert "version 7" in capsys.readouterr().out


def test_migrate_closes_the_connection_even_when_it_fails(monkeypatch):
    """A migration that dies holding the owner connection blocks the next attempt."""
    import library.migrate as migrate

    closed: list[bool] = []

    class FakeConnection:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(migrate, "connect", lambda *a: FakeConnection())
    monkeypatch.setattr(
        migrate, "create_schema", lambda c: (_ for _ in ()).throw(RuntimeError("bad sql"))
    )
    monkeypatch.setattr(sys, "argv", ["migrate"])

    with pytest.raises(RuntimeError):
        migrate.main()
    assert closed == [True]


def test_migrate_uses_the_supplied_owner_dsn(monkeypatch, capsys):
    """Migrations run as the owner; the runtime role must not be able to apply them."""
    import library.migrate as migrate

    used: list[str] = []

    class FakeConnection:
        def close(self):
            pass

    monkeypatch.setattr(migrate, "connect", lambda *a: (used.extend(a), FakeConnection())[1])
    monkeypatch.setattr(migrate, "create_schema", lambda c: None)
    monkeypatch.setattr(migrate, "schema_version", lambda c: 7)
    monkeypatch.setattr(sys, "argv", ["migrate", "--dsn", "postgresql:///owner"])

    migrate.main()
    assert used == ["postgresql:///owner"]


# --- logging, which the worker pool re-imports --------------------------------


@pytest.fixture
def clean_root():
    """Restore the root logger, since these tests attach handlers to a global."""
    root = logging.getLogger()
    before = list(root.handlers)
    level = root.level
    yield root
    root.handlers = before
    root.setLevel(level)
    for attribute in ("_dsl_alpha_path",):
        if hasattr(root, attribute):
            delattr(root, attribute)


def test_configure_attaches_handlers_and_returns_the_path(clean_root, tmp_path, monkeypatch):
    import research.logging_setup as setup

    monkeypatch.setattr(setup, "LOG_DIR", tmp_path / "logs")
    path = setup.configure(name="probe")

    assert path is not None and path.exists()
    assert any(getattr(h, "_dsl_alpha", False) for h in clean_root.handlers)


def test_configure_is_idempotent(clean_root, tmp_path, monkeypatch):
    """The worker pool re-imports the entry point; a second call must not double lines.

    Doubling is not cosmetic here — it makes a per-generation log unreadable exactly when
    a long campaign needs reading back.
    """
    import research.logging_setup as setup

    monkeypatch.setattr(setup, "LOG_DIR", tmp_path / "logs")
    first = setup.configure(name="probe")
    count = len(clean_root.handlers)
    second = setup.configure(name="probe")

    assert len(clean_root.handlers) == count, "a second call added handlers"
    assert first == second


def test_configure_can_stay_off_disk(clean_root, tmp_path, monkeypatch):
    """A read-only or full filesystem must not stop a run from logging to the console."""
    import research.logging_setup as setup

    monkeypatch.setattr(setup, "LOG_DIR", tmp_path / "logs")
    assert setup.configure(name="probe", to_file=False) is None
    assert any(getattr(h, "_dsl_alpha", False) for h in clean_root.handlers)


# --- the null the search actually faces ---------------------------------------


def test_the_generator_null_scores_draws_not_noise(ctx):
    """The bar belongs at the top of *drawn* scores, not of an i.i.d. noise distribution.

    A search makes thousands of draws and keeps the best, so calibrating against i.i.d.
    noise sets a much easier bar than the one the search actually clears.
    """
    from search.calibration import random_alpha_null

    scores = random_alpha_null(ctx, horizon=5, n_iter=12, seed=0)

    assert scores.size > 0, "no draw survived; the null would be uncomputable"
    assert (scores >= 0).all(), "the null is built from absolute ICIR"
    import numpy as np

    assert np.isfinite(scores).all(), "a non-finite draw must be dropped, not recorded"


def test_the_generator_null_is_deterministic_for_a_seed(ctx):
    import numpy as np

    from search.calibration import random_alpha_null

    first = random_alpha_null(ctx, horizon=5, n_iter=8, seed=3)
    second = random_alpha_null(ctx, horizon=5, n_iter=8, seed=3)
    np.testing.assert_array_equal(first, second)


def test_an_unevaluable_draw_is_skipped_rather_than_scored(ctx, monkeypatch):
    """A draw that cannot be evaluated is not evidence in either direction."""

    import search.calibration as calibration

    monkeypatch.setattr(
        calibration, "evaluate_alpha", lambda *a: (_ for _ in ()).throw(ValueError("nope"))
    )
    assert random_alpha_null_size(calibration, ctx) == 0


def random_alpha_null_size(calibration, ctx) -> int:
    return calibration.random_alpha_null(ctx, horizon=5, n_iter=5, seed=0).size


# --- the lock files that CI installs and audits --------------------------------


@pytest.mark.parametrize("name", ["requirements-lock.txt", "requirements-runtime.lock"])
def test_every_locked_requirement_carries_a_hash(name):
    lines = (Path(__file__).parent.parent / name).read_text().splitlines()
    pinned = [i for i, line in enumerate(lines) if "==" in line and not line.startswith((" ", "#"))]
    assert pinned, f"{name} pins nothing"
    bare = [lines[i] for i in pinned if "--hash=sha256:" not in lines[i + 1]]
    assert not bare, f"pinned without a hash: {bare}"
