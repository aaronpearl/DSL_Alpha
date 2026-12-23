"""The dates after the development period cannot be loaded, scored, claimed or forgotten.

Closure follows the dates. A new download of the same sessions is a new snapshot, and it
must not come with a fresh permission to look at them.
"""

import ast
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from conftest import make_context, published

import data.panels_io
from data.panels_io import load_context, load_factors
from library import LibraryError, require_unexposed

DEVELOPMENT_END = pd.Timestamp("2021-12-31")


def crossing(seed=0, n_dates=300):
    """A synthetic panel with its last 60 sessions after the development period."""
    ctx = make_context(seed=seed, n_dates=n_dates)
    index = pd.bdate_range(end="2022-03-25", periods=n_dates)
    for frame in (*ctx.panels.values(), *ctx.market.values(), ctx.sectors):
        frame.index = index
    assert (index > DEVELOPMENT_END).sum() == 60
    return ctx


# --- loading ------------------------------------------------------------------


def test_a_loaded_panel_ends_with_the_development_period(tmp_path):
    ctx = crossing()
    snapshot = published(ctx, tmp_path)
    loaded = load_context(snapshot)
    assert loaded.index[-1] == DEVELOPMENT_END
    assert len(loaded.index) == 240
    for frame in (*loaded.panels.values(), *loaded.market.values(), loaded.sectors):
        assert frame.index.equals(loaded.index)
    assert load_factors(snapshot).index[-1] == DEVELOPMENT_END


def test_nothing_that_is_loaded_depends_on_a_later_row(tmp_path):
    ctx = crossing()
    before = load_context(published(ctx, tmp_path / "a"))
    for name in ("open", "high", "low", "close", "volume"):
        ctx.panels[name].iloc[240:] *= 3.0
    ctx.market["vix"].iloc[240:] = 99.0
    after = load_context(published(ctx, tmp_path / "b"))
    for name, frame in before.panels.items():
        pd.testing.assert_frame_equal(frame, after.panels[name])
    for name, series in before.market.items():
        pd.testing.assert_series_equal(series, after.market[name])


# --- commands -----------------------------------------------------------------


class DoorOpened(Exception):
    """A command got past its arguments."""


@pytest.mark.parametrize(
    "module",
    [
        "library.reset",
        "library.show",
        "library.validate",
        "research.__main__",
        "research.search_space",
        "research.strategy",
        "benchmarks.bakeoff",
    ],
)
def test_every_command_refuses_the_segment(monkeypatch, capsys, module):
    import importlib

    def opened(*args, **kwargs):
        raise DoorOpened(module)

    command = importlib.import_module(module)
    monkeypatch.setattr("library.store.connect", opened)
    monkeypatch.setattr(data.panels_io, "load_context", opened)
    monkeypatch.setattr(data.panels_io, "latest_snapshot", opened)
    for name in ("connect", "load_context", "latest_snapshot"):
        if hasattr(command, name):
            monkeypatch.setattr(command, name, opened)
    monkeypatch.setattr("sys.argv", [module, "--segment", "holdout"])
    with pytest.raises(SystemExit) as stopped:
        command.main()
    assert stopped.value.code == 2
    assert "--segment" in capsys.readouterr().err


def test_no_production_code_names_the_segment():
    """Not as a choice, an argument or a row to write. `split_context` cuts by position."""
    named = []
    for package in ("data", "dsl", "search", "validation", "ensemble", "library", "research"):
        for path in Path(package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and node.value == "holdout":
                    named.append(f"{path}:{node.lineno}")
    assert named == []


# --- the record ---------------------------------------------------------------


def exposed(conn):
    rows = conn.execute("SELECT * FROM exposed_dates ORDER BY first_date, last_date").fetchall()
    conn.commit()
    return rows


def test_the_old_reserve_is_on_record_in_every_database(conn):
    was_read, closed = exposed(conn)
    assert was_read["first_date"] == closed["first_date"] == dt.date(2022, 1, 1)
    assert was_read["last_date"] >= dt.date(2026, 8, 17)
    assert closed["last_date"] is None


@pytest.mark.parametrize("day", ["2022-01-03", "2026-08-17", "2026-08-18", "2041-05-01"])
def test_every_day_after_the_development_period_is_closed_with_no_end(conn, day):
    """The record used to end with the last download, which left the next one open."""
    sessions = pd.DatetimeIndex(["2021-12-31", day])
    with pytest.raises(LibraryError, match=f"{day} to {day} are closed"):
        require_unexposed(conn, sessions)
    require_unexposed(conn, sessions[:1])


def test_a_refreshed_snapshot_of_the_same_dates_is_refused(conn):
    from library import record_snapshot

    for seed, as_of in ((0, "2026-08-17"), (1, "2027-01-04")):
        with pytest.raises(LibraryError, match="2022-01-03 to 2022-03-25 are closed"):
            record_snapshot(conn, crossing(seed).panels, pd.Timestamp(as_of))
    assert conn.execute("SELECT count(*) AS n FROM data_snapshot").fetchone()["n"] == 0


def test_validation_and_the_strategy_test_refuse_a_panel_that_reaches_them(conn, monkeypatch):
    from library import validate
    from research import strategy

    rows = pd.DataFrame({"alpha_hash": ["a"], "expression": ["cs_rank(close)"]})
    monkeypatch.setattr(validate, "candidates", lambda *args: rows)
    with pytest.raises(LibraryError, match="are closed"):
        validate.validate_library(
            conn, crossing(), pd.Timestamp("2026-08-17"), factors=pd.DataFrame()
        )
    with pytest.raises(LibraryError, match="are closed"):
        strategy.assess(conn, crossing())


def test_a_reset_leaves_the_record_alone(conn):
    from library.reset import reset_database

    before = exposed(conn)
    reset_database(conn)
    assert exposed(conn) == before != []


@pytest.mark.parametrize("name", ["dsl_alpha", "dsl_alpha_test_copy"])
def test_only_a_test_database_can_be_reset(monkeypatch, tmp_path, name):
    from library import reset

    def execute(*args, **kwargs):
        raise DoorOpened("the database was touched")

    checkpoint = tmp_path / "loop.json"
    checkpoint.write_text("{}")
    conn = SimpleNamespace(info=SimpleNamespace(dbname=name), execute=execute)
    monkeypatch.setattr(reset, "connect", lambda: conn)
    monkeypatch.setattr(reset, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["reset", "--yes"])
    with pytest.raises(LibraryError, match=f"{name} is not a test database"):
        reset.main()
    with pytest.raises(LibraryError, match=f"{name} is not a test database"):
        reset.reset_database(conn)
    assert checkpoint.exists()


def test_old_claims_become_date_ranges(conn):
    """The ledger was keyed by snapshot. What it recorded is kept, as dates."""
    old = Path("library/migrations/002_holdout_access.sql").read_text()
    new = Path("library/migrations/008_exposed_dates.sql").read_text()
    try:
        # In a scratch schema that disappears with the transaction.
        conn.execute("CREATE SCHEMA before_008")
        conn.execute("SET LOCAL search_path TO before_008")
        conn.execute("CREATE TABLE data_snapshot (snapshot_id INT PRIMARY KEY, end_date DATE)")
        conn.execute("CREATE TABLE evaluation (snapshot_id INT, segment TEXT, created_at DATE)")
        conn.execute("INSERT INTO data_snapshot VALUES (1, '2026-08-07'), (2, '2026-09-30')")
        conn.execute(old)
        conn.execute(
            "INSERT INTO holdout_access (snapshot_id, status, purpose) "
            "VALUES (2, 'claimed', 'final review')"
        )
        conn.execute(new)
        rows = conn.execute("SELECT * FROM exposed_dates ORDER BY last_date").fetchall()
    finally:
        conn.rollback()
    assert [(r["first_date"], r["last_date"], r["purpose"]) for r in rows] == [
        (dt.date(2022, 1, 1), dt.date(2026, 9, 30), "final review"),
        (dt.date(2022, 1, 1), dt.date(2026, 9, 30), "read as the reserved segment"),
    ]
