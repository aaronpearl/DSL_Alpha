"""An old library keeps everything it knew when it is migrated, or it is not migrated.

Version 7 is what the working library had before the overhaul. Its record of who opened the
reserved segment names a snapshot, not dates. Only the evaluations made there say which dates.
"""

from __future__ import annotations

import datetime as dt
import shutil

import pytest
from conftest import TEST_DSN

from library import LibraryError, connect, create_schema, migrate, store
from library.store import require_current_schema, required_schema_version, schema_version

SCHEMA = "an_old_library"
DAY = dt.date.fromisoformat


@pytest.fixture
def old(conn, monkeypatch, tmp_path):
    """A version 7 database with two snapshots, made by the migrations that made the real one."""
    connection = connect(TEST_DSN)
    connection.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    connection.execute(f"CREATE SCHEMA {SCHEMA}")
    connection.execute(f"SET search_path TO {SCHEMA}")
    connection.commit()
    at_version(connection, 7, monkeypatch, tmp_path)
    connection.execute(
        "INSERT INTO alpha (alpha_hash, expression, complexity, lookback) "
        "VALUES ('a', 'cs_rank(close)', 2, 0)"
    )
    for snapshot, end in ((1, "2026-08-07"), (2, "2021-11-01")):
        connection.execute(
            "INSERT INTO data_snapshot "
            "(snapshot_id, as_of, start_date, end_date, n_dates, n_tickers, content_hash) "
            "VALUES (%s, '2026-08-15', '2004-01-02', %s, 5685, 857, %s)",
            (snapshot, end, str(snapshot)),
        )
    connection.commit()
    yield connection
    connection.rollback()
    connection.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
    connection.commit()
    connection.close()


def at_version(conn, version, monkeypatch, folder):
    """Run only the first `version` migrations."""
    for path in store.MIGRATIONS_PATH.glob(f"00[1-{version}]_*.sql"):
        shutil.copy(path, folder)
    with monkeypatch.context() as patch:
        patch.setattr(store, "MIGRATIONS_PATH", folder)
        create_schema(conn)
    assert schema_version(conn) == version


def evaluated(conn, snapshot, first, last, segment="holdout"):
    conn.execute(
        "INSERT INTO evaluation (alpha_hash, snapshot_id, segment, horizon, start_date, end_date) "
        "VALUES ('a', %s, %s, 5, %s, %s)",
        (snapshot, segment, first, last),
    )
    conn.commit()


def claimed(conn, snapshot):
    conn.execute(
        "INSERT INTO holdout_access (snapshot_id, status, purpose) "
        "VALUES (%s, 'claimed', 'final review')",
        (snapshot,),
    )
    conn.commit()


def everything(conn):
    """Every row of every table, and every column there is."""
    names = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = %s ORDER BY 1, 2",
        (SCHEMA,),
    ).fetchall()
    tables = sorted({row["table_name"] for row in names})
    held = {name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in tables}
    conn.commit()
    return names, held


def exposed(conn):
    rows = conn.execute("SELECT * FROM exposed_dates ORDER BY first_date, last_date").fetchall()
    conn.commit()
    return [(row["first_date"], row["last_date"], row["purpose"]) for row in rows]


#: The closed period, which every library has on record.
CLOSED = [
    (DAY("2022-01-01"), DAY("2026-08-17"), "read as the reserved segment"),
    (DAY("2022-01-01"), None, "everything after the development period"),
]


@pytest.mark.parametrize(
    ("use", "said"),
    [
        # The two histories of the review.
        (
            [(evaluated, 1, "2019-06-03", "2022-01-12")],
            "snapshot 1: read from 2019-06-03 to 2022-01-12, which overlaps the development period",
        ),
        ([(claimed, 2)], "snapshot 2: opened, but nothing says on which dates"),
        # The same with everything recorded, one that runs backwards, and two at once.
        (
            [(claimed, 2), (evaluated, 2, "2020-03-02", "2021-11-01")],
            "snapshot 2: read from 2020-03-02 to 2021-11-01, which overlaps",
        ),
        (
            [(evaluated, 1, "2023-05-01", "2022-05-01")],
            "snapshot 1: read from 2023-05-01 to 2022-05-01, which is not a period",
        ),
        # Dates that the snapshot itself does not have: after its end, and past it.
        (
            [(claimed, 2), (evaluated, 2, "2023-01-01", "2024-01-01")],
            "snapshot 2: read from 2023-01-01 to 2024-01-01, and its own dates are "
            "2004-01-02 to 2021-11-01",
        ),
        (
            [(evaluated, 1, "2022-01-26", "2026-08-08")],
            "snapshot 1: read from 2022-01-26 to 2026-08-08, and its own dates are "
            "2004-01-02 to 2026-08-07",
        ),
        (
            [(claimed, 1), (evaluated, 2, "2021-01-04", "2021-11-01")],
            "snapshot 1: opened.*snapshot 2: read from 2021-01-04",
        ),
    ],
)
def test_an_old_use_that_cannot_be_carried_over_stops_the_migration(old, use, said):
    for record, *details in use:
        record(old, *details)
    before = everything(old)
    for attempt in (lambda: migrate.check(old), lambda: create_schema(old)):
        with pytest.raises(LibraryError, match=said):
            attempt()
        assert everything(old) == before, "it changed something before it stopped"
    assert schema_version(old) == 7


def test_an_old_use_keeps_its_own_dates_and_its_record(old):
    evaluated(old, 1, "2022-01-26", "2025-03-14")
    evaluated(old, 1, "2004-01-02", "2017-09-07", segment="train")
    claimed(old, 1)
    (was,) = old.execute("SELECT * FROM holdout_access").fetchall()
    create_schema(old)
    use = (DAY("2022-01-26"), DAY("2025-03-14"), "final review")
    assert sorted(exposed(old), key=str) == sorted([use, *CLOSED], key=str)
    (kept,) = old.execute("SELECT * FROM holdout_access").fetchall()
    assert {name: kept[name] for name in was} == was
    # Emptying the snapshots no longer empties the record with them.
    old.execute("TRUNCATE data_snapshot CASCADE")
    assert len(old.execute("SELECT * FROM holdout_access").fetchall()) == 1
    old.rollback()


def test_a_normal_version_7_library_loses_nothing(old):
    """And a second run changes nothing."""
    evaluated(old, 1, "2004-01-02", "2017-09-07", segment="train")
    old.execute(
        "INSERT INTO search_run (snapshot_id, seed, generations, population, distinct_trials, "
        "train_start, train_end, fitness_version) "
        "VALUES (1, 0, 5, 100, 900, '2004-01-02', '2017-09-07', 1)"
    )
    old.execute(
        "INSERT INTO verdict (alpha_hash, snapshot_id, accepted, n_trials) VALUES ('a', 1, true, 9)"
    )
    old.commit()
    _, before = everything(old)
    create_schema(old)
    _, after = everything(old)
    for table, rows in before.items():
        still = after[table][: len(rows)]  # migrations add rows to their own list
        kept = [{name: row[name] for name in was} for row, was in zip(still, rows, strict=True)]
        assert kept == rows, table
    assert exposed(old) == CLOSED
    assert schema_version(old) == required_schema_version()
    # What nobody recorded stays unrecorded: the search is exploratory, the verdict old.
    assert [row["offered_before"] for row in after["search_run"]] == [None]
    assert [row["judgement_id"] for row in after["verdict"]] == [None]

    create_schema(old)
    assert everything(old)[1] == after


def test_migration_11_clears_the_old_pruning_marks(old):
    """They were made by verdicts that do not say which days they read."""
    old.execute(
        "INSERT INTO alpha (alpha_hash, expression, complexity, lookback, superseded_by) "
        "VALUES ('b', 'cs_rank(open)', 2, 0, 'a')"
    )
    old.commit()
    create_schema(old)
    marks = old.execute("SELECT superseded_by FROM alpha").fetchall()
    assert [row["superseded_by"] for row in marks] == [None, None]


def test_an_empty_database_gets_the_whole_schema(old):
    old.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
    old.execute(f"CREATE SCHEMA {SCHEMA}")
    old.commit()
    assert "never set up" in migrate.check(old)[0]
    for _ in range(2):
        create_schema(old)
        assert exposed(old) == CLOSED
        assert schema_version(old) == required_schema_version()


# --- the check that only reads ------------------------------------------------


def test_the_check_says_what_would_happen_and_cannot_write(old, monkeypatch, capsys):
    evaluated(old, 1, "2022-01-26", "2025-03-14")
    before = everything(old)
    monkeypatch.setattr(migrate, "connect", lambda *dsn: old)
    monkeypatch.setattr(old, "close", lambda: None)
    monkeypatch.setattr("sys.argv", ["migrate", "--check"])
    migrate.main()
    said = capsys.readouterr().out
    assert f"schema version 7: 8 to {required_schema_version()} can be applied" in said
    assert "alpha 1, data_snapshot 2, evaluation 1" in said and "nothing was changed" in said
    assert everything(old) == before

    create_schema(old)
    migrate.main()
    assert f"schema version {required_schema_version()}: current" in capsys.readouterr().out


def test_the_check_runs_in_a_transaction_that_refuses_to_write(old, monkeypatch):
    import psycopg

    def writes(conn):
        conn.execute("UPDATE alpha SET expression = 'x'")

    monkeypatch.setattr(migrate, "schema_version", writes)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        migrate.check(old)


def test_a_library_that_lost_its_record_is_not_migrated(old, monkeypatch, tmp_path):
    """The first form of 008 dropped the old ledger, and nothing after it can bring that back."""
    at_version(old, 8, monkeypatch, tmp_path)
    old.execute("ALTER TABLE holdout_access RENAME TO gone")
    old.commit()
    before = everything(old)
    for attempt in (migrate.check, create_schema):
        with pytest.raises(LibraryError, match="earlier form of migration 008 ran here"):
            attempt(old)
        assert everything(old) == before


def test_no_command_works_on_a_library_that_lost_its_record(old):
    """Migrated all the way by an earlier checkout, it looks current."""
    create_schema(old)
    assert require_current_schema(old) == required_schema_version()
    old.execute("ALTER TABLE holdout_access RENAME TO gone")
    with pytest.raises(LibraryError, match="earlier form of migration 008 ran here"):
        require_current_schema(old)


def test_the_check_names_a_library_it_cannot_judge(conn, monkeypatch, tmp_path):
    connection = connect(TEST_DSN)
    try:
        connection.execute(f"CREATE SCHEMA {SCHEMA}")
        connection.execute(f"SET search_path TO {SCHEMA}")
        connection.commit()
        at_version(connection, 2, monkeypatch, tmp_path)
        with pytest.raises(LibraryError, match="version 2 is too old"):
            migrate.check(connection)
        connection.execute("ALTER TABLE schema_migration RENAME TO lost")
        connection.commit()
        with pytest.raises(LibraryError, match="no record of the migrations"):
            migrate.check(connection)
    finally:
        connection.rollback()
        connection.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
        connection.commit()
        connection.close()
