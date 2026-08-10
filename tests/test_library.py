"""The alpha library.

Postgres-backed tests skip when no server is reachable, so CI stays green without one.
The pure functions — fingerprinting, NaN coercion — are always exercised.

The load-bearing test is `test_a_restated_panel_gets_a_new_snapshot`: a metric recorded
against "the data" rather than a specific version of it cannot be reproduced, and Tiingo
restates history on every corporate action.
"""

import os

import numpy as np
import pandas as pd
import pytest

from dsl import expr_hash, parse
from library import LibraryError, panel_fingerprint
from library.store import _f, _i

pytest_plugins = ()


def _panels(seed: int = 0, n_dates: int = 30, n_names: int = 5, bump: float = 0.0):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n_dates)))
    cols = [f"T{i}" for i in range(n_names)]
    close = pd.DataFrame(100 + rng.normal(0, 1, (n_dates, n_names)) + bump, index=idx, columns=cols)
    return {"close": close, "volume": close * 10}


TABLES = (
    "alpha_correlation",
    "verdict",
    "evaluation",
    "search_result",
    "search_run",
    "alpha",
    "data_snapshot",
)


#: Tests truncate, so they must never touch the working library. Overridable for CI.
TEST_DSN = os.environ.get("DSL_ALPHA_TEST_DSN", "postgresql:///dsl_alpha_test")


@pytest.fixture
def conn():
    """A clean library per test, in a database reserved for tests.

    The store commits inside each `record_*` call, so wrapping a test in a transaction
    and rolling back isolates nothing — the rows are already durable. Truncating is what
    actually gives each test an empty database, which is exactly why this must point at
    a separate database: pointed at the working library, running the suite would destroy
    every alpha ever found.
    """
    pytest.importorskip("psycopg")
    from library import connect, create_schema

    try:
        connection = connect(TEST_DSN)
    except LibraryError as exc:
        pytest.skip(f"no PostgreSQL test database available: {exc}")
    try:
        create_schema(connection)
        connection.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
        connection.commit()
        yield connection
    finally:
        connection.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
        connection.commit()
        connection.close()


# --- pure helpers ------------------------------------------------------------


def test_nan_and_infinity_become_null():
    """SQL should see NULL for an absent measurement, not a float that lies."""
    assert _f(float("nan")) is None
    assert _f(float("inf")) is None
    assert _f(None) is None
    assert _f(1.5) == 1.5
    assert _i(float("nan")) is None
    assert _i(3.0) == 3


def test_fingerprint_is_stable_and_content_sensitive():
    assert panel_fingerprint(_panels(0)) == panel_fingerprint(_panels(0))
    assert panel_fingerprint(_panels(0)) != panel_fingerprint(_panels(0, bump=0.01))
    assert panel_fingerprint(_panels(0)) != panel_fingerprint(_panels(0, n_dates=31))


def test_fingerprint_notices_a_renamed_column():
    a = _panels(0)
    b = {k: v.rename(columns={"T0": "ZZ"}) for k, v in a.items()}
    assert panel_fingerprint(a) != panel_fingerprint(b)


# --- persistence -------------------------------------------------------------


def test_schema_has_every_table(conn):
    rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()
    names = {r["tablename"] for r in rows}
    assert {
        "alpha",
        "data_snapshot",
        "search_run",
        "search_result",
        "evaluation",
        "verdict",
        "alpha_correlation",
    } <= names


def test_the_same_expression_is_one_alpha(conn):
    """Identity is the canonical expression, so a rediscovery is not a new alpha."""
    from library import record_alpha

    a = record_alpha(conn, parse("cs_rank(ts_returns(close, 5))"))
    b = record_alpha(conn, parse("cs_rank(ts_returns(close, 5))"))
    assert a == b == expr_hash(parse("cs_rank(ts_returns(close, 5))"))
    count = conn.execute("SELECT count(*) AS n FROM alpha").fetchone()["n"]
    assert count == 1


def test_a_restated_panel_gets_a_new_snapshot(conn):
    """Corporate actions restate history; a metric must name the version it used."""
    from library import record_snapshot

    as_of = pd.Timestamp("2026-01-01")
    first = record_snapshot(conn, _panels(0), as_of)
    same = record_snapshot(conn, _panels(0), as_of)
    restated = record_snapshot(conn, _panels(0, bump=0.5), as_of)

    assert first.snapshot_id == same.snapshot_id, "identical content is one snapshot"
    assert restated.snapshot_id != first.snapshot_id, "restated content must differ"


def test_evaluations_are_scoped_to_a_segment(conn):
    """An in-sample number and a holdout number are different claims."""
    from library import record_alpha, record_evaluation, record_snapshot

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    alpha_hash = record_alpha(conn, parse("cs_rank(close)"))
    idx = _panels(0)["close"].index

    record_evaluation(conn, alpha_hash, snapshot, "train", 5, idx, {"icir": 0.20})
    record_evaluation(conn, alpha_hash, snapshot, "holdout", 5, idx, {"icir": 0.03})

    rows = conn.execute(
        "SELECT segment, icir FROM evaluation WHERE alpha_hash = %s ORDER BY segment",
        (alpha_hash,),
    ).fetchall()
    assert {r["segment"]: r["icir"] for r in rows} == {"holdout": 0.03, "train": 0.20}


def test_an_unknown_segment_is_refused(conn):
    from library import record_alpha, record_evaluation, record_snapshot

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    alpha_hash = record_alpha(conn, parse("cs_rank(close)"))
    with pytest.raises(LibraryError, match="unknown segment"):
        record_evaluation(conn, alpha_hash, snapshot, "test", 5, _panels(0)["close"].index, {})


def test_rejections_are_kept_and_summarised(conn):
    """A library of only successes cannot show which gate is doing the work."""
    from library import record_snapshot, record_verdict, rejection_summary
    from validation import Verdict

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    for expression, reason in [
        ("cs_rank(close)", "weak out-of-sample ic"),
        ("cs_rank(volume)", "weak out-of-sample ic"),
        ("cs_rank(ts_returns(close, 5))", "fails multiple-testing correction"),
    ]:
        record_verdict(
            conn,
            Verdict(expression=expression, alpha_hash="", accepted=False, rejected_by=reason),
            snapshot,
            n_trials=500,
        )
    summary = rejection_summary(conn).set_index("rejected_by")["n"]
    assert summary["weak out-of-sample ic"] == 2
    assert summary["fails multiple-testing correction"] == 1


def test_accepted_alphas_are_retrievable(conn):
    from library import accepted_alphas, record_snapshot, record_verdict
    from validation import Verdict

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    record_verdict(
        conn,
        Verdict(
            expression="cs_rank(ts_returns(close, 5))",
            alpha_hash="",
            accepted=True,
            oos_icir=0.06,
            deflated_sharpe=0.97,
        ),
        snapshot,
        n_trials=1200,
    )
    record_verdict(
        conn,
        Verdict(
            expression="cs_rank(close)",
            alpha_hash="",
            accepted=False,
            rejected_by="weak out-of-sample ic",
        ),
        snapshot,
        n_trials=1200,
    )
    out = accepted_alphas(conn)
    assert len(out) == 1
    assert out.iloc[0]["expression"] == "cs_rank(ts_returns(close, 5))"
    assert out.iloc[0]["n_trials"] == 1200


def test_nan_metrics_are_stored_as_null(conn):
    from library import record_snapshot, record_verdict
    from validation import Verdict

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    record_verdict(
        conn,
        Verdict(
            expression="cs_rank(close)",
            alpha_hash="",
            accepted=False,
            rejected_by="evaluation",
            oos_icir=float("nan"),
        ),
        snapshot,
        n_trials=10,
    )
    row = conn.execute("SELECT oos_icir FROM verdict").fetchone()
    assert row["oos_icir"] is None


def test_a_search_run_records_its_trial_count(conn):
    """Without the trial count an alpha cannot be corrected for selection bias."""
    from library import record_search_run, record_snapshot
    from search.evolve import EvolutionResult, Individual
    from search.fitness import Fitness

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    result = EvolutionResult(
        best=[Individual(parse("cs_rank(close)"), Fitness(value=0.1, icir=0.2))],
        trials=4321,
    )
    run_id = record_search_run(
        conn,
        snapshot,
        result,
        _panels(0)["close"].index,
        seed=1,
        generations=10,
        population=50,
    )
    row = conn.execute(
        "SELECT distinct_trials FROM search_run WHERE run_id = %s", (run_id,)
    ).fetchone()
    assert row["distinct_trials"] == 4321
    stored = conn.execute("SELECT count(*) AS n FROM search_result").fetchone()["n"]
    assert stored == 1


def test_tests_never_point_at_the_working_library():
    """A guard, because the suite truncates.

    Running the tests against the working library would destroy every alpha ever found —
    which is exactly what happened once before this separation existed.
    """
    from library.store import DEFAULT_DSN

    assert TEST_DSN != DEFAULT_DSN
    assert "test" in TEST_DSN


# --- pruning correlated alphas -----------------------------------------------


def _corr_context(seed=0, n_dates=260):
    """A panel small enough to evaluate quickly in a test."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    return make_context(seed=seed, n_dates=n_dates)


def test_pruning_supersedes_the_weaker_of_a_correlated_pair(conn):
    """A converging search produces families; the library should keep one of each."""
    from library import record_alpha
    from library.prune import ensure_column, prune_correlated

    ctx = _corr_context()
    ensure_column(conn)
    # Two windows of the same idea: highly correlated. Plus one unrelated alpha.
    strong = record_alpha(conn, parse("cs_rank(ts_mean(close, 20))"))
    twin = record_alpha(conn, parse("cs_rank(ts_mean(close, 21))"))
    other = record_alpha(conn, parse("cs_rank(ts_returns(volume, 5))"))
    conn.commit()

    report = prune_correlated(conn, ctx, threshold=0.8)
    assert report.superseded >= 1, "near-duplicate windows should collapse"

    rows = {
        r["alpha_hash"]: r["superseded_by"]
        for r in conn.execute("SELECT alpha_hash, superseded_by FROM alpha").fetchall()
    }
    assert rows[other] is None, "an unrelated alpha must survive"
    survivors = [h for h, s in rows.items() if s is None]
    assert strong in survivors or twin in survivors, "one of the pair is kept"
    assert not (rows[strong] and rows[twin]), "both of a pair must not be removed"


def test_pruning_is_reversible_because_it_marks_rather_than_deletes(conn):
    """Deleting the losers would shrink the trial count and inflate every survivor."""
    from library import record_alpha
    from library.prune import ensure_column, prune_correlated

    ctx = _corr_context()
    ensure_column(conn)
    record_alpha(conn, parse("cs_rank(ts_mean(close, 20))"))
    record_alpha(conn, parse("cs_rank(ts_mean(close, 21))"))
    conn.commit()

    before = conn.execute("SELECT count(*) AS n FROM alpha").fetchone()["n"]
    prune_correlated(conn, ctx, threshold=0.8)
    after = conn.execute("SELECT count(*) AS n FROM alpha").fetchone()["n"]
    assert after == before, "rows must survive so the trial count stays honest"


def test_dry_run_changes_nothing(conn):
    from library import record_alpha
    from library.prune import ensure_column, prune_correlated

    ctx = _corr_context()
    ensure_column(conn)
    record_alpha(conn, parse("cs_rank(ts_mean(close, 20))"))
    record_alpha(conn, parse("cs_rank(ts_mean(close, 21))"))
    conn.commit()

    report = prune_correlated(conn, ctx, threshold=0.8, apply=False)
    marked = conn.execute(
        "SELECT count(*) AS n FROM alpha WHERE superseded_by IS NOT NULL"
    ).fetchone()["n"]
    assert marked == 0
    assert report.superseded >= 1, "a dry run still reports what it would do"


def test_pruning_an_empty_library_is_harmless(conn):
    from library.prune import ensure_column, prune_correlated

    ensure_column(conn)
    assert prune_correlated(conn, _corr_context()).superseded == 0


# --- resetting ---------------------------------------------------------------


def test_reset_empties_every_table(conn):
    from library import record_alpha, record_snapshot
    from library.reset import counts, reset_database

    record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    record_alpha(conn, parse("cs_rank(close)"))
    conn.commit()
    assert sum(counts(conn).values()) > 0

    reset_database(conn)
    assert sum(counts(conn).values()) == 0


def test_reset_clears_checkpoints_too(tmp_path):
    """Clearing the database alone resets nothing.

    The next run would resume mid-cycle from its saved population and write those same
    alphas straight back.
    """
    from library.reset import reset_checkpoints

    (tmp_path / "run_state.json").write_text("{}")
    (tmp_path / "run_population.json").write_text("[]")
    assert reset_checkpoints(tmp_path) == 2
    assert not tmp_path.exists()


def test_clearing_absent_checkpoints_is_harmless(tmp_path):
    from library.reset import reset_checkpoints

    assert reset_checkpoints(tmp_path / "never-existed") == 0


def test_counts_survive_a_missing_table():
    """A partially-created schema must still be reportable rather than raising."""
    from library.reset import counts

    class HalfBuilt:
        """Answers for one table and raises for the rest, as an old schema would."""

        def execute(self, sql):
            if "alpha_correlation" in sql:
                raise RuntimeError("relation does not exist")

            class Result:
                @staticmethod
                def fetchone():
                    return {"n": 7}

            return Result()

        def rollback(self):
            pass

    reported = counts(HalfBuilt())
    assert reported["alpha_correlation"] == 0
    assert reported["alpha"] == 7
