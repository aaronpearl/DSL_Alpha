"""The alpha library.

Postgres-backed tests skip when no server is reachable, so CI stays green without one.
The pure functions — fingerprinting, NaN coercion — are always exercised.

The load-bearing test is `test_a_restated_panel_gets_a_new_snapshot`: a metric recorded
against "the data" rather than a specific version of it cannot be reproduced, and Tiingo
restates history on every corporate action.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import TEST_DSN

from dsl import Context, canonical, expr_hash, parse
from library import LibraryError, panel_fingerprint
from library.store import _f, _i, _redact_dsn
from validation.pipeline import Verdict
from validation.significance import Significance

pytest_plugins = ()


def _panels(seed: int = 0, n_dates: int = 30, n_names: int = 5, bump: float = 0.0):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n_dates)))
    cols = [f"T{i}" for i in range(n_names)]
    close = pd.DataFrame(100 + rng.normal(0, 1, (n_dates, n_names)) + bump, index=idx, columns=cols)
    return {"close": close, "volume": close * 10}


# --- pure helpers ------------------------------------------------------------


def test_nan_and_infinity_become_null():
    """SQL should see NULL for an absent measurement, not a float that lies."""
    assert _f(float("nan")) is None
    assert _f(float("inf")) is None
    assert _f(None) is None
    assert _f(1.5) == 1.5
    assert _i(float("nan")) is None
    assert _i(3.0) == 3


def test_database_credentials_are_redacted():
    assert (
        _redact_dsn(
            "postgresql://analyst:very-secret@db.internal/alpha"
        )  # pragma: allowlist secret
        == "postgresql://analyst:***@db.internal/alpha"
    )


def test_latest_schema_includes_validation_monotonicity():
    from library.store import required_schema_version

    migration = Path("library/migrations/006_validation_monotonicity.sql").read_text()
    assert required_schema_version() >= 6
    assert "ADD COLUMN IF NOT EXISTS monotonicity" in migration


def test_top_alpha_report_reads_monotonicity_from_validation():
    """The obsolete search column was always NULL after monotonicity moved to Tier 1."""
    from library.show import top_alphas

    class Cursor:
        def fetchall(self):
            return []

    class Connection:
        sql = ""

        def execute(self, query, params):
            self.sql = query
            assert params == (20,)
            return Cursor()

    connection = Connection()
    assert top_alphas(connection).empty
    assert "v.monotonicity AS validation_monotonicity" in connection.sql
    assert "r.monotonicity" not in connection.sql
    assert "DISTINCT ON (r.alpha_hash)" in connection.sql
    assert "very-secret" not in _redact_dsn(
        "host=db.internal user=analyst password=very-secret dbname=alpha"
    )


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
    """An in-sample number and an out-of-sample number are different claims."""
    from library import record_alpha, record_evaluation, record_snapshot

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    alpha_hash = record_alpha(conn, parse("cs_rank(close)"))
    idx = _panels(0)["close"].index

    record_evaluation(conn, alpha_hash, snapshot, "train", 5, idx, {"icir": 0.20})
    record_evaluation(conn, alpha_hash, snapshot, "validation", 5, idx, {"icir": 0.03})

    rows = conn.execute(
        "SELECT segment, icir FROM evaluation WHERE alpha_hash = %s ORDER BY segment",
        (alpha_hash,),
    ).fetchall()
    assert {r["segment"]: r["icir"] for r in rows} == {"train": 0.20, "validation": 0.03}


def test_an_unknown_segment_is_refused(conn):
    from library import record_alpha, record_evaluation, record_snapshot

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    alpha_hash = record_alpha(conn, parse("cs_rank(close)"))
    for name in ("test", "holdout"):
        with pytest.raises(LibraryError, match="unknown segment"):
            record_evaluation(conn, alpha_hash, snapshot, name, 5, _panels(0)["close"].index, {})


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
            orientation=-1.0,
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
    assert out.iloc[0]["orientation"] == -1.0, "the strategy test has to know which way to trade"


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


def test_validation_monotonicity_is_persisted(conn):
    """The search no longer owns this metric; validation must not discard it."""
    from library import record_snapshot, record_verdict
    from validation import Verdict

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    record_verdict(
        conn,
        Verdict(
            expression="cs_rank(close)",
            alpha_hash="",
            accepted=False,
            rejected_by="non-monotone quantile returns",
            monotonicity=-0.37,
        ),
        snapshot,
        n_trials=10,
    )
    row = conn.execute("SELECT monotonicity FROM verdict").fetchone()
    assert row["monotonicity"] == pytest.approx(-0.37)


def test_a_search_run_records_its_trial_count(conn):
    """Without the trial count an alpha cannot be corrected for selection bias."""
    from library import record_search_run, record_snapshot
    from search.evolve import EvolutionResult, Individual
    from search.fitness import FITNESS_VERSION, Fitness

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
        fitness_version=FITNESS_VERSION,
    )
    row = conn.execute(
        "SELECT distinct_trials FROM search_run WHERE run_id = %s", (run_id,)
    ).fetchone()
    assert row["distinct_trials"] == 4321
    stored = conn.execute("SELECT count(*) AS n FROM search_result").fetchone()["n"]
    assert stored == 1


def test_unversioned_fitness_run_is_rejected_before_sql():
    from library import record_search_run
    from library.store import SnapshotRef
    from search.evolve import EvolutionResult

    with pytest.raises(LibraryError, match="fitness_version is required"):
        record_search_run(
            None,
            SnapshotRef(1, pd.Timestamp("2026-01-01"), "hash"),
            EvolutionResult(),
            _panels()["close"].index,
            seed=0,
            generations=1,
            population=2,
        )


def test_search_results_persist_their_scoring_semantics(conn):
    from library import record_search_run, record_snapshot
    from search.evolve import EvolutionResult, Individual
    from search.fitness import FITNESS_VERSION, Fitness

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    result = EvolutionResult(
        best=[
            Individual(
                parse("cs_rank(close)"),
                Fitness(
                    value=0.1,
                    icir=0.2,
                    residual_sharpe=0.03,
                    scored_on="residual_sharpe",
                    stability=0.7,
                    sign_stable=False,
                ),
            )
        ],
        trials=12,
        generations_run=3,
    )
    run_id = record_search_run(
        conn,
        snapshot,
        result,
        _panels(0)["close"].index,
        seed=7,
        generations=3,
        population=20,
        config={"horizon": 5, "factor_orthogonal": True},
        factor_data_hash="factor-hash",
        code_version="commit-hash",
        fitness_version=FITNESS_VERSION,
    )
    run = conn.execute("SELECT * FROM search_run WHERE run_id = %s", (run_id,)).fetchone()
    score = conn.execute("SELECT * FROM search_result WHERE run_id = %s", (run_id,)).fetchone()
    assert run["factor_data_hash"] == "factor-hash"
    assert run["code_version"] == "commit-hash"
    assert run["fitness_version"] == FITNESS_VERSION
    assert score["scored_on"] == "residual_sharpe"
    assert score["residual_sharpe"] == pytest.approx(0.03)
    assert score["fitness_version"] == FITNESS_VERSION


def test_failed_search_persistence_rolls_back_candidates_and_records_failure(conn, monkeypatch):
    from library import record_search_run, record_snapshot
    from search.evolve import EvolutionResult, Individual
    from search.fitness import Fitness

    snapshot = record_snapshot(conn, _panels(0), pd.Timestamp("2026-01-01"))
    result = EvolutionResult(
        best=[Individual(parse("cs_rank(close)"), Fitness(value=0.1, icir=0.2))],
        trials=1,
    )

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected candidate failure")

    monkeypatch.setattr("library.store.record_alpha", fail)
    with pytest.raises(RuntimeError, match="injected"):
        record_search_run(
            conn,
            snapshot,
            result,
            _panels(0)["close"].index,
            seed=0,
            generations=1,
            population=8,
            fitness_version=2,
        )

    run = conn.execute("SELECT status, error FROM search_run").fetchone()
    assert run == {"status": "failed", "error": "RuntimeError"}
    assert conn.execute("SELECT count(*) AS n FROM search_result").fetchone()["n"] == 0


def test_tests_never_point_at_the_working_library():
    """A guard, because the suite truncates.

    Running the tests against the working library would destroy every alpha ever found —
    which is exactly what happened once before this separation existed.
    """
    from library.store import default_dsn

    assert default_dsn() != TEST_DSN
    assert "test" in TEST_DSN


# --- pruning correlated alphas -----------------------------------------------


def _corr_context(seed=0, n_dates=260):
    """A panel small enough to evaluate quickly in a test."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    return make_context(seed=seed, n_dates=n_dates)


TWINS = [("cs_rank(ts_mean(close, 20))", 0.3), ("cs_rank(ts_mean(close, 21))", 0.2)]


def test_pruning_supersedes_the_weaker_of_a_correlated_pair(conn):
    """A converging search produces families; the library should keep one of each."""
    from library.prune import ensure_column, prune_correlated

    ctx = _corr_context()
    ensure_column(conn)
    # Two windows of the same idea: highly correlated. Plus one unrelated alpha.
    unrelated = "cs_rank(ts_returns(volume, 5))"
    _record_run(conn, ctx, [*TWINS, (unrelated, 0.1)], trials=9)
    strong, twin, other = (expr_hash(parse(text)) for text in (*dict(TWINS), unrelated))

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
    from library.prune import ensure_column, prune_correlated

    ctx = _corr_context()
    ensure_column(conn)
    _record_run(conn, ctx, TWINS, trials=9)

    before = conn.execute("SELECT count(*) AS n FROM alpha").fetchone()["n"]
    prune_correlated(conn, ctx, threshold=0.8)
    after = conn.execute("SELECT count(*) AS n FROM alpha").fetchone()["n"]
    assert after == before, "rows must survive so the trial count stays honest"


def test_dry_run_changes_nothing(conn):
    from library.prune import ensure_column, prune_correlated

    ctx = _corr_context()
    ensure_column(conn)
    _record_run(conn, ctx, TWINS, trials=9)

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
            import psycopg

            if "alpha_correlation" in str(sql):
                raise psycopg.errors.UndefinedTable("relation does not exist")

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


# --- validating what the search stored ---------------------------------------


def _factor_frame(index):
    """Synthetic factors, so validation never depends on a network fetch."""
    from data.factors import FACTOR_COLUMNS

    rng = np.random.default_rng(3)
    return pd.DataFrame(
        rng.normal(0, 0.008, (len(index), len(FACTOR_COLUMNS))),
        index=index,
        columns=FACTOR_COLUMNS,
    )


def _record_run(conn, ctx, scored, trials, ic_mean=0.01, trained_on=None):
    """Store a search run and its results the way the runner does."""
    from library import record_search_run, record_snapshot
    from search import split_context
    from search.evolve import EvolutionResult, Individual
    from search.fitness import FITNESS_VERSION, Fitness

    snapshot = record_snapshot(conn, ctx.panels, pd.Timestamp("2024-01-02"))
    result = EvolutionResult(
        best=[
            Individual(parse(text), Fitness(value=value, ic_mean=ic_mean)) for text, value in scored
        ],
        trials=trials,
    )
    record_search_run(
        conn,
        snapshot,
        result,
        split_context(ctx, purge=5)[0].index if trained_on is None else trained_on,
        seed=0,
        generations=1,
        population=len(scored),
        fitness_version=FITNESS_VERSION,
    )
    return snapshot


def test_validation_records_a_verdict_for_every_candidate(conn):
    """The gap this closes: before it, alphas were stored having never been tested."""
    from library.validate import validate_library

    ctx = _corr_context(n_dates=900)
    # `candidates` reads search_result rows, so the alphas have to arrive via a run.
    _record_run(
        conn,
        ctx,
        [("ts_mean(close, 20)", 0.3), ("ts_returns(close, 5)", 0.2), ("ts_slope(volume, 10)", 0.1)],
        trials=500,
    )

    report = validate_library(
        conn,
        ctx,
        pd.Timestamp("2024-01-02"),
        factors=_factor_frame(ctx.index),
        show_progress=False,
    )

    assert len(report) == 3
    stored = conn.execute("SELECT count(*) AS n FROM verdict").fetchone()["n"]
    assert stored == 3, "every candidate must leave a verdict, accepted or not"
    reasons = set(report[~report.accepted].rejected_by)
    assert reasons, "on random data nothing should clear the gates"


def test_validation_checks_the_schema_and_never_changes_it(conn, monkeypatch):
    """An old database is a reason to stop and say so, not to migrate it on the quiet."""
    from library import store
    from library.validate import validate_library

    current = store.schema_version(conn)
    monkeypatch.setattr(store, "required_schema_version", lambda: current + 1)
    with pytest.raises(LibraryError, match="run `python -m library migrate`"):
        validate_library(conn, _corr_context(n_dates=300), pd.Timestamp("2024-01-02"))
    assert store.schema_version(conn) == current


def test_a_database_that_was_never_set_up_says_what_to_run(conn):
    from library import require_current_schema

    conn.execute("CREATE SCHEMA never_set_up")
    conn.execute("SET LOCAL search_path TO never_set_up")
    try:
        with pytest.raises(LibraryError, match="version 0.*run `python -m library migrate`"):
            require_current_schema(conn)
    finally:
        conn.rollback()


@pytest.mark.parametrize("stored", ["NULL", "'NaN'", "0"])
def test_a_stored_alpha_with_no_direction_stops_the_run_by_name(conn, stored):
    from library.validate import validate_library

    ctx = _corr_context(n_dates=900)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.3), ("ts_returns(close, 5)", 0.2)], trials=9)
    conn.execute(f"UPDATE search_result SET ic_mean = {stored} WHERE fitness < 0.25")
    conn.commit()
    with pytest.raises(ValueError, match=r"no direction from training for: ts_returns\(close, 5\)"):
        validate_library(
            conn,
            ctx,
            pd.Timestamp("2024-01-02"),
            factors=_factor_frame(ctx.index),
            show_progress=False,
        )
    for table in ("verdict", "evaluation"):
        assert conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] == 0


def test_a_stored_verdict_keeps_every_number_it_was_decided_on(conn):
    """Through the database and back, against the same alphas judged in memory."""
    from library.show import one_alpha
    from library.validate import validate_library
    from search import split_context
    from validation import build_library

    ctx = _corr_context(n_dates=3000)
    formulas = ["ts_mean(close, 20)", "ts_returns(close, 5)", "ts_slope(volume, 10)"]
    scored = [(text, 0.3 - 0.1 * i) for i, text in enumerate(formulas)]
    _record_run(conn, ctx, scored, trials=500, ic_mean=0.01)
    # Ten of the admission days have no factor row.
    factors = _factor_frame(ctx.index).drop(index=ctx.index[2400:2410])
    validate_library(conn, ctx, pd.Timestamp("2024-01-02"), factors=factors, show_progress=False)

    _, oos, _ = split_context(ctx, purge=5)
    expected = build_library(
        [parse(text) for text in formulas], oos, factors, n_trials=1, in_sample_ic=[0.01] * 3
    ).verdicts
    assert any(v.attribution for v in expected), "no candidate got as far as the factors"
    for verdict in expected:
        (row,) = one_alpha(conn, verdict.alpha_hash)["verdicts"].to_dict("records")
        assert row["rejected_by"] == verdict.rejected_by
        assert row["ic_tstat"] == pytest.approx(verdict.significance.tstat)
        assert row["p_value"] == pytest.approx(verdict.significance.p_value)
        assert row["strict_discovery"] is verdict.strict_discovery
        assert row["decision_p"] == pytest.approx(verdict.decision_p)
        assert row["p_bar"] == pytest.approx(verdict.p_bar)
        assert row["judged_with"] == verdict.judged_with == 3
        assert set(row["ic_intervals"]) == {"10", "20", "60"}
        assert tuple(row["ic_intervals"]["20"]) == pytest.approx(verdict.significance.intervals[20])
        stored = one_alpha(conn, verdict.alpha_hash)["evaluations"].set_index("segment")
        assert stored.loc["validation", "ic_tstat"] == pytest.approx(row["ic_tstat"])
        assert np.isfinite(stored.loc["train", "ic_tstat"])
        if verdict.attribution:
            assert row["attributed_sessions"] == verdict.attribution.n_obs > 300
            assert row["factor_days_lost"] == verdict.attribution.n_missing_factors == 10


def test_nothing_after_the_admission_days_reaches_a_verdict(conn):
    """Those days judge the book, so they may not help to choose what goes into it."""
    from library.validate import validate_library
    from search import split_context

    ctx = _corr_context(n_dates=3000)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.3), ("ts_returns(close, 5)", 0.2)], trials=9)
    train, admission, judgement = split_context(ctx, purge=5)
    changed = {name: panel.copy() for name, panel in ctx.panels.items()}
    for panel in changed.values():
        panel.iloc[judgement.warmup :] *= 7.0
    reports = [
        validate_library(
            conn,
            Context(panels=panels, market=ctx.market, sectors=ctx.sectors),
            pd.Timestamp(as_of),
            factors=_factor_frame(ctx.index),
            show_progress=False,
        )
        for panels, as_of in ((ctx.panels, "2024-01-02"), (changed, "2024-01-03"))
    ]
    pd.testing.assert_frame_equal(*reports)
    assert np.isfinite(reports[0].ic_t).all()

    read = conn.execute("SELECT DISTINCT judged_through FROM verdict").fetchall()
    assert [row["judged_through"] for row in read] == [admission.index[-1].date()]
    dates = conn.execute("SELECT DISTINCT segment, start_date, end_date FROM evaluation").fetchall()
    assert {row["segment"]: (row["start_date"], row["end_date"]) for row in dates} == {
        "train": (train.index[0].date(), train.index[-1].date()),
        "validation": (admission.score_index[0].date(), admission.index[-1].date()),
    }


def test_judging_again_replaces_the_dates_with_the_scores(conn, judge_top):
    """The days that decide can move. A new score may not keep the days of the old one."""
    judge_top(limit=1)
    kept = "SELECT v.judged_through, e.start_date, e.end_date FROM verdict v JOIN evaluation e "
    kept += "USING (alpha_hash) WHERE e.segment = 'validation'"
    first = conn.execute(kept).fetchall()
    conn.execute("UPDATE verdict SET judged_through = NULL")
    conn.execute("UPDATE evaluation SET start_date = '1999-01-04', end_date = '1999-01-05'")
    judge_top(limit=1)
    assert conn.execute(kept).fetchall() == first
    assert first[0]["judged_through"] == first[0]["end_date"]


def _verdicts(conn):
    rows = conn.execute(
        "SELECT a.expression, v.accepted, v.rejected_by, v.decision_p, v.p_bar, v.judged_with "
        "FROM verdict v JOIN alpha a USING (alpha_hash) ORDER BY a.expression"
    ).fetchall()
    return {row.pop("expression"): row for row in rows}


@pytest.fixture
def judge_top(conn, monkeypatch):
    """Judge the strongest of twenty alphas: p = 0.03 for the first, nothing in the rest.

    Only the measuring is replaced, so that the p-values are known.
    """
    from library.validate import validate_library
    from validation.attribution import Attribution

    ctx = _corr_context(n_dates=900)
    formulas = [f"ts_mean(close, {days})" for days in range(10, 30)]
    _record_run(conn, ctx, [(text, 0.5 - i / 100) for i, text in enumerate(formulas)], trials=500)
    p_values = dict(zip(formulas, [0.03, *np.linspace(0.2, 0.9, 19)], strict=True))

    def measured(expr, ctx, factors, n_trials, in_sample_ic, **kwargs):
        text = canonical(expr)
        return Verdict(
            expression=text,
            alpha_hash=expr_hash(expr),
            orientation=float(np.sign(in_sample_ic)),
            significance=Significance(tstat=2.2, p_value=p_values.get(text, 0.9)),
            attribution=Attribution(0.001, 0.25, alpha_tstat=5.0, r_squared=0.0, n_obs=900),
        )

    monkeypatch.setattr("validation.pipeline.measure", measured)

    def run(limit, as_of="2024-01-02", rest=None):
        """`rest`, when given, is the p-value of every alpha but the first."""
        with monkeypatch.context() as patch:
            if rest is not None:
                for text in formulas[1:]:
                    patch.setitem(p_values, text, rest)
            return validate_library(
                conn,
                ctx,
                pd.Timestamp(as_of),
                limit=limit,
                factors=_factor_frame(ctx.index),
                show_progress=False,
            )

    return run


UNREAD = "ts_mean(close, 15)"
FIRST_OF_TWENTY = {
    "accepted": False,
    "rejected_by": "not significant",
    "decision_p": 0.03,
    "p_bar": pytest.approx(0.10 / 20),
    "judged_with": 20,
}


def test_judging_fewer_alphas_does_not_change_their_verdicts(conn, judge_top):
    """The rest were tried on the same days, whichever run they were tried in."""
    judge_top(limit=20)
    together = _verdicts(conn)
    assert together["ts_mean(close, 10)"] == FIRST_OF_TWENTY
    judge_top(limit=1)
    assert _verdicts(conn) == together


def test_verdicts_from_before_the_p_value_was_stored_count_as_tried(conn, judge_top, capsys):
    """How they did is not known, so they count as misses."""
    judge_top(limit=20)
    conn.execute("UPDATE verdict SET decision_p = NULL, p_bar = NULL, judged_with = NULL")
    conn.commit()
    judge_top(limit=1)
    assert _verdicts(conn)["ts_mean(close, 10)"] == FIRST_OF_TWENTY
    assert "19 other alphas were judged on these days before" in capsys.readouterr().out


@pytest.mark.parametrize("sessions", [None, 0, -1])
def test_a_verdict_counts_only_if_it_was_reached_before_the_judged_days(conn, judge_top, sessions):
    """One that read them, or does not say, may not lower the bar for the others."""
    from search import split_context

    ctx = _corr_context(n_dates=900)
    first_judged = split_context(ctx, purge=5)[2].warmup
    through = None if sessions is None else ctx.index[first_judged + sessions].date()
    judge_top(limit=20, rest=1e-6)
    conn.execute("UPDATE verdict SET judged_through = %s", (through,))
    conn.commit()
    judge_top(limit=1)
    first = _verdicts(conn)["ts_mean(close, 10)"]
    if sessions == -1:
        assert first["accepted"], "the last day before them is allowed"
    else:
        assert first == FIRST_OF_TWENTY


def test_an_alpha_whose_search_read_later_days_is_left_out_by_name(conn, judge_top, capsys):
    """It was fitted on the days that would admit it, and its direction comes from them."""
    from search import split_context

    ctx = _corr_context(n_dates=900)
    train, admission, _ = split_context(ctx, purge=5)
    late, both = "ts_mean(close, 40)", "ts_mean(close, 10)"
    through = ctx.index[: admission.warmup + 1]
    _record_run(conn, ctx, [(late, 0.9), (both, 0.8)], trials=9, ic_mean=-0.01, trained_on=through)
    report = judge_top(limit=2)
    assert set(report.expression) == {both, "ts_mean(close, 11)"}
    said = capsys.readouterr().out
    assert "leaving out 1" in said and late in said and both not in said
    turned = conn.execute("SELECT orientation FROM verdict").fetchall()
    assert {row["orientation"] for row in turned} == {1.0}, "a direction from the later search"


def test_a_stored_verdict_reaches_the_strategy_test_with_its_last_day(conn, judge_top, capsys):
    from research.strategy import build_signals
    from search import split_context

    ctx = _corr_context(n_dates=900)
    first_judged = split_context(ctx, purge=5)[2].score_index[0]
    judge_top(limit=1)
    assert len(build_signals(conn, ctx, 10, first_judged)) == 1
    assert "leaving out" not in capsys.readouterr().out

    # The same alpha let in once more, by a row that does not say which days it read.
    judge_top(limit=1, as_of="2024-02-01")
    undated = "UPDATE verdict SET judged_through = NULL"
    conn.execute(undated + " WHERE snapshot_id = (SELECT min(snapshot_id) FROM verdict)")
    capsys.readouterr()
    assert len(build_signals(conn, ctx, 10, first_judged)) == 1
    assert "leaving out" not in capsys.readouterr().out, "it named an alpha that it used"

    conn.execute(undated)
    assert build_signals(conn, ctx, 10, first_judged) == {}
    assert "leaving out 1" in capsys.readouterr().out


def test_a_new_search_starts_from_the_best_in_training(conn, judge_top):
    """Starting from what was let in would bring the later days into the search."""
    from research import library_seed

    judge_top(limit=20)
    weakest = "ts_mean(close, 29)"
    conn.execute(
        "UPDATE verdict SET accepted = true WHERE alpha_hash = %s", (expr_hash(parse(weakest)),)
    )
    later = pd.Timestamp("2100-01-01")
    seeds = [canonical(e) for e in library_seed(conn, later, 3, max_share=1.0)]
    assert seeds == ["ts_mean(close, 10)", "ts_mean(close, 11)", "ts_mean(close, 12)"]


def test_a_campaign_reads_only_what_earlier_searches_found(conn, monkeypatch, tmp_path):
    """Seeds and the formulas to steer away from: a score from later days brings them back."""
    from research import runner
    from search import split_context
    from tests.test_research_loop import write_snapshot

    class Started(Exception):
        pass

    def started(*args, **kwargs):
        raise Started([canonical(e) for e in kwargs["seed_population"]], kwargs["crowding_prior"])

    ctx = _corr_context(n_dates=900)
    first_admitted = split_context(ctx, purge=5)[1].score_index[0]
    through = ctx.index[ctx.index <= first_admitted]
    clean = [("ts_slope(volume, 10)", 0.3), ("ts_returns(close, 5)", 0.2)]
    _record_run(conn, ctx, clean, trials=9)
    _record_run(conn, ctx, [("ts_mean(close, 40)", 0.9)], trials=9, trained_on=through)

    monkeypatch.setattr("library.connect", lambda: conn)
    monkeypatch.setattr(runner, "load_context", lambda path: ctx)
    monkeypatch.setattr(runner, "evolve", started)
    passed = {"data_quality": {"release_passed": True}}
    monkeypatch.setattr("data.panels_io.snapshot_manifest", lambda path: passed)
    config = runner.LoopConfig(factor_orthogonal=False, random_cycle_fraction=0.0, processes=1)
    snapshot = write_snapshot(tmp_path / "2026-01-01", ctx)
    with pytest.raises(Started) as campaign:
        runner.run_loop(config, snapshot=snapshot, checkpoint_dir=tmp_path)
    seeds, steered_from = campaign.value.args
    assert seeds == [text for text, _ in clean]
    assert len(steered_from) == len(clean)


@pytest.mark.parametrize("later", ["a score", "an acceptance"])
def test_pruning_keeps_the_twin_that_was_best_in_training(conn, judge_top, later):
    """Whatever later days say: the next search starts from what pruning keeps."""
    from library.prune import prune_correlated

    ctx = _corr_context(n_dates=900)
    judge_top(limit=20)
    weakest = "ts_mean(close, 29)"
    if later == "a score":
        _record_run(conn, ctx, [(weakest, 0.95)], trials=9, trained_on=ctx.index)
    else:
        conn.execute(
            "UPDATE verdict SET accepted = true WHERE alpha_hash = %s", (expr_hash(parse(weakest)),)
        )
    prune_correlated(conn, ctx)
    kept = conn.execute("SELECT expression FROM alpha WHERE superseded_by IS NULL").fetchall()
    assert [row["expression"] for row in kept] == ["ts_mean(close, 10)"]


def test_pruning_compares_twins_on_the_search_days_only(conn):
    """Later prices may not decide what counts as a twin either."""
    from dataclasses import replace

    from library.prune import prune_correlated
    from search import split_context

    ctx = _corr_context(n_dates=900)
    _record_run(conn, ctx, TWINS, trials=9)
    cut = split_context(ctx, purge=5)[1].warmup
    other = _corr_context(seed=1, n_dates=900).panels["close"].to_numpy()
    close = ctx.panels["close"].copy()
    close.iloc[cut:] = other[cut:]
    edited = replace(ctx, panels={**ctx.panels, "close": close})
    before, after = (
        prune_correlated(conn, panel, threshold=0.5, apply=False).pairs for panel in (ctx, edited)
    )
    assert len(before) == 1
    pd.testing.assert_frame_equal(before, after)


def test_migration_11_clears_the_old_pruning_marks(conn):
    """They were made by verdicts that do not say which days they read."""
    from library import create_schema

    ctx = _corr_context(n_dates=300)
    _record_run(conn, ctx, [("ts_mean(close, 10)", 0.3), ("ts_mean(close, 11)", 0.2)], trials=9)
    conn.execute(
        "UPDATE alpha SET superseded_by = (SELECT max(alpha_hash) FROM alpha) "
        "WHERE alpha_hash = (SELECT min(alpha_hash) FROM alpha)"
    )
    conn.execute("ALTER TABLE verdict DROP COLUMN judged_through")
    conn.execute("DELETE FROM schema_migration WHERE version = 11")
    create_schema(conn)
    marks = conn.execute("SELECT superseded_by FROM alpha").fetchall()
    assert [row["superseded_by"] for row in marks] == [None, None]


def test_the_others_count_as_they_did_on_the_same_snapshot(conn, judge_top):
    """On a later download the rest look real, which would make the first easier to believe."""
    judge_top(limit=20)
    assert judge_top(limit=20, as_of="2024-02-01", rest=1e-6).accepted.all()
    (again,) = judge_top(limit=1).to_dict("records")
    assert not again["accepted"] and again["p_bar"] == pytest.approx(0.10 / 20)


def test_an_interrupted_run_stores_nothing(conn, judge_top, monkeypatch):
    """Half a set would leave the next run with too few tries to count."""
    from psycopg.pq import TransactionStatus

    from library import store, validate

    stored = []

    def stop_at_the_third(*args, **kwargs):
        if len(stored) == 2:
            raise KeyboardInterrupt
        stored.append(store.record_verdict(*args, **kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(validate, "record_verdict", stop_at_the_third)
        with pytest.raises(KeyboardInterrupt):
            judge_top(limit=20)
    assert conn.info.transaction_status == TransactionStatus.IDLE, "the rest is still pending"
    assert len(stored) == 2 and _verdicts(conn) == {}


def test_a_stored_formula_that_cannot_be_read_is_named_and_counted(conn, judge_top, capsys):
    conn.execute("UPDATE alpha SET expression = 'gone(close)' WHERE expression = %s", (UNREAD,))
    conn.commit()
    report = judge_top(limit=20)
    assert "1 stored formula cannot be read and counts as tried: gone(close)" in (
        capsys.readouterr().out
    )
    assert report.rejected_by.value_counts()["cannot be read"] == 1
    together = _verdicts(conn)
    assert together["ts_mean(close, 10)"] == FIRST_OF_TWENTY
    unread = together["gone(close)"]
    assert (unread["accepted"], unread["decision_p"]) == (False, 1.0)
    judge_top(limit=1)
    assert _verdicts(conn) == together, "a run that does not offer it forgot it"


def test_bad_factor_data_stops_validation_before_the_first_verdict(conn, capsys):
    from data.factors import FactorError
    from library.validate import validate_library

    ctx = _corr_context(n_dates=3000)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.3)], trials=100)
    factors = _factor_frame(ctx.index)

    def run(frame):
        validate_library(
            conn,
            ctx,
            pd.Timestamp("2024-01-02"),
            factors=frame,
            show_progress=False,
        )

    with pytest.raises(FactorError, match="ST_Rev"):
        run(factors.drop(columns="ST_Rev"))
    with pytest.raises(FactorError, match="covers 0 of"):
        run(factors.iloc[:900])
    assert conn.execute("SELECT count(*) AS n FROM verdict").fetchone()["n"] == 0

    # The admission days are rows 2280 to 2635, the last 2 unpaid; 10 of them lose factors.
    run(factors.drop(index=ctx.index[2400:2410]))
    assert "no factor data for 10 of 353 sessions" in capsys.readouterr().out
    assert conn.execute("SELECT count(*) AS n FROM verdict").fetchone()["n"] == 1


def test_validation_records_both_segments_so_decay_is_visible(conn):
    """The in-sample/out-of-sample gap is the whole diagnosis; it has to be stored."""
    from library.validate import validate_library

    ctx = _corr_context(n_dates=900)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.3)], trials=100)

    validate_library(
        conn,
        ctx,
        pd.Timestamp("2024-01-02"),
        factors=_factor_frame(ctx.index),
        show_progress=False,
    )

    segments = {
        r["segment"] for r in conn.execute("SELECT DISTINCT segment FROM evaluation").fetchall()
    }
    assert segments == {"train", "validation"}


def test_schema_migrations_are_ordered_and_idempotent(conn):
    from library import (
        create_schema,
        require_current_schema,
        required_schema_version,
        schema_version,
    )

    first = schema_version(conn)
    assert first >= 2
    create_schema(conn)
    assert schema_version(conn) == first
    assert require_current_schema(conn) == required_schema_version() == first
    rows = conn.execute("SELECT version FROM schema_migration ORDER BY version").fetchall()
    assert [r["version"] for r in rows] == sorted({r["version"] for r in rows})


def test_trials_charged_are_search_trials_not_stored_alphas(conn):
    """The DSR needs how many candidates were examined, not how many were kept."""
    from library.validate import total_trials

    ctx = _corr_context(n_dates=300)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.3)], trials=4772)
    _record_run(conn, ctx, [("ts_returns(close, 5)", 0.2)], trials=163)
    assert total_trials(conn) == 4935


def test_orientation_and_selection_come_from_the_same_run(conn):
    """`ic_mean` is signed, so its average over runs that disagree is a direction nobody
    measured: +0.04 and -0.04 would average to none at all."""
    from library.validate import candidates

    ctx = _corr_context(n_dates=300)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.9)], trials=100, ic_mean=+0.04)
    _record_run(conn, ctx, [("ts_mean(close, 20)", 0.1)], trials=100, ic_mean=-0.04)

    row = candidates(conn, 10, first_admitted=ctx.index[-1]).iloc[0]
    assert row.fitness == pytest.approx(0.9), "selection takes the best run"
    assert row.in_sample_ic == pytest.approx(0.04), "and orientation comes from that run"
    assert row.in_sample_ic != 0.0, "the mean of the two would have been exactly zero"


def test_candidate_limit_is_applied_after_global_fitness_ordering(conn):
    ctx = _corr_context(n_dates=300)
    scored = [(f"ts_mean(close, {window})", float(window)) for window in range(5, 25)]
    _record_run(conn, ctx, scored, trials=100)

    from library.validate import candidates

    top = candidates(conn, 3, first_admitted=ctx.index[-1])
    assert list(top.fitness) == [24.0, 23.0, 22.0]


def test_the_two_validation_paths_cannot_diverge():
    """One acceptance loop: `validate_library` drives `build_library`."""
    import inspect

    from library.validate import validate_library

    source = inspect.getsource(validate_library)
    assert "build_library(" in source, "validate_library must drive the shared loop"
    assert "measure(" not in source, "deciding needs the whole set, so it happens there"
