"""The strategy command reaches a Tier 2 verdict from stored alphas.

These are wiring tests: whether every configuration is traded on the same days, in its
stored direction, and counted. Whether the verdict is right is in
`tests/evidence/test_final_strategy.py`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_context, recorded

from backtesting.metrics import deflated_sharpe_ratio
from data.panels import UNIVERSE_PROVENANCE
from dsl import evaluate_alpha, parse
from research import strategy
from search import split_context
from validation.strategy import StrategyVerdict

#: Before any session these panels are judged on.
EARLY = pd.Timestamp("2004-01-01").date()


class FakeConn:
    """Just enough of a connection for `recorded_verdicts` to be stubbed around."""


ALPHAS = [
    "ts_returns(close, 5)",
    "neg(ts_returns(close, 21))",
    "ts_slope(close, 20)",
    "cs_rank(ts_std(close, 20))",
]


@pytest.fixture
def stubbed(monkeypatch):
    rows = pd.DataFrame(
        {
            "alpha_hash": [f"{i:012x}" for i in range(len(ALPHAS))],
            "expression": ALPHAS,
            "orientation": [1.0, -1.0, 1.0, 1.0],
            "judged_through": EARLY,
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    monkeypatch.setattr(strategy, "require_unexposed", lambda conn, sessions: None)
    return FakeConn()


def admission_of(full):
    return split_context(full, purge=5)[1]


def signals_of(conn, ctx, limit=10):
    return strategy.build_signals(conn, ctx, limit, first_judged=ctx.index[-1], horizon=5)


@pytest.fixture(scope="module")
def long_history():
    """Long enough that the days left to judge clear the 250 that Tier 2 asks for."""
    return make_context(seed=4, n_dates=4200)


def test_the_command_is_registered():
    import research.__main__ as entry

    source = __import__("inspect").getsource(entry.main)
    assert "from .strategy import main as run_strategy" in source


def test_the_chain_reaches_a_tier_two_verdict(stubbed, long_history):
    """Stored alphas -> forecast -> backtest -> Tier 2, with nothing stubbed between."""
    verdict, evidence = strategy.assess(stubbed, long_history, horizon=5)

    assert evidence["n_alphas"] == len(ALPHAS)
    assert np.isfinite(verdict.net_sharpe), "no net Sharpe computed"
    # The ensemble, the equal-weight mix, and every alpha on its own.
    assert evidence["n_configurations"] == len(ALPHAS) + 2
    assert verdict.n_configurations == len(ALPHAS) + 2
    assert evidence["backtest"].universe_provenance == UNIVERSE_PROVENANCE

    # The hurdle is set by the spread and the number of everything that was traded.
    returns = evidence["net_returns"]
    book = returns["ensemble"].dropna()
    assert verdict.deflated_sharpe == pytest.approx(
        deflated_sharpe_ratio(
            observed_sr=book.mean() / book.std(),
            n_trials=len(ALPHAS) + 2,
            n_obs=len(book),
            skew=book.skew(),
            kurtosis=book.kurtosis() + 3.0,
            trial_sr_std=(returns.mean() / returns.std()).std(),
        )
    )


def test_every_configuration_is_judged_on_the_same_out_of_sample_days(stubbed, long_history):
    _, evidence = strategy.assess(stubbed, long_history, horizon=5)
    returns, fits = evidence["net_returns"], evidence["fits"]
    judged = split_context(long_history, purge=5)[2].score_index
    assert returns.index[0] == fits["first_prediction"].iloc[0] == judged[0]
    assert returns.index[-1] == judged[-1] == long_history.index[-1]
    # Only the last signals of the segment, which are paid after it, have no return.
    assert returns.iloc[:-2].notna().all().all()
    assert returns.iloc[-2:].isna().all().all()
    assert (fits["last_label_known"] < fits["first_prediction"]).all()
    pd.testing.assert_series_equal(
        returns["ensemble"], evidence["backtest"].returns, check_names=False
    )


def test_an_alpha_let_in_on_a_judged_day_is_left_out_by_name(stubbed, monkeypatch, capsys):
    """Also one whose verdict does not say which days it read."""
    full = make_context(seed=4, n_dates=1400)
    judged = split_context(full, purge=5)[2].score_index
    rows = pd.DataFrame(
        {
            "alpha_hash": ["before", "sameday", "after", "unknown"],
            "expression": ALPHAS,
            "orientation": 1.0,
            "judged_through": [d.date() for d in full.index[full.index < judged[0]][-1:]]
            + [judged[0].date(), judged[-1].date(), None],
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    signals = strategy.build_signals(stubbed, full, 10, first_judged=judged[0], horizon=5)
    assert list(signals) == ["before"]
    said = capsys.readouterr().out
    assert "leaving out 3, judged on days about to be judged" in said
    assert "after, sameday, unknown" in said
    with pytest.raises(ValueError, match="only 1 accepted alpha"):
        strategy.assess(stubbed, full)


def test_an_empty_library_says_what_to_run(stubbed, monkeypatch):
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: [])
    with pytest.raises(ValueError, match="only 0 accepted.*library validate"):
        strategy.assess(stubbed, make_context(seed=4, n_dates=1400))


def test_an_alpha_is_traded_in_its_stored_direction(stubbed):
    ctx = admission_of(make_context(seed=4, n_dates=800))
    signals = signals_of(stubbed, ctx)
    raw = evaluate_alpha(parse(ALPHAS[1]), ctx)
    pd.testing.assert_frame_equal(signals[f"{1:012x}"], -raw)


@pytest.mark.parametrize("direction", [None, float("nan"), 0.0])
def test_an_alpha_without_a_stored_direction_is_an_error(stubbed, monkeypatch, direction):
    rows = pd.DataFrame(
        {
            "alpha_hash": ["abc"],
            "expression": [ALPHAS[0]],
            "orientation": [direction],
            "judged_through": EARLY,
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    ctx = admission_of(make_context(seed=4, n_dates=800))
    with pytest.raises(ValueError, match="abc has no stored direction"):
        signals_of(stubbed, ctx)


def test_the_latest_verdict_decides_the_direction(stubbed, monkeypatch):
    """An alpha judged twice has two rows, newest first."""
    rows = pd.DataFrame(
        {
            "alpha_hash": ["abc", "abc"],
            "expression": [ALPHAS[0], ALPHAS[0]],
            "orientation": [-1.0, 1.0],
            "judged_through": EARLY,
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    ctx = admission_of(make_context(seed=4, n_dates=800))
    signals = signals_of(stubbed, ctx)
    pd.testing.assert_frame_equal(signals["abc"], -evaluate_alpha(parse(ALPHAS[0]), ctx))


def test_an_alpha_judged_twice_takes_one_place_in_the_limit(stubbed, monkeypatch):
    rows = pd.DataFrame(
        {
            "alpha_hash": ["abc", "abc", "def"],
            "expression": [ALPHAS[0], ALPHAS[0], ALPHAS[1]],
            "orientation": [1.0, 1.0, 1.0],
            "judged_through": EARLY,
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    ctx = admission_of(make_context(seed=4, n_dates=800))
    assert list(signals_of(stubbed, ctx, limit=2)) == ["abc", "def"]


def test_a_thin_pool_is_refused_rather_than_answered(stubbed, monkeypatch):
    """Tier 2 asks about a pool. Below a pool it would answer the Tier 1 question."""
    one = pd.DataFrame(
        {
            "alpha_hash": ["abc"],
            "expression": [ALPHAS[0]],
            "orientation": [1.0],
            "judged_through": EARLY,
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(one))
    full = make_context(seed=4, n_dates=1400)
    with pytest.raises(ValueError, match="judges a pool"):
        strategy.assess(stubbed, full)


def test_signals_cover_every_scored_session(stubbed):
    validation = admission_of(make_context(seed=4, n_dates=1400))
    signals = signals_of(stubbed, validation)
    assert signals, "no signals evaluated"
    for signal in signals.values():
        scored = signal.iloc[validation.warmup :]
        assert scored.index.equals(validation.score_index)


def test_an_admitted_alpha_that_cannot_be_read_stops_the_run_by_name(stubbed, monkeypatch):
    """Without it the pool and the number of comparisons would not be the declared ones."""
    rows = pd.DataFrame(
        {
            "alpha_hash": ["good1", "broken", "good2", "good3"],
            "expression": [ALPHAS[0], "ts_mean(close", ALPHAS[1], ALPHAS[2]],
            "orientation": 1.0,
            "judged_through": EARLY,
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    with pytest.raises(ValueError, match="broken was admitted and cannot be evaluated: Parse"):
        strategy.assess(stubbed, make_context(seed=4, n_dates=1400))


def test_an_alpha_without_a_signal_on_judged_days_rejects(stubbed, monkeypatch, long_history):
    """The backtest holds nothing on such a day and earns exactly zero, which looks like a
    result. Both alphas have a signal on every admission day."""
    judged = split_context(long_history, purge=5)[2].score_index
    paid = judged[:-2]
    build = strategy.build_signals

    def damaged(*args):
        signals = build(*args)
        for name, lost in ((f"{2:012x}", judged), (f"{3:012x}", judged[:-302])):
            signals[name] = signals[name].copy()
            signals[name].loc[lost] = np.nan
        return signals

    monkeypatch.setattr(strategy, "build_signals", damaged)
    verdict, _ = strategy.assess(stubbed, long_history, horizon=5)
    assert verdict.rejected_by == "missing comparison"
    assert verdict.notes == "; ".join(
        f"single:{i:012x} covers {n} of {len(paid)} judged sessions" for i, n in ((2, 0), (3, 300))
    )


def test_a_stock_that_stopped_trading_is_judged_at_both_values(
    stubbed, long_history, capsys, monkeypatch
):
    """Held or not, the same name disappears in the middle of the judged days."""
    judged = split_context(long_history, purge=5)[2].score_index
    name, last = long_history.columns[0], judged[len(judged) // 2]
    dead = long_history.index > last
    ctx = replace(
        long_history,
        panels={field: panel.copy() for field, panel in long_history.panels.items()},
        sectors=long_history.sectors.copy(),
    )
    for frame in (*ctx.panels.values(), ctx.sectors):
        frame.loc[dead, name] = np.nan
    verdict, evidence = strategy.assess(stubbed, ctx, horizon=5)
    assert list(evidence["endings"]) == ["its last price", "a 30% loss"]
    kept, lost = (judgement.net_sharpe for judgement in evidence["endings"].values())
    assert kept != lost
    assert verdict.deflated_sharpe == min(v.deflated_sharpe for v in evidence["endings"].values())
    book = evidence["backtest"]
    assert book.unresolved["name"].tolist() == [name] and book.unresolved["ended"].all()
    assert "1 had stopped" in book.report()

    monkeypatch.setattr(strategy, "assess", lambda *args, **kwargs: (verdict, evidence))
    monkeypatch.setattr(strategy, "connect", FakeConn)
    monkeypatch.setattr(strategy, "require_current_schema", lambda conn: None)
    monkeypatch.setattr("data.panels_io.latest_snapshot", lambda: Path("made-up"))
    monkeypatch.setattr("data.panels_io.load_context", lambda path: ctx)
    monkeypatch.setattr("sys.argv", ["strategy"])
    strategy.main()
    said = capsys.readouterr().out
    assert "was worth its last price" in said and "was worth a 30% loss" in said
    assert f"{book.unresolved['date'].iloc[0]:%Y-%m-%d}" in said and f" {name} " in said


@pytest.mark.parametrize("answers", [(True, False), (False, True), (True, True), (False, False)])
def test_a_conclusion_that_depends_on_an_assumed_value_is_not_established(
    stubbed, long_history, monkeypatch, answers
):
    given = iter(answers)

    def answer(*args, **kwargs):
        accepted = next(given)
        return StrategyVerdict(accepted, "" if accepted else "why", deflated_sharpe=0.9)

    monkeypatch.setattr(strategy, "assess_strategy", answer)
    verdict, _ = strategy.assess(stubbed, long_history, horizon=5)
    assert verdict.accepted == all(answers)
    if len(set(answers)) == 2:
        assert verdict.rejected_by == "depends on what a stock that stopped trading was worth"
        assert "why" in verdict.notes


def test_the_signals_are_evaluated_not_fabricated(stubbed):
    """Guards against the chain 'working' on placeholder data."""
    ctx = admission_of(make_context(seed=4, n_dates=800))
    signals = signals_of(stubbed, ctx)
    expected = evaluate_alpha(parse(ALPHAS[0]), ctx)
    pd.testing.assert_frame_equal(signals[f"{0:012x}"[:12]], expected)
