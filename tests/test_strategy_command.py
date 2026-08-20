"""A.11 — a production command that reaches Tier 2.

`assess_strategy`, `fit_ensemble` and `run_backtest` were implemented, unit-tested and
exported, and appeared nowhere outside `tests/` and `benchmarks/`. The documented
search-to-strategy pipeline stopped after per-alpha validation, so the final stage of
the pipeline was breaking the repository's own "every capability needs a caller" rule.

These tests are reachability tests, not accuracy tests: the question is whether the
system can produce a Tier 2 verdict end to end, not whether that verdict is favourable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from dsl import evaluate_alpha, parse
from research import strategy


class FakeConn:
    """Just enough of a connection for `accepted_alphas` to be stubbed around."""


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
        }
    )
    monkeypatch.setattr(strategy, "accepted_alphas", lambda conn: rows)
    return FakeConn()


def test_the_command_is_registered():
    """A module nobody can invoke is the defect this step exists to fix.

    It lives under `research`, the orchestration layer, rather than `library`, the
    persistence one. The first attempt put it in `library` and the import-graph test
    rejected it — correctly, and the rejection exposed that *no* layer was permitted to
    compose ensemble, backtesting and validation, which is why Tier 2 had never been
    wired at all.
    """
    import research.__main__ as entry

    source = __import__("inspect").getsource(entry.main)
    assert "from .strategy import main as run_strategy" in source


def test_the_chain_reaches_a_tier_two_verdict(stubbed):
    """Search output -> ensemble -> backtest -> Tier 2, with nothing stubbed between."""
    full = make_context(seed=4, n_dates=1400)
    verdict, evidence = strategy.assess(stubbed, full, segment="validation", horizon=5)

    assert evidence["n_alphas"] == len(ALPHAS)
    assert isinstance(verdict.accepted, bool), "Tier 2 must reach a decision"
    # Whatever it decided, it must have decided it from real numbers.
    assert np.isfinite(verdict.net_sharpe), "no net Sharpe computed"
    assert evidence["backtest"].returns.notna().any(), "the backtest produced nothing"


def test_pbo_receives_every_configuration_considered(stubbed):
    """PBO is a statement about a distribution; one column makes it meaningless."""
    full = make_context(seed=4, n_dates=1400)
    _, evidence = strategy.assess(stubbed, full, segment="validation", horizon=5)
    # ensemble + equal weight + one per alpha.
    assert evidence["n_configurations"] >= len(ALPHAS) + 2


def test_a_thin_pool_is_refused_rather_than_answered(stubbed, monkeypatch):
    """Tier 2 asks about a pool. Below a pool it would answer the Tier 1 question."""
    one = pd.DataFrame({"alpha_hash": ["abc"], "expression": [ALPHAS[0]]})
    monkeypatch.setattr(strategy, "accepted_alphas", lambda conn: one)
    full = make_context(seed=4, n_dates=1400)
    with pytest.raises(ValueError, match="judges a pool"):
        strategy.assess(stubbed, full, segment="validation")


def test_tier_two_runs_on_the_segment_it_was_asked_for(stubbed):
    """A holdout spent by accident is spent all the same."""
    full = make_context(seed=4, n_dates=1400)
    validation = strategy._segment(full, "validation")
    holdout = strategy._segment(full, "holdout")
    assert validation.score_index.max() < holdout.score_index.min()

    signals = strategy.build_signals(stubbed, validation, limit=10)
    assert signals, "no signals evaluated"
    for signal in signals.values():
        scored = signal.iloc[validation.warmup :]
        assert scored.index.equals(validation.score_index)


def test_a_broken_stored_expression_does_not_stop_the_run(stubbed, monkeypatch, capsys):
    """One unparseable row must not cost the whole assessment."""
    rows = pd.DataFrame(
        {
            "alpha_hash": ["good1", "broken", "good2", "good3"],
            "expression": [ALPHAS[0], "ts_mean(close", ALPHAS[1], ALPHAS[2]],
        }
    )
    monkeypatch.setattr(strategy, "accepted_alphas", lambda conn: rows)
    ctx = strategy._segment(make_context(seed=4, n_dates=800), "validation")
    signals = strategy.build_signals(stubbed, ctx, limit=10)
    assert len(signals) == 3
    assert "skipping" in capsys.readouterr().out


def test_the_signals_are_evaluated_not_fabricated(stubbed):
    """Guards against the chain 'working' on placeholder data."""
    ctx = strategy._segment(make_context(seed=4, n_dates=800), "validation")
    signals = strategy.build_signals(stubbed, ctx, limit=10)
    expected = evaluate_alpha(parse(ALPHAS[0]), ctx)
    pd.testing.assert_frame_equal(signals[f"{0:012x}"[:12]], expected)
