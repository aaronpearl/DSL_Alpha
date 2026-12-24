"""The universe's limitation is measured and printed, not assumed and forgotten.

The decision to defer buying a governed point-in-time security master is defensible only
with a number attached. These tests hold the measurement honest and hold the caveat
visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from data.panels import START_FLOOR, UNIVERSE_PROVENANCE
from validation.survivorship import (
    BIAS_WINDOW,
    HARD_DELISTING_WINDOW,
    analyse,
    leaver_last_bars,
    membership_provenance,
    yearly_turnover,
)


def synthetic_membership(tickers, leave_at=None):
    """A membership table with a known number of planted leavers."""
    leave_at = leave_at or {}
    return pd.DataFrame(
        {
            "ticker": list(tickers),
            "start_date": [pd.Timestamp(START_FLOOR)] * len(tickers),
            "end_date": [leave_at.get(t, pd.NaT) for t in tickers],
        }
    )


def test_planted_leavers_are_recovered_exactly():
    """A report that cannot count a known answer cannot be trusted on the real one."""
    ctx = make_context(seed=0, n_dates=300)
    close = ctx.panels["close"]
    names = list(close.columns[:10])
    planted = {names[0]: close.index[100], names[1]: close.index[150], names[2]: close.index[200]}

    membership = synthetic_membership(names, planted)
    n_intervals, floored, leavers = membership_provenance(membership)
    assert n_intervals == 10
    assert floored == 10, "every synthetic interval starts at the floor"
    assert leavers == 3, "three planted leavers must be found, no more and no fewer"


def test_a_name_that_stops_trading_at_removal_is_a_hard_delisting():
    """The distinction the report rests on: dying is not the same as being rotated out."""
    ctx = make_context(seed=0, n_dates=300)
    close = ctx.panels["close"].copy()
    dies, rotates = close.columns[0], close.columns[1]

    removal = close.index[200]
    close.loc[removal:, dies] = np.nan  # stops trading at removal
    # `rotates` keeps trading to the end of the panel.

    membership = synthetic_membership([dies, rotates], {dies: removal, rotates: removal})
    table = leaver_last_bars(close, membership).set_index("ticker")

    assert table.loc[dies, "hard_delisting"]
    assert not table.loc[rotates, "hard_delisting"]
    assert table.loc[rotates, "sessions_after_removal"] > HARD_DELISTING_WINDOW


def test_yearly_turnover_separates_floored_entries_from_real_ones():
    """A floored start date is an artefact; counting it as a join hides the artefact."""
    ctx = make_context(seed=0, n_dates=300)
    names = list(ctx.panels["close"].columns[:4])
    membership = synthetic_membership(names)
    membership.loc[3, "start_date"] = pd.Timestamp("2010-06-01")

    table = yearly_turnover(membership)
    floor_year = pd.Timestamp(START_FLOOR).year
    assert table.loc[floor_year, "of_which_floored"] == 3
    assert table.loc[2010, "of_which_floored"] == 0


def test_the_bias_bound_is_finite_and_the_report_is_complete():
    """The end-to-end measurement, on a universe with planted leavers."""
    ctx = make_context(seed=2, n_dates=900)
    close = ctx.panels["close"]
    names = list(close.columns)
    planted = {names[i]: close.index[300 + 40 * i] for i in range(6)}

    report = analyse(ctx, synthetic_membership(names, planted))

    assert report.n_leavers == 6
    assert 0.0 <= report.leaver_cell_share <= 1.0
    assert not report.ic_bound.empty, "the bound is the point of the report"
    for column in ("ic_full", "ic_trimmed", "shift", "relative_shift"):
        assert np.isfinite(report.ic_bound[column]).all(), column
    assert np.isfinite(report.worst_relative_shift)
    assert "worst relative shift" in report.summary()


def test_a_removal_after_the_last_session_has_not_happened_yet():
    """The panel stops in 2021 and the membership table does not."""
    ctx = make_context(seed=2, n_dates=600)
    names = list(ctx.panels["close"].columns)
    past = {names[0]: ctx.index[300]}
    later = {n: ctx.index[-1] + pd.Timedelta(days=400 + i) for i, n in enumerate(names[1:9])}

    known = analyse(ctx, synthetic_membership(names, past))
    report = analyse(ctx, synthetic_membership(names, {**past, **later}))
    joined = synthetic_membership([*names, "LATER"], past)
    joined.loc[len(names), "start_date"] = ctx.index[-1] + pd.Timedelta(days=30)

    assert (report.n_leavers, report.n_hard_delistings) == (1, 0)
    assert report.summary() == known.summary() == analyse(ctx, joined).summary()


def test_trimming_actually_removes_data():
    """Guards the bound against being a no-op that always reports zero shift."""
    from validation.survivorship import _trimmed_context

    ctx = make_context(seed=2, n_dates=600)
    close = ctx.panels["close"]
    names = list(close.columns[:5])
    planted = {n: close.index[400] for n in names}
    leavers = leaver_last_bars(close, synthetic_membership(names, planted))

    trimmed = _trimmed_context(ctx, leavers, BIAS_WINDOW)
    before = int(ctx.panels["close"].notna().to_numpy().sum())
    after = int(trimmed.panels["close"].notna().to_numpy().sum())
    assert after < before, "trimming removed nothing, so the bound would be vacuous"
    # Roughly window+1 sessions per planted leaver.
    assert before - after >= len(names) * BIAS_WINDOW


# --- the caveat has to be visible ---------------------------------------------


def test_the_backtest_report_states_both_limitations():
    """A result that cannot be printed without its caveat cannot be quoted without it."""
    from backtesting import PortfolioConfig, run_backtest
    from dsl.evaluate import normalize_sector_neutral

    ctx = make_context(seed=0, n_dates=300)
    rng = np.random.default_rng(0)
    close = ctx.panels["close"]
    signal = normalize_sector_neutral(
        pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns), ctx
    )
    result = run_backtest(
        signal,
        close,
        ctx.panels["dollar_volume"],
        config=PortfolioConfig(),
        sectors=ctx.sectors,
        universe_provenance=UNIVERSE_PROVENANCE,
    )
    rendered = result.report()
    assert "delistings:" in rendered
    assert "universe:" in rendered
    assert "Wikipedia" in rendered, "the caveat must name what it rests on"


def test_an_unthreaded_caller_shows_unspecified_rather_than_nothing():
    """Silence would read as 'no caveat'; the line is always printed."""
    from backtesting import BacktestResult

    assert "universe:   unspecified" in BacktestResult().report()


@pytest.mark.parametrize("field", ["Wikipedia", START_FLOOR, "delisting returns"])
def test_the_provenance_string_names_what_matters(field):
    assert field in UNIVERSE_PROVENANCE
