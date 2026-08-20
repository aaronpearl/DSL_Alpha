"""A.3 — `trade_when` as an actual state machine.

The implementation formed entries, forward-filled them, then blanked exit dates. The
fill had already crossed the exit, so the pre-exit position reappeared the day after
every exit and persisted to the end of the sample. `exit_cond` was not an exit; it was a
one-day mask.

Precedence is **exit-first**: on a day where entry and exit are both true, the position
is closed. That is the safer reading, and it has to be stated somewhere testable rather
than left to fall out of the implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsl.operators import trade_when

IDX = pd.date_range("2024-01-01", periods=8, freq="B")


def frame(values):
    return pd.DataFrame({"A": values}, index=IDX)


def run(alpha, enter, exit_):
    return trade_when(frame(enter), frame(alpha), frame(exit_))["A"].to_list()


ALPHA = [1.0, 2, 3, 4, 5, 6, 7, 8]


def test_a_position_does_not_come_back_the_day_after_an_exit():
    """The defect, stated directly."""
    held = run(ALPHA, [1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0])
    assert held[:3] == [1.0, 1.0, 1.0], "entry is held while nothing says otherwise"
    assert all(np.isnan(v) for v in held[3:]), f"exit must be permanent, got {held[3:]}"


def test_entry_holds_its_value_rather_than_tracking_the_alpha():
    """`trade_when` is a gate with memory: it holds what it entered on."""
    held = run(ALPHA, [1, 0, 0, 0, 0, 0, 0, 0], [0] * 8)
    assert held == [1.0] * 8


def test_re_entry_after_an_exit_establishes_a_new_position():
    held = run(ALPHA, [1, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0])
    assert held[:3] == [1.0, 1.0, 1.0]
    assert np.isnan(held[3]) and np.isnan(held[4])
    assert held[5:] == [6.0, 6.0, 6.0], "the new entry holds the alpha of its own day"


def test_exit_wins_when_entry_and_exit_coincide():
    held = run(ALPHA, [1, 0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0])
    assert held[:2] == [1.0, 1.0]
    assert all(np.isnan(v) for v in held[2:]), "a simultaneous signal must close the position"


def test_an_exit_with_no_position_is_harmless():
    held = run(ALPHA, [0, 0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0])
    assert all(np.isnan(v) for v in held[:4])
    assert held[4:] == [5.0, 5.0, 5.0, 5.0]


def test_nothing_is_held_before_the_first_entry():
    held = run(ALPHA, [0, 0, 0, 1, 0, 0, 0, 0], [0] * 8)
    assert all(np.isnan(v) for v in held[:3])
    assert held[3:] == [4.0] * 5


def test_a_missing_alpha_cannot_establish_a_position():
    """There is nothing to hold, so the entry does not take effect."""
    alpha = [1.0, 2, np.nan, 4, 5, 6, 7, 8]
    held = run(alpha, [0, 0, 1, 0, 0, 0, 0, 0], [0] * 8)
    assert all(np.isnan(v) for v in held), f"a NaN entry must not become a position: {held}"


def test_a_later_entry_recovers_after_a_missing_one():
    alpha = [1.0, 2, np.nan, 4, 5, 6, 7, 8]
    held = run(alpha, [0, 0, 1, 1, 0, 0, 0, 0], [0] * 8)
    assert all(np.isnan(v) for v in held[:3])
    assert held[3:] == [4.0] * 5


@pytest.mark.parametrize("n_exits", [1, 3])
def test_every_exit_is_permanent_until_a_new_entry(n_exits):
    """Property form: after any exit, the output stays missing until an entry."""
    rng = np.random.default_rng(0)
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    alpha = pd.DataFrame({"A": rng.normal(size=n)}, index=idx)
    enter = pd.DataFrame({"A": rng.random(n) < 0.05}, index=idx)
    exits = np.zeros(n, dtype=bool)
    exits[rng.choice(np.arange(1, n), size=n_exits, replace=False)] = True
    exit_ = pd.DataFrame({"A": exits}, index=idx)

    held = trade_when(enter, alpha, exit_)["A"].to_numpy()
    entered = enter["A"].to_numpy() & alpha["A"].notna().to_numpy()
    for t in np.flatnonzero(exits):
        following = np.flatnonzero(entered[t + 1 :]) + t + 1
        stop = following[0] if following.size else n
        assert np.isnan(held[t:stop]).all(), f"position survived exit at {t}"
