"""Cross-source price validation.

`outlier_mask` only catches a bad print that reverses, which is the right rule for
keeping crash days — and it means a *sustained* error passes silently. A second source is
the only way to notice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.crosscheck import MAX_SINGLE_GAP, compare, sample_tickers

INDEX = pd.bdate_range("2020-01-01", periods=700)


def _series(seed=0, name="T"):
    rng = np.random.default_rng(seed)
    return pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(INDEX)))), index=INDEX, name=name
    )


def test_identical_series_agree():
    base = _series()
    assert compare(base, base).mismatches == 0


def test_a_constant_scale_factor_is_not_a_disagreement():
    """Adjustment conventions differ and are allowed to. Returns are invariant to a
    constant factor, which is why the comparison is on returns rather than levels."""
    base = _series()
    check = compare(base, base * 2.5)
    assert check.mismatches == 0
    assert not check.suspect


def test_a_misapplied_split_is_caught_despite_a_low_rate():
    """It disagrees enormously on exactly one day and perfectly on either side, so a
    rate threshold alone would never see it."""
    base = _series()
    rebased = base.copy()
    rebased.iloc[350:] *= 2.0

    check = compare(base, rebased)
    assert check.rate < 0.05, "the rate is low by construction"
    assert check.max_gap > MAX_SINGLE_GAP
    assert check.suspect, "and the single large gap is what must catch it"


def test_persistent_low_level_disagreement_is_caught_too():
    base = _series()
    rng = np.random.default_rng(1)
    noisy = base * np.exp(np.cumsum(rng.normal(0, 0.05, len(INDEX))))
    assert compare(base, noisy).suspect


def test_too_little_overlap_is_reported_not_guessed():
    base = _series()
    check = compare(base, base.iloc[:20])
    assert check.error == "too little overlap"
    assert not check.suspect


def test_the_sample_skips_names_without_enough_history():
    frame = pd.DataFrame({"LONG": _series(), "SHORT": _series(1)})
    frame.loc[frame.index[300:], "SHORT"] = np.nan
    assert sample_tickers(frame, n=5) == ["LONG"]
