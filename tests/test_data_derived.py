"""Derived panel features: do they compute what they claim, and only from the past?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.derived import DERIVED_FEATURES, YANG_ZHANG_K, derive, with_derived


def _panels(n=200, seed=0, **override):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n)))
    cols = ["A", "B", "C"]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.015, (n, 3)), axis=0)), index=idx, columns=cols
    )
    spread = pd.DataFrame(rng.uniform(0.002, 0.03, close.shape), index=idx, columns=cols)
    panels = {
        "close": close,
        "open": close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.005, close.shape)),
        "high": close * (1 + spread),
        "low": close * (1 - spread),
        "volume": pd.DataFrame(rng.lognormal(13, 0.4, close.shape), index=idx, columns=cols),
    }
    panels["dollar_volume"] = close * panels["volume"]
    panels.update(override)
    return panels


def test_every_declared_feature_is_produced():
    out = derive(_panels())
    assert set(out) == set(DERIVED_FEATURES)


def test_missing_inputs_produce_nothing_rather_than_an_error():
    """A snapshot pinned before a field existed must still load."""
    assert derive({"close": pd.DataFrame([[1.0]])}) == {}


def test_typical_price_is_the_vwap_proxy():
    p = _panels()
    expected = (p["high"] + p["low"] + p["close"]) / 3
    pd.testing.assert_frame_equal(derive(p)["typical_price"], expected)


def test_dollar_volume_is_turnover_in_currency():
    p = _panels()
    pd.testing.assert_frame_equal(derive(p)["dollar_volume"], p["close"] * p["volume"])


def test_the_two_session_returns_compose_to_the_daily_return():
    """(1 + overnight)(1 + intraday) - 1 is close-to-close. That is what makes it a split."""
    p = _panels()
    out = derive(p)
    composed = (1 + out["overnight_ret"]) * (1 + out["intraday_ret"]) - 1
    daily = p["close"] / p["close"].shift(1) - 1
    pd.testing.assert_frame_equal(composed.iloc[1:], daily.iloc[1:], check_exact=False, rtol=1e-9)


def test_overnight_return_reaches_back_exactly_one_bar():
    p = _panels()
    out = derive(p)
    assert out["overnight_ret"].iloc[0].isna().all(), "day one has no prior close"
    assert out["intraday_ret"].iloc[0].notna().all(), "intraday needs no history"


# --- the variance estimators -------------------------------------------------


def test_parkinson_matches_its_published_formula():
    p = _panels()
    expected = np.log(p["high"] / p["low"]) ** 2 / (4 * np.log(2))
    pd.testing.assert_frame_equal(derive(p)["pk_var"], expected, check_exact=False, rtol=1e-12)


def test_garman_klass_matches_its_published_formula():
    p = _panels()
    hl = np.log(p["high"] / p["low"])
    co = np.log(p["close"] / p["open"])
    expected = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    pd.testing.assert_frame_equal(derive(p)["gk_var"], expected, check_exact=False, rtol=1e-12)


def test_rogers_satchell_is_drift_independent():
    """Its whole reason for existing: a trending name is not a volatile one.

    On a bar that opens at the low and closes at the high — pure drift, no reversal —
    Rogers-Satchell reports zero while Parkinson reports the full range.
    """
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=2)))
    cols = ["A"]
    frame = lambda v: pd.DataFrame([[v], [v]], index=idx, columns=cols)  # noqa: E731
    out = derive(
        {
            "open": frame(100.0),
            "low": frame(100.0),
            "high": frame(110.0),
            "close": frame(110.0),
            "volume": frame(1e6),
            "dollar_volume": frame(1.1e8),
        }
    )
    assert out["rs_var"].abs().max().max() < 1e-12
    assert out["pk_var"].min().min() > 0


def test_yang_zhang_sees_an_overnight_gap_that_the_range_estimators_miss():
    """Parkinson and Garman-Klass are computed inside the session and cannot see a gap."""
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=3)))
    cols = ["A"]
    # Flat sessions, but the second day opens 10% above the prior close.
    close = pd.DataFrame([[100.0], [110.0], [110.0]], index=idx, columns=cols)
    open_ = pd.DataFrame([[100.0], [110.0], [110.0]], index=idx, columns=cols)
    out = derive(
        {
            "open": open_,
            "close": close,
            "high": close,
            "low": close,
            "volume": close * 1e4,
            "dollar_volume": close * close * 1e4,
        }
    )
    gap_day = out["yz_var"].iloc[1, 0]
    assert gap_day == pytest.approx(np.log(110 / 100) ** 2, rel=1e-9)
    assert out["pk_var"].iloc[1, 0] == pytest.approx(0.0, abs=1e-12)


def test_yang_zhang_weights_its_two_intraday_terms():
    p = _panels()
    out = derive(p)
    overnight = np.log(p["open"] / p["close"].shift(1)) ** 2
    co = np.log(p["close"] / p["open"]) ** 2
    expected = overnight + YANG_ZHANG_K * co + (1 - YANG_ZHANG_K) * out["rs_var"]
    pd.testing.assert_frame_equal(out["yz_var"], expected, check_exact=False, rtol=1e-12)


def test_amihud_is_impact_per_unit_of_turnover():
    p = _panels()
    out = derive(p)
    expected = (p["close"] / p["close"].shift(1) - 1).abs() / (p["close"] * p["volume"])
    pd.testing.assert_frame_equal(out["amihud_illiq"], expected, check_exact=False, rtol=1e-12)


# --- causality and hygiene ---------------------------------------------------


@pytest.mark.parametrize("feature", DERIVED_FEATURES)
def test_a_derived_feature_never_moves_when_the_future_changes(feature):
    """The guarantee the whole system rests on, checked one feature at a time."""
    base = _panels(n=120)
    cut = 80

    tampered = {k: v.copy() for k, v in base.items()}
    for frame in tampered.values():
        frame.iloc[cut:] *= 3.0

    original = derive(base)[feature].iloc[:cut]
    after = derive(tampered)[feature].iloc[:cut]
    pd.testing.assert_frame_equal(original, after)


@pytest.mark.parametrize("feature", DERIVED_FEATURES)
def test_no_derived_feature_carries_an_infinity(feature):
    """A zero price or a zero-volume day must give NaN, not an infinity that propagates."""
    p = _panels()
    p["volume"].iloc[10] = p["dollar_volume"].iloc[10] = 0.0
    p["close"].iloc[20] = 0.0
    values = derive(p)[feature].to_numpy()
    assert not np.isinf(values).any()


def test_with_derived_leaves_the_input_alone():
    p = _panels()
    before = set(p)
    merged = with_derived(p)
    from data.indicators import INDICATOR_FEATURES

    assert set(p) == before, "the caller's dict must not be mutated"
    assert set(merged) == before | set(DERIVED_FEATURES) | set(INDICATOR_FEATURES)
