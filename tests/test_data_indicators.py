"""Technical indicators: right formulas, causal, and comparable across names."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.indicators import (
    INDICATOR_FEATURES,
    adx,
    bollinger,
    compute,
    obv_normalised,
    rsi,
    stochastic_k,
    trix,
    wilder,
    williams_r,
)


def _panels(n=400, names=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n)))
    cols = [f"T{i}" for i in range(names)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.015, (n, names)), axis=0)), index=idx, columns=cols
    )
    spread = pd.DataFrame(rng.uniform(0.004, 0.03, close.shape), index=idx, columns=cols)
    return {
        "close": close,
        "open": close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.004, close.shape)),
        "high": close * (1 + spread),
        "low": close * (1 - spread * 0.6),
        "volume": pd.DataFrame(rng.lognormal(13, 0.4, close.shape), index=idx, columns=cols),
    }


def test_every_declared_indicator_is_produced():
    assert set(compute(_panels())) == set(INDICATOR_FEATURES)


def test_missing_inputs_produce_nothing():
    assert compute({"close": pd.DataFrame([[1.0]])}) == {}


# --- formulas ----------------------------------------------------------------


def test_wilder_smoothing_matches_its_recursion():
    """Wilder is alpha = 1/n, not the 2/(n+1) of a conventional EMA."""
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=60)))
    x = pd.DataFrame({"A": np.arange(60.0)}, index=idx)
    got = wilder(x, 14)

    manual = x["A"].iloc[:14].mean()
    for value in x["A"].iloc[14:]:
        manual = manual + (value - manual) / 14
    assert got["A"].iloc[-1] == pytest.approx(manual, rel=1e-6)


def test_rsi_is_bounded_and_saturates_on_an_unbroken_rally():
    """Zero average loss is RSI 100, not a division by zero."""
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=60)))
    rising = pd.DataFrame({"A": np.arange(100.0, 160.0)}, index=idx)

    out = rsi(rising).dropna()
    assert out["A"].iloc[-1] == pytest.approx(100.0)
    assert ((out >= 0) & (out <= 100)).all().all()


def test_williams_r_is_the_stochastic_shifted():
    p = _panels()
    k = stochastic_k(p["high"], p["low"], p["close"])
    r = williams_r(p["high"], p["low"], p["close"])
    pd.testing.assert_frame_equal(r, k - 100.0)


def test_bollinger_pct_b_places_price_in_its_bands():
    p = _panels()
    pct_b, width = bollinger(p["close"])
    # Mostly inside the bands, and the width is a positive fraction of the middle.
    # Two standard deviations, so most but not all of the mass sits inside.
    inside = ((pct_b >= 0) & (pct_b <= 1)).to_numpy().mean()
    assert 0.75 < inside < 0.98
    assert (width.dropna() > 0).all().all()


def test_adx_measures_strength_not_direction():
    """A clean trend either way should register; a flat series should not."""
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=300)))
    up = pd.DataFrame({"A": np.arange(100.0, 400.0)}, index=idx)
    flat = pd.DataFrame({"A": np.full(300, 100.0)}, index=idx)

    trending = adx(up * 1.01, up * 0.99, up).dropna()
    still = adx(flat, flat, flat).dropna()
    assert trending["A"].iloc[-1] > 40
    assert still.empty or still["A"].iloc[-1] < 20


def test_obv_is_normalised_so_it_does_not_rank_size():
    """Raw OBV is a running total whose scale follows share count and listing age."""
    p = _panels()
    small = obv_normalised(p["close"], p["volume"])
    large = obv_normalised(p["close"], p["volume"] * 1000.0)
    pd.testing.assert_frame_equal(small, large, check_exact=False, rtol=1e-9)


def test_trix_is_scale_free():
    p = _panels()
    pd.testing.assert_frame_equal(
        trix(p["close"]), trix(p["close"] * 7.0), check_exact=False, rtol=1e-9
    )


# --- the properties that make them usable cross-sectionally -------------------


BOUNDED = {
    "rsi": (0.0, 100.0),
    "stochastic_k": (0.0, 100.0),
    "mfi": (0.0, 100.0),
    "williams_r": (-100.0, 0.0),
    "cmf": (-1.0, 1.0),
    "ultimate_osc": (0.0, 100.0),
    "aroon_osc": (-100.0, 100.0),
    "donchian_pos": (0.0, 1.0),
    "adx": (0.0, 100.0),
}


@pytest.mark.parametrize(("name", "bounds"), sorted(BOUNDED.items()))
def test_a_bounded_oscillator_stays_in_its_range(name, bounds):
    values = compute(_panels())[name].to_numpy()
    finite = values[np.isfinite(values)]
    assert finite.min() >= bounds[0] - 1e-9
    assert finite.max() <= bounds[1] + 1e-9


@pytest.mark.parametrize("name", INDICATOR_FEATURES)
def test_an_indicator_never_moves_when_the_future_changes(name):
    """Wilder smoothing and EMAs are recursive; a seeding mistake leaks backwards."""
    base = _panels(n=300)
    cut = 200

    tampered = {k: v.copy() for k, v in base.items()}
    for frame in tampered.values():
        frame.iloc[cut:] *= 3.0

    pd.testing.assert_frame_equal(
        compute(base)[name].iloc[:cut], compute(tampered)[name].iloc[:cut]
    )


@pytest.mark.parametrize("name", INDICATOR_FEATURES)
def test_an_indicator_carries_no_infinity(name):
    p = _panels()
    p["volume"].iloc[10] = 0.0
    p["high"].iloc[20] = p["low"].iloc[20]  # a zero-range bar
    assert not np.isinf(compute(p)[name].to_numpy()).any()


@pytest.mark.parametrize("name", INDICATOR_FEATURES)
def test_an_indicator_blanks_its_warm_up(name):
    """A value computed from a partial window is a real number that reads as signal."""
    assert compute(_panels(n=400))[name].iloc[0].isna().all()


def test_every_indicator_is_reachable_from_the_dsl():
    """The registry is the leakage firewall: unlisted means unreadable."""
    from dsl.registry import FEATURES

    assert set(INDICATOR_FEATURES) <= set(FEATURES)
