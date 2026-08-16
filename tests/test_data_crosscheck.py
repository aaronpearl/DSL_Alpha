"""Cross-source price validation.

`outlier_mask` only catches a bad print that reverses, which is the right rule for
keeping crash days — and it means a *sustained* error passes silently. A second source is
the only way to notice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.crosscheck import (
    MAX_SINGLE_GAP,
    CrossCheckError,
    compare,
    fetch_yahoo,
    report_payload,
    require_release_quality,
    sample_tickers,
    write_report,
)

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


def test_explicit_cash_action_dates_are_reported_and_excluded():
    base = _series()
    alternative = base.copy()
    alternative.iloc[350:] *= 1.15
    action_date = pd.DatetimeIndex([base.index[350]])
    check = compare(base, alternative, excluded_cash_actions=action_date)
    assert check.excluded_cash_actions == 1
    assert not check.suspect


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


def test_independent_source_validates_response_schema():
    class Response:
        status_code = 200
        content = b"{}"

        @staticmethod
        def json():
            return {
                "chart": {
                    "error": None,
                    "result": [
                        {
                            "timestamp": [1_577_836_800, 1_577_923_200],
                            "indicators": {"adjclose": [{"adjclose": [10.0, 11.0]}]},
                        }
                    ],
                }
            }

    class Session:
        @staticmethod
        def get(url, **kwargs):
            assert "BRK-B" in url
            assert kwargs["timeout"] == 30
            return Response()

    out = fetch_yahoo("BRK.B", Session())
    assert out is not None
    assert out.tolist() == [10.0, 11.0]
    assert isinstance(out.index, pd.DatetimeIndex)


def test_independent_source_rejects_malformed_payload():
    class Response:
        status_code = 200
        content = b"{}"

        @staticmethod
        def json():
            return {"chart": {"error": None, "result": [{}]}}

    class Session:
        @staticmethod
        def get(*args, **kwargs):
            return Response()

    assert fetch_yahoo("AAPL", Session()) is None


def test_the_sample_skips_names_without_enough_history():
    frame = pd.DataFrame({"LONG": _series(), "SHORT": _series(1)})
    frame.loc[frame.index[300:], "SHORT"] = np.nan
    assert sample_tickers(frame, n=5) == ["LONG"]


def test_cross_source_report_is_persisted_and_release_blocking(tmp_path):
    frame = pd.DataFrame(
        [
            {"ticker": "OK", "error": "", "suspect": False},
            {"ticker": "BAD", "error": "", "suspect": True},
        ]
    )
    failed = report_payload(frame, snapshot="2026-01-01", seed=7)
    with pytest.raises(CrossCheckError, match="validation failed"):
        require_release_quality(failed)

    frame.loc[1, "suspect"] = False
    passed = report_payload(frame, snapshot="2026-01-01", seed=7)
    require_release_quality(passed)
    target = write_report(passed, tmp_path / "crosscheck.json")
    assert target.read_text().endswith("\n")
    assert '"release_passed": true' in target.read_text()
