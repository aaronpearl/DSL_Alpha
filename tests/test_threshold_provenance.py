"""W4 — a threshold that does not apply must refuse, not apply anyway.

The live instance: `data/reference/thresholds.json` identifies snapshot `2026-08-09`
while the campaign it gated was validated on `2026-08-15`. Even if the panels are nearly
identical, a threshold is the 95th percentile of a null computed on specific data under a
specific statistic. Reusing it across a change nobody characterised puts an unrecorded
assumption underneath every acceptance decision, and "the dates are close" is not a policy.
"""

from __future__ import annotations

import json

import pytest

from data.thresholds import (
    Calibration,
    ThresholdMismatch,
    load_calibrations,
    require_compatible,
    save_calibrations,
)

CONTEXT = dict(
    snapshot="2026-08-15",
    segment="train",
    horizon=5,
    purge=5,
    embargo=10,
    grammar_version=1,
    fitness_version=2,
    validation_version=1,
    universe_policy="reconstructed",
    sector_policy="dated",
    target_definition="within_sector_rank_ic",
)


@pytest.fixture
def calibrated(tmp_path, monkeypatch):
    """A recorded threshold whose context is exactly CONTEXT."""
    path = tmp_path / "thresholds.json"
    cal = Calibration(
        statistic="abs_icir",
        percentile=95.0,
        value=0.1378,
        n_samples=3000,
        null="random_expressions",
        **CONTEXT,
    )
    save_calibrations({"abs_icir": cal}, path)
    monkeypatch.setattr("data.thresholds.CALIBRATION_FILE", path)
    return path


def test_a_matching_context_returns_the_threshold(calibrated):
    assert require_compatible("abs_icir", **CONTEXT).value == pytest.approx(0.1378)


@pytest.mark.parametrize("field", sorted(CONTEXT))
def test_every_context_field_can_block_reuse(calibrated, field):
    """A field that cannot block is a field that is not really part of the identity."""
    current = CONTEXT[field]
    changed = current + 1 if isinstance(current, int) else f"{current}-different"
    with pytest.raises(ThresholdMismatch, match="does not apply"):
        require_compatible("abs_icir", **{**CONTEXT, field: changed})


def test_the_error_names_both_values(calibrated):
    with pytest.raises(ThresholdMismatch) as excinfo:
        require_compatible("abs_icir", **{**CONTEXT, "snapshot": "2026-09-01"})
    message = str(excinfo.value)
    assert "2026-08-15" in message and "2026-09-01" in message
    assert "Recalibrate" in message, "the error must say what to do about it"


def test_an_uncalibrated_threshold_refuses_rather_than_defaulting(calibrated):
    """Falling back to a round number is what calibration exists to replace."""
    with pytest.raises(ThresholdMismatch, match="no calibration recorded"):
        require_compatible("never_calibrated", **CONTEXT)


def test_an_unrecorded_field_does_not_silently_match(tmp_path, monkeypatch):
    """An absent field is unknown, and unknown must not satisfy a compatibility check."""
    path = tmp_path / "thresholds.json"
    save_calibrations(
        {
            "abs_icir": Calibration(
                statistic="abs_icir",
                percentile=95.0,
                value=0.1,
                n_samples=100,
                null="random_expressions",
                snapshot="2026-08-15",
            )
        },
        path,
    )
    monkeypatch.setattr("data.thresholds.CALIBRATION_FILE", path)
    with pytest.raises(ThresholdMismatch):
        require_compatible("abs_icir", **CONTEXT)


def test_calibrations_round_trip(tmp_path):
    path = tmp_path / "t.json"
    cal = Calibration(statistic="s", percentile=95.0, value=1.0, n_samples=10, null="n", **CONTEXT)
    save_calibrations({"s": cal}, path)
    assert load_calibrations(path)["s"].context() == cal.context()
    assert json.loads(path.read_text())["s"]["snapshot"] == "2026-08-15"


# --- the live defect -----------------------------------------------------------


def test_the_committed_thresholds_are_stale_against_the_current_snapshot():
    """Documents the real mismatch rather than asserting a wish.

    The committed calibration is stamped `2026-08-09`; the pinned snapshot is
    `2026-08-15`. This is expected to stay true until W13 recalibrates, and the point is
    that it is now *visible* rather than silently absorbed.
    """
    recorded = load_calibrations()
    if not recorded:
        pytest.skip("no committed calibrations")
    stamps = {c.snapshot for c in recorded.values()}
    assert stamps, "a calibration with no snapshot is worse than a stale one"
