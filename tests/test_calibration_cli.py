"""W13 — the caller that lets thresholds be regenerated.

`validation/calibration.py` could compute thresholds since it was written, and
`calibrate()` was called **only by tests**. Nothing regenerated
`data/reference/thresholds.json`, so it still identified snapshot `2026-08-09` while the
panel had moved to `2026-08-17` — and `require_compatible` fails closed, which blocked
every acceptance decision in the project.

That is the same defect as the unreachable operators, the uncalled factor matrix and the
engine nothing could select: a correct, tested capability with no way to invoke it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from research.calibrate import RANDOM_ALPHA, SHUFFLED_RETURNS, calibrate_all, main


def test_both_nulls_are_recorded(dsl_context):
    """Two nulls, because they answer different questions.

    Random alphas say what an expression with no thesis reaches on this panel. Shuffled
    returns say what *one* alpha reaches when date alignment is destroyed but the
    cross-sections are intact.
    """
    out = calibrate_all(dsl_context, snapshot="2026-01-01", iterations=20, shuffle_iterations=15)

    assert set(out) == {RANDOM_ALPHA, SHUFFLED_RETURNS}
    for recorded in out.values():
        assert recorded["n_samples"] > 0
        assert np.isfinite(recorded["value"])
        assert set(recorded["quantiles"]) == {"p50", "p75", "p90", "p95", "p99"}


def test_provenance_is_recorded_so_the_gate_can_check_it(dsl_context):
    """A threshold without provenance cannot be refused when it stops applying.

    `require_compatible` compares these fields and raises on any mismatch; that is the
    whole mechanism, and it needs the fields to be there.
    """
    out = calibrate_all(dsl_context, snapshot="2026-01-01", horizon=5, iterations=15)

    for recorded in out.values():
        assert recorded["snapshot"] == "2026-01-01"
        assert recorded["segment"] == "train"
        assert recorded["horizon"] == 5
        assert recorded["computed_at"]


def test_the_written_file_is_accepted_by_the_gate_that_reads_it(dsl_context, tmp_path, monkeypatch):
    """The round trip that matters: calibrate, load, and pass the provenance check.

    Writing a file the loader then rejects would be a recalibration that changed nothing.
    """
    import data.thresholds as thresholds_mod

    out = calibrate_all(dsl_context, snapshot="2026-01-01", iterations=20, shuffle_iterations=15)
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    # `load_calibrations` resolves the path at call time rather than binding the module
    # constant as a default argument, so patching the constant is enough and there is no
    # cache to clear.
    monkeypatch.setattr(thresholds_mod, "CALIBRATION_FILE", path)

    recorded = thresholds_mod.require_compatible(
        RANDOM_ALPHA, snapshot="2026-01-01", segment="train", horizon=5
    )
    assert np.isfinite(recorded.value)

    with pytest.raises(thresholds_mod.ThresholdMismatch, match="different context"):
        thresholds_mod.require_compatible(RANDOM_ALPHA, snapshot="2020-01-01")


def test_a_dry_run_writes_nothing(dsl_context, tmp_path, monkeypatch, capsys):
    """The file gates every acceptance, so it must be possible to look before writing."""
    from data.panels_io import PRICE_FIELDS

    snapshot = tmp_path / "2026-01-01"
    snapshot.mkdir()
    for field in PRICE_FIELDS:
        dsl_context.panels[field].to_parquet(snapshot / f"{field}.parquet")
    dsl_context.sectors.to_parquet(snapshot / "sectors.parquet")
    import pandas as pd

    pd.DataFrame(dsl_context.market).to_parquet(snapshot / "market.parquet")

    target = tmp_path / "thresholds.json"
    main(
        [
            "--snapshot",
            str(snapshot),
            "--iterations",
            "10",
            "--shuffle-iterations",
            "10",
            "--output",
            str(target),
            "--dry-run",
        ]
    )
    assert not target.exists(), "a dry run must not touch the file that gates acceptance"
    assert "dry run" in capsys.readouterr().out


def test_nonsense_iteration_counts_are_refused():
    with pytest.raises(SystemExit):
        main(["--iterations", "0"])
