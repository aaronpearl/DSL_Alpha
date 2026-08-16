"""W3 — a gate outcome is a status, and null is not one.

`Verdict.sign_agrees` defaults to `True`. When the IC gate returns first, orientation is
never decided and that default survives into the report — a boolean nobody measured,
indistinguishable from one that was. `monotonicity` renders as `None`, which readers took
to mean "failed monotonicity" when it meant "the gate never ran".
"""

from __future__ import annotations

import pytest

from validation.ledger import (
    UNMEASURED,
    GateLedger,
    GateOutcome,
    GateStatus,
    complete,
    funnel,
)

ORDER = (
    "coverage",
    "ic",
    "orientation",
    "monotonicity",
    "permutation",
    "walk_forward",
    "redundancy",
)


def campaign(n_weak_ic: int = 123, n_total: int = 124) -> list[GateLedger]:
    """The reported campaign: most stop at IC, one gets further and fails fold stability."""
    ledgers = []
    for i in range(n_total):
        led = GateLedger(alpha_hash=f"{i:04d}")
        led.record(GateOutcome("coverage", GateStatus.PASS, value=1200.0, threshold=250.0))
        if i < n_weak_ic:
            led.record(GateOutcome("ic", GateStatus.FAIL, value=0.02, threshold=0.1378))
        else:
            led.record(GateOutcome("ic", GateStatus.PASS, value=0.1584, threshold=0.1378))
            led.record(GateOutcome("orientation", GateStatus.PASS, value=1.0))
            led.record(GateOutcome("monotonicity", GateStatus.PASS, value=0.6, threshold=0.0))
            led.record(GateOutcome("permutation", GateStatus.PASS, value=0.01, threshold=0.05))
            led.record(GateOutcome("walk_forward", GateStatus.FAIL, value=0.25, threshold=0.5))
        ledgers.append(complete(led, ORDER))
    return ledgers


# --- the contradiction the ledger refuses to represent -------------------------


@pytest.mark.parametrize("status", sorted(UNMEASURED, key=lambda s: s.value))
def test_an_unmeasured_status_cannot_carry_a_value(status):
    """The defect, made unconstructable."""
    with pytest.raises(ValueError, match="nothing was measured"):
        GateOutcome("ic", status, value=0.5)


@pytest.mark.parametrize("status", [GateStatus.PASS, GateStatus.FAIL])
def test_a_measured_status_must_carry_a_value(status):
    with pytest.raises(ValueError, match="claims a measurement"):
        GateOutcome("ic", status)


def test_a_gate_that_never_ran_has_no_value():
    """`None` here means 'not measured' and can mean nothing else."""
    led = complete(GateLedger(), ORDER)
    assert led.value_of("monotonicity") is None
    assert led.status_of("monotonicity") is GateStatus.NOT_REACHED


def test_an_absent_gate_reports_not_reached_rather_than_passing():
    assert GateLedger().status_of("ic") is GateStatus.NOT_REACHED


# --- admission semantics -------------------------------------------------------


def test_insufficient_data_fails_closed():
    """A gate that could not decide has not decided in the candidate's favour."""
    assert not GateStatus.INSUFFICIENT_DATA.admits
    assert not GateStatus.ERROR.admits
    assert not GateStatus.NOT_REACHED.admits
    assert GateStatus.PASS.admits
    assert GateStatus.NOT_APPLICABLE.admits


def test_only_pass_and_fail_count_as_measured():
    measured = {s for s in GateStatus if s.was_measured}
    assert measured == {GateStatus.PASS, GateStatus.FAIL}


def test_a_candidate_is_accepted_only_when_every_gate_admits():
    led = GateLedger()
    for gate in ORDER:
        led.record(GateOutcome(gate, GateStatus.PASS, value=1.0))
    assert led.accepted

    led.record(GateOutcome("extra", GateStatus.INSUFFICIENT_DATA))
    assert not led.accepted


def test_an_empty_ledger_is_not_accepted():
    """Nothing evaluated is not the same as everything passed."""
    assert not GateLedger().accepted


# --- the funnel ----------------------------------------------------------------


def test_the_funnel_reproduces_the_reported_campaign():
    """124 in, 123 weak IC, one later fold failure, zero accepted.

    The number that matters is monotonicity: **one** candidate reached it. The old
    presentation showed `None` for all 124 and was read as 124 monotonicity failures.
    """
    table = funnel(campaign(), ORDER)
    assert table.loc["coverage", "reached"] == 124
    assert table.loc["ic", "reached"] == 124
    assert table.loc["ic", "fail"] == 123
    assert table.loc["monotonicity", "reached"] == 1
    assert table.loc["monotonicity", "fail"] == 0, "nobody failed monotonicity"
    assert table.loc["monotonicity", "not_reached"] == 123
    assert table.loc["walk_forward", "fail"] == 1
    assert table.loc["redundancy", "reached"] == 0


def test_no_candidate_is_accepted_in_that_campaign():
    assert sum(led.accepted for led in campaign()) == 0


def test_stopped_at_names_the_first_non_admitting_gate():
    ledgers = campaign()
    assert ledgers[0].stopped_at == "ic"
    assert ledgers[-1].stopped_at == "walk_forward"


def test_completing_a_ledger_is_idempotent():
    led = complete(complete(GateLedger(), ORDER), ORDER)
    assert len(led.outcomes) == len(ORDER)


def test_the_frame_carries_every_outcome():
    frame = campaign()[-1].to_frame()
    assert len(frame) == len(ORDER)
    assert set(frame.columns) >= {"gate", "status", "value", "threshold", "threshold_id"}
    assert frame.status.isin([s.value for s in GateStatus]).all()
