"""W3 — one row per candidate per gate, with a status that is never a default.

`Verdict.sign_agrees` defaults to `True`. When the IC gate returns first, orientation is
never decided and that default survives into the report — a boolean that was never
measured, indistinguishable from one that was. `monotonicity` has the same shape: it
renders as `None` in the top table, which readers took to mean "failed monotonicity" when
it meant "the gate never ran".

**Null is not a gate state.** A gate outcome is a status, a value, the threshold it was
compared against, and when it happened. Six statuses, because the difference between them
is the difference between "this alpha is bad" and "we did not look":

    PASS               measured, cleared the threshold
    FAIL               measured, did not clear it
    NOT_REACHED        an earlier gate returned first; nothing was computed
    NOT_APPLICABLE     the gate does not apply to this candidate
    INSUFFICIENT_DATA  attempted, not enough evidence to decide
    ERROR              the gate itself failed

`INSUFFICIENT_DATA` fails closed for admission. A gate that cannot decide has not decided
in the candidate's favour.

The alpha-level summary may denormalise the last result for speed, but this ledger is the
source of truth, and the funnel is computed from it rather than reconstructed by guessing
which gate returned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

import pandas as pd


class GateStatus(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_REACHED = "NOT_REACHED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    #: Attempted, but the bucketing itself was unusable — too few names per group, or
    #: every bucket collapsed to the same value. Distinct from INSUFFICIENT_DATA because
    #: the remedy differs: fewer buckets rather than more dates.
    DEGENERATE_BUCKETS = "DEGENERATE_BUCKETS"
    ERROR = "ERROR"

    @property
    def was_measured(self) -> bool:
        """Whether a number was actually computed. The distinction the defaults erased."""
        return self in (GateStatus.PASS, GateStatus.FAIL)

    @property
    def admits(self) -> bool:
        """Whether this outcome permits admission.

        `INSUFFICIENT_DATA` does not: a gate that could not decide has not decided in the
        candidate's favour, and treating it as a pass is how an unmeasured value becomes
        an acceptance.
        """
        return self in (GateStatus.PASS, GateStatus.NOT_APPLICABLE)


#: Statuses that mean the gate never ran, so no value can be attributed to it.
UNMEASURED = frozenset(
    {
        GateStatus.NOT_REACHED,
        GateStatus.NOT_APPLICABLE,
        GateStatus.INSUFFICIENT_DATA,
        GateStatus.DEGENERATE_BUCKETS,
    }
)


@dataclass(frozen=True)
class GateOutcome:
    """What one gate concluded about one candidate."""

    gate: str
    status: GateStatus
    #: The statistic the gate computed. `None` whenever `status.was_measured` is false —
    #: and a value with an unmeasured status is a contradiction, refused at construction.
    value: float | None = None
    threshold: float | None = None
    #: Identifies the calibration the threshold came from, so a stored row can be checked
    #: against the null it was derived from rather than assumed current.
    threshold_id: str = ""
    reason: str = ""
    evaluated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if self.status in UNMEASURED and self.value is not None:
            raise ValueError(
                f"{self.gate}: status {self.status.value} means nothing was measured, "
                f"but a value of {self.value} was supplied. That combination is exactly "
                "the ambiguity this ledger exists to remove."
            )
        if self.status.was_measured and self.value is None:
            raise ValueError(
                f"{self.gate}: status {self.status.value} claims a measurement, "
                "but no value was supplied"
            )


@dataclass
class GateLedger:
    """Every gate outcome for one candidate, in the order they were attempted."""

    alpha_hash: str = ""
    outcomes: list[GateOutcome] = field(default_factory=list)

    def record(self, outcome: GateOutcome) -> None:
        self.outcomes.append(outcome)

    def status_of(self, gate: str) -> GateStatus:
        for outcome in self.outcomes:
            if outcome.gate == gate:
                return outcome.status
        return GateStatus.NOT_REACHED

    def value_of(self, gate: str) -> float | None:
        """The measured value, or None. Never a default standing in for a measurement."""
        for outcome in self.outcomes:
            if outcome.gate == gate:
                return outcome.value
        return None

    @property
    def stopped_at(self) -> str:
        """The gate that ended this candidate's run, or "" if it cleared them all."""
        for outcome in self.outcomes:
            if not outcome.status.admits:
                return outcome.gate
        return ""

    @property
    def accepted(self) -> bool:
        return bool(self.outcomes) and all(o.status.admits for o in self.outcomes)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "alpha_hash": self.alpha_hash,
                    "gate": o.gate,
                    "status": o.status.value,
                    "value": o.value,
                    "threshold": o.threshold,
                    "threshold_id": o.threshold_id,
                    "reason": o.reason,
                    "evaluated_at": o.evaluated_at,
                }
                for o in self.outcomes
            ]
        )


def complete(ledger: GateLedger, ordering: tuple[str, ...]) -> GateLedger:
    """Fill in `NOT_REACHED` for every gate after the one that stopped this candidate.

    Validation stops at the first failure, so most gates in an ordering never run. Leaving
    them absent makes the funnel a guess; recording them explicitly makes "0 candidates
    reached monotonicity" a statement rather than an inference.
    """
    seen = {o.gate for o in ledger.outcomes}
    for gate in ordering:
        if gate not in seen:
            ledger.record(GateOutcome(gate=gate, status=GateStatus.NOT_REACHED))
    return ledger


def funnel(ledgers: list[GateLedger], ordering: tuple[str, ...]) -> pd.DataFrame:
    """Per-gate counts: how many reached it, and what happened to them.

    This is the validation funnel, computed rather than reconstructed. A campaign where
    123 candidates stopped at the IC gate shows 0 reaching monotonicity — and does not
    imply 123 monotonicity failures, which is precisely what the old presentation did.
    """
    rows = []
    for gate in ordering:
        statuses = [led.status_of(gate) for led in ledgers]
        reached = sum(1 for s in statuses if s is not GateStatus.NOT_REACHED)
        rows.append(
            {
                "gate": gate,
                "reached": reached,
                **{
                    status.value.lower(): sum(1 for s in statuses if s is status)
                    for status in GateStatus
                },
            }
        )
    return pd.DataFrame(rows).set_index("gate")
