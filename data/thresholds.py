"""Recorded acceptance thresholds, and where they came from.

A threshold without its provenance is a round number with better manners. Every value
here carries the null it was computed against, the snapshot and segment it was computed
on, and the date — so a reader can judge whether it still applies rather than trusting it.

Loading lives in `data/` because every layer needs to read a threshold and only
`validation/` and `search/` compute them; putting the reader here keeps the import graph
matching the pipeline direction.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

#: Committed, because a threshold is a decision and decisions belong in the repository.
CALIBRATION_FILE = Path(__file__).parent / "reference" / "thresholds.json"


@dataclass
class Calibration:
    """A threshold, and everything needed to judge whether it still applies."""

    statistic: str
    percentile: float
    value: float
    n_samples: int
    null: str
    snapshot: str = ""
    segment: str = ""
    horizon: int = 5
    computed_at: str = field(default_factory=lambda: datetime.now(UTC).date().isoformat())
    #: The whole distribution, briefly, so a reader can see its shape rather than trust
    #: one quantile.
    quantiles: dict[str, float] = field(default_factory=dict)
    #: Everything else that determines whether this number still means what it meant.
    #: Empty strings are "not recorded", which `require_compatible` treats as unknown
    #: rather than matching — an absent field must never satisfy a compatibility check.
    purge: int = 0
    embargo: int = 0
    grammar_version: int = 0
    fitness_version: int = 0
    validation_version: int = 0
    universe_policy: str = ""
    sector_policy: str = ""
    target_definition: str = ""

    def context(self) -> dict[str, object]:
        """The fields a caller's context must match for this threshold to apply."""
        return {
            "snapshot": self.snapshot,
            "segment": self.segment,
            "horizon": self.horizon,
            "purge": self.purge,
            "embargo": self.embargo,
            "grammar_version": self.grammar_version,
            "fitness_version": self.fitness_version,
            "validation_version": self.validation_version,
            "universe_policy": self.universe_policy,
            "sector_policy": self.sector_policy,
            "target_definition": self.target_definition,
        }

    def summary(self) -> str:
        return (
            f"{self.statistic} under {self.null}: p{self.percentile:.0f} = {self.value:.5f} "
            f"(n={self.n_samples}, {self.segment} of {self.snapshot})"
        )


def load_calibrations(path: Path | None = None) -> dict[str, Calibration]:
    """Recorded thresholds, or an empty mapping if none have been computed.

    `path` resolves at call time rather than binding the module constant as a default
    argument. A default argument is evaluated once at import, so redirecting the file —
    which tests and any alternative calibration store need to do — silently had no effect.
    """
    path = path or CALIBRATION_FILE
    if not path.exists():
        return {}
    return {k: Calibration(**v) for k, v in json.loads(path.read_text()).items()}


def save_calibrations(calibrations: dict[str, Calibration], path: Path | None = None) -> None:
    path = path or CALIBRATION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: asdict(v) for k, v in calibrations.items()}, indent=2) + "\n")


def calibrated_or_default(name: str, default: float) -> float:
    """The recorded threshold for `name`, or `default` if none has been computed.

    Falling back rather than failing keeps a fresh checkout runnable, but the fallback is
    exactly what calibration exists to replace — so `is_calibrated` lets a caller report
    which of its thresholds are measured and which are still guesses.
    """
    recorded = load_calibrations().get(name)
    return recorded.value if recorded else default


def is_calibrated(name: str) -> bool:
    return name in load_calibrations()


class ThresholdMismatch(Exception):
    """A recorded threshold does not apply to the context asking for it."""


def require_compatible(name: str, **context: object) -> Calibration:
    """The recorded threshold for `name`, or raise if it does not apply here.

    **Fails closed.** The live instance: `thresholds.json` identifies snapshot
    `2026-08-09` while candidates were validated on `2026-08-15`. Even if those panels are
    nearly identical, "the dates are close" is not a policy — a threshold is the 95th
    percentile of a null computed on specific data under a specific statistic, and reusing
    it across a change nobody characterised is an unrecorded assumption sitting underneath
    every acceptance decision.

    A deliberately reusable threshold is expressible: record an equivalence policy and the
    test that established it, then pass the matching context. What is not expressible is
    silently continuing.
    """
    recorded = load_calibrations().get(name)
    if recorded is None:
        raise ThresholdMismatch(
            f"no calibration recorded for {name!r}. Run the calibration rather than "
            "falling back to a round number."
        )
    expected = recorded.context()
    differing = {
        field: (expected[field], value)
        for field, value in context.items()
        if field in expected and expected[field] != value
    }
    if differing:
        detail = "; ".join(
            f"{field}: threshold has {have!r}, caller has {want!r}"
            for field, (have, want) in sorted(differing.items())
        )
        raise ThresholdMismatch(
            f"{name} was calibrated under a different context and does not apply here. "
            f"{detail}. Recalibrate, or record an equivalence policy and its test."
        )
    return recorded
