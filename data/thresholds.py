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

    def summary(self) -> str:
        return (
            f"{self.statistic} under {self.null}: p{self.percentile:.0f} = {self.value:.5f} "
            f"(n={self.n_samples}, {self.segment} of {self.snapshot})"
        )


def load_calibrations(path: Path = CALIBRATION_FILE) -> dict[str, Calibration]:
    """Recorded thresholds, or an empty mapping if none have been computed."""
    if not path.exists():
        return {}
    return {k: Calibration(**v) for k, v in json.loads(path.read_text()).items()}


def save_calibrations(calibrations: dict[str, Calibration], path: Path = CALIBRATION_FILE) -> None:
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
