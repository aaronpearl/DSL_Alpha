"""W5 — preregistration: what the experiment was, decided before it ran.

Researcher degrees of freedom are the largest multiple-testing burden in this system and
the hardest to account for, because they leave no trace. Choosing the objective after
seeing which objective produced acceptances, adjusting a gate because too few passed,
redefining the candidate family after seeing the winners — none of these appear in a trial
count, and all of them inflate the significance of whatever survives.

An `ExperimentDefinition` is written **before execution** and hashed. The run stores the
hash. Changing anything produces a new version rather than editing the old row, so the
sequence of definitions is itself the record of how the research question moved.

This does not prevent exploration. It makes exploratory work *labelled*: an analysis run
without a prior definition is `exploratory=True` and can never be reported as confirmatory
without a new definition and a new run. The distinction the registry protects is not
"allowed versus forbidden" but "predicted versus discovered".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime


class RegistryError(Exception):
    """A definition is incomplete, or a result does not match the one it claims."""


@dataclass(frozen=True)
class ExperimentDefinition:
    """Everything that must be fixed before the experiment is allowed to run."""

    #: What is being asked, in one sentence. Not decoration — an experiment whose
    #: hypothesis cannot be written down before the run is an exploration.
    hypothesis: str
    #: Content identity of the panels and the factor bundle.
    snapshot: str
    factors: str
    #: What is being predicted, and over what span.
    target_definition: str
    horizon: int
    #: Temporal design.
    segment: str
    purge: int
    embargo: int
    #: Code and configuration identity.
    code_commit: str
    dirty_tree: bool
    grammar_version: int
    fitness_version: int
    #: The declared budget. Recorded before the run so "we stopped when it looked good"
    #: is not available afterwards.
    seeds: tuple[int, ...]
    budget_per_seed: int
    #: Metrics and gates that will decide the outcome, named in advance.
    primary_metric: str
    gates: tuple[str, ...]
    #: The rule for choosing among configurations, so selection is not invented later.
    model_selection_rule: str
    #: What would count as success, and what would count as failure.
    acceptance_criteria: str
    #: Which comparisons are planned. Comparisons discovered afterwards are exploratory.
    declared_comparisons: tuple[str, ...] = ()
    registered_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    #: An experiment that reads a prior definition and refines it records the ancestor,
    #: so the chain of revisions is visible rather than a single overwritten row.
    supersedes: str = ""

    def __post_init__(self) -> None:
        missing = [
            name
            for name in (
                "hypothesis",
                "snapshot",
                "target_definition",
                "code_commit",
                "primary_metric",
                "model_selection_rule",
                "acceptance_criteria",
            )
            if not getattr(self, name)
        ]
        if missing:
            raise RegistryError(
                f"an experiment definition needs {missing}. A blank field is not a "
                "shortcut, it is the part of the design that stayed undecided until the "
                "results were visible."
            )
        if not self.seeds:
            raise RegistryError("declare the seeds before running, not after")
        if self.budget_per_seed <= 0:
            raise RegistryError("declare a positive budget per seed")

    def digest(self) -> str:
        """Stable hash over the definition, excluding the registration timestamp."""
        payload = {k: v for k, v in asdict(self).items() if k != "registered_at"}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> ExperimentDefinition:
        raw = json.loads(text)
        for key in ("seeds", "gates", "declared_comparisons"):
            if key in raw and raw[key] is not None:
                raw[key] = tuple(raw[key])
        return cls(**raw)


@dataclass
class RunRecord:
    """A run, and the definition it claims to be executing."""

    definition_digest: str
    #: True when no definition preceded the run. Such a result is exploratory and cannot
    #: be reported as confirmatory without a fresh definition and a fresh run.
    exploratory: bool = False
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @classmethod
    def for_definition(cls, definition: ExperimentDefinition) -> RunRecord:
        return cls(definition_digest=definition.digest())

    @classmethod
    def unregistered(cls) -> RunRecord:
        """An exploratory run, labelled as such at the moment it starts."""
        return cls(definition_digest="", exploratory=True)


def require_matching(record: RunRecord, definition: ExperimentDefinition) -> None:
    """Refuse a result whose definition changed after the run began.

    Editing a definition mid-flight and reporting against the edited version is the
    cleanest possible way to make a discovered result look predicted, and it leaves no
    other trace.
    """
    if record.exploratory:
        raise RegistryError(
            "this run was not preregistered; its results are exploratory and cannot be "
            "reported against a definition written afterwards"
        )
    if record.definition_digest != definition.digest():
        raise RegistryError(
            "the definition changed after the run started. Register the new version as a "
            "separate experiment with `supersedes` set, and re-run it."
        )
