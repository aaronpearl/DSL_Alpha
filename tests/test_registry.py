"""W5 — preregistration, so a discovered result cannot be reported as a predicted one.

Researcher degrees of freedom are the largest multiple-testing burden here and the only
one that leaves no trace. Choosing the objective after seeing which one produced
acceptances does not appear in any trial count.
"""

from __future__ import annotations

import pytest

from research.registry import (
    ExperimentDefinition,
    RegistryError,
    RunRecord,
    require_matching,
)

FIELDS = dict(
    hypothesis="raw-IC scoring predicts the first validation gate better than the residual",
    snapshot="sha256:abc",
    factors="ff5mom-v1",
    target_definition="within_sector_rank_ic",
    horizon=5,
    segment="train",
    purge=5,
    embargo=10,
    code_commit="9e5c7f2",
    dirty_tree=False,
    grammar_version=1,
    fitness_version=2,
    seeds=tuple(range(10)),
    budget_per_seed=100_000,
    primary_metric="validation_survival_per_10k",
    gates=("coverage", "ic", "orientation"),
    model_selection_rule="best mean over 10 seeds on reusable validation",
    acceptance_criteria="a written result; no gate is lowered",
)


def definition(**overrides) -> ExperimentDefinition:
    return ExperimentDefinition(**{**FIELDS, **overrides})


def test_a_complete_definition_registers():
    assert definition().digest()


@pytest.mark.parametrize(
    "field",
    [
        "hypothesis",
        "snapshot",
        "target_definition",
        "code_commit",
        "primary_metric",
        "model_selection_rule",
        "acceptance_criteria",
    ],
)
def test_a_blank_required_field_is_refused(field):
    """A blank field is the part of the design that stayed undecided until results."""
    with pytest.raises(RegistryError, match="experiment definition needs"):
        definition(**{field: ""})


def test_seeds_and_budget_must_be_declared():
    with pytest.raises(RegistryError, match="declare the seeds"):
        definition(seeds=())
    with pytest.raises(RegistryError, match="positive budget"):
        definition(budget_per_seed=0)


def test_the_digest_ignores_registration_time_only():
    import time

    first = definition()
    time.sleep(0.01)
    assert first.digest() == definition().digest()
    assert first.digest() != definition(horizon=10).digest()


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot", "sha256:different"),
        ("horizon", 21),
        ("seeds", (0, 1)),
        ("budget_per_seed", 50_000),
        ("primary_metric", "something_else"),
        ("gates", ("coverage",)),
        ("model_selection_rule", "whatever looked best"),
    ],
)
def test_changing_any_declared_choice_changes_the_digest(field, value):
    assert definition().digest() != definition(**{field: value}).digest()


def test_a_definition_round_trips():
    original = definition()
    assert ExperimentDefinition.from_json(original.to_json()).digest() == original.digest()


# --- the protection ------------------------------------------------------------


def test_a_matching_run_is_accepted():
    spec = definition()
    require_matching(RunRecord.for_definition(spec), spec)


def test_editing_the_definition_after_the_run_is_refused():
    """The cleanest way to make a discovered result look predicted."""
    spec = definition()
    record = RunRecord.for_definition(spec)
    with pytest.raises(RegistryError, match="changed after the run started"):
        require_matching(record, definition(primary_metric="whatever_worked"))


def test_an_unregistered_run_cannot_be_reported_as_confirmatory():
    with pytest.raises(RegistryError, match="exploratory"):
        require_matching(RunRecord.unregistered(), definition())


def test_exploratory_runs_are_labelled_at_the_start_not_the_end():
    record = RunRecord.unregistered()
    assert record.exploratory and record.definition_digest == ""


def test_a_revision_records_its_ancestor():
    first = definition()
    second = definition(hypothesis="a refined question", supersedes=first.digest())
    assert second.supersedes == first.digest()
    assert second.digest() != first.digest()
