"""A.2 — segment evaluation must match continuous evaluation.

Evaluating a segment from a cold start makes its early outputs differ from what a
continuous live process would produce, and makes any expression whose lookback exceeds
the segment length *entirely* NaN — so it fails the coverage gate regardless of merit.
That is not a harsh judgement of long-horizon alphas, it is the absence of one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from dsl import evaluate_alpha, parse
from search import split_context

# Chosen so the lookback exceeds the validation segment: that is the case that goes from
# "slightly wrong at the edges" to "unmeasurable".
LONG = "ts_mean(close, 200)"
RECURSIVE = "ts_ewma(close, 60)"
RANKED = "ts_rank(close, 120)"


@pytest.fixture(scope="module")
def contexts():
    full = make_context(seed=3, n_dates=800)
    train, validation, holdout = split_context(full, 0.6, 0.2)
    return full, train, validation, holdout


@pytest.mark.parametrize("source", [LONG, RECURSIVE, RANKED])
def test_segment_evaluation_equals_continuous_evaluation(contexts, source):
    """The property the whole fix exists to establish."""
    full, _, validation, _ = contexts
    expr = parse(source)

    # Compare only the scoreable region: the warm-up prefix is masked by construction
    # and is not part of the contract.
    segment = evaluate_alpha(expr, validation).iloc[validation.warmup :]
    continuous = evaluate_alpha(expr, full).reindex(segment.index)

    assert segment.notna().any().any(), "nothing to compare — the segment is all NaN"
    pd.testing.assert_frame_equal(segment, continuous, check_exact=False, atol=1e-10, rtol=1e-10)


def test_a_lookback_longer_than_the_segment_is_still_measurable(contexts):
    """`ts_mean(close, 200)` on a ~155-day segment was 100% NaN before the fix."""
    _, _, validation, _ = contexts
    signal = evaluate_alpha(parse(LONG), validation).iloc[validation.warmup :]
    scoreable = signal.notna().any(axis=1).sum()
    assert scoreable > 0, "a 200-day mean must be computable on a shorter segment"
    # It should be usable on most of the segment, not merely on the last day.
    assert scoreable >= 0.9 * len(signal), f"only {scoreable} of {len(signal)} dates usable"


def test_the_warmup_prefix_is_never_scored(contexts):
    """A warm-up row exists to prime operators, not to be part of the sample."""
    _, _, validation, _ = contexts
    signal = evaluate_alpha(parse("close"), validation)
    prefix, scored = signal.iloc[: validation.warmup], signal.iloc[validation.warmup :]
    assert validation.warmup > 0, "the validation segment should carry prior history"
    assert prefix.isna().all().all(), "warm-up rows must never carry a value"
    assert scored.notna().any().any(), "the scoreable region must survive"
    assert scored.index.equals(validation.score_index)


def test_warmup_history_cannot_reach_forward(contexts):
    """The prefix supplies past features only — it must not import future labels."""
    full, _, validation, _ = contexts
    # Corrupt everything strictly after the segment's first scoreable date. That date's
    # own value legitimately uses its own bar, so perturbing from the date itself would
    # be testing causality backwards.
    start = validation.score_index[1]
    perturbed = {name: frame.copy() for name, frame in full.panels.items()}
    for frame in perturbed.values():
        frame.loc[start:] = frame.loc[start:] * 1.5

    from dsl import Context

    moved = Context(
        panels=perturbed,
        market=dict(full.market),
        sectors=full.sectors,
        min_names_per_sector=full.min_names_per_sector,
    )
    _, moved_validation, _ = split_context(moved, 0.6, 0.2)
    before = evaluate_alpha(parse(RECURSIVE), validation)
    after = evaluate_alpha(parse(RECURSIVE), moved_validation)
    # The first scoreable row depends only on the prefix, which was not perturbed.
    first_before = before.iloc[validation.warmup].dropna()
    first_after = after.iloc[moved_validation.warmup].dropna()
    assert not first_before.empty
    np.testing.assert_allclose(
        first_before.to_numpy(), first_after.to_numpy(), rtol=1e-10, atol=1e-10
    )
