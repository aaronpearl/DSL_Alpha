"""The model and the columns the ensemble is built from.

Whether its forecasts are out of sample is in `tests/evidence/test_evidence_chain.py`.
"""

import numpy as np
import pandas as pd
import pytest

from dsl import Context
from ensemble.features import context_frame, sector_rank
from ensemble.model import default_model, lightgbm_available


def test_target_is_a_within_sector_rank(dsl_context):
    values = pd.DataFrame(
        np.tile(np.arange(len(dsl_context.columns), dtype=float), (len(dsl_context.index), 1)),
        index=dsl_context.index,
        columns=dsl_context.columns,
    )
    ranked = sector_rank(values, dsl_context.sectors, min_names=5)
    row = ranked.iloc[0].dropna()
    assert row.min() > 0 and row.max() == pytest.approx(1.0)
    # Each sector ranks independently, so 1.0 appears once per sector, not once overall.
    assert (row == 1.0).sum() == len(dsl_context.sector_masks)


def test_model_defaults_are_regularised():
    model = default_model()
    assert model.max_depth == 3
    assert model.learning_rate <= 0.05
    assert model.l2_regularization > 0


def test_the_lightgbm_backend_is_optional():
    """The default path must not require a binary dependency."""
    assert default_model(0) is not None
    if lightgbm_available():
        assert default_model(0, backend="lightgbm") is not None


def test_context_columns_are_present_and_causal(dsl_context):
    """A booster can only condition alpha weights on regime if it can see the regime."""
    frame = context_frame(dsl_context, dsl_context.index)
    assert {"vix", "dispersion", "market_vol20", "breadth"} <= set(frame.columns)

    # Nothing may move when the future changes.
    cut = len(dsl_context.index) // 2
    tampered = dsl_context.panels["close"].copy()
    tampered.iloc[cut:] *= 5.0
    future = Context(
        panels={**dsl_context.panels, "close": tampered},
        market=dsl_context.market,
        sectors=dsl_context.sectors,
        min_names_per_sector=dsl_context.min_names_per_sector,
    )
    after = context_frame(future, future.index)
    pd.testing.assert_frame_equal(frame.iloc[:cut], after.iloc[:cut])
