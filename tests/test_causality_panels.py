"""A.1 — the causality property test. Must FAIL against the current outlier_mask."""

import numpy as np
import pandas as pd

from data.panels import outlier_mask


def test_no_panel_mask_depends_on_the_future():
    """Perturbing every bar after date t must not change any mask value at or before t.

    This is the property the `shift(-1)` reversal test violates: it lets tomorrow's
    return decide whether today's observation is valid.
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=120, freq="B")
    cols = [f"T{i}" for i in range(6)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.015, (120, 6)), axis=0)), index=idx, columns=cols
    )
    close.iloc[60, 0] *= 3.0  # a spike, so the mask has something to decide about

    base = outlier_mask(close)
    for cut in (61, 70, 90):
        alt = close.copy()
        # arbitrary, aggressive perturbation of the future only
        alt.iloc[cut:] = alt.iloc[cut:] * rng.uniform(0.2, 5.0, alt.iloc[cut:].shape)
        moved = outlier_mask(alt)
        pd.testing.assert_frame_equal(
            base.iloc[:cut],
            moved.iloc[:cut],
            obj=f"mask at or before row {cut} changed when only the future moved",
        )
