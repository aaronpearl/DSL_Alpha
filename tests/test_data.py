def test_unknown_liquidity_fails_closed():
    """A name with no liquidity history must not pass a liquidity screen.

    The mask ended `| dollar_volume.isna()`, so a name nobody had liquidity data for
    *passed* a filter whose docstring says "False where a name is too thinly traded". A
    cross-sectional alpha puts its capital in the tails of the ranking, so the least
    observed names are exactly the ones it wants to hold most — and `capacity_cap` would
    then refuse the position the evaluation layer had already scored. Two layers
    disagreeing about who is tradable.
    """
    import numpy as np
    import pandas as pd

    from data.panels import liquidity_mask

    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    names = ["LIQUID", "THIN", "UNKNOWN"]
    close = pd.DataFrame(100.0, index=dates, columns=names)
    volume = pd.DataFrame({"LIQUID": 1e7, "THIN": 1e3, "UNKNOWN": np.nan}, index=dates)

    mask = liquidity_mask(close * volume)

    assert mask["LIQUID"].iloc[-1], "a genuinely liquid name must pass"
    assert not mask["UNKNOWN"].iloc[-1], "unknown liquidity must fail closed, not pass"
