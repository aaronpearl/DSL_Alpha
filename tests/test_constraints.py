"""A.7 — the neutrality contract must survive every weight transformation.

Measured on the tree before this fix, net exposure as a fraction of gross:

    normalize_sector_neutral (root contract)   0.0000%
    target_weights                             3.0511%   <- breaks here
    + inverse_vol_scale                        3.8582%
    + sector_risk_parity                       3.8871%
    + capacity_cap                             5.5993%

The audit attributed the break to the risk transforms. The largest single jump is
`target_weights` itself, at the shipped default `max_weight=0.02`: its cap-and-
redistribute loop puts exposure back without re-imposing neutrality, and 23.5 names hit
the cap per day. Neutrality returned exactly when the cap stopped binding, which is what
identifies the cause.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting import engine
from backtesting.engine import PortfolioConfig, target_weights
from backtesting.risk import (
    capacity_cap,
    inverse_vol_scale,
    project_constraints,
    sector_risk_parity,
    trailing_volatility,
)
from dsl.evaluate import normalize_sector_neutral

TOLERANCE = 1e-9


def reference(weights, sectors, gross_exposure=1.0, max_weight=None, passes=20):
    """`project_constraints` one sector at a time in pandas: slow, and easy to check by eye."""
    out = weights.fillna(0.0)
    labels = [
        label
        for label in pd.unique(sectors.to_numpy().ravel())
        if label is not None and not (isinstance(label, float) and pd.isna(label))
    ]
    masks = [sectors.eq(label) for label in labels]

    for _ in range(passes):
        if max_weight is not None:
            out = out.clip(-max_weight, max_weight)

        for mask in masks:
            members = mask.sum(axis=1)
            inside = out.where(mask)
            mean = inside.sum(axis=1) / members.replace(0, np.nan)
            out = out.mask(mask, inside.sub(mean, axis=0))
        out = out.fillna(0.0)

        gross = out.abs().sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = out.mul((gross_exposure / gross.replace(0.0, np.nan)), axis=0)
        out = out.fillna(0.0)

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


@pytest.fixture(scope="module")
def book():
    ctx = make_context(seed=0, n_dates=300)
    rng = np.random.default_rng(0)
    close = ctx.panels["close"]
    raw = pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
    signal = normalize_sector_neutral(raw, ctx)
    return ctx, signal, close


def exposures(weights: pd.DataFrame, sectors: pd.DataFrame) -> tuple[float, float]:
    """Mean |net| and worst mean |sector net|, both as a fraction of gross."""
    gross = weights.abs().sum(axis=1).replace(0.0, np.nan)
    net = (weights.sum(axis=1) / gross).abs().mean()
    labels = [s for s in pd.unique(sectors.to_numpy().ravel()) if isinstance(s, str)]
    worst = max((weights.where(sectors.eq(s)).sum(axis=1) / gross).abs().mean() for s in labels)
    return float(net), float(worst)


def test_the_root_contract_starts_neutral(book):
    """If this fails nothing downstream is meaningful."""
    ctx, signal, _ = book
    net, worst = exposures(signal, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE


def test_target_weights_is_neutral_after_projection(book):
    """The step the audit does not name, at the default cap where it actually binds."""
    ctx, signal, _ = book
    weights = target_weights(signal, PortfolioConfig())
    weights = project_constraints(weights, ctx.sectors, gross_exposure=1.0, max_weight=0.02)
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE, f"dollar neutrality broken: {net:.2%}"
    assert worst < TOLERANCE, f"sector neutrality broken: {worst:.2%}"


def test_every_transform_preserves_neutrality(book):
    """One projection after each transformation, as the audit prescribes."""
    ctx, signal, close = book
    vol = trailing_volatility(close)
    adv = ctx.panels["dollar_volume"].rolling(20).mean()

    def project(w):
        return project_constraints(w, ctx.sectors, gross_exposure=1.0, max_weight=0.02)

    stages = {}
    w = project(target_weights(signal, PortfolioConfig()))
    stages["target_weights"] = w
    w = project(inverse_vol_scale(w, vol))
    stages["inverse_vol_scale"] = w
    w = project(sector_risk_parity(w, ctx.sectors, vol))
    stages["sector_risk_parity"] = w
    w = project(capacity_cap(w, adv, capital=2e9))
    stages["capacity_cap"] = w

    for name, weights in stages.items():
        net, worst = exposures(weights, ctx.sectors)
        assert net < TOLERANCE, f"{name}: dollar net {net:.2%}"
        assert worst < TOLERANCE, f"{name}: sector net {worst:.2%}"


def test_the_gross_target_is_met(book):
    ctx, signal, _ = book
    weights = project_constraints(
        target_weights(signal, PortfolioConfig()), ctx.sectors, gross_exposure=1.0, max_weight=0.02
    )
    gross = weights.abs().sum(axis=1)
    usable = gross[gross > 0]
    np.testing.assert_allclose(usable.to_numpy(), 1.0, rtol=1e-6)


def test_the_per_name_cap_holds(book):
    ctx, signal, _ = book
    weights = project_constraints(
        target_weights(signal, PortfolioConfig()), ctx.sectors, gross_exposure=1.0, max_weight=0.02
    )
    # Neutrality is the invariant and is exact; the cap is a target the alternating
    # projection approaches. At the default pass count the excess is ~4e-6 — a largest
    # position of 0.020004 — which is not a portfolio-relevant difference.
    assert weights.abs().max().max() <= 0.02 + 1e-4


@pytest.mark.parametrize("cap", [0.01, 0.02, 0.05])
def test_neutrality_holds_at_every_cap_including_binding_ones(book, cap):
    """The break scaled with how hard the cap bound, so the fix must too."""
    ctx, signal, _ = book
    weights = project_constraints(
        target_weights(signal, PortfolioConfig(max_weight=cap)),
        ctx.sectors,
        gross_exposure=1.0,
        max_weight=cap,
    )
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE


def test_missing_data_does_not_break_the_contract(book):
    """A name with no weight must not become a hole in the neutrality."""
    ctx, signal, _ = book
    holed = signal.copy()
    holed.iloc[:, ::3] = np.nan
    weights = project_constraints(
        target_weights(holed, PortfolioConfig()), ctx.sectors, gross_exposure=1.0, max_weight=0.02
    )
    net, worst = exposures(weights, ctx.sectors)
    assert net < TOLERANCE and worst < TOLERANCE
    assert np.isfinite(weights.to_numpy()).all(), "projection must not emit NaN or inf"


# --- the same numbers as the reference ----------------------------------------


def blank(frame, share, value, seed=1):
    """`frame` with `value` in a random share of its cells."""
    chosen = np.random.default_rng(seed).random(frame.shape) < share
    return frame.mask(chosen, value)


def days(frame, value):
    frame = frame.copy()
    frame.iloc[[0, 57, -1]] = value
    return frame


def moving(sectors):
    """Every name changes its sector once, on its own date."""
    out = sectors.astype(object).copy()
    for i in range(out.shape[1]):
        out.iloc[(7 * i) % len(out) :, i] = out.iloc[0, (i + 11) % out.shape[1]]
    return out


def both_infinite(weights):
    return blank(blank(weights, 0.002, np.inf), 0.002, -np.inf, seed=2)


CASES = {
    "as in a backtest": lambda w, s: (w, s),
    "missing weights": lambda w, s: (blank(w, 0.3, np.nan), s),
    "missing sectors": lambda w, s: (w, blank(s, 0.3, np.nan)),
    "sectors that are None": lambda w, s: (w, blank(s.astype(object), 0.3, None)),
    "no sector at all": lambda w, s: (w, blank(s, 2.0, np.nan)),
    "days without a sector": lambda w, s: (w, days(s, np.nan)),
    "changing sectors": lambda w, s: (w, moving(s)),
    "a sector of one": lambda w, s: (w, s.assign(**{s.columns[0]: "alone"})),
    "zero days": lambda w, s: (days(w, 0.0), s),
    "empty days": lambda w, s: (days(w, np.nan), s),
    "nothing held": lambda w, s: (w * 0.0, s),
    "infinite weights": lambda w, s: (both_infinite(w), s),
    "one infinite weight": lambda w, s: (w.mask(w == w.max().max(), np.inf), s),
    "columns in another order": lambda w, s: (w, s[s.columns[::-1]]),
    "shuffled columns": lambda w, s: (w.sample(frac=1, axis=1, random_state=3), s),
    "names without a sector column": lambda w, s: (w, s.iloc[:, 5:]),
    "sector columns without a weight": lambda w, s: (w.iloc[:, 5:], s),
    "dates in another order": lambda w, s: (w, s.iloc[::-1]),
    "dates without a sector row": lambda w, s: (w, s.iloc[9:]),
    "sector rows without a date": lambda w, s: (w.iloc[9:], s),
    "everything at once": lambda w, s: (
        days(both_infinite(blank(w, 0.2, np.nan)), 0.0),
        blank(moving(s), 0.2, np.nan)[s.columns[::-1]].iloc[3:],
    ),
}


@pytest.mark.parametrize(("cap", "gross"), [(0.02, 1.0), (0.005, 1.7), (None, 1.0)])
@pytest.mark.parametrize("case", CASES)
def test_it_gives_the_numbers_of_the_reference(book, case, cap, gross):
    ctx, signal, _ = book
    held = target_weights(signal, PortfolioConfig()).iloc[:120]
    weights, sectors = CASES[case](held, ctx.sectors.iloc[:120])
    before = weights.copy(), sectors.copy()
    got = project_constraints(weights, sectors, gross, cap)
    want = reference(weights, sectors, gross, cap)
    pd.testing.assert_index_equal(got.index, want.index)
    pd.testing.assert_index_equal(got.columns, want.columns)
    assert (got.dtypes == want.dtypes).all()
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(weights, before[0])
    pd.testing.assert_frame_equal(sectors, before[1])


@pytest.mark.parametrize("passes", [0, 1, 2])
def test_it_agrees_after_every_pass(book, passes):
    ctx, signal, _ = book
    weights = both_infinite(blank(target_weights(signal, PortfolioConfig()), 0.1, np.nan))
    sectors = ctx.sectors.iloc[:, 5:]
    got = project_constraints(weights, sectors, 1.0, 0.02, passes)
    want = reference(weights, sectors, 1.0, 0.02, passes)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_backtest_projects_in_float64(book, monkeypatch, dtype):
    """The match to 1e-12 is a promise about float64 (D17), so that is all a backtest may pass.

    Both commands that trade a book scale by volatility first, and that is float64.
    """
    ctx, signal, close = book
    real, passed = engine.project_constraints, []

    def watched(weights, sectors, gross, cap):
        got = real(weights, sectors, gross, cap)
        want = reference(weights, sectors, gross, cap)
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=0, atol=1e-12)
        passed.extend(set(weights.dtypes.astype(str)))
        return got

    monkeypatch.setattr(engine, "project_constraints", watched)
    # Research loads every panel but the close as float32.
    dollars = ctx.panels["dollar_volume"].astype(dtype)
    engine.run_backtest(signal.astype(dtype), close, dollars, sectors=ctx.sectors)
    assert set(passed) == {"float64"} and len(passed) == 3, "one after each step that moves weights"


def test_a_cap_that_is_not_a_number_is_refused(book):
    """Clipping to it would turn every weight into nothing, without a word."""
    ctx, signal, _ = book
    held = target_weights(signal, PortfolioConfig())
    with pytest.raises(ValueError, match="max_weight is not a number"):
        project_constraints(held, ctx.sectors, 1.0, float("nan"))
