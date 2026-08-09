"""The leakage guarantee for the whole DSL.

If any operator ever reads forward, the value it produces at date *t* will change when
data after *t* changes. This generates random well-typed trees, evaluates each against
a panel, rewrites every observation after a cut date, and asserts the output up to the
cut is bit-identical. One failing tree here is a look-ahead bug anywhere in the language.
"""

import numpy as np
import pandas as pd
import pytest

from dsl import Const, Context, Feature, Op, Type, canonical, evaluate, max_lookback
from dsl.registry import OPERATORS

CUT = 60


def _leaves(rng):
    pool = [Feature(n) for n in ("close", "open", "high", "low", "volume")]
    pool += [Feature("vix")] * 2
    pool += [Const(float(rng.integers(1, 5)))]
    return pool[rng.integers(len(pool))]


def random_expr(rng, depth: int = 3):
    """Build a well-typed tree bottom-up by only applying operators that fit."""
    if depth <= 0:
        return _leaves(rng)
    for _ in range(24):
        name = list(OPERATORS)[rng.integers(len(OPERATORS))]
        sig = OPERATORS[name]
        children = tuple(random_expr(rng, depth - 1) for _ in range(sig.arity))
        params = tuple(int(rng.integers(2, 12)) for _ in sig.params)
        try:
            return Op(name, children, params)
        except Exception:  # noqa: BLE001 - wrong shapes are expected while sampling
            continue
    return _leaves(rng)


def _perturbed(ctx: Context, cut: int, seed: int = 99) -> Context:
    """Same context, with every value strictly after `cut` replaced by noise."""
    rng = np.random.default_rng(seed)
    panels = {}
    for name, frame in ctx.panels.items():
        new = frame.copy()
        tail = new.iloc[cut + 1 :]
        new.iloc[cut + 1 :] = rng.uniform(1, 500, tail.shape)
        panels[name] = new
    market = {}
    for name, series in ctx.market.items():
        new = series.copy()
        new.iloc[cut + 1 :] = rng.uniform(1, 500, len(new) - cut - 1)
        market[name] = new
    return Context(
        panels=panels,
        market=market,
        sectors=ctx.sectors,
        min_names_per_sector=ctx.min_names_per_sector,
    )


def _head(value, cut: int):
    if isinstance(value, pd.DataFrame | pd.Series):
        return value.iloc[: cut + 1]
    return value


@pytest.mark.parametrize("seed", range(40))
def test_random_expressions_are_causal(seed, ctx):
    """Data after the cut must not change any value at or before it."""
    rng = np.random.default_rng(seed)
    expr = random_expr(rng, depth=3)

    before = _head(evaluate(expr, ctx), CUT)
    after = _head(evaluate(expr, _perturbed(ctx, CUT)), CUT)

    if isinstance(before, pd.DataFrame | pd.Series):
        assert before.equals(after), f"look-ahead in: {canonical(expr)}"
    else:
        assert before == after, f"look-ahead in: {canonical(expr)}"


@pytest.mark.parametrize("name", sorted(OPERATORS))
def test_every_operator_is_exercised_causally(name, ctx):
    """Per-operator version, so a leak cannot hide behind random sampling."""
    sig = OPERATORS[name]
    close, vix = Feature("close"), Feature("vix")
    bool_panel = Op("gt", (close, Const(0)))

    def fits(allowed, candidate):
        return candidate.type in allowed

    children = []
    for allowed in sig.arg_types:
        for candidate in (close, vix, bool_panel, Const(2)):
            if fits(allowed, candidate):
                children.append(candidate)
                break
        else:  # pragma: no cover - registry would have to gain a new type
            pytest.skip(f"no sample value for {name}")
    params = tuple(5 for _ in sig.params)
    expr = Op(name, tuple(children), params)

    before = _head(evaluate(expr, ctx), CUT)
    after = _head(evaluate(expr, _perturbed(ctx, CUT)), CUT)
    assert before.equals(after), f"look-ahead in {name}: {canonical(expr)}"


def test_the_test_can_actually_detect_a_leak(ctx):
    """A deliberately forward-looking expression must fail the same check.

    Without this, the causality suite passing would prove nothing.
    """
    leaky = evaluate(Feature("close"), ctx).shift(-5)  # tomorrow's price, today
    leaky_after = evaluate(Feature("close"), _perturbed(ctx, CUT)).shift(-5)
    assert not leaky.iloc[: CUT + 1].equals(leaky_after.iloc[: CUT + 1])


def test_warmup_region_is_never_reported(ctx):
    """A window that was never full must not produce a number."""
    expr = Op("ts_mean", (Feature("close"),), (20,))
    out = evaluate(expr, ctx)
    assert out.iloc[: max_lookback(expr)].isna().all().all()
    assert out.iloc[max_lookback(expr) :].notna().all().all()


def test_short_history_yields_all_nan(make_ctx):
    """An expression that outruns the available history reports nothing, not garbage."""
    short = make_ctx(n_dates=10)
    out = evaluate(Op("ts_mean", (Feature("close"),), (60,)), short)
    assert out.isna().all().all()


def test_market_series_expression_is_causal(ctx):
    expr = Op("ts_zscore", (Feature("vix"),), (10,))
    assert expr.type is Type.MARKET
    assert _head(evaluate(expr, ctx), CUT).equals(_head(evaluate(expr, _perturbed(ctx, CUT)), CUT))
