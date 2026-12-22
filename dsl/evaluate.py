"""Evaluating an expression tree against a Context.

`evaluate` returns the raw value of a node. `evaluate_alpha` is what the research
pipeline calls: it evaluates the tree, applies the sector-neutral root contract, and
trims the warm-up region the expression's own lookback makes unusable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .context import Context
from .expr import Const, Expr, Feature, max_lookback
from .operators import IMPLEMENTATIONS, normalize_sector_neutral
from .registry import OPERATORS
from .types import Type


class EvaluationError(Exception):
    """An expression could not be evaluated against the given context."""


Value = pd.DataFrame | pd.Series | float


def evaluate(expr: Expr, ctx: Context) -> Value:
    """Evaluate a node. Panels come back as frames, market series as series."""
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Feature):
        return ctx.lookup(expr.name)

    sig = OPERATORS[expr.name]
    impl = IMPLEMENTATIONS.get(expr.name)
    if impl is None:  # pragma: no cover - guards a registry/implementation mismatch
        raise EvaluationError(f"operator {expr.name!r} has no implementation")

    args = [evaluate(child, ctx) for child in expr.children]
    kwargs = dict(zip(sig.params, expr.params, strict=True))
    return impl(*args, ctx=ctx, **kwargs)


def coverage(signal: pd.DataFrame, ctx: Context) -> float:
    """Share of the eligible stock-days on which the signal has a value.

    Eligible means a scored session, a known sector and a price. The panel also has a
    column for every name that ever left the index, about half of them on any day, and no
    signal can cover those.
    """
    known = np.logical_or.reduce(ctx.sector_mask_arrays)
    eligible = (known & ctx.panels["close"].notna().to_numpy())[ctx.warmup :]
    if not eligible.any():
        raise EvaluationError("no session has a stock with a price and a sector")
    return float(signal.notna().to_numpy()[ctx.warmup :][eligible].mean())


def evaluate_alpha(expr: Expr, ctx: Context) -> pd.DataFrame:
    """Evaluate an alpha and apply the sector-neutral root contract.

    Every alpha passes through the same terminal normalisation, so neutrality is a
    property of the pipeline rather than something an individual expression has to
    remember to do. The warm-up region is dropped to NaN: within it the expression's
    operators would be reporting values from windows that were never full.
    """
    if expr.type is not Type.PANEL:
        raise EvaluationError(
            f"an alpha must evaluate to a panel, got {expr.type}. "
            "A market-wide series has no cross-section to rank."
        )

    raw = evaluate(expr, ctx)
    if not isinstance(raw, pd.DataFrame):  # pragma: no cover - type system prevents this
        raise EvaluationError(f"expected a panel, got {type(raw).__name__}")

    # Two reasons to blank leading rows, and the wider one wins. The expression's own
    # lookback is the region where its operators ran on partial windows. The context's
    # warm-up prefix is history handed to a segment so its operators start primed rather
    # than cold; those dates belong to an earlier segment and must never be scored here.
    warmup = max(max_lookback(expr), ctx.warmup)
    if warmup:
        raw = raw.copy()
        raw.iloc[:warmup] = float("nan")
    return normalize_sector_neutral(raw, ctx)
