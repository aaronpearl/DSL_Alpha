"""Is the edge a plateau, or a spike?

A genuine effect is not sharply tuned. If `ts_slope(close, 15)` predicts returns, then
`ts_slope(close, 9)` and `ts_slope(close, 22)` should predict them too — a little worse,
perhaps, but in the same direction and the same order of magnitude. Momentum does not
switch off between fourteen and sixteen days.

An overfit alpha behaves the opposite way. Its window was chosen, implicitly, by the
search trying many and keeping whichever happened to fit the training noise best. Move it
slightly and the edge collapses, because there was no edge — only a coincidence at one
setting.

This measures that, and it is the reason the same computation should **not** be used to
optimise the windows. The search already swept them: `ts_slope(close, ...)` at 10, 15 and
20 all reached the library, with 15 winning in-sample. On held-out data 15 retained 23%
of its ICIR while `ts_slope(low, 252)` retained 111%. Tuning on the training segment would
have picked the spike and discarded the plateau, then charged nothing for the extra
degrees of freedom it had just spent. Reading the neighbourhood as a *rejection* rule
costs the same arithmetic and cannot inflate the trial count, because it never promotes
anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting.metrics import rank_ic_within_sector
from dsl import Const, Context, Expr, Feature, Op, evaluate_alpha
from dsl.registry import OPERATORS, WINDOW_PARAM

#: Multipliers applied to one window at a time. Wide enough that a spike cannot survive
#: both, narrow enough that a real alpha is not asked to work at a different time scale.
DEFAULT_SCALES = (0.6, 1.5)

#: The shortest window worth testing; below this most operators are degenerate.
MIN_WINDOW = 2


@dataclass(frozen=True)
class SensitivityReport:
    """How the alpha's IC behaves when its windows are nudged."""

    n_neighbours: int = 0
    #: Median neighbour |IC| as a fraction of the alpha's own |IC|. 1.0 is a flat
    #: plateau; near 0 means the edge exists only at the exact windows chosen.
    retention: float = float("nan")
    #: Fraction of neighbours predicting in the same direction. A real alpha that weakens
    #: still points the same way; a fitted one changes sign at random.
    sign_agreement: float = float("nan")
    fragile: bool = False

    def summary(self) -> str:
        if not self.n_neighbours:
            return "no windows to vary"
        return (
            f"{self.n_neighbours} neighbours, retention {self.retention:.2f}, "
            f"sign agreement {self.sign_agreement:.0%}"
        )


def _rewrite(expr: Expr, target: int, scale: float, seen: list[int]) -> Expr:
    """Rebuild the tree with the `target`-th window scaled. `seen` counts as it walks.

    Passing `target=-1` matches nothing, so the same traversal serves to count windows —
    which guarantees counting and rewriting agree on the ordering.
    """
    if isinstance(expr, Const | Feature):
        return expr

    params = list(expr.params)
    for slot, name in enumerate(OPERATORS[expr.name].params):
        if name != WINDOW_PARAM:
            continue
        if seen[0] == target:
            params[slot] = max(MIN_WINDOW, int(round(params[slot] * scale)))
        seen[0] += 1

    children = tuple(_rewrite(child, target, scale, seen) for child in expr.children)
    return Op(expr.name, children, tuple(params))


def count_windows(expr: Expr) -> int:
    seen = [0]
    _rewrite(expr, -1, 1.0, seen)
    return seen[0]


def neighbours(expr: Expr, scales: tuple[float, ...] = DEFAULT_SCALES) -> list[Expr]:
    """Every one-window perturbation of the expression.

    One window at a time rather than all together: scaling the whole tree asks whether
    the alpha works at a different time scale, which is a different and much harsher
    question than whether any single window was tuned.
    """
    out: list[Expr] = []
    for index in range(count_windows(expr)):
        for scale in scales:
            variant = _rewrite(expr, index, scale, [0])
            # A short window may round to the same integer, giving back the original.
            if variant != expr:
                out.append(variant)
    return out


def window_sensitivity(
    expr: Expr,
    ctx: Context,
    forward: pd.DataFrame,
    scales: tuple[float, ...] = DEFAULT_SCALES,
    min_retention: float = 0.5,
    min_sign_agreement: float = 0.6,
) -> SensitivityReport:
    """Score the alpha's neighbourhood in window space.

    An expression with no windows at all is reported as not fragile: there is nothing
    to have tuned, so the test has no opinion.
    """
    base_ic = rank_ic_within_sector(evaluate_alpha(expr, ctx), forward, ctx.sectors).mean()
    variants = neighbours(expr, scales)
    if not np.isfinite(base_ic) or abs(base_ic) < 1e-12 or not variants:
        return SensitivityReport(n_neighbours=len(variants))

    scores = []
    for variant in variants:
        try:
            ic = rank_ic_within_sector(evaluate_alpha(variant, ctx), forward, ctx.sectors).mean()
        except Exception:  # noqa: BLE001 - a variant that will not evaluate is no evidence
            continue
        if np.isfinite(ic):
            scores.append(ic)

    if not scores:
        return SensitivityReport(n_neighbours=0)

    values = np.array(scores)
    retention = float(np.median(np.abs(values)) / abs(base_ic))
    agreement = float(np.mean(np.sign(values) == np.sign(base_ic)))
    return SensitivityReport(
        n_neighbours=len(values),
        retention=retention,
        sign_agreement=agreement,
        fragile=retention < min_retention or agreement < min_sign_agreement,
    )
