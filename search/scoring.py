"""What a formula is scored against, fixed before the first one is scored.

A score depends on the labels, the one-day returns, the factor returns, the horizon and
which quantity is being maximised. They are gathered here once and handed to every route:
a direct call, a pool worker, the genetic engine, random search, the bake-off, a resumed
run. None of them builds its own, so none of them can score something different.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from backtesting.returns import forward_returns
from data.factors import FactorError, factors_on_realization
from dsl import Context

#: Bumped when the scoring arithmetic changes in a way that makes stored fitness values
#: incomparable. Version 1 *subtracted* `turnover_penalty * churn` and
#: `complexity_penalty * complexity`; version 2 multiplies by `(1 - discount * ...)`,
#: scores the factor residual rather than the raw ICIR, and measures IC within sector.
#: Those parameters kept their names and their values across the change, so nothing in a
#: stored config, checkpoint or CLI invocation marked which arithmetic produced a row.
#: Version 3 joins factor returns on the session the return is earned and adds the
#: short-term-reversal factor, so its residuals are different numbers from version 2's.
#: Version 4 measures coverage against the eligible stock-days, so formulas that version 3
#: rejected as thin now have a score.
FITNESS_VERSION = 4

#: Below this many scored dates the estimate is noise, whatever it says.
MIN_SCORED_DATES = 100

#: `raw_ic` pays for the information ratio of the IC. `factor_residual` pays for the
#: Sharpe ratio of what is left after the known factors.
Objective = Literal["raw_ic", "factor_residual"]


class ScoringError(ValueError):
    """The run is set up wrongly. Never a statement about a formula."""


class MissingLabelsError(ScoringError):
    """There is no future return to predict, whatever the objective."""


@dataclass(frozen=True)
class Scoring:
    objective: Objective
    horizon: int
    #: Return over `horizon` sessions, what the IC is measured against.
    labels: pd.DataFrame
    #: Return over one session, what the alpha's own daily return is built from.
    daily: pd.DataFrame
    #: One row per scored date, each the factor returns of the session that date's signal
    #: is paid on. None exactly when the objective is `raw_ic`.
    factors: np.ndarray | None
    version: int = FITNESS_VERSION

    def __post_init__(self) -> None:
        if self.objective not in get_args(Objective):
            raise ScoringError(f"unknown objective {self.objective!r}")
        if not self.labels.index.equals(self.daily.index):
            raise ScoringError("labels and daily returns cover different dates")
        labelled = int(self.labels.notna().to_numpy().any(axis=1).sum())
        if labelled < MIN_SCORED_DATES:
            raise MissingLabelsError(
                f"the {self.horizon}-session labels cover {labelled} of {len(self.labels)} "
                f"sessions; {MIN_SCORED_DATES} needed"
            )
        if self.objective == "raw_ic":
            if self.factors is not None:
                raise ScoringError("raw_ic does not use factors; the objective is ambiguous")
            return
        if self.factors is None:
            raise ScoringError("factor_residual needs factor returns")
        if len(self.factors) != len(self.daily):
            raise ScoringError(f"{len(self.factors)} factor rows for {len(self.daily)} dates")
        usable = len(self.daily) - self.unpaid_sessions - self.sessions_without_factors
        if usable < MIN_SCORED_DATES:
            raise ScoringError(
                f"factor data covers {usable} of the scored sessions; {MIN_SCORED_DATES} needed"
            )

    @property
    def _paid(self) -> np.ndarray:
        return self.daily.notna().to_numpy().any(axis=1)

    @property
    def unpaid_sessions(self) -> int:
        """The last sessions of the segment, whose one-day return ends after it."""
        return int((~self._paid).sum())

    @property
    def sessions_without_factors(self) -> int:
        """Sessions with a return and no factor row. Every score leaves them out."""
        if self.factors is None:
            return 0
        return int((self._paid & ~np.isfinite(self.factors).all(axis=1)).sum())

    def require(self, ctx: Context) -> None:
        """Refuse a panel that is not the one these inputs were built from."""
        if not self.labels.index.equals(ctx.index) or not self.labels.columns.equals(ctx.columns):
            raise ScoringError("the panel being scored is not the one the labels were built from")

    def identity(self) -> dict[str, Any]:
        """What must match before two runs' scores may be mixed."""
        return {
            "objective": self.objective,
            "horizon": self.horizon,
            "version": self.version,
            "returns": _digest(self.labels.to_numpy(), self.daily.to_numpy()),
            "factors": self.factor_hash,
        }

    @property
    def factor_hash(self) -> str | None:
        if self.factors is None:
            return None
        return _digest(self.factors)


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def build_scoring(
    ctx: Context, objective: Objective, horizon: int, factors: pd.DataFrame | None = None
) -> Scoring:
    """Labels, daily returns and factors for one segment. The only place they are built.

    `factors` is the published daily file, dated by the session the factor was earned.
    The segment's own sessions are calendar enough: a signal paid after the segment ends
    has no return inside it either.
    """
    aligned = None
    if factors is not None:
        try:
            aligned = factors_on_realization(factors, ctx.index, ctx.index).to_numpy(dtype=float)
        except FactorError as exc:
            raise ScoringError(str(exc)) from exc
    close = ctx.panels["close"]
    return Scoring(
        objective=objective,
        horizon=horizon,
        labels=forward_returns(close, horizon),
        daily=forward_returns(close, 1),
        factors=aligned,
    )
