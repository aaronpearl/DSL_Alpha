"""Which of a set of alphas are real?

1. **Requirements**, one alpha at a time: enough scored sessions, an IC that is a number,
   and the direction it had in training. A sign that flips out of sample is a failed
   forecast, never a free turn.
2. **Significance**, for the whole set: the p-value of each IC, with false discoveries
   held to a tenth of the alphas let in. A pass mark on the IC itself cannot do this,
   because it knows neither how long the segment is nor how many were tried.
3. **Factor attribution**: whether a gain is left after the known risk premia.

Monotonicity, window sensitivity, agreement across folds and similarity to the others are
measured and stored for reading. They decide nothing: each was a pass mark nobody had
tested, and on a few years of data a weak real signal fails some of them by chance.

The verdict records what stopped a candidate, because "rejected" without a reason teaches
nothing about the search.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dsl import Context, Expr, canonical, evaluate_alpha, expr_hash

from .attribution import Attribution
from .gates import REQUIREMENTS, Assessment, Gate, run_gates
from .redundancy import PCAReport, RedundancyReport, screen_correlation
from .sensitivity import SensitivityReport
from .significance import Significance, discoveries


@dataclass
class Thresholds:
    min_deflated_sharpe: float = 0.95
    min_alpha_tstat: float = 2.0
    min_oos_dates: int = 250


@dataclass
class Verdict:
    expression: str
    alpha_hash: str
    accepted: bool = False
    rejected_by: str = ""
    oos_icir: float = float("nan")
    oos_ic_mean: float = float("nan")
    #: Whole-universe IC, reported only.
    oos_ic_universe: float = float("nan")
    #: How sure the IC is. Two-sided, whatever direction the alpha was stored with.
    significance: Significance | None = None
    #: Whether it would also be let in by the stricter rule, which holds however the
    #: alphas of the set depend on each other. Reported only.
    strict_discovery: bool = False
    spread_sharpe: float = float("nan")
    deflated_sharpe: float = float("nan")
    attribution: Attribution | None = None
    redundancy: RedundancyReport | None = None
    walk_forward_agreement: float = float("nan")
    sensitivity: SensitivityReport | None = None
    #: +1 or -1: which way round the alpha is traded, decided in sample.
    orientation: float = float("nan")
    #: Whether the out-of-sample IC kept the sign it had in training.
    sign_agrees: bool = True
    walk_forward_decay: float = float("nan")
    #: Quantile monotonicity, read in the direction of the IC.
    monotonicity: float = float("nan")
    n_trials_charged: float = float("nan")
    #: Seconds this candidate took, and where they went. `gate_seconds` holds only the
    #: checks that ran, so an absent one means "never reached", never "took no time".
    eval_seconds: float = float("nan")
    gate_seconds: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def row(self) -> dict[str, object]:
        return {
            "expression": self.expression,
            "accepted": self.accepted,
            "rejected_by": self.rejected_by,
            "oos_icir": self.oos_icir,
            "ic_t": self.significance.tstat if self.significance else np.nan,
            "p_value": self.significance.p_value if self.significance else np.nan,
            "strict": self.strict_discovery,
            "deflated_sharpe": self.deflated_sharpe,
            "alpha_t": self.attribution.alpha_tstat if self.attribution else np.nan,
            "factor_r2": self.attribution.r_squared if self.attribution else np.nan,
            "factor_days_lost": (
                self.attribution.n_missing_factors if self.attribution else np.nan
            ),
            "max_corr": self.redundancy.max_correlation if self.redundancy else np.nan,
            "monotonicity": self.monotonicity,
            "win_retention": self.sensitivity.retention if self.sensitivity else np.nan,
            "fold_agreement": self.walk_forward_agreement,
        }


def measure(
    expr: Expr,
    oos_ctx: Context,
    factors: pd.DataFrame,
    n_trials: int,
    in_sample_ic: float,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    seed: int = 0,
    population: PCAReport | None = None,
    trial_sr_std: float | None = None,
    gates: tuple[Gate, ...] = REQUIREMENTS,
) -> Verdict:
    """Everything that can be said about one candidate on its own.

    The verdict carries the requirement that failed, if one did, and is never accepted
    here: that takes the p-values of the whole set, which `build_library` has.

    `n_trials`, `population` and `trial_sr_std` feed the deflated Sharpe ratio, which only
    `STRICT_REQUIREMENTS` asks for.
    """
    assessment = Assessment(
        expr=expr,
        ctx=oos_ctx,
        verdict=Verdict(expression=canonical(expr), alpha_hash=expr_hash(expr)),
        thresholds=thresholds or Thresholds(),
        factors=factors,
        in_sample_ic=in_sample_ic,
        horizon=horizon,
        n_trials=n_trials,
        trial_sr_std=trial_sr_std,
        population=population,
        seed=seed,
    )
    verdict: Verdict = assessment.verdict
    verdict.rejected_by = run_gates(assessment, gates)
    verdict.gate_seconds = dict(assessment.seconds)
    verdict.eval_seconds = sum(assessment.seconds.values())
    return verdict


def unexplained(verdict: Verdict, minimum: float) -> str:
    """Why the known factors rule this alpha out, or the empty string if a gain is left."""
    attribution = verdict.attribution
    if attribution is None or not np.isfinite(attribution.alpha_tstat):
        sessions = attribution.n_obs if attribution else 0
        verdict.notes = f"{sessions} sessions have a return and factors"
        return "too few sessions to attribute"
    if attribution.explained_by_factors(minimum):
        verdict.notes = f"dominant: {attribution.dominant_factor()}"
        return "explained by known factors"
    return ""


def decide(verdicts: Sequence[Verdict], thresholds: Thresholds) -> None:
    """Accept or reject each of a set of measured candidates, all at once."""
    # One that failed a requirement was still tried. It stays in the count, as a miss, so
    # that failing early never makes the others easier to believe.
    p_values = [
        1.0 if v.rejected_by or v.significance is None else v.significance.p_value for v in verdicts
    ]
    for verdict, real, strict in zip(verdicts, *discoveries(p_values), strict=True):
        verdict.strict_discovery = bool(strict)
        if not verdict.rejected_by:
            verdict.rejected_by = (
                unexplained(verdict, thresholds.min_alpha_tstat) if real else "not significant"
            )
        verdict.accepted = not verdict.rejected_by


@dataclass
class LibraryResult:
    verdicts: list[Verdict] = field(default_factory=list)
    signals: dict[str, pd.DataFrame] = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([v.row() for v in self.verdicts])

    @property
    def accepted(self) -> list[Verdict]:
        return [v for v in self.verdicts if v.accepted]

    def rejection_reasons(self) -> pd.Series:
        return pd.Series([v.rejected_by for v in self.verdicts if not v.accepted]).value_counts()

    def timing(self) -> pd.DataFrame:
        """Where validation time actually went, per gate, most expensive first.

        `calls` is not decoration. Gates run in a fixed order and stop at the first
        rejection, so the late gates run on far fewer candidates than the early ones. A
        total without a call count says nothing about whether a gate is expensive or
        merely popular, and `seconds_per_call` is the number that decides whether the
        cheap-first ordering is actually cheap-first.
        """
        totals: dict[str, float] = {}
        calls: dict[str, int] = {}
        for verdict in self.verdicts:
            for gate, seconds in verdict.gate_seconds.items():
                totals[gate] = totals.get(gate, 0.0) + seconds
                calls[gate] = calls.get(gate, 0) + 1
        if not totals:
            return pd.DataFrame(columns=["seconds", "calls", "seconds_per_call", "share"])
        frame = pd.DataFrame(
            {
                "seconds": pd.Series(totals),
                "calls": pd.Series(calls),
            }
        )
        frame["seconds_per_call"] = frame["seconds"] / frame["calls"]
        frame["share"] = frame["seconds"] / frame["seconds"].sum()
        return frame.sort_values("seconds", ascending=False)


def build_library(
    candidates: Sequence[Expr],
    oos_ctx: Context,
    factors: pd.DataFrame,
    n_trials: int,
    in_sample_ic: Sequence[float | None],
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    seed: int = 0,
    population: PCAReport | None = None,
    trial_sr_std: float | None = None,
    on_measured: Callable[[int], None] | None = None,
    on_verdict: Callable[[Verdict], None] | None = None,
) -> LibraryResult:
    """Measure every candidate, then decide on all of them together.

    The only acceptance loop: `library/validate.py` drives it. `in_sample_ic` holds each
    candidate's mean IC in training, whose sign is the way round it trades. Without one
    the direction could only come from the segment being judged, so it is an error.

    `on_measured` is called with the number done so far, `on_verdict` with each verdict
    once the set is decided.
    """
    result = LibraryResult()
    if len(in_sample_ic) != len(candidates):
        raise ValueError(
            f"in_sample_ic has {len(in_sample_ic)} entries for {len(candidates)} candidates"
        )
    signs = [float(ic) if ic is not None and np.isfinite(ic) else 0.0 for ic in in_sample_ic]
    undirected = [canonical(e) for e, sign in zip(candidates, signs, strict=True) if sign == 0]
    if undirected:
        raise ValueError(
            f"no direction from training for: {'; '.join(undirected)}. "
            "The mean IC stored with it is missing or zero"
        )

    thresholds = thresholds or Thresholds()
    for expr, sign in zip(candidates, signs, strict=True):
        result.verdicts.append(
            measure(
                expr,
                oos_ctx,
                factors,
                n_trials,
                sign,
                horizon=horizon,
                thresholds=thresholds,
                population=population,
                seed=seed,
                trial_sr_std=trial_sr_std,
            )
        )
        if on_measured is not None:
            on_measured(len(result.verdicts))

    decide(result.verdicts, thresholds)

    for expr, verdict in zip(candidates, result.verdicts, strict=True):
        if verdict.accepted:
            # Evaluated again rather than kept: a few hundred panels do not fit in memory.
            signal = evaluate_alpha(expr, oos_ctx)
            verdict.redundancy = screen_correlation(signal, result.signals)
            if verdict.redundancy.closest:
                verdict.notes = f"closest: {verdict.redundancy.closest}"
            result.signals[verdict.expression] = signal
        if on_verdict is not None:
            on_verdict(verdict)
    return result
