"""The acceptance gates, one function each.

Split out of `pipeline.py` because Tier 1 and Tier 2 need *different orderings of the
same checks*, and a hardcoded sequence inside one 150-line function cannot provide that.
Each gate reads and writes a shared `Assessment` and returns a rejection reason or the
empty string, so an ordering is data rather than control flow.

The ordering still matters and is still cheap-first: an alpha that fails on coverage
should not cost a thousand permutations to find out. What changes is that the ordering is
now a tuple a caller can choose.

## Why two tiers

Judging alphas one at a time when the value of a pool is collective is what produces a
library of thousands and zero acceptances. Tier 1 asks *"is this noise?"* — a question
about one alpha, answered permissively. Tier 2 asks *"would I trade this?"* — a question
about the **combined, net-of-cost ensemble**, answered strictly, where the trial count is
small, the effect size is larger, and the number is the one that would actually be
deployed.

The deflated Sharpe ratio is the clearest case. At a bar of roughly 2.0 annualised it
answers "would I trade this alpha alone?", which nobody intends to do. It belongs at Tier
2 and is absent from `TIER1_GATES`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd

from backtesting.metrics import (
    deflated_sharpe_ratio,
    ic_summary,
    monotonicity,
    quantile_returns,
    rank_ic,
    rank_ic_within_sector,
    sharpe,
)
from backtesting.returns import alpha_returns, forward_returns
from data.factors import factors_on_realization
from dsl import Context, Expr, evaluate_alpha

from .attribution import attribute, require_factor_coverage
from .redundancy import PCAReport, effective_trials, screen_correlation
from .resampling import permutation_test, walk_forward
from .sensitivity import window_sensitivity

#: Buckets the cross-section is cut into for the monotonicity gate.
N_QUANTILES = 5


@dataclass
class Assessment:
    """Everything the gates share, filled in as they run.

    A gate may read anything here and write to `verdict` and to the cached fields it
    computes. Nothing else is shared, so a gate can be reordered or removed without
    silently changing another one.
    """

    expr: Expr
    ctx: Context
    verdict: Any
    thresholds: Any
    horizon: int = 5
    n_trials: int = 1
    trial_sr_std: float | None = None
    population: PCAReport | None = None
    in_sample_ic: float | None = None
    accepted: dict[str, pd.DataFrame] = field(default_factory=dict)
    factors: pd.DataFrame | None = None
    permutations: int = 1000
    seed: int = 0

    # Filled in by `prepare`, which every ordering runs first.
    signal: pd.DataFrame | None = None
    fwd: pd.DataFrame | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    daily: pd.Series | None = None
    oriented: pd.Series | None = None

    #: Seconds each gate spent on this candidate, in the order they ran. **Gates that
    #: never ran are absent, not zero** — the same distinction `GateStatus.NOT_REACHED`
    #: exists to draw. An ordering stops at the first rejection, so most gates never run
    #: on most candidates, and recording 0.0 for them would report the expensive gates as
    #: cheap by averaging in the candidates that never reached them.
    seconds: dict[str, float] = field(default_factory=dict)


Gate = Callable[[Assessment], str]


def prepare(a: Assessment) -> str:
    """Evaluate the signal and its IC. Every ordering runs this first."""
    try:
        a.signal = evaluate_alpha(a.expr, a.ctx)
    except Exception as exc:  # noqa: BLE001 - a broken candidate is a rejection
        a.verdict.notes = type(exc).__name__
        return "evaluation"

    close = a.ctx.panels["close"]
    a.fwd = forward_returns(close, a.horizon)
    ic = rank_ic_within_sector(a.signal, a.fwd, a.ctx.sectors)
    a.summary = ic_summary(ic, a.horizon)
    a.daily = alpha_returns(a.signal, forward_returns(close, 1))

    # Whole-universe IC alongside, as a diagnostic. The gap measures how much of the
    # signal lives across sectors — the part a sector-neutral book never trades.
    a.verdict.oos_ic_universe = float(rank_ic(a.signal, a.fwd).mean())
    a.verdict.oos_icir = a.summary["icir"]
    a.verdict.oos_ic_mean = a.summary["mean"]
    return ""


def gate_coverage(a: Assessment) -> str:
    if a.summary["n_dates"] < a.thresholds.min_oos_dates:
        return "insufficient holdout"
    return ""


def gate_ic(a: Assessment) -> str:
    icir = a.summary["icir"]
    if not np.isfinite(icir) or abs(icir) < a.thresholds.min_abs_icir:
        return "weak out-of-sample ic"
    return ""


def gate_orientation(a: Assessment) -> str:
    """Which way round the alpha trades, decided on data the search already saw.

    Taken from the out-of-sample IC this is a selection made on the test segment — one
    binary degree of freedom, worth roughly a doubling of the trial count, awarded
    silently.
    """
    sign = a.in_sample_ic
    if sign is not None and np.isfinite(sign) and sign != 0:
        a.verdict.orientation = 1.0 if sign > 0 else -1.0
        a.verdict.sign_agrees = bool(np.sign(a.summary["mean"]) == np.sign(sign))
        if not a.verdict.sign_agrees:
            # Predicting the opposite of what it predicted in training is a failed
            # forecast, not an alpha to be turned around and kept.
            return "sign flipped out of sample"
    else:
        a.verdict.orientation = 1.0 if a.summary["mean"] >= 0 else -1.0
        a.verdict.sign_agrees = True
        a.verdict.notes = "oriented out of sample; trials doubled"

    assert a.daily is not None
    a.oriented = a.daily * a.verdict.orientation
    a.verdict.spread_sharpe = sharpe(a.oriented)
    return ""


def gate_deflated_sharpe(a: Assessment) -> str:
    """The multiple-testing correction.

    **Not in `TIER1_GATES`.** At a bar of roughly 2.0 annualised it answers "would I
    trade this alpha alone?", which is not what a pool of weak alphas is for. It belongs
    on the combined ensemble, where the trial count is small and the effect size larger.
    """
    charged = (
        effective_trials(a.n_trials, a.population)
        if a.population is not None
        else float(a.n_trials)
    )
    if a.in_sample_ic is None:
        charged *= 2.0  # the orientation was chosen on the test segment
    assert a.oriented is not None
    a.verdict.n_trials_charged = charged
    a.verdict.deflated_sharpe = deflated_sharpe_ratio(
        observed_sr=a.verdict.spread_sharpe / np.sqrt(252),
        n_trials=max(int(charged), 1),
        n_obs=int(a.oriented.notna().sum()),
        skew=float(cast(Any, a.oriented.skew())),
        kurtosis=float(cast(Any, a.oriented.kurtosis())) + 3.0,
        trial_sr_std=a.trial_sr_std,
    )
    value = a.verdict.deflated_sharpe
    if not np.isfinite(value) or value < a.thresholds.min_deflated_sharpe:
        return "fails multiple-testing correction"
    return ""


def gate_monotonicity(a: Assessment) -> str:
    """The edge should be an ordering across the cross-section, not one extreme bucket."""
    assert a.signal is not None and a.fwd is not None
    quantiles = quantile_returns(a.signal, a.fwd, N_QUANTILES).mean()
    a.verdict.monotonicity = float(monotonicity(quantiles) * np.sign(a.summary["mean"]))
    if (
        np.isfinite(a.verdict.monotonicity)
        and a.verdict.monotonicity < a.thresholds.min_monotonicity
    ):
        return "not monotone across quantiles"
    return ""


def gate_permutation(a: Assessment) -> str:
    assert a.signal is not None and a.fwd is not None
    # Sectors are not optional here: without them the null describes a whole-universe
    # statistic while gate_ic decides on the within-sector one.
    result = permutation_test(a.signal, a.fwd, a.ctx.sectors, n_iter=a.permutations, seed=a.seed)
    a.verdict.permutation_p = result.p_value
    if result.p_value > a.thresholds.max_permutation_p:
        return "permutation test"
    return ""


def gate_window_sensitivity(a: Assessment) -> str:
    assert a.fwd is not None
    a.verdict.sensitivity = window_sensitivity(
        a.expr,
        a.ctx,
        a.fwd,
        min_retention=a.thresholds.min_window_retention,
        min_sign_agreement=a.thresholds.min_sign_agreement,
    )
    if a.verdict.sensitivity.fragile:
        a.verdict.notes = a.verdict.sensitivity.summary()
        return "window-sensitive"
    return ""


def gate_walk_forward(a: Assessment) -> str:
    assert a.signal is not None and a.fwd is not None
    # The horizon is not optional: it sets both the purge between folds and the
    # annualisation of oos_icir, and defaulting it to 1 silently inflated the latter.
    # Folds are cut over the scored sessions only. The warm-up prefix has no signal, so a
    # fold inside it has no IC and counts as a disagreement.
    scored = a.ctx.score_index
    result = walk_forward(
        a.signal.loc[scored],
        a.fwd.loc[scored],
        n_folds=4,
        sectors=a.ctx.sectors.loc[scored],
        horizon=a.horizon,
    )
    a.verdict.walk_forward_agreement = result.oos_hit_rate
    a.verdict.walk_forward_decay = result.decay_ratio
    if (
        np.isfinite(result.oos_hit_rate)
        and result.oos_hit_rate < a.thresholds.min_walk_forward_agreement
    ):
        a.verdict.notes = f"sign held in {result.oos_hit_rate:.0%} of folds"
        return "unstable across folds"
    return ""


def gate_attribution(a: Assessment) -> str:
    if a.factors is None:
        return ""
    assert a.oriented is not None
    a.verdict.attribution = attribute(
        a.oriented,
        factors_on_realization(a.factors, pd.DatetimeIndex(a.oriented.index), a.ctx.index),
    )
    fit = a.verdict.attribution
    require_factor_coverage(
        fit.n_obs, fit.n_obs + fit.n_missing_factors, a.thresholds.min_oos_dates
    )
    if a.verdict.attribution.explained_by_factors(a.thresholds.min_alpha_tstat):
        a.verdict.notes = f"dominant: {a.verdict.attribution.dominant_factor()}"
        return "explained by known factors"
    return ""


def gate_redundancy(a: Assessment) -> str:
    assert a.signal is not None
    a.verdict.redundancy = screen_correlation(a.signal, a.accepted, a.thresholds.max_correlation)
    if a.verdict.redundancy.redundant:
        a.verdict.notes = f"closest: {a.verdict.redundancy.closest}"
        return "redundant"
    return ""


#: Tier 1 — pool admission. The question is "is this noise?", not "would I trade this
#: alone?". Cheap gates first; the deflated Sharpe is deliberately absent.
TIER1_GATES: tuple[Gate, ...] = (
    gate_coverage,
    gate_ic,
    gate_orientation,
    gate_monotonicity,
    gate_permutation,
    gate_window_sensitivity,
    gate_walk_forward,
    gate_attribution,
    gate_redundancy,
)

#: The full per-alpha sequence, including the multiple-testing correction. Kept so the
#: stricter per-alpha behaviour remains available and comparable, and so the change from
#: one to the other is a choice a caller makes rather than a rewrite.
STRICT_GATES: tuple[Gate, ...] = (
    gate_coverage,
    gate_ic,
    gate_orientation,
    gate_deflated_sharpe,
    gate_monotonicity,
    gate_permutation,
    gate_window_sensitivity,
    gate_walk_forward,
    gate_attribution,
    gate_redundancy,
)


def run_gates(a: Assessment, gates: tuple[Gate, ...]) -> str:
    """Run an ordering until one fires. Returns the rejection reason, or "" if none did.

    Each gate is timed as it runs. This is how the ordering gets checked against its own
    premise: the sequence is meant to be cheap-first, and nothing has ever measured
    whether it is. A gate that turns out to cost more than every gate after it combined
    is in the wrong place, and that is only visible once the seconds are recorded.
    """
    started = perf_counter()
    reason = prepare(a)
    a.seconds["prepare"] = perf_counter() - started
    if reason:
        return reason
    for gate in gates:
        started = perf_counter()
        reason = gate(a)
        a.seconds[gate.__name__] = perf_counter() - started
        if reason:
            return reason
    return ""
