"""What is checked about one candidate, and what is only written down.

Requirements come first and stop at the first failure: enough scored sessions, an IC that
is a number, a direction that held. Everything after them is measured for each candidate
that met them and rejects nothing here. Whether an IC is significant depends on how many
others were tried, so that is decided for the whole set in `pipeline.build_library`.

The deflated Sharpe ratio asks "would I trade this alone?", which nobody intends. It is
charged to the combined strategy, and appears here only in `STRICT_REQUIREMENTS`.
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
from dsl import Context, Expr, evaluate_alpha

from .attribution import attribute, segment_factors
from .redundancy import PCAReport, effective_trials
from .resampling import walk_forward
from .sensitivity import window_sensitivity
from .significance import significance

#: Buckets the cross-section is cut into to measure monotonicity.
N_QUANTILES = 5


@dataclass
class Assessment:
    """Everything the checks share, filled in as they run.

    A check may read anything here and write to `verdict` and to the cached fields it
    computes. Nothing else is shared, so one can be reordered or removed without
    silently changing another.
    """

    expr: Expr
    ctx: Context
    verdict: Any
    thresholds: Any
    factors: pd.DataFrame
    horizon: int = 5
    n_trials: int = 1
    trial_sr_std: float | None = None
    population: PCAReport | None = None
    in_sample_ic: float | None = None
    seed: int = 0

    # Filled in by `prepare`, which always runs first.
    signal: pd.DataFrame | None = None
    fwd: pd.DataFrame | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    daily: pd.Series | None = None
    oriented: pd.Series | None = None

    #: Seconds each check spent on this candidate, in the order they ran. One that never
    #: ran is absent, not zero: averaging in zeros would make it look cheap.
    seconds: dict[str, float] = field(default_factory=dict)


#: Returns why the candidate is rejected, or the empty string.
Gate = Callable[[Assessment], str]
Measurement = Callable[[Assessment], None]


def prepare(a: Assessment) -> str:
    """Evaluate the signal, its IC and how sure that IC is."""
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
    a.verdict.significance = significance(ic, a.horizon, seed=a.seed)
    return ""


def gate_coverage(a: Assessment) -> str:
    if a.summary["n_dates"] < a.thresholds.min_oos_dates:
        return "insufficient holdout"
    return ""


def gate_finite(a: Assessment) -> str:
    """An IC that is the same every day has no spread, and so no t-statistic."""
    if not np.isfinite([a.summary["mean"], a.verdict.significance.tstat]).all():
        return "ic is not a number"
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
    """The multiple-testing correction for one alpha traded alone."""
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


def measure_attribution(a: Assessment) -> None:
    """What the known risk premia leave. `pipeline.unexplained` reads the answer."""
    assert a.oriented is not None
    aligned, *_ = segment_factors(a.factors, a.ctx, a.thresholds.min_oos_dates)
    a.verdict.attribution = attribute(a.oriented, aligned)


def measure_monotonicity(a: Assessment) -> None:
    """Whether the edge is an ordering across the cross-section or one extreme bucket."""
    assert a.signal is not None and a.fwd is not None
    quantiles = quantile_returns(a.signal, a.fwd, N_QUANTILES).mean()
    a.verdict.monotonicity = float(monotonicity(quantiles) * a.verdict.orientation)


def measure_window_sensitivity(a: Assessment) -> None:
    assert a.fwd is not None
    a.verdict.sensitivity = window_sensitivity(a.expr, a.ctx, a.fwd)


def measure_walk_forward(a: Assessment) -> None:
    assert a.signal is not None and a.fwd is not None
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


#: What a candidate must have before its IC means anything.
REQUIREMENTS: tuple[Gate, ...] = (gate_coverage, gate_finite, gate_orientation)

#: The same, for an alpha that would be traded alone.
STRICT_REQUIREMENTS: tuple[Gate, ...] = (*REQUIREMENTS, gate_deflated_sharpe)

#: Measured for every candidate that met the requirements.
MEASUREMENTS: tuple[Measurement, ...] = (
    measure_attribution,
    measure_monotonicity,
    measure_window_sensitivity,
    measure_walk_forward,
)


def run_gates(a: Assessment, gates: tuple[Gate, ...]) -> str:
    """Run the requirements until one fails, then the measurements if none did.

    Returns the rejection reason, or the empty string. Each step is timed as it runs.
    """
    for gate in (prepare, *gates):
        started = perf_counter()
        reason = gate(a)
        a.seconds[gate.__name__] = perf_counter() - started
        if reason:
            return reason
    for measurement in MEASUREMENTS:
        started = perf_counter()
        measurement(a)
        a.seconds[measurement.__name__] = perf_counter() - started
    return ""
