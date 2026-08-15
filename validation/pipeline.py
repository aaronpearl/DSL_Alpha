"""The acceptance pipeline: which alphas are real?

Everything before this stage was permissive by design — the search is supposed to
generate freely. This is where candidates are rejected, and the gates are ordered so the
cheap ones run first.

1. **Sufficient holdout** — enough scored dates for the rest to mean anything.
2. **Out-of-sample IC** — measured within sector, against a threshold calibrated on a
   null rather than chosen. The old round number sat at the median of what a random
   expression scores, so this gate was admitting half of pure noise.
3. **Orientation** — which way round the alpha trades is decided from its *in-sample* IC
   and carried with it. An out-of-sample sign that contradicts it is a failed forecast
   and a rejection, never a free flip. Where no in-sample sign is available the
   orientation is taken out of sample and the charged trial count doubles to pay for it,
   but production never takes that path.
4. **Multiple testing** — the deflated Sharpe ratio, charged the effective independent
   count of the set scored on *this* segment. Selection on the training segment consumes
   no degrees of freedom here.
5. **Permutation** — an empirical p-value that assumes nothing about the distribution.
6. **Window sensitivity** — whether the edge survives nudging the windows the search
   chose. A real effect sits on a plateau; a fitted one is a spike at one setting.
7. **Walk-forward agreement** — the share of folds keeping the in-sample sign. Computed
   for a long time before anything gated on it.
8. **Monotonicity** — returns should rise across the quantiles rather than come from one
   extreme bucket. Moved here from the search, where it was computed on a different
   object from the one being scored.
9. **Factor attribution** — what survives the known risk premia.
10. **Redundancy** — what the library does not already contain.

A candidate must clear every gate. The report records which one stopped it, because
"rejected" without a reason teaches nothing about the search.

`build_library` is the single acceptance loop; `library/validate.py` drives it rather
than reimplementing it. The two previously diverged, and the divergence was invisible:
production passed the in-sample orientation and the empirical trial dispersion while the
path the tests exercised passed neither.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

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
from data.factors import align_factors
from data.thresholds import calibrated_or_default
from dsl import Context, Expr, canonical, evaluate_alpha, expr_hash

from .attribution import Attribution, attribute
from .redundancy import PCAReport, RedundancyReport, effective_trials, screen_correlation
from .resampling import permutation_test, walk_forward
from .sensitivity import SensitivityReport, window_sensitivity

#: Permutation iterations. 200 resolves a p-value only to about 0.005, which cannot
#: separate p=0.04 from p=0.06 — the range where the decision actually sits.
DEFAULT_PERMUTATIONS = 1000

#: Buckets the cross-section is cut into to check the edge is an ordering rather than
#: one extreme corner.
N_QUANTILES = 5


@dataclass
class Thresholds:
    #: Calibrated, not chosen. A random expression drawn from the generator scores a
    #: median |ICIR| of 0.0289 on this data, so the old 0.03 admitted half of pure noise.
    #: The `0 of 300` result was never produced by this gate — the deflated Sharpe was
    #: doing all the rejecting while this one waved candidates through.
    min_abs_icir: float = field(default_factory=lambda: calibrated_or_default("abs_icir", 0.03))
    min_deflated_sharpe: float = 0.95
    max_permutation_p: float = 0.05
    min_alpha_tstat: float = 2.0
    max_correlation: float = 0.7
    min_oos_dates: int = 250
    #: Median neighbouring-window |IC| as a share of the alpha's own, below which the
    #: edge is a spike at the chosen windows rather than a property of the signal.
    min_window_retention: float = 0.5
    #: Share of neighbours that must still predict in the same direction.
    min_sign_agreement: float = 0.6
    #: Share of walk-forward folds whose out-of-sample IC must keep the in-sample sign.
    #: Computed but never gated on until now, which wasted the measurement.
    min_walk_forward_agreement: float = 0.5
    #: Quantile monotonicity, read in the direction of the IC. Moved here from the search,
    #: where it was a continuous discount computed on the raw signal while the magnitude
    #: term was a factor residual — two different objects. Quantile spread is defined
    #: against returns, so it cannot follow the residual into the search without
    #: residualising the forward-return panel; as a Tier-1 gate it is estimated on more
    #: data and a binary reject is a cleaner statement than a discount on the wrong thing.
    min_monotonicity: float = 0.0


@dataclass
class Verdict:
    expression: str
    alpha_hash: str
    accepted: bool = False
    rejected_by: str = ""
    oos_icir: float = float("nan")
    oos_ic_mean: float = float("nan")
    #: Whole-universe IC, reported only. No gate reads it.
    oos_ic_universe: float = float("nan")
    spread_sharpe: float = float("nan")
    deflated_sharpe: float = float("nan")
    permutation_p: float = float("nan")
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
    notes: str = ""

    def row(self) -> dict:
        return {
            "expression": self.expression,
            "accepted": self.accepted,
            "rejected_by": self.rejected_by,
            "oos_icir": self.oos_icir,
            "deflated_sharpe": self.deflated_sharpe,
            "perm_p": self.permutation_p,
            "alpha_t": self.attribution.alpha_tstat if self.attribution else np.nan,
            "factor_r2": self.attribution.r_squared if self.attribution else np.nan,
            "max_corr": self.redundancy.max_correlation if self.redundancy else np.nan,
            "win_retention": self.sensitivity.retention if self.sensitivity else np.nan,
        }


def validate(
    expr: Expr,
    oos_ctx: Context,
    factors: pd.DataFrame,
    n_trials: int,
    accepted: dict[str, pd.DataFrame] | None = None,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
    population: PCAReport | None = None,
    in_sample_ic: float | None = None,
    trial_sr_std: float | None = None,
) -> tuple[Verdict, pd.DataFrame | None]:
    """Run one candidate through every gate. Returns the verdict and its OOS signal.

    `population` describes how much the search's candidates repeat each other. When
    supplied, the trial count charged by the multiple-testing gate is discounted to the
    number of genuinely independent draws, because the deflated Sharpe ratio assumes
    independence and a converging search does not deliver it.

    `in_sample_ic` decides which way round the alpha trades. Passing it matters: chosen
    from the out-of-sample IC instead, the orientation is a decision made on the test
    segment, and picking whichever sign makes the test Sharpe positive is exactly the
    selection this pipeline exists to prevent.

    `trial_sr_std` is the measured dispersion of Sharpe ratios across the candidate
    population, which is what the deflated Sharpe formula asks for. Without it the null
    sampling error stands in, which is a different and generally smaller quantity.
    """
    t = thresholds or Thresholds()
    accepted = accepted or {}
    verdict = Verdict(expression=canonical(expr), alpha_hash=expr_hash(expr))

    try:
        signal = evaluate_alpha(expr, oos_ctx)
    except Exception as exc:  # noqa: BLE001 - a broken candidate is a rejection
        verdict.rejected_by = "evaluation"
        verdict.notes = type(exc).__name__
        return verdict, None

    close = oos_ctx.panels["close"]
    fwd = forward_returns(close, horizon)
    ic = rank_ic_within_sector(signal, fwd, oos_ctx.sectors)
    summary = ic_summary(ic, horizon)
    # Whole-universe IC alongside, as a diagnostic. The gap between the two measures
    # how much of the signal lives across sectors — the part a sector-neutral book
    # never trades.
    verdict.oos_ic_universe = float(rank_ic(signal, fwd).mean())
    verdict.oos_icir = summary["icir"]
    verdict.oos_ic_mean = summary["mean"]

    if summary["n_dates"] < t.min_oos_dates:
        verdict.rejected_by = "insufficient holdout"
        return verdict, signal
    if not np.isfinite(summary["icir"]) or abs(summary["icir"]) < t.min_abs_icir:
        verdict.rejected_by = "weak out-of-sample ic"
        return verdict, signal

    # The alpha's own long-short return stream, used for both the Sharpe-based
    # multiple-testing gate and the factor regression.
    daily = alpha_returns(signal, forward_returns(close, 1))

    # Which way round to trade it. The search scores abs(icir), so the expression alone
    # does not say — but the answer has to come from data the search already saw. Taken
    # from `summary` (the out-of-sample IC) this would be a free flip granted on the
    # test segment, worth roughly a doubling of the trial count and awarded silently.
    if in_sample_ic is not None and np.isfinite(in_sample_ic) and in_sample_ic != 0:
        verdict.orientation = 1.0 if in_sample_ic > 0 else -1.0
        verdict.sign_agrees = bool(np.sign(summary["mean"]) == np.sign(in_sample_ic))
        if not verdict.sign_agrees:
            # The alpha predicts the opposite of what it predicted in training. That is
            # a failed forecast, not an alpha to be turned around and kept.
            verdict.rejected_by = "sign flipped out of sample"
            return verdict, signal
    else:
        # No in-sample sign available. Orienting on the test segment spends a binary
        # degree of freedom, so charge it: the trial count doubles below.
        verdict.orientation = 1.0 if summary["mean"] >= 0 else -1.0
        verdict.sign_agrees = True
        verdict.notes = "oriented out of sample; trials doubled"

    oriented = daily * verdict.orientation
    verdict.spread_sharpe = sharpe(oriented)

    charged_trials = (
        effective_trials(n_trials, population) if population is not None else float(n_trials)
    )
    if in_sample_ic is None:
        charged_trials *= 2.0  # the orientation was chosen on the test segment
    verdict.n_trials_charged = charged_trials
    verdict.deflated_sharpe = deflated_sharpe_ratio(
        observed_sr=verdict.spread_sharpe / np.sqrt(252),  # per-period, as the formula expects
        n_trials=max(int(charged_trials), 1),
        n_obs=int(oriented.notna().sum()),
        skew=float(oriented.skew()),
        kurtosis=float(oriented.kurtosis() + 3.0),
        trial_sr_std=trial_sr_std,
    )
    if not np.isfinite(verdict.deflated_sharpe) or verdict.deflated_sharpe < t.min_deflated_sharpe:
        verdict.rejected_by = "fails multiple-testing correction"
        return verdict, signal

    quantiles = quantile_returns(signal, fwd, N_QUANTILES).mean()
    verdict.monotonicity = float(monotonicity(quantiles) * np.sign(summary["mean"]))
    if np.isfinite(verdict.monotonicity) and verdict.monotonicity < t.min_monotonicity:
        # The edge comes from one extreme bucket rather than from an ordering across the
        # cross-section, which is the shape of a signal that will not survive costs.
        verdict.rejected_by = "not monotone across quantiles"
        return verdict, signal

    perm = permutation_test(signal, fwd, n_iter=permutations, seed=seed)
    verdict.permutation_p = perm.p_value
    if perm.p_value > t.max_permutation_p:
        verdict.rejected_by = "permutation test"
        return verdict, signal

    verdict.sensitivity = window_sensitivity(
        expr,
        oos_ctx,
        fwd,
        min_retention=t.min_window_retention,
        min_sign_agreement=t.min_sign_agreement,
    )
    if verdict.sensitivity.fragile:
        verdict.rejected_by = "window-sensitive"
        verdict.notes = verdict.sensitivity.summary()
        return verdict, signal

    wf = walk_forward(signal, fwd, n_folds=4, sectors=oos_ctx.sectors)
    verdict.walk_forward_agreement = wf.oos_hit_rate
    verdict.walk_forward_decay = wf.decay_ratio
    # An alpha that only holds its direction in half its folds is not a forecast.
    if np.isfinite(wf.oos_hit_rate) and wf.oos_hit_rate < t.min_walk_forward_agreement:
        verdict.rejected_by = "unstable across folds"
        verdict.notes = f"sign held in {wf.oos_hit_rate:.0%} of folds"
        return verdict, signal

    verdict.attribution = attribute(oriented, align_factors(factors, oriented.index))
    if verdict.attribution.explained_by_factors(t.min_alpha_tstat):
        verdict.rejected_by = "explained by known factors"
        verdict.notes = f"dominant: {verdict.attribution.dominant_factor()}"
        return verdict, signal

    verdict.redundancy = screen_correlation(signal, accepted, t.max_correlation)
    if verdict.redundancy.redundant:
        verdict.rejected_by = "redundant"
        verdict.notes = f"closest: {verdict.redundancy.closest}"
        return verdict, signal

    verdict.accepted = True
    return verdict, signal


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


def build_library(
    candidates: Sequence[Expr],
    oos_ctx: Context,
    factors: pd.DataFrame,
    n_trials: int,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
    population: PCAReport | None = None,
    in_sample_ic: Sequence[float | None] | None = None,
    trial_sr_std: float | None = None,
    on_verdict: Callable[[Verdict, pd.DataFrame | None], None] | None = None,
) -> LibraryResult:
    """Validate candidates in order, growing the accepted set as it goes.

    **The single acceptance loop.** `library/validate.py` drives this rather than
    reimplementing it, which it previously did — and the two had drifted apart in ways
    that mattered: production passed `in_sample_ic` and `trial_sr_std`, this did not, so
    the path the tests exercised oriented alphas out of sample, charged double the
    trials, and could never fire the sign-flip rejection. Tests were confirming the
    behaviour of a path that no longer resembled production.

    Order matters: redundancy is judged against what has already been accepted, so the
    strongest candidate is offered first and its near-duplicates are rejected rather than
    the other way round.

    `on_verdict` is called as each candidate is decided, so a caller that persists can do
    so incrementally instead of losing an hour's work to a crash at the end.
    """
    result = LibraryResult()
    signs = list(in_sample_ic) if in_sample_ic is not None else [None] * len(candidates)
    if len(signs) != len(candidates):
        raise ValueError(f"in_sample_ic has {len(signs)} entries for {len(candidates)} candidates")

    for expr, sign in zip(candidates, signs, strict=True):
        verdict, signal = validate(
            expr,
            oos_ctx,
            factors,
            n_trials,
            accepted=result.signals,
            horizon=horizon,
            thresholds=thresholds,
            permutations=permutations,
            population=population,
            seed=seed,
            in_sample_ic=sign,
            trial_sr_std=trial_sr_std,
        )
        result.verdicts.append(verdict)
        if verdict.accepted and signal is not None:
            result.signals[verdict.expression] = signal
        if on_verdict is not None:
            on_verdict(verdict, signal)
    return result
