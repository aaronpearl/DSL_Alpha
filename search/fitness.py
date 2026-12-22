"""What the search optimises.

Fitness is deliberately not the information coefficient. Scoring the real panel in
Phase 3 produced a 12-1 momentum alpha with the *highest* IC of everything tried
(+0.0124) whose quantile monotonicity was -0.10 and whose long-short spread was flat.
Optimising IC alone would have selected it, and thousands of its relatives. A search run
against a single number finds whatever degenerate corner of expression space maximises
that number.

**The magnitude term.** By default `|ICIR|` — predictive power per unit of its own
instability. When a factor matrix is supplied, which production always does, it is
instead the per-period Sharpe ratio of the alpha's return stream *after* the known factors are
regressed out, so the search is paid only for what the known premia do not already
explain. These are different statistics on different objects and their scales differ by
an order of magnitude, so `Fitness.scored_on` records which one produced `value`. Nothing
should compare a residual-Sharpe row with an ICIR row.

**The IC is measured within sector.** The root contract leaves the signal with zero
cross-sector variation, so a whole-universe correlation puts all of that variance in the
denominator as noise — measured at f = 0.434 on this panel, depressing IC by about a
quarter.

One multiplier and two discounts, all applied multiplicatively, and all computed on
whichever object `scored_on` names:

- **Stability** — the weakest of three contiguous sub-periods, weighted heavily. A signal
  confined to one regime has a fine average and no future, and an alpha that reverses
  direction inside the training window scores a worst block of zero and keeps a tenth of
  its edge. Measured on the raw IC while the magnitude was a residual, this term handed a
  momentum clone near-full credit for stability it had on a quantity it was not scored on.
- **Turnover** and **complexity** — *fractions of the edge*, never subtractions from it.
  As subtractions they were calibrated against a raw |ICIR| of 0.1-0.2; scoring the factor
  residual dropped the magnitude by an order of magnitude while they kept their scale, so
  every candidate scored negative and the search silently began ranking by cheapness.

**Monotonicity and the ICIR screen used to live here and have gone.** Quantile spread is
defined against returns, so it cannot follow the magnitude term onto a residual return
series; it is now a Tier-1 validation gate, estimated on more data, where a binary reject
is a cleaner statement than a discount computed on the wrong object. The screen existed
only to avoid paying for the quantile computation, and with no quantile term there is
nothing to avoid — it had also become harmful, running *before* the residual replaced
`icir` and so assigning worst-case terms to exactly the alphas this scoring prefers.

Fitness is computed on the training window only. The holdout is never touched here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting.metrics import (
    quantile_turnover,
    rank_ic_within_sector,
)
from backtesting.returns import alpha_returns
from dsl import Context, Expr, Op, canonical, evaluate_alpha, size, walk

from .simplify import fold_negations

#: Below this many scored dates the estimate is noise, whatever it says.
MIN_SCORED_DATES = 100
#: Below this coverage the alpha is defined on too little of the cross-section.
MIN_COVERAGE = 0.20

#: Root operators whose effect the evaluator's sector-neutral normalisation already
#: performs. `evaluate_alpha` demeans and L1-normalises within (date, sector), which
#: subsumes all three exactly — measured byte-identical output with and without them.
#: They remain useful *inside* a tree, so this is a search rule rather than a language
#: rule. `cs_rank` is deliberately absent: ranking is non-affine and does change the
#: signal, even though it rarely improves it.
NO_OP_ROOTS = frozenset({"cs_zscore", "cs_demean", "cs_scale"})


#: The overfitting risk a conditional expression carries is *branching*, not *comparing*.
#: A comparison feeding one consumer carves history once; a comparison feeding a nested
#: boolean tree carves it many times.
#:
#: Counting both in one budget conflated them and made five operators unreachable. A
#: boolean can only come from a comparison, so the cheapest legal
#: `trade_when(gt(a,b), x, lt(c,d))` already cost three against a budget of two:
#: `trade_when`, `xor`, `and`, `or` and `not` could not appear in any expression the
#: search would score. Two of them had been added one PR earlier to fill exactly the gaps
#: they were then unable to fill.
BRANCHING_OPS = frozenset({"where", "trade_when"})
CONNECTIVE_OPS = frozenset({"and", "or", "not", "xor"})
COMPARISON_OPS = frozenset({"gt", "lt", "ge", "le"})

#: How many times a tree may split into cases.
MAX_BRANCHING = 2
#: How complex any one condition may be. One connective allows `and`/`or` of two
#: comparisons — the tightest genuinely-conditional form worth having — while deeply
#: nested boolean trees still die.
MAX_CONNECTIVES = 1
#: Comparisons are deliberately not capped. They are bounded by their consumers: a
#: comparison with nothing to feed is rejected as a non-panel root.

#: Contiguous sub-periods the training window is cut into to check the edge is not
#: confined to one regime, and how much of the score that check is allowed to move.
STABILITY_BLOCKS = 3
#: How much of the score the stability term is allowed to move. High, because a signal
#: confined to one regime is close to worthless and the previous 0.5 let an alpha that
#: reversed direction inside the training window keep half its edge. At 0.9, a worst
#: block at or below zero — which a sign flip guarantees — keeps a tenth.
STABILITY_WEIGHT = 0.9
#: What `block_stability` returns when there is too little history to measure it. The
#: midpoint of the [0, 1] multiplier: an unmeasured candidate should rank neither ahead
#: of nor behind a measured one. See `block_stability` for why 1.0 was wrong.
UNMEASURED_STABILITY = 0.5

#: Bumped when the scoring arithmetic changes in a way that makes stored fitness values
#: incomparable. Version 1 *subtracted* `turnover_penalty * churn` and
#: `complexity_penalty * complexity`; version 2 multiplies by `(1 - discount * ...)`,
#: scores the factor residual rather than the raw ICIR, and measures IC within sector.
#: Version 3 joins factor returns on the session the return is earned and adds the
#: short-term-reversal factor, so its residuals are different numbers from version 2's.
#: Those parameters kept their names and their values across the change, so nothing in a
#: stored config, checkpoint or CLI invocation marked which arithmetic produced a row.
FITNESS_VERSION = 3


#: Cells sampled from a signal to fingerprint it. Enough to estimate a correlation,
#: cheap enough to carry for every individual in every generation.
FINGERPRINT_SIZE = 1024


def fingerprint(signal: pd.DataFrame, size: int = FINGERPRINT_SIZE) -> np.ndarray:
    """A short, comparable summary of what a signal looks like.

    Sampled at fixed positions and ranked, so the correlation between two fingerprints
    approximates the correlation between the signals themselves. Comparing full panels
    pairwise every generation would cost more than the fitness evaluation it informs.
    """
    flat = signal.to_numpy(dtype=float).ravel()
    if flat.size == 0:
        return np.zeros(size)
    step = max(1, flat.size // size)
    sampled = flat[::step][:size]
    if sampled.size < size:
        sampled = np.pad(sampled, (0, size - sampled.size), constant_values=np.nan)
    ranks = pd.Series(sampled).rank(pct=True).to_numpy()
    return np.nan_to_num(ranks, nan=0.5)


def similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(abs(np.corrcoef(a, b)[0, 1]))


@dataclass(frozen=True)
class Fitness:
    value: float
    ic_mean: float = float("nan")
    icir: float = float("nan")
    monotonicity: float = float("nan")
    turnover: float = float("nan")
    complexity: int = 0
    coverage: float = float("nan")
    n_dates: int = 0
    rejected: str = ""
    fingerprint: np.ndarray | None = None
    #: Per-period Sharpe ratio of the return stream left after the known factors are
    #: removed. NaN when no factor matrix was supplied. Named for what it is: an
    #: information ratio of an IC series and a Sharpe ratio of a return series are
    #: different statistics with different scales.
    residual_sharpe: float = float("nan")
    #: Which quantity `value` was actually built from — "icir" or "residual_sharpe".
    #: Stored so results from runs with and without factors are never silently compared.
    scored_on: str = "icir"
    #: Share of the edge surviving in the weakest training sub-period, measured on
    #: whichever object `scored_on` names.
    stability: float = float("nan")
    #: Whether every training sub-period agreed on the direction. Reported rather than
    #: gated on: 61.2% of random expressions disagree somewhere, so rejecting on it culls
    #: most of the search space. The stability multiplier already charges for it.
    sign_stable: bool = True
    #: Which scoring arithmetic produced `value`. See FITNESS_VERSION.
    fitness_version: int = FITNESS_VERSION

    @property
    def viable(self) -> bool:
        return not self.rejected and np.isfinite(self.value)


REJECTED = Fitness(value=-np.inf)


def branching_nodes(expr: Expr) -> int:
    """How many times the tree splits into cases."""
    return sum(1 for node in walk(expr) if isinstance(node, Op) and node.name in BRANCHING_OPS)


def connective_nodes(expr: Expr) -> int:
    """How many boolean connectives appear, i.e. how complex the conditions are."""
    return sum(1 for node in walk(expr) if isinstance(node, Op) and node.name in CONNECTIVE_OPS)


def factor_residual_series(
    signal: pd.DataFrame, daily_fwd: pd.DataFrame, factors: np.ndarray
) -> pd.Series | None:
    """Per-period mean and standard deviation of the alpha's return stream after the
    known factors are removed.

    **This is a Sharpe ratio, not an information ratio.** The distinction is not
    pedantic: `mean(IC)/std(IC)` and `mean(residual return)/std(residual return)` are
    different statistics on different objects and differ by an order of magnitude in
    scale, so every penalty calibrated against one is wrong against the other. It was
    previously called `factor_residual_ic` and assigned to a field named `icir`, which
    made `Fitness.icir` mean one thing when factors were supplied and another when they
    were not — with nothing marking which.

    The point of scoring it: Fama-French attribution ran at *validation* time, by which
    point the search had already spent thousands of trials rediscovering momentum, and a
    60-day slope of normalised price is momentum. Scoring the residual means the search
    is paid only for what the known premia do not already explain.

    Returns are built with `alpha_returns`, which uses `min_count=1`. Reimplementing it
    with `np.nansum` — as this function did — turns every uncovered date into a real
    `0.0` that `np.isfinite` accepts: 42% of the series on a 252-day-window alpha,
    pulling the mean toward zero, deflating the standard deviation, and biasing the
    whole search toward short windows.

    The **series** is returned rather than its two moments, because every term that
    discounts the magnitude has to be computed on the same object the magnitude is. See
    `block_stability`.
    """
    series = alpha_returns(signal, daily_fwd)
    returns = series.to_numpy(dtype=float)
    usable = np.isfinite(returns) & np.isfinite(factors).all(axis=1)
    if usable.sum() < MIN_SCORED_DATES:
        return None

    y = returns[usable]
    exposures = factors[usable]
    design = np.column_stack([np.ones(usable.sum()), exposures])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)

    # Subtract only the factor part. The intercept is the alpha — the return the factors
    # do not explain — so removing it too would force the mean to exactly zero and make
    # this ratio identically zero for every candidate, which is what a first attempt
    # here did.
    unexplained = y - exposures @ coefficients[1:]
    return pd.Series(unexplained, index=series.index[usable], name="residual")


def block_stability(series: pd.Series, n_blocks: int = STABILITY_BLOCKS) -> tuple[float, bool]:
    """The weakest of `n_blocks` contiguous sub-period ICs, as a share of the mean.

    Returns `(share, sign_stable)`. An alpha that works in one regime and not the others
    has a fine average and no future; scoring the worst block rather than the average is
    what makes in-sample fitness predict out-of-sample fitness.

    **`series` must be the object being scored.** Computed on the raw IC while the
    magnitude term was a factor residual, this handed a momentum clone near-full credit
    — strong, stable raw IC — while the residual it was actually scored on collapsed.
    The error ran in favour of exactly the alphas factor orthogonalisation suppresses.

    A sign flip is reported rather than discounted. Clipping a negative block to zero
    floored the multiplier at `1 - stability_weight`, so an alpha reversing direction in
    a third of the *training* window kept half its edge.

    **Nothing rejects on it.** This paragraph used to end "the caller rejects on it — the
    same statement `validate` already makes about an out-of-sample reversal", and no caller
    does: `sign_stable` is carried on `Fitness` and written to `search_result` by
    `library/store.py`, and that is the end of it. A flag computed, stored and never acted
    on is this project's most repeated defect, and a docstring asserting the gate exists is
    what stops anyone noticing it does not.

    Whether it *should* gate is a live question and a threshold decision, so it belongs in
    the gate ledger rather than in a quiet change here.
    """
    values = series.dropna()
    if len(values) < n_blocks * 20:
        # Genuinely neutral, which 1.0 was not. The comment here used to say "the
        # neutral value" while returning full credit — so the alphas with too little
        # evidence to measure stability received the largest possible multiplier, which
        # is precisely backwards: that is where instability is both most likely and
        # least detectable.
        #
        # `value` is a ranking quantity, so the question is what an unmeasured candidate
        # should rank against a measured one. The midpoint answers "neither ahead nor
        # behind" without pretending to evidence in either direction.
        return UNMEASURED_STABILITY, True

    blocks = np.array_split(values.to_numpy(), n_blocks)
    means = np.array([b.mean() for b in blocks])
    overall = values.mean()
    if not np.isfinite(overall) or overall == 0:
        return 0.0, True

    finite = means[np.isfinite(means)]
    sign_stable = finite.size > 0 and np.sign(finite).min() == np.sign(finite).max()

    # Read in the direction of the overall edge, so a consistently negative alpha is not
    # punished for being negative.
    aligned = means / overall
    return float(np.clip(aligned.min(), 0.0, 1.0)), bool(sign_stable)


def evaluate_fitness(
    expr: Expr,
    ctx: Context,
    fwd: pd.DataFrame,
    n_quantiles: int = 5,
    complexity_discount: float = 0.01,
    turnover_discount: float = 0.30,
    max_complexity: int = 30,
    factors: np.ndarray | None = None,
    daily_fwd: pd.DataFrame | None = None,
    stability_weight: float = STABILITY_WEIGHT,
) -> Fitness:
    """Score one candidate on the in-sample window.

    The absolute ICIR is used, so an alpha that predicts reliably in the wrong
    direction is as valuable as one that predicts in the right direction — the sign is
    free to flip at the portfolio stage and discarding those would waste half the
    search space.
    """
    complexity = size(expr)
    if complexity > max_complexity:
        return Fitness(value=-np.inf, complexity=complexity, rejected="too complex")

    # Structural, so the panel evaluation is never paid for at all.
    if isinstance(expr, Op) and expr.name in NO_OP_ROOTS:
        return Fitness(value=-np.inf, complexity=complexity, rejected="redundant root")

    # Fitness below reads abs(icir), so a negation anywhere it can be hoisted out is a
    # second spelling of an alpha the search can reach directly.
    if canonical(fold_negations(expr)) != canonical(expr):
        return Fitness(value=-np.inf, complexity=complexity, rejected="sign duplicate")

    if branching_nodes(expr) > MAX_BRANCHING:
        return Fitness(value=-np.inf, complexity=complexity, rejected="too many branches")
    if connective_nodes(expr) > MAX_CONNECTIVES:
        return Fitness(value=-np.inf, complexity=complexity, rejected="condition too complex")

    try:
        signal = evaluate_alpha(expr, ctx)
    except Exception as exc:  # noqa: BLE001 - a bad candidate must not stop the run
        return Fitness(value=-np.inf, complexity=complexity, rejected=type(exc).__name__)

    coverage = float(signal.notna().mean().mean())
    if coverage < MIN_COVERAGE:
        return Fitness(
            value=-np.inf, complexity=complexity, coverage=coverage, rejected="thin coverage"
        )

    # Within sector: the signal has no cross-sector variation by construction, so a
    # whole-universe correlation puts all of it in the denominator as noise.
    ic = rank_ic_within_sector(signal, fwd, ctx.sectors)
    scored = int(ic.notna().sum())
    if scored < MIN_SCORED_DATES:
        return Fitness(
            value=-np.inf,
            complexity=complexity,
            coverage=coverage,
            n_dates=scored,
            rejected="too few dates",
        )

    mean, std = float(ic.mean()), float(ic.std(ddof=1))
    if not np.isfinite(std) or std <= 0:
        return Fitness(value=-np.inf, complexity=complexity, rejected="degenerate ic")
    icir = mean / std
    # The default magnitude term. Replaced below by the factor residual when a factor
    # matrix is supplied; `scored_on` records which, so a stored row is self-describing.
    magnitude = abs(icir)

    # What the score is built from. Everything that discounts it below is computed on
    # this same object. The previous version took the magnitude from the factor residual
    # and both multipliers from the raw signal, which is how a momentum clone collected
    # near-full credit while the residual it was scored on collapsed.
    scored_on = "icir"
    residual_sharpe = float("nan")
    scored_series = ic

    if factors is not None and daily_fwd is not None:
        # Fail closed. Asking for factor-orthogonal scoring and silently receiving raw
        # ICIR when the residual cannot be built is the worst of both: the run reports a
        # mode it did not use, and the resulting rows mix two statistics whose scales
        # differ by an order of magnitude, under one column. A candidate whose residual
        # is undefined has not been scored in the requested mode, so it is rejected with
        # a reason that names the cause rather than the candidate.
        residual = factor_residual_series(signal, daily_fwd, factors)
        if residual is None:
            return Fitness(value=-np.inf, complexity=complexity, rejected="no factor residual")
        if not np.isfinite(residual.std(ddof=1)) or float(residual.std(ddof=1)) <= 0:
            return Fitness(
                value=-np.inf, complexity=complexity, rejected="degenerate factor residual"
            )
        residual_sharpe = float(residual.mean() / residual.std(ddof=1))
        scored_on = "residual_sharpe"
        scored_series = residual

    magnitude = abs(icir) if scored_on == "icir" else abs(residual_sharpe)

    # A sign flip already drives `stability` to zero through the arithmetic below — an
    # opposite-signed block gives a negative ratio, clipped to zero — so it needs no
    # separate branch. It is *reported* rather than gated on.
    #
    # Rejecting outright was the first attempt and was measured wrong: 61.2% of random
    # expressions flip sign across three blocks on this panel, so a hard cull removes
    # most of the search space before anything is known about quality. The discount is
    # severe instead: at `STABILITY_WEIGHT = 0.9` a stability of zero keeps a tenth of
    # the edge.
    stability, sign_stable = block_stability(scored_series)

    churn = float(quantile_turnover(signal, n_quantiles).mean())
    churn = churn if np.isfinite(churn) else 1.0

    # Predictive power, discounted by how unevenly it is spread across the training
    # window.
    #
    # Monotonicity used to sit here as a third multiplier and has moved to Tier-1
    # validation. Quantile spread is defined against *returns*, so it cannot be computed
    # on a residual return series without residualising the forward-return panel too —
    # and a binary reject estimated on more data is a cleaner statement than a continuous
    # discount computed on the wrong object. The stability term does most of the work it
    # was added for.
    #
    # The ICIR screen went with it. Its purpose was to avoid paying for the quantile
    # computation on hopeless candidates; with no quantile term there is nothing to
    # avoid, and it had become actively harmful — it ran *before* the residual replaced
    # `icir`, so an alpha with a weak raw IC and a strong residual, which is the ideal
    # candidate under this scoring, was assigned worst-case terms. A subsidy to
    # factor-loaded alphas.
    edge = magnitude * (1.0 - stability_weight + stability_weight * stability)

    # Churn and size are charged as *fractions of the edge*, not subtracted from it.
    #
    # As flat subtractions they were calibrated against a raw |ICIR| of 0.1 to 0.2.
    # Scoring the factor residual dropped the magnitude term by an order of magnitude
    # while the penalties kept their scale: 0.30 x churn is about 0.15, and 0.01 per node
    # is 0.05 on a five-node tree. Both dwarfed the signal, every candidate scored
    # negative, and the search quietly began ranking by cheapness — its best result was a
    # bare `cmf`, three nodes with no windows and no edge.
    #
    # As fractions the trade-off means the same thing at any signal scale.
    churn_factor = max(0.0, 1.0 - turnover_discount * churn)
    size_factor = max(0.0, 1.0 - complexity_discount * complexity)
    value = edge * churn_factor * size_factor

    return Fitness(
        value=float(value),
        fingerprint=fingerprint(signal),
        residual_sharpe=residual_sharpe,
        scored_on=scored_on,
        stability=stability,
        sign_stable=sign_stable,
        ic_mean=mean,
        icir=icir,
        turnover=churn,
        complexity=complexity,
        coverage=coverage,
        n_dates=scored,
    )


class FitnessCache:
    """Memoises fitness by canonical form, and counts distinct candidates tried.

    Both matter. A genetic algorithm regenerates identical expressions constantly, so
    the cache is most of the run's speed. The trial count is what the deflated Sharpe
    ratio needs later: without knowing how many candidates were examined, in-sample
    significance cannot be discounted for selection bias.
    """

    def __init__(self) -> None:
        self._store: dict[str, Fitness] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)

    @property
    def trials(self) -> int:
        """Distinct expressions ever scored."""
        return len(self._store)

    def peek(self, key: str) -> Fitness | None:
        result = self._store.get(key)
        if result is not None:
            self.hits += 1
        return result

    def put(self, key: str, fitness: Fitness) -> None:
        if key not in self._store:
            self.misses += 1
        self._store[key] = fitness

    def snapshot(self) -> dict[str, Fitness]:
        return dict(self._store)

    def restore(self, store: dict[str, Fitness]) -> None:
        """Reload a previous run's scores, so a resumed run does not re-pay for them."""
        self._store.update(store)

    def get(self, expr: Expr, compute: Callable[[Expr], Fitness]) -> Fitness:
        key = canonical(expr)
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        result = compute(expr)
        self._store[key] = result
        return result
