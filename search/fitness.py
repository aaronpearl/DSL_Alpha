"""What the search optimises.

Fitness is deliberately not the information coefficient. Scoring the real panel in
Phase 3 produced a 12-1 momentum alpha with the *highest* IC of everything tried
(+0.0124) whose quantile monotonicity was -0.10 and whose long-short spread was flat.
Optimising IC alone would have selected it, and thousands of its relatives. A search run
against a single number finds whatever degenerate corner of expression space maximises
that number.

**The magnitude term.** By default `|ICIR|` — predictive power per unit of its own
instability. When a factor matrix is supplied, which production always does, it is
instead the per-period Sharpe ratio of the alpha's return stream *after* FF5+MOM are
regressed out, so the search is paid only for what the known premia do not already
explain. These are different statistics on different objects and their scales differ by
an order of magnitude, so `Fitness.scored_on` records which one produced `value`. Nothing
should compare a residual-Sharpe row with an ICIR row.

**The IC is measured within sector.** The root contract leaves the signal with zero
cross-sector variation, so a whole-universe correlation puts all of that variance in the
denominator as noise — measured at f = 0.434 on this panel, depressing IC by about a
quarter.

Three multipliers and two discounts, all applied multiplicatively:

- **Monotonicity** — returns should rise across the quantiles rather than come from one
  extreme bucket. This is the term that rejects the momentum case above.
- **Stability** — the weakest of three contiguous sub-periods. An alpha that works in one
  regime has a fine average and no future.
- **Turnover** and **complexity** — charged as *fractions of the edge*, never subtracted
  from it. As subtractions they were calibrated against a raw ICIR of 0.1-0.2; scoring
  the factor residual dropped the magnitude term by an order of magnitude while the
  penalties kept their scale, so every candidate scored negative and the search silently
  began ranking by cheapness rather than by predictive power.

Thresholds here are calibrated against a null rather than chosen: see
`data/reference/thresholds.json`. `ICIR_SCREEN` was 0.02 when a random expression drawn
from the generator scores a median of 0.029 — it sat below the middle of pure noise.

Fitness is computed on the training window only. The holdout is never touched here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting.metrics import (
    monotonicity,
    quantile_returns,
    quantile_turnover,
    rank_ic_within_sector,
)
from backtesting.returns import alpha_returns
from data.thresholds import calibrated_or_default
from dsl import Context, Expr, Op, canonical, evaluate_alpha, size, walk

from .simplify import fold_negations

#: |ICIR| below this is not worth paying for the quantile terms. A screened candidate
#: is scored with the worst-case assumptions below, so screening can only ever
#: under-rate it — never promote something on incomplete information.
#: Calibrated against the null, not chosen. Measured on the training segment: random
#: expressions drawn from the generator score |ICIR| with a median of 0.0289 and a 95th
#: percentile of 0.1378. The old value of 0.02 sat *below the median of pure noise* — it
#: screened out less than half of what chance produces. See `data/reference/thresholds.json`
#: for the recorded distribution and `python -m validation calibrate` to recompute it.
ICIR_SCREEN = calibrated_or_default("abs_icir", 0.02)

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
STABILITY_WEIGHT = 0.5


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
    #: Share of the edge surviving in the weakest training sub-period.
    stability: float = float("nan")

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


def factor_residual_sharpe(
    signal: pd.DataFrame, daily_fwd: pd.DataFrame, factors: np.ndarray
) -> tuple[float, float]:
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
    """
    returns = alpha_returns(signal, daily_fwd).to_numpy(dtype=float)
    usable = np.isfinite(returns) & np.isfinite(factors).all(axis=1)
    if usable.sum() < MIN_SCORED_DATES:
        return float("nan"), float("nan")

    y = returns[usable]
    exposures = factors[usable]
    design = np.column_stack([np.ones(usable.sum()), exposures])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)

    # Subtract only the factor part. The intercept is the alpha — the return the factors
    # do not explain — so removing it too would force the mean to exactly zero and make
    # this ratio identically zero for every candidate, which is what a first attempt
    # here did.
    unexplained = y - exposures @ coefficients[1:]
    return float(unexplained.mean()), float(unexplained.std(ddof=1))


def block_stability(ic: pd.Series, n_blocks: int = STABILITY_BLOCKS) -> float:
    """The weakest of `n_blocks` contiguous sub-period ICs, as a share of the mean.

    An alpha that works in one regime and not the others has a fine average and no
    future. Scoring the worst block rather than the average is what makes in-sample
    fitness predict out-of-sample fitness, which is the whole game — and a slow price
    trend is exactly the kind of signal that lives in one regime.
    """
    values = ic.dropna()
    if len(values) < n_blocks * 20:
        return 1.0
    blocks = np.array_split(values.to_numpy(), n_blocks)
    means = np.array([b.mean() for b in blocks])
    overall = values.mean()
    if not np.isfinite(overall) or overall == 0:
        return 0.0
    # Read in the direction of the overall IC, so a consistently negative alpha is not
    # punished for being negative.
    aligned = means / overall
    return float(np.clip(aligned.min(), 0.0, 1.0))


def evaluate_fitness(
    expr: Expr,
    ctx: Context,
    fwd: pd.DataFrame,
    n_quantiles: int = 5,
    complexity_penalty: float = 0.01,
    turnover_penalty: float = 0.30,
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

    if abs(icir) < ICIR_SCREEN:
        # Worst case: no monotonic ordering and complete daily churn.
        directional_mono, churn = 0.0, 1.0
    else:
        mono = monotonicity(quantile_returns(signal, fwd, n_quantiles).mean())
        # An alpha with the opposite sign should show the opposite ordering, so
        # monotonicity is read in the same direction as the IC.
        directional_mono = mono * np.sign(mean) if np.isfinite(mono) else 0.0
        churn = float(quantile_turnover(signal, n_quantiles).mean())
        churn = churn if np.isfinite(churn) else 1.0

    # If the known risk premia are available, score what they cannot explain instead of
    # the raw signal. A momentum clone keeps its ICIR and loses its residual.
    residual_sharpe = float("nan")
    scored_on = "icir"
    if factors is not None and daily_fwd is not None:
        mean_residual, std_residual = factor_residual_sharpe(signal, daily_fwd, factors)
        if np.isfinite(std_residual) and std_residual > 0:
            residual_sharpe = mean_residual / std_residual
            magnitude = abs(residual_sharpe)
            scored_on = "residual_sharpe"

    # How much of the edge survives in the weakest sub-period.
    stability = block_stability(ic)

    # Predictive power, discounted by how much of it comes from a monotone ordering
    # rather than one extreme bucket, and by how unevenly it is spread across the
    # training window.
    edge = (
        magnitude
        * (0.5 + 0.5 * max(directional_mono, 0.0))
        * (1.0 - stability_weight + stability_weight * stability)
    )

    # Churn and size are charged as *fractions of the edge*, not subtracted from it.
    #
    # They used to be flat subtractions, which worked only while the first term was the
    # raw |ICIR| — around 0.1 to 0.2. Scoring the factor residual instead dropped that
    # term by an order of magnitude, to roughly 0.005-0.05, while the penalties kept
    # their old scale: 0.30 x churn is about 0.15, and 0.01 per node is 0.05 on a
    # five-node tree. Both dwarfed the signal, so every candidate scored negative and
    # the search quietly stopped ranking alphas by predictive power and started ranking
    # them by cheapness. The first run after the change returned a bare `cmf` — no
    # windows, three nodes, minimal turnover, and no edge — as its best result.
    #
    # As fractions the trade-off means the same thing at any signal scale: an alpha may
    # give up this share of its edge to trade less, or to be simpler.
    churn_factor = max(0.0, 1.0 - turnover_penalty * churn)
    size_factor = max(0.0, 1.0 - complexity_penalty * complexity)
    value = edge * churn_factor * size_factor

    return Fitness(
        value=float(value),
        fingerprint=fingerprint(signal),
        residual_sharpe=residual_sharpe,
        scored_on=scored_on,
        stability=stability,
        ic_mean=mean,
        icir=icir,
        monotonicity=directional_mono,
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

    def get(self, expr: Expr, compute) -> Fitness:
        key = canonical(expr)
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        result = compute(expr)
        self._store[key] = result
        return result
