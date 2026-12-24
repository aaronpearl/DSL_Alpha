"""Tier 2: is the strategy real?

Tier 1 admits alphas to a pool. This asks the only question that matters commercially —
would the **combined, net-of-cost forecast** be worth trading — and it asks it where the
answer is meaningful: the trial count is small (one per ensemble configuration actually
evaluated), the effect size is larger because pooling raises it, and the number is the one
that would be deployed.

Three checks, and the second is the one nothing else in the pipeline performs.

**Deflated Sharpe.** The same correction Tier 1 no longer applies per alpha, applied here
instead. At a bar of roughly 2.0 annualised it is a reasonable question about a strategy
and an unreasonable one about a single weak signal.

**Probability of backtest overfitting**, via combinatorial purged cross-validation. This
catches overfitting introduced *after* the alpha stage — in ensemble hyperparameters, in
iteration selection, in cost assumptions — which nothing else is looking for. The method
(Bailey, Borwein, López de Prado & Zhu) splits the history into blocks, forms every
train/test partition of them, and asks how often the configuration that looked best in
training underperformed the median out of sample. A PBO near 0.5 means the selection
process carries no information at all.

**The Harvey-Liu-Zhu hurdle.** t > 3.0 rather than 2.0 for anything described externally
as a discovered factor, because the literature's own multiple-testing correction puts the
minimum defensible threshold near 3.18 once publication bias is accounted for. Tier 1
keeps 2.0 for pool admission; this is a different claim about a different object.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import rankdata

from backtesting.metrics import (
    TRADING_DAYS,
    deflated_sharpe_ratio,
    newey_west_tstat,
    sharpe,
)

#: Blocks the history is cut into for the combinatorial partition. Sixteen gives 12,870
#: train/test splits at a test size of eight, which is ample; more blocks explode the
#: count for no additional resolution.
DEFAULT_BLOCKS = 16
#: Blocks held out in each partition. Half is the usual choice and keeps train and test
#: comparable in length.
DEFAULT_TEST_BLOCKS = 8
#: Partitions actually evaluated. The full set is combinatorially large and the estimate
#: converges long before it is exhausted.
DEFAULT_PATHS = 250

#: Above this, the selection procedure is closer to noise than to skill.
MAX_PBO = 0.5
#: Harvey, Liu & Zhu (2016). Their BHY-adjusted minimum is about 3.18.
HLZ_TSTAT = 3.0


@dataclass
class StrategyVerdict:
    """What Tier 2 concluded, and every number it concluded it from."""

    accepted: bool = False
    rejected_by: str = ""
    net_sharpe: float = float("nan")
    gross_sharpe: float = float("nan")
    deflated_sharpe: float = float("nan")
    pbo: float = float("nan")
    tstat: float = float("nan")
    #: What sets the hurdle, as yearly Sharpe ratios: how far luck alone spreads worthless
    #: books over these days, how far these books spread, and the net Sharpe that passes.
    noise_spread: float = float("nan")
    measured_spread: float = float("nan")
    n_configurations: int = 0
    hurdle: float = float("nan")
    n_paths: int = 0
    notes: str = ""

    def summary(self) -> str:
        verdict = "ACCEPTED" if self.accepted else f"rejected: {self.rejected_by}"
        return (
            f"{verdict}  net Sharpe {self.net_sharpe:+.2f}  "
            f"DSR {self.deflated_sharpe:.3f}  PBO {self.pbo:.3f}  t {self.tstat:+.2f}"
        )

    def explain_hurdle(self) -> str:
        if not np.isfinite(self.hurdle):
            return "no hurdle was worked out"
        return (
            f"net Sharpe needed {self.hurdle:+.2f}: {self.n_configurations} comparisons whose "
            f"Sharpe ratios spread by {self.measured_spread:.2f}, where luck alone gives "
            f"{self.noise_spread:.2f}"
        )


@dataclass
class Tier2Thresholds:
    min_deflated_sharpe: float = 0.95
    max_pbo: float = MAX_PBO
    #: Applied only when the result is to be described as a discovered factor.
    min_tstat: float = HLZ_TSTAT
    require_hlz: bool = False
    #: Below this many observations nothing here is worth computing.
    min_observations: int = 250


def combinatorial_splits(
    n_blocks: int = DEFAULT_BLOCKS,
    test_blocks: int = DEFAULT_TEST_BLOCKS,
    max_paths: int = DEFAULT_PATHS,
    seed: int = 0,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Every (train, test) partition of the blocks, sampled if there are too many.

    Walk-forward gives one path through history and therefore one estimate. The
    combinatorial version gives many, which is what makes a *distribution* of
    out-of-sample performance available — and PBO is a statement about that distribution.
    """
    blocks = range(n_blocks)
    every = list(combinations(blocks, test_blocks))
    if len(every) > max_paths:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(every), size=max_paths, replace=False)
        every = [every[i] for i in chosen]
    return [(tuple(b for b in blocks if b not in test), test) for test in every]


def probability_of_backtest_overfitting(
    performance: pd.DataFrame,
    n_blocks: int = DEFAULT_BLOCKS,
    test_blocks: int = DEFAULT_TEST_BLOCKS,
    max_paths: int = DEFAULT_PATHS,
    purge: int = 5,
    embargo: int = 5,
    seed: int = 0,
) -> tuple[float, int]:
    """How often the in-sample best configuration underperforms out of sample.

    `performance` is (observations x configurations): one column per configuration that
    was actually evaluated, each holding its per-period returns. Selecting a column *is*
    the overfitting being measured, so the frame must contain every configuration
    considered, not only the one chosen.

    Returns `(pbo, n_paths)`. A value near 0.5 says the selection carries no information;
    near 0 says the in-sample winner reliably remains a winner.
    """
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be non-negative")
    values = performance.to_numpy(dtype=float)
    n_obs, n_configs = values.shape
    if n_configs < 2 or n_obs < n_blocks * 2:
        return float("nan"), 0

    edges = np.linspace(0, n_obs, n_blocks + 1).astype(int)
    logits = []

    for train, test in combinatorial_splits(n_blocks, test_blocks, max_paths, seed):
        train_rows = _purged_partition_rows(edges, train, test, purge, embargo)
        test_rows = np.concatenate([np.arange(edges[b], edges[b + 1]) for b in test])
        if train_rows.size < 30 or test_rows.size < 30:
            continue

        with np.errstate(invalid="ignore", divide="ignore"):
            in_sample = np.nanmean(values[train_rows], axis=0) / (
                np.nanstd(values[train_rows], axis=0, ddof=1) + 1e-12
            )
            out_sample = np.nanmean(values[test_rows], axis=0) / (
                np.nanstd(values[test_rows], axis=0, ddof=1) + 1e-12
            )
        enough = (np.isfinite(values[train_rows]).sum(axis=0) >= 30) & (
            np.isfinite(values[test_rows]).sum(axis=0) >= 30
        )
        in_sample[~enough] = np.nan
        out_sample[~enough] = np.nan
        if not np.isfinite(in_sample).any() or not np.isfinite(out_sample).any():
            continue

        best = int(np.nanargmax(in_sample))
        field = out_sample[np.isfinite(out_sample)]
        if not np.isfinite(out_sample[best]) or field.size < 2:
            continue
        # Where the in-sample winner ranks out of sample among the configurations that
        # have a score there, as a fraction of the field. Ties share their average rank.
        below = rankdata(field)[np.isfinite(out_sample)[:best].sum()] - 1.0
        rank = float(below) / (field.size - 1)
        # The logit of that relative rank. PBO is the share of paths where the winner
        # landed in the bottom half, i.e. where the logit is non-positive.
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))

    if not logits:
        return float("nan"), 0
    return float(np.mean(np.array(logits) <= 0)), len(logits)


def _purged_partition_rows(
    edges: np.ndarray,
    train_blocks: tuple[int, ...],
    test_blocks: tuple[int, ...],
    purge: int,
    embargo: int,
) -> np.ndarray:
    """Training rows whose labels cannot overlap or trail any held-out block."""
    n_obs = int(edges[-1])
    allowed = np.zeros(n_obs, dtype=bool)
    for block in train_blocks:
        allowed[edges[block] : edges[block + 1]] = True
    for block in test_blocks:
        start, stop = int(edges[block]), int(edges[block + 1])
        allowed[max(0, start - purge) : min(n_obs, stop + embargo)] = False
    return np.flatnonzero(allowed)


def _has_a_sharpe(book: pd.Series) -> bool:
    """Returns can be finite and change, and still square to zero or to infinity."""
    mean, deviation = float(book.mean()), float(book.std())
    return bool(
        np.isfinite([mean, deviation]).all() and deviation > 0 and np.isfinite(mean / deviation)
    )


def missing_comparisons(
    returns: pd.DataFrame, declared: Sequence[str], sessions: pd.DatetimeIndex
) -> list[str]:
    """What is wrong with the set of books, by name. Empty when it is the declared set.

    The hurdle rests on how many books there are and how far their Sharpe ratios spread. A
    book that is not there, or was paid on other days, would drop out of the spread and the
    overfitting statistic without a trace.
    """
    problems = [f"{name} was not declared" for name in returns if name not in set(declared)]
    there, wanted = Counter(returns.columns), Counter(declared)
    problems += [f"{name} is declared {n} times" for name, n in wanted.items() if n > 1]
    for name in wanted:
        if there[name] != 1:
            many = f"there {there[name]} times" if there[name] else "missing"
            problems.append(f"{name} is {many}")
            continue
        book = returns[name].replace([np.inf, -np.inf], np.nan).dropna()
        inside = book.index.isin(sessions).sum()
        if not book.index.equals(sessions):
            others = f" and {len(book) - inside} other days" if len(book) > inside else ""
            problems.append(f"{name} covers {inside} of {len(sessions)} judged sessions{others}")
        elif book.nunique() < 2:
            problems.append(f"{name} never changes")
        elif not _has_a_sharpe(book):
            problems.append(f"{name} has no finite Sharpe ratio")
    return problems


def sharpe_hurdle(net: pd.Series, n_books: int, spread: float, required: float) -> float:
    """The net Sharpe, per session, at which the deflated Sharpe reaches `required`."""

    def short_of_it(ratio: float) -> float:
        return _deflated(net, ratio, n_books, spread) - required

    highest = 1.0
    while short_of_it(highest) < 0:
        highest *= 2
        if highest > 1e3:
            return float("inf")  # returns with such fat tails prove nothing at any Sharpe
    return float(brentq(short_of_it, -highest, highest))


def _deflated(net: pd.Series, ratio: float, n_books: int, spread: float) -> float:
    return deflated_sharpe_ratio(
        observed_sr=ratio,
        n_trials=n_books,
        n_obs=len(net),
        skew=float(cast(Any, net.skew())),
        kurtosis=float(cast(Any, net.kurtosis())) + 3.0,
        trial_sr_std=spread,
    )


def assess_strategy(
    returns: pd.DataFrame,
    judged: str,
    declared: Sequence[str],
    sessions: pd.DatetimeIndex,
    gross_returns: pd.Series | None = None,
    thresholds: Tier2Thresholds | None = None,
) -> StrategyVerdict:
    """Tier 2 on the book `judged`, among every book it was compared with.

    `returns` holds one column per book, after costs. Computing any of this on gross returns
    answers a question about a strategy nobody can trade. `declared` names the books that were
    planned and `sessions` the days all of them are judged on. A statistic that cannot be
    computed rejects, and so does a comparison that is not there: a test that was not taken
    was not passed.
    """
    t = thresholds or Tier2Thresholds()
    verdict = StrategyVerdict(n_configurations=len(declared))

    if len(sessions) < t.min_observations:
        verdict.rejected_by = "insufficient history"
        return verdict
    if problems := missing_comparisons(returns, declared, sessions):
        verdict.rejected_by = "missing comparison"
        verdict.notes = "; ".join(problems)
        return verdict

    net = returns[judged].dropna()
    year = np.sqrt(TRADING_DAYS)
    verdict.net_sharpe = sharpe(net)
    if gross_returns is not None:
        verdict.gross_sharpe = sharpe(gross_returns.dropna())

    # Per session, not annualised: the unit the deflated Sharpe is computed in.
    spread = float((returns.mean() / returns.std()).std())
    verdict.noise_spread = float(year / np.sqrt(len(net) - 1))
    verdict.measured_spread = spread * year
    verdict.deflated_sharpe = _deflated(net, verdict.net_sharpe / year, len(declared), spread)
    verdict.tstat = newey_west_tstat(net, lags=5)
    for name, value in (
        ("net Sharpe", verdict.net_sharpe),
        ("deflated Sharpe", verdict.deflated_sharpe),
        ("t-statistic", verdict.tstat),
    ):
        if not np.isfinite(value):
            verdict.rejected_by = f"missing statistic: {name}"
            return verdict
    needed = sharpe_hurdle(net, len(declared), spread, t.min_deflated_sharpe)
    verdict.hurdle = needed * year

    if verdict.deflated_sharpe < t.min_deflated_sharpe:
        verdict.rejected_by = "fails multiple-testing correction"
        return verdict

    verdict.pbo, verdict.n_paths = probability_of_backtest_overfitting(returns)
    if not np.isfinite(verdict.pbo) or verdict.n_paths == 0:
        verdict.rejected_by = "missing statistic: probability of backtest overfitting"
        return verdict
    if verdict.pbo > t.max_pbo:
        verdict.rejected_by = "probability of backtest overfitting"
        verdict.notes = f"PBO {verdict.pbo:.2f} over {verdict.n_paths} paths"
        return verdict

    if t.require_hlz and verdict.tstat < t.min_tstat:
        verdict.rejected_by = "below the Harvey-Liu-Zhu hurdle"
        verdict.notes = f"t = {verdict.tstat:+.2f}, needs {t.min_tstat:+.2f}"
        return verdict

    verdict.accepted = True
    return verdict
