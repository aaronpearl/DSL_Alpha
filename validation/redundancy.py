"""Population-level redundancy: is this alpha new, or the library again?

A genetic search converges. Left alone it returns fifty variations on one idea, each
individually significant and collectively worth about as much as one of them. Two
screens catch that.

**Pairwise correlation** is the cheap gate: an alpha too close to something already
accepted adds nothing, whatever its own statistics say.

**PCA** is the structural view. Decomposing the correlation matrix of accepted alphas
shows how many genuinely independent directions the library spans. When fifty alphas
collapse onto three components, the ensemble in Phase 7 has three inputs and fifty
opportunities to overfit the collinearity between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import alpha_correlation

#: Above this, a candidate is treated as a restatement of one already accepted.
MAX_CORRELATION = 0.7


@dataclass(frozen=True)
class RedundancyReport:
    max_correlation: float
    closest: str = ""
    redundant: bool = False


def screen_correlation(
    candidate: pd.DataFrame,
    accepted: dict[str, pd.DataFrame],
    threshold: float = MAX_CORRELATION,
) -> RedundancyReport:
    """Compare a candidate against every alpha already in the library."""
    if not accepted:
        return RedundancyReport(max_correlation=0.0)

    correlations = {
        name: abs(alpha_correlation(candidate, signal)) for name, signal in accepted.items()
    }
    finite = {k: v for k, v in correlations.items() if np.isfinite(v)}
    if not finite:
        return RedundancyReport(max_correlation=0.0)

    closest = max(finite, key=lambda name: finite[name])
    worst = finite[closest]
    return RedundancyReport(
        max_correlation=float(worst), closest=closest, redundant=worst >= threshold
    )


@dataclass(frozen=True)
class PCAReport:
    explained_variance_ratio: np.ndarray = field(default_factory=lambda: np.array([]))
    n_components_90: int = 0
    n_alphas: int = 0
    correlation: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def effective_rank(self) -> float:
        """Perplexity of the eigenvalue spectrum — independent directions, continuously.

        A cleaner summary than a component count at some threshold: equal eigenvalues
        give the full rank, and one dominant eigenvalue gives ~1, with no cliff between.
        """
        ratios = self.explained_variance_ratio
        ratios = ratios[ratios > 0]
        if ratios.size == 0:
            return float("nan")
        return float(np.exp(-(ratios * np.log(ratios)).sum()))

    @property
    def redundancy(self) -> float:
        """0 means every alpha is independent; near 1 means they are one idea."""
        if self.n_alphas < 2 or not np.isfinite(self.effective_rank):
            return float("nan")
        return float(1.0 - (self.effective_rank - 1) / (self.n_alphas - 1))


def correlation_matrix(
    signals: dict[str, pd.DataFrame], fill_missing: float | None = 0.0
) -> pd.DataFrame:
    """Pairwise rank correlation between alphas.

    `fill_missing` decides what an incomputable pair becomes. The eigendecomposition
    needs a number, so it takes 0.0 — "assume uncorrelated", the conservative choice
    since it cannot manufacture redundancy. A report shown to a person passes None
    instead, because "we could not measure this" and "these are unrelated" are different
    statements and only one of them should be printed as 0.00.
    """
    names = list(signals)
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            value = alpha_correlation(signals[a], signals[b])
            if not np.isfinite(value):
                value = fill_missing if fill_missing is not None else np.nan
            out.loc[a, b] = out.loc[b, a] = value
    return out


def effective_trials(n_trials: int, report: PCAReport) -> float:
    """Discount a raw trial count by how much the candidates repeat each other.

    The deflated Sharpe ratio asks how good the *best of N independent draws* would look
    under a null. A genetic search does not produce independent draws: it converges, and
    the first real run returned seven "different" winners whose PCA effective rank was
    2.60 — roughly two and a half ideas wearing seven hats.

    Charging those as seven independent trials overstates the correction and makes the
    gate unclearable at realistic effect sizes. The count is scaled by the measured
    independence of the population, so the discount is only ever as large as the
    correlation actually observed. It cannot fall below the number of independent
    directions the population genuinely spans.
    """
    if n_trials < 1:
        return float("nan")
    if report.n_alphas < 2 or not np.isfinite(report.effective_rank):
        return float(n_trials)
    independence = report.effective_rank / report.n_alphas
    return float(max(n_trials * independence, report.effective_rank, 1.0))


def shrink_correlation(corr: pd.DataFrame, n_obs: int) -> pd.DataFrame:
    """Pull a noisy sample correlation matrix toward the identity.

    With many alphas and few effective observations the sample correlation's smallest
    eigenvalues are driven by noise, and noise spreads the spectrum — which inflates
    `effective_rank` and so *understates* how much the population repeats itself. That
    error runs the wrong way for us: it inflates the charged trial count and makes the
    multiple-testing gate harsher than the evidence warrants.

    **This is not Ledoit-Wolf**, whatever an earlier version of this docstring claimed.
    Ledoit and Wolf derive the shrinkage intensity that minimises expected squared error,
    estimating it from the dispersion of the sample entries. What follows is a heuristic:
    intensity is the alpha-count-to-observation ratio, chosen because it has the right
    shape — zero when observations are plentiful, one when they are not — and no
    optimality claim attaches to it.

    The distinction is not pedantic. The real estimator adapts to how noisy *this*
    correlation matrix is; a fixed ratio does not, so the shrinkage here can be far too
    strong or too weak without anything signalling which. Treat the resulting
    `effective_rank` as indicative, and see the renovation plan for replacing this with
    an estimator computed from an observation matrix.
    """
    n = corr.shape[0]
    if n < 2 or n_obs < 2:
        return corr
    intensity = min(1.0, n / float(n_obs))
    shrunk = (1.0 - intensity) * corr.to_numpy() + intensity * np.eye(n)
    np.fill_diagonal(shrunk, 1.0)
    return pd.DataFrame(shrunk, index=corr.index, columns=corr.columns)


def pca_report(signals: dict[str, pd.DataFrame], shrink: bool = True) -> PCAReport:
    """Decompose the alpha population's correlation structure."""
    if len(signals) < 2:
        return PCAReport(n_alphas=len(signals))

    corr = correlation_matrix(signals)
    if shrink:
        n_obs = min((s.shape[0] for s in signals.values()), default=0)
        corr = shrink_correlation(corr, n_obs)
    eigenvalues = np.linalg.eigvalsh(corr.to_numpy())[::-1]
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = eigenvalues.sum()
    ratios = eigenvalues / total if total > 0 else eigenvalues
    cumulative = np.cumsum(ratios)
    n_90 = int(np.searchsorted(cumulative, 0.90) + 1)
    return PCAReport(
        explained_variance_ratio=ratios,
        n_components_90=n_90,
        n_alphas=len(signals),
        correlation=corr,
    )
