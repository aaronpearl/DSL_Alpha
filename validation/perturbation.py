"""W11 — does the signal survive plausible noise in its inputs?

[AlphaEval](https://arxiv.org/html/2508.13174v1) proposes five evaluation dimensions for
mined alphas; this system measures four. The missing one is robustness to input
perturbation, and it targets exactly the fragility that keeps turning up here — window
sensitivity, sign instability, edges confined to one regime.

**The implementation problem is that naive noise produces impossible markets.** Adding
Gaussian noise to raw OHLCV gives `high < low`, negative volume, negative prices, and
adjustment relationships that cannot hold. Heavy-tailed noise makes it worse. A robustness
score computed on bars that could not exist measures nothing, and would flatter exactly
the operators that ignore the bar structure.

So perturbation is feature-aware:

- **returns are perturbed, not price levels** — a price level random-walks away from
  itself, and the shock that matters is to the move, not to the accumulated level;
- **volume is perturbed in logs**, so it cannot go negative;
- **bar ordering is restored** after perturbation, so `low <= min(open, close) <=
  max(open, close) <= high` still holds;
- **noise scales with a training-only volatility estimate**, so a 1% shock means the same
  thing for a quiet stock and a violent one;
- **missingness is held fixed** here and perturbed in a separate test, because "does the
  signal survive noise" and "does it survive gaps" are different questions;
- **several deterministic seeds**, reporting a distribution rather than one number.

A single fidelity score would be its own kind of fragility.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtesting.metrics import rank_ic_within_sector
from dsl import Context, Expr, evaluate_alpha

#: Shock sizes as a multiple of each name's own trailing volatility.
DEFAULT_SCALES = (0.25, 0.5, 1.0)
#: Deterministic seeds. A distribution, because one draw is not a robustness measurement.
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
#: Trailing window for the volatility the shock is scaled by. Training-only by
#: construction: it is computed from the panel the alpha already sees.
VOL_WINDOW = 60
#: Student-t degrees of freedom for the heavy-tailed variant. Three keeps the variance
#: finite while making large shocks far more common than Gaussian noise allows.
HEAVY_TAIL_DF = 3


@dataclass
class PerturbationReport:
    """How much the signal moved when its inputs were shaken."""

    #: Rank correlation between original and perturbed signal, pooled per date then
    #: averaged. One per (scale, seed) draw.
    fidelity: dict[float, list[float]] = field(default_factory=dict)
    #: Share of cells whose sign flipped, per scale.
    sign_flips: dict[float, float] = field(default_factory=dict)
    #: Share of the original top decile still in the perturbed top decile.
    top_decile_stability: dict[float, float] = field(default_factory=dict)
    #: Mean within-sector IC before and after, per scale.
    ic_original: float = float("nan")
    ic_perturbed: dict[float, float] = field(default_factory=dict)
    distribution: str = "gaussian"

    def median_fidelity(self, scale: float) -> float:
        values = [v for v in self.fidelity.get(scale, []) if np.isfinite(v)]
        return float(np.median(values)) if values else float("nan")

    def worst_fidelity(self, scale: float) -> float:
        """The 5th percentile across seeds — the number a gate would be set on."""
        values = [v for v in self.fidelity.get(scale, []) if np.isfinite(v)]
        return float(np.quantile(values, 0.05)) if values else float("nan")

    def summary(self) -> str:
        rows = [f"perturbation ({self.distribution}), IC before {self.ic_original:+.5f}"]
        for scale in sorted(self.fidelity):
            rows.append(
                f"  {scale:>4.2f}x vol   fidelity median {self.median_fidelity(scale):+.3f}"
                f"  worst {self.worst_fidelity(scale):+.3f}"
                f"  sign flips {self.sign_flips.get(scale, float('nan')):.1%}"
                f"  top-decile kept {self.top_decile_stability.get(scale, float('nan')):.1%}"
                f"  IC {self.ic_perturbed.get(scale, float('nan')):+.5f}"
            )
        return "\n".join(rows)


def perturb_panels(
    panels: dict[str, pd.DataFrame],
    rng: np.random.Generator,
    scale: float,
    distribution: str = "gaussian",
) -> dict[str, pd.DataFrame]:
    """Shake the inputs while keeping every bar a possible bar.

    Returns a new panel dict; the input is untouched. Missingness is preserved exactly —
    a perturbation that also changes which cells exist is measuring two things at once.
    """
    close = panels["close"]
    if distribution == "heavy":
        raw = rng.standard_t(HEAVY_TAIL_DF, size=close.shape) / np.sqrt(
            HEAVY_TAIL_DF / (HEAVY_TAIL_DF - 2)
        )
    else:
        raw = rng.standard_normal(close.shape)
    shock = pd.DataFrame(raw, index=close.index, columns=close.columns)

    # Scale by each name's own trailing volatility, so the same nominal shock means the
    # same thing across a quiet utility and a volatile small cap.
    returns = close.pct_change()
    volatility = returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW // 2).std()
    volatility = volatility.fillna(returns.std()).clip(lower=1e-6)
    perturbed_returns = returns + shock * volatility * scale

    out = dict(panels)
    # Rebuild the level from the first observed price so the series stays positive and
    # keeps its own starting point rather than drifting from an arbitrary base.
    grown = (1.0 + perturbed_returns.fillna(0.0)).cumprod()
    base = close.bfill().iloc[0]
    new_close = (grown * base).where(close.notna())
    out["close"] = new_close

    ratio = (new_close / close).where(close.notna())
    for field_name in ("open", "high", "low"):
        if field_name in panels:
            out[field_name] = panels[field_name] * ratio
    if "volume" in panels:
        volume = panels["volume"]
        log_shock = shock * scale * 0.5
        # In logs, so volume cannot go negative however large the shock.
        out["volume"] = (
            (np.log1p(volume.clip(lower=0.0)) + log_shock).pipe(np.expm1).clip(lower=0.0)  # type: ignore[attr-defined]
        )

    # Restore bar ordering. Scaling by a common ratio preserves it, but the volume and
    # any independently perturbed field can break the invariant, so it is enforced rather
    # than assumed.
    if {"open", "high", "low"} <= set(out):
        # Elementwise, aligned on the shared index and columns: the high must sit at or
        # above the body and the reported high, the low at or below both.
        body_high = out["open"].combine(out["close"], np.maximum)
        body_low = out["open"].combine(out["close"], np.minimum)
        out["high"] = out["high"].combine(body_high, np.maximum)
        out["low"] = out["low"].combine(body_low, np.minimum)
    return out


def _rank_fidelity(original: pd.DataFrame, perturbed: pd.DataFrame) -> float:
    """Mean per-date rank correlation between the two signals."""
    both = original.notna() & perturbed.notna()
    a = original.where(both).rank(axis=1)
    b = perturbed.where(both).rank(axis=1)
    counts = both.sum(axis=1)
    valid = counts >= 10
    if not valid.any():
        return float("nan")
    centred_a = a.sub(a.mean(axis=1), axis=0)
    centred_b = b.sub(b.mean(axis=1), axis=0)
    numerator = (centred_a * centred_b).sum(axis=1)
    denominator = np.sqrt((centred_a**2).sum(axis=1) * (centred_b**2).sum(axis=1))
    rho = (numerator / denominator.replace(0.0, np.nan)).where(valid)  # type: ignore[attr-defined]
    return float(rho.mean())


def assess_perturbation(
    expr: Expr,
    ctx: Context,
    fwd: pd.DataFrame,
    scales: tuple[float, ...] = DEFAULT_SCALES,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    distribution: str = "gaussian",
) -> PerturbationReport:
    """How stable the signal's ordering is under plausible input noise."""
    original = evaluate_alpha(expr, ctx)
    report = PerturbationReport(distribution=distribution)
    report.ic_original = float(rank_ic_within_sector(original, fwd, ctx.sectors).mean())

    top_cut = original.quantile(0.9, axis=1)
    original_top = original.ge(top_cut, axis=0)

    for scale in scales:
        fidelities, flips, kept, ics = [], [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            shaken = Context(
                panels=perturb_panels(ctx.panels, rng, scale, distribution),
                market=dict(ctx.market),
                sectors=ctx.sectors,
                min_names_per_sector=ctx.min_names_per_sector,
                warmup=ctx.warmup,
            )
            moved = evaluate_alpha(expr, shaken)
            fidelities.append(_rank_fidelity(original, moved))
            both = original.notna() & moved.notna()
            flipped = ((np.sign(original) != np.sign(moved)) & both).sum().sum()
            flips.append(float(flipped / max(both.sum().sum(), 1)))
            moved_top = moved.ge(moved.quantile(0.9, axis=1), axis=0)
            overlap = (original_top & moved_top).sum().sum()
            kept.append(float(overlap / max(original_top.sum().sum(), 1)))
            ics.append(float(rank_ic_within_sector(moved, fwd, ctx.sectors).mean()))
        report.fidelity[scale] = fidelities
        report.sign_flips[scale] = float(np.mean(flips))
        report.top_decile_stability[scale] = float(np.mean(kept))
        report.ic_perturbed[scale] = float(np.mean(ics))
    return report
