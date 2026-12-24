"""The risk model the portfolio did not have.

Weights were proportional to the sector-normalised signal with a per-name cap, and
nothing else. That treats a unit of signal in a 90%-volatility name as interchangeable
with a unit in a 15%-volatility one, which they are not: the first contributes six times
the risk for the same conviction. The same omission runs at sector level, where every
sector received equal gross exposure regardless of how much it moves, concentrating the
book's risk in whichever sectors happened to be most volatile.

Neither is a subtle effect and neither is compensated. A cross-sectional alpha has no
view on volatility — that is the whole point of ranking within sector — so any risk it
takes from volatility differences is uncompensated by construction.

This is the ten-line version, not the convex optimiser. It is worth having first because
for a daily-rebalanced S&P 500 book, turnover and costs dominate the optimiser choice,
so the ordering is: remove the uncompensated concentration, then see whether an
optimiser adds anything on top.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Trailing window for the volatility estimate used to scale positions.
VOL_WINDOW = 20
#: Volatility floor, annualised. Without one, a name that stopped moving — a halted or
#: stale-priced stock — divides to an enormous position.
MIN_ANNUAL_VOL = 0.05
#: Realised book beta beyond which the backtest is flagged. Sector-neutral is not
#: beta-neutral, and nothing in the engine constrains it.
BETA_ALARM = 0.10

TRADING_DAYS = 252


def trailing_volatility(
    close: pd.DataFrame, window: int = VOL_WINDOW, variance: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Annualised trailing volatility per name, using only past sessions.

    `variance` accepts a daily variance panel — `yz_var` and the other range-based
    estimators from `data/derived.py` are several times more efficient than
    close-to-close and reach a usable estimate in a much shorter window. Without one,
    this falls back to the standard deviation of daily returns.
    """
    if variance is not None:
        daily = variance.rolling(window, min_periods=window // 2).mean().pow(0.5)
    else:
        daily = close.pct_change().rolling(window, min_periods=window // 2).std()
    annual = daily * np.sqrt(TRADING_DAYS)
    return annual.clip(lower=MIN_ANNUAL_VOL)


def inverse_vol_scale(
    signal: pd.DataFrame, volatility: pd.DataFrame, target_vol: float = 0.20
) -> pd.DataFrame:
    """Convert a signal in units of conviction into one in units of risk.

    Dividing by volatility makes a unit of signal mean the same amount of risk wherever
    it appears, which is what the portfolio is actually allocating. `target_vol` only
    sets the scale — `target_weights` renormalises to the gross target immediately
    afterwards — so it exists to keep the numbers interpretable rather than to bind.
    """
    scaled = signal * (target_vol / volatility.reindex_like(signal))
    return scaled.replace([np.inf, -np.inf], np.nan)


def sector_risk_parity(
    weights: pd.DataFrame, sectors: pd.DataFrame, volatility: pd.DataFrame
) -> pd.DataFrame:
    """Rescale each sector's gross exposure inversely to its own volatility.

    The root contract gives every sector equal gross weight, which is a statement about
    conviction rather than about risk. Left alone, the book's risk lands wherever
    volatility is highest — energy in 2008, technology in 2000 — for no expected return,
    since the alpha ranks within sector and has no view across them.
    """
    total = weights.abs().sum(axis=1)

    # Equal risk per sector: gross exposure proportional to 1 / sector volatility.
    #
    # The per-sector frame construction below looks wasteful and was flagged as such —
    # eleven full-panel allocations per call on an eleven-sector universe. Measured on a
    # 3000 x 500 panel it peaks at 134 MB, about eleven times the panel's own size, so
    # the description is accurate. Three rewrites intended to remove it — broadcasting a
    # column with `np.copyto`, and summing with `einsum` against a boolean mask — each
    # measured *worse*, at 146 MB and 160 MB, so none was kept. This runs once per
    # backtest rather than inside the evaluation loop, and a transient of this size there
    # is not what threatens the memory budget; the worker pool is.
    scale = pd.DataFrame(np.nan, index=weights.index, columns=weights.columns)
    for label in pd.unique(sectors.to_numpy().ravel()):
        if pd.isna(label):
            continue
        mask = sectors.eq(label)
        sector_vol = volatility.where(mask).mean(axis=1)
        factor = (1.0 / sector_vol).replace([np.inf, -np.inf], np.nan)
        scale = scale.where(~mask, pd.DataFrame({c: factor for c in weights.columns}))

    out = weights * scale.fillna(1.0)
    # Preserve the gross the caller asked for; only the split between sectors changes.
    rescaled_total = out.abs().sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = out.mul((total / rescaled_total.replace(0.0, np.nan)), axis=0)
    return out.fillna(0.0)


def book_beta(returns: pd.Series, market: pd.Series) -> float:
    """Realised beta of the strategy against the equal-weighted universe.

    Sector-neutral is **not** beta-neutral: long high-beta against short low-beta inside
    every sector still nets a market position. The attribution step measures this after
    the fact; nothing in the engine constrains it, so at minimum it should be visible.
    """
    aligned = pd.concat([returns, market], axis=1).dropna()
    if len(aligned) < 30:
        return float("nan")
    y, x = aligned.iloc[:, 0].to_numpy(), aligned.iloc[:, 1].to_numpy()
    if x.std() == 0:
        return float("nan")
    # Both terms need the same degrees of freedom: np.cov defaults to ddof=1 and np.var
    # to ddof=0, which biases the ratio by (n-1)/n.
    return float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))


def concentration(weights: pd.DataFrame, sectors: pd.DataFrame | None = None) -> dict[str, float]:
    """How few names and sectors the book actually rests on.

    A Sharpe ratio says nothing about whether it came from four hundred small positions
    or from six large ones, and the two have entirely different failure modes.
    """
    gross = weights.abs()
    total = gross.sum(axis=1).replace(0.0, np.nan)
    share = gross.div(total, axis=0)

    # Inverse Herfindahl: the number of equally sized positions that would carry the
    # same concentration. A book of 400 names with one dominant holding scores near 1.
    herfindahl = (share**2).sum(axis=1)
    effective_n = (1.0 / herfindahl.replace(0.0, np.nan)).mean()

    out = {
        "effective_names": float(effective_n),
        "max_weight": float(gross.max(axis=1).mean()),
    }
    if sectors is not None:
        by_sector = []
        for label in pd.unique(sectors.to_numpy().ravel()):
            if pd.isna(label):
                continue
            by_sector.append(share.where(sectors.eq(label)).sum(axis=1))
        if by_sector:
            frame = pd.concat(by_sector, axis=1)
            out["max_sector_share"] = float(frame.max(axis=1).mean())
    return out


def feasible_weights(
    target: pd.DataFrame,
    sectors: pd.DataFrame,
    limit: pd.DataFrame,
    gross_exposure: float = 1.0,
    passes: int = 10,
) -> pd.DataFrame:
    """Sector-neutral weights that never exceed a per-name limit.

    `limit` is the smaller of the position cap and what the name's liquidity can carry; a
    missing limit means no position. Neutrality is restored by shrinking the heavier side
    of each sector, never by demeaning, because demeaning hands weight back to names whose
    limit is zero. When the gross target cannot be reached inside the limits the book is
    simply smaller, which is the honest answer.
    """
    bound = limit.reindex_like(target).fillna(0.0).clip(lower=0.0).to_numpy()
    w = np.clip(np.nan_to_num(target.to_numpy(dtype=float)), -bound, bound)
    labels = sectors.reindex_like(target).to_numpy()
    groups = [labels == s for s in pd.unique(labels.ravel()) if not pd.isna(s)]
    w = np.where(np.logical_or.reduce(groups), w, 0.0)

    def balance(x: np.ndarray) -> np.ndarray:
        for member in groups:
            longs = np.where(member & (x > 0), x, 0.0).sum(axis=1, keepdims=True)
            shorts = -np.where(member & (x < 0), x, 0.0).sum(axis=1, keepdims=True)
            side = np.minimum(longs, shorts)
            with np.errstate(divide="ignore", invalid="ignore"):
                up = np.where(longs > 0, side / longs, 0.0)
                down = np.where(shorts > 0, side / shorts, 0.0)
            x = np.where(member, np.where(x > 0, x * up, x * down), x)
        return x

    w = balance(w)
    for _ in range(passes):
        gross = np.abs(w).sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(gross > 0, gross_exposure / gross, 0.0)
        w = balance(np.clip(w * scale, -bound, bound))
    gross = np.abs(w).sum(axis=1, keepdims=True)
    w = np.where(gross > gross_exposure, w * gross_exposure / np.maximum(gross, 1e-300), w)
    return pd.DataFrame(w, index=target.index, columns=target.columns)


def balanced(
    weights: np.ndarray, low: np.ndarray, high: np.ndarray, sector: np.ndarray, n_sectors: int
) -> np.ndarray:
    """One day's weights inside `low` and `high`, with every sector netting to zero.

    The heavier side shrinks, and each name gives up the same share of what it can. When names
    that cannot be sold keep that side too heavy, the names on the other side grow toward their
    own bounds. What is left after that cannot be balanced today.
    """

    def move(x: np.ndarray, bound: np.ndarray, heavier: bool) -> np.ndarray:
        net = np.bincount(sector, x, n_sectors)[sector]
        side = x * net > 0 if heavier else x * net < 0
        step = np.where(side, bound - x, 0.0)
        total = np.bincount(sector, step, n_sectors)[sector]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(total != 0, np.minimum(-net / total, 1.0), 0.0)
        return x + step * share

    x = np.clip(weights, low, high)
    x = move(x, np.clip(0.0, low, high), heavier=True)
    return move(x, np.where(x > 0, high, low), heavier=False)
