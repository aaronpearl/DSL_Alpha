"""Alpha quality metrics.

The vocabulary follows the standard factor-research toolkit — Alphalens for rank IC,
quantile returns, turnover and rank autocorrelation; Grinold's fundamental law for the
IC-to-IR relationship; Bailey and Lopez de Prado for the deflated Sharpe ratio.

One statistical point shapes several choices here. Scoring a 5-day forward return on
every date means consecutive observations share four days of return, so the IC series
is strongly autocorrelated and a naive t-statistic is badly overstated. `ic_tstat` allows
for that; how often it is wrong is measured in `tests/evidence/test_false_alarms.py`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

TRADING_DAYS = 252

#: Sessions of dependence the t-statistic of a daily IC allows for. Overlapping labels
#: explain only the first few; a slow signal bets on the same names for weeks.
SIGNIFICANCE_LAGS = 20


# --------------------------------------------------------------------------
# ranking helpers
# --------------------------------------------------------------------------


def _row_ranks(frame: pd.DataFrame) -> np.ndarray:
    """Per-date ranks, NaN preserved. Ranking makes the IC a Spearman correlation."""
    return frame.rank(axis=1).to_numpy(dtype=float)


def _row_corr(a: np.ndarray, b: np.ndarray, min_names: int) -> np.ndarray:
    """Pearson correlation of each row pair, ignoring cells missing from either."""
    valid = np.isfinite(a) & np.isfinite(b)
    counts = valid.sum(axis=1)
    a = np.where(valid, a, np.nan)
    b = np.where(valid, b, np.nan)
    # Rows with nothing valid legitimately produce an empty-slice mean; the count
    # guard below discards them, so the warning is noise.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a_dev = a - np.nanmean(a, axis=1, keepdims=True)
        b_dev = b - np.nanmean(b, axis=1, keepdims=True)
        num = np.nansum(a_dev * b_dev, axis=1)
        den = np.sqrt(np.nansum(a_dev**2, axis=1) * np.nansum(b_dev**2, axis=1))
        out = np.where(den > 0, num / den, np.nan)
    return np.where(counts >= min_names, out, np.nan)


#: Minimum names in a group before its correlation is trusted. Lower than the
#: whole-universe figure because a sector is a tenth of the cross-section, and a bar set
#: for 500 names would discard most sectors on most dates.
MIN_SECTOR_NAMES = 10


def rank_ic(signal: pd.DataFrame, fwd: pd.DataFrame, min_names: int = 20) -> pd.Series:
    """Whole-universe cross-sectional Spearman correlation, per date.

    **This is a diagnostic, not the number any gate should read.** See
    `rank_ic_within_sector`, which is what the pipeline scores on, and why.

    Kept because the gap between the two is informative: it measures how much of a
    signal lives across sectors, which for a sector-neutral book is exactly the part
    that is never traded.

    Rank rather than Pearson because an alpha is a ranking, not a return forecast, and
    ranks are immune to the outliers a raw price ratio can produce.
    """
    both = signal.notna() & fwd.notna()
    s, f = signal.where(both), fwd.where(both)
    values = _row_corr(_row_ranks(s), _row_ranks(f), min_names)
    return pd.Series(values, index=signal.index, name="ic")


def rank_ic_within_sector(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    sectors: pd.DataFrame,
    min_names: int = MIN_SECTOR_NAMES,
) -> pd.Series:
    """Per-date IC computed inside each sector, aggregated weighted by group size.

    This is the correct benchmark for a sector-neutral signal, and the difference is not
    small. The root contract demeans and L1-scales within `(date, sector)`, so the signal
    reaching here carries **zero cross-sector variation by construction**. Forward
    returns carry a great deal: measured on this panel, sector effects account for
    f = 0.434 of cross-sectional return variance. All of it lands in the denominator of a
    whole-universe correlation, where it is noise with respect to this signal, depressing
    measured IC by roughly sqrt(1-f) = 0.75.

    Measured on real alphas, within-sector IC is 1.16x to 1.35x the whole-universe
    figure — bracketing the predicted 1.33.

    There is a second, subtler part. The per-sector L1 scaling divides each sector by a
    different constant. That is monotone *within* a sector but not *across* them, so
    whole-universe ranks are reshuffled between sectors in a way that carries no
    information at all.

    Weighting by group size stops a five-name sector counting for as much as a
    seventy-name one.
    """
    signal_values = signal.to_numpy(dtype=float)
    fwd_values = fwd.to_numpy(dtype=float)
    labels = sectors.to_numpy()

    numerator = np.zeros(len(signal))
    denominator = np.zeros(len(signal))

    for label in pd.unique(labels.ravel()):
        if label is None or (isinstance(label, float) and np.isnan(label)):
            continue
        member = labels == label
        a = np.where(member, signal_values, np.nan)
        b = np.where(member, fwd_values, np.nan)
        valid = np.isfinite(a) & np.isfinite(b)
        counts = valid.sum(axis=1)

        group_signal = pd.DataFrame(np.where(valid, a, np.nan), index=signal.index)
        group_fwd = pd.DataFrame(np.where(valid, b, np.nan), index=signal.index)
        rho = _row_corr(_row_ranks(group_signal), _row_ranks(group_fwd), min_names)

        usable = (counts >= min_names) & np.isfinite(rho)
        numerator += np.where(usable, rho * counts, 0.0)
        denominator += np.where(usable, counts, 0.0)

    values = np.where(
        denominator > 0, numerator / np.where(denominator > 0, denominator, 1), np.nan
    )
    return pd.Series(values, index=signal.index, name="ic")


# --------------------------------------------------------------------------
# significance
# --------------------------------------------------------------------------


def newey_west_tstat(series: pd.Series, lags: int) -> float:
    """t-statistic for a non-zero mean, with a Newey-West HAC correction."""
    x = series.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return float("nan")
    dev = x - x.mean()
    variance = float(dev @ dev) / n
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        cov = float(dev[lag:] @ dev[:-lag]) / n
        variance += 2.0 * weight * cov
    # A series that never changes has no spread. Rounding leaves about 1e-16 of its mean.
    if variance <= (1e-12 * x.mean()) ** 2:
        return float("nan")
    return float(x.mean() / np.sqrt(variance / n))


def newey_west_dof(n: int, lags: int) -> float:
    """Degrees of freedom of Student's t that a Newey-West t-statistic should be read with.

    The variance is itself estimated, from about `1.5 n / (lags + 1)` separate stretches of
    data. On a year of days with 20 lags that is 18, and the normal distribution then calls
    p < 0.001 about seven times too often.
    """
    return 1.5 * n / (lags + 1)


def ic_lags(horizon: int) -> int:
    """How far back a daily IC may depend on itself. Longer labels overlap for longer."""
    return max(SIGNIFICANCE_LAGS, horizon)


def ic_tstat(ic: pd.Series, horizon: int) -> float:
    """The t-statistic of a mean daily IC."""
    return newey_west_tstat(ic, lags=ic_lags(horizon))


def ic_summary(ic: pd.Series, horizon: int) -> dict[str, float]:
    """Headline IC statistics for one horizon."""
    clean = ic.dropna()
    n = len(clean)
    if n == 0:
        return {
            k: float("nan")
            for k in ("mean", "std", "icir", "icir_ann", "t_stat", "hit_rate", "n_dates")
        }
    mean, std = float(clean.mean()), float(clean.std(ddof=1))
    icir = mean / std if std > 0 else float("nan")
    return {
        "mean": mean,
        "std": std,
        "icir": icir,
        # Rescaled to a year of independent observations at this horizon.
        "icir_ann": icir * np.sqrt(TRADING_DAYS / horizon) if np.isfinite(icir) else float("nan"),
        "t_stat": ic_tstat(clean, horizon),
        "hit_rate": float((clean > 0).mean()),
        "n_dates": float(n),
    }


def information_ratio_from_ic(mean_ic: float, breadth: float) -> float:
    """Grinold's fundamental law: IR ~ IC * sqrt(breadth).

    An upper bound in practice — it assumes the forecast is implemented without
    constraint, which the transfer coefficient in Phase 8 will discount.
    """
    return float(mean_ic * np.sqrt(breadth)) if breadth > 0 else float("nan")


# --------------------------------------------------------------------------
# decay
# --------------------------------------------------------------------------


def decay_profile(ic_by_horizon: dict[int, pd.Series]) -> pd.DataFrame:
    """Mean IC at each horizon.

    The shape carries the diagnostic: real signal decays smoothly as the horizon
    lengthens, whereas a spike at one horizon with nothing either side is the
    signature of a fit to noise.
    """
    rows = [
        {
            "horizon": h,
            **{k: v for k, v in ic_summary(ic, h).items() if k in ("mean", "icir", "t_stat")},
        }
        for h, ic in sorted(ic_by_horizon.items())
    ]
    return pd.DataFrame(rows).set_index("horizon")


def ic_half_life(profile: pd.DataFrame) -> float:
    """Horizon at which mean IC first falls to half its peak, interpolated."""
    means = profile["mean"].abs()
    if means.empty or means.max() <= 0:
        return float("nan")
    target = means.max() / 2.0
    horizons = means.index.to_numpy(dtype=float)
    values = means.to_numpy(dtype=float)
    peak = int(np.argmax(values))
    for i in range(peak + 1, len(values)):
        if values[i] <= target:
            span = values[i - 1] - values[i]
            frac = (values[i - 1] - target) / span if span > 0 else 0.0
            return float(horizons[i - 1] + frac * (horizons[i] - horizons[i - 1]))
    return float("nan")  # still above half at the longest horizon tested


# --------------------------------------------------------------------------
# quantiles and the long-short spread
# --------------------------------------------------------------------------


def quantile_labels(signal: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """Assign each name to a bucket by signal rank within its date."""
    ranks = signal.rank(axis=1, pct=True)
    labels = pd.DataFrame(
        np.ceil(ranks.to_numpy(dtype=float) * n_quantiles),
        index=ranks.index,
        columns=ranks.columns,
    )
    return labels.where(ranks.notna()).clip(lower=1, upper=n_quantiles)


def quantile_returns(signal: pd.DataFrame, fwd: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """Mean forward return per bucket per date."""
    buckets = quantile_labels(signal, n_quantiles)
    out = {}
    for q in range(1, n_quantiles + 1):
        out[q] = fwd.where(buckets == q).mean(axis=1)
    return pd.DataFrame(out, index=signal.index)


def monotonicity(mean_by_quantile: pd.Series) -> float:
    """Spearman correlation of bucket number against mean return.

    +1 means returns rise monotonically with the signal. A strong top-minus-bottom
    spread with a jumbled middle is usually a couple of outliers rather than a signal.
    """
    clean = mean_by_quantile.dropna()
    if len(clean) < 3:
        return float("nan")
    return float(
        pd.Series(clean.index, dtype=float).corr(pd.Series(clean.to_numpy()), method="spearman")
    )


def spread_series(
    signal: pd.DataFrame, fwd: pd.DataFrame, n_quantiles: int = 5, step: int = 1
) -> pd.Series:
    """Top bucket minus bottom bucket — the long-short leg.

    `step` subsamples to non-overlapping periods. An h-day return recorded every day
    overlaps h-1 days with its neighbour, so compounding the daily series models h
    stacked portfolios rather than one and inflates both drawdown and Sharpe. Pass
    `step=horizon` for anything that compounds.
    """
    q = quantile_returns(signal, fwd, n_quantiles)
    spread = (q[n_quantiles] - q[1]).rename("spread")
    return spread.iloc[::step] if step > 1 else spread


def sharpe(returns: pd.Series, periods_per_year: float = TRADING_DAYS) -> float:
    clean = returns.dropna()
    if len(clean) < 3 or clean.std(ddof=1) == 0:
        return float("nan")
    return float(clean.mean() / clean.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    curve = (1.0 + clean).cumprod()
    return float((curve / curve.cummax() - 1.0).min())


# --------------------------------------------------------------------------
# stability and turnover
# --------------------------------------------------------------------------


def rank_autocorrelation(signal: pd.DataFrame, lag: int = 1) -> pd.Series:
    """Correlation of the signal's cross-sectional ranks with their own past.

    Alphalens' turnover proxy. Near 1 means a slow-moving signal that costs little to
    hold; near 0 means the ranking is rebuilt every day and trading costs will eat it.
    """
    ranks = _row_ranks(signal)
    values = _row_corr(ranks[lag:], ranks[:-lag], min_names=2)
    return pd.Series(values, index=signal.index[lag:], name=f"rank_autocorr_{lag}")


def quantile_turnover(
    signal: pd.DataFrame, n_quantiles: int = 5, which: int | None = None, lag: int = 1
) -> pd.Series:
    """Fraction of a bucket's names that were not in it `lag` dates earlier."""
    which = n_quantiles if which is None else which
    buckets = quantile_labels(signal, n_quantiles) == which
    previous = buckets.shift(lag).fillna(False).astype(bool)
    entered = (buckets & ~previous).sum(axis=1)
    total = buckets.sum(axis=1)
    return (entered / total.replace(0, np.nan)).rename(f"turnover_q{which}")


def signal_half_life(signal: pd.DataFrame, max_lag: int = 60) -> float:
    """Lag at which rank autocorrelation first falls below 0.5."""
    for lag in range(1, max_lag + 1):
        value = rank_autocorrelation(signal, lag).mean()
        if not np.isfinite(value):
            return float("nan")
        if value < 0.5:
            return float(lag)
    return float("nan")


# --------------------------------------------------------------------------
# redundancy and multiple testing
# --------------------------------------------------------------------------


def alpha_correlation(a: pd.DataFrame, b: pd.DataFrame, min_names: int = 20) -> float:
    """Average cross-sectional rank correlation between two alphas.

    The pairwise primitive behind Phase 5's population-level redundancy screen: a new
    alpha earns its place only by being different from what the library already holds.
    """
    both = a.notna() & b.notna()
    values = _row_corr(_row_ranks(a.where(both)), _row_ranks(b.where(both)), min_names)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def whole_ranks(signal: pd.DataFrame) -> np.ndarray:
    """Twice the per-date ranks, which ties cannot make fractional, and 0 for a missing value."""
    return (2 * signal.rank(axis=1)).fillna(0).to_numpy(dtype=np.uint16)


def _numbered(sets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The different rows among these packed sets of names, and which of them each row is."""
    numbers: dict[bytes, int] = {}
    rows = np.ascontiguousarray(sets).view(f"V{sets.shape[1]}").ravel().tolist()
    which = np.array([numbers.setdefault(row, len(numbers)) for row in rows])
    return np.frombuffer(b"".join(numbers), dtype=np.uint8).reshape(-1, sets.shape[1]), which


def _unit_ranks(rows: np.ndarray) -> np.ndarray:
    """Rank each row again within itself, centred and scaled to length one. NaN if it is flat.

    The entries are small whole numbers, so counting them ranks them, ties included.
    """
    n, width = len(rows), int(rows.max()) + 1
    cell = rows + width * np.arange(n)[:, None]
    up_to = np.bincount(cell.ravel(), minlength=n * width).reshape(n, width).cumsum(axis=1).ravel()
    dev = up_to[cell] + up_to[cell - 1] - float(rows.shape[1])
    size = np.sqrt((dev**2).sum(axis=1, keepdims=True))
    return np.divide(dev, size, out=np.full_like(dev, np.nan), where=size > 0)


def rank_correlations(
    first: Sequence[np.ndarray], second: Sequence[np.ndarray], min_names: int
) -> np.ndarray:
    """`alpha_correlation` of each signal in `first` with each in `second`, over every date.

    Both hold `whole_ranks`. A pair is ranked on the names that both cover. On one date many
    pairs share that set of names, so each set is ranked once and all its pairs are multiplied
    out together.
    """
    same = first is second
    total = np.zeros((len(first), len(second)))
    dates = np.zeros(total.shape, dtype=int)
    for start in range(0, len(first[0]) if len(first) and len(second) else 0, 64):
        a = np.stack([ranks[start : start + 64] for ranks in first], axis=1).astype(np.int64)
        b = (
            a
            if same
            else np.stack([ranks[start : start + 64] for ranks in second], axis=1).astype(np.int64)
        )
        for x, y in zip(a, b, strict=True):
            sets_x, of_x = _numbered(np.packbits(x > 0, axis=1))
            sets_y, of_y = (sets_x, of_x) if same else _numbered(np.packbits(y > 0, axis=1))
            shared, of_pair = _numbered((sets_x[:, None] & sets_y).reshape(-1, sets_x.shape[1]))
            of_pair = of_pair.reshape(len(sets_x), len(sets_y))
            for number, packed in enumerate(shared):
                names = np.flatnonzero(np.unpackbits(packed))
                if len(names) < min_names:
                    continue
                here = of_pair == number
                rows = np.flatnonzero(here.any(axis=1)[of_x])
                cols = np.flatnonzero(here.any(axis=0)[of_y])
                left = _unit_ranks(x[np.ix_(rows, names)])
                right = left if same else _unit_ranks(y[np.ix_(cols, names)])
                rho = left @ right.T
                usable = here[np.ix_(of_x[rows], of_y[cols])] & np.isfinite(rho)
                total[np.ix_(rows, cols)] += np.where(usable, rho, 0.0)
                dates[np.ix_(rows, cols)] += usable
    return np.divide(total, dates, out=np.full(total.shape, np.nan), where=dates > 0)


def deflated_sharpe_ratio(
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    trial_sr_std: float | None = None,
) -> float:
    """Probability the Sharpe ratio is real, given how many candidates were tried.

    Bailey and Lopez de Prado. Searching thousands of expressions guarantees some will
    look excellent by chance, so the benchmark is not zero but the *expected maximum*
    Sharpe of that many draws from a null.

    Both Sharpe arguments are per-observation, not annualised. `trial_sr_std` is the
    dispersion of Sharpe ratios across the trials; when it is unknown the null
    sampling error of a single Sharpe estimate, 1/sqrt(n_obs - 1), is used. That
    scaling is essential and easy to omit: the order-statistic term below is expressed
    in units of that dispersion, so comparing it against a raw Sharpe rejects
    everything regardless of merit.
    """
    from scipy.stats import norm

    if n_trials < 1 or n_obs < 3 or not np.isfinite(observed_sr):
        return float("nan")

    dispersion = 1.0 / np.sqrt(n_obs - 1) if trial_sr_std is None else float(trial_sr_std)
    if n_trials == 1:
        threshold = 0.0
    else:
        euler = 0.5772156649015329
        order_statistic = (1 - euler) * norm.ppf(1 - 1 / n_trials) + euler * norm.ppf(
            1 - 1 / (n_trials * np.e)
        )
        threshold = dispersion * order_statistic

    denom = 1.0 - skew * observed_sr + (kurtosis - 1.0) / 4.0 * observed_sr**2
    if denom <= 0:
        return float("nan")
    z = (observed_sr - threshold) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(norm.cdf(z))
