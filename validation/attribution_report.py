"""Which shared structure drives redundancy in the library.

`skeleton_diversity` says *how much* the population repeats itself. It does not say what
it repeats — and the `ts_slope` monoculture was found twice by reading a table by eye,
which is twice more than should be necessary.

This attributes pairwise correlation to shared structure: when two alphas correlate above
a threshold, which operators, features and window values do they have in common? The
answer is a report rather than a number, because the useful output is "eleven of the top
twenty share `ts_slope` at a 60-day window", not a scalar.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from backtesting.metrics import alpha_correlation

#: Above this, two alphas are treated as expressing the same idea for attribution.
REDUNDANT_ABOVE = 0.7

_TOKEN = re.compile(r"[a-z_][a-z_0-9]*|\d+")


def tokens(expression: str) -> set[str]:
    """Operators, features and window values appearing in an expression."""
    return set(_TOKEN.findall(expression))


def redundancy_attribution(
    signals: dict[str, pd.DataFrame], threshold: float = REDUNDANT_ABOVE
) -> pd.DataFrame:
    """What the correlated pairs have in common, ranked by how often it recurs.

    Reads the shared tokens of every pair above `threshold`. A token appearing in most
    redundant pairs and few others is the thing the population has converged on.
    """
    names = list(signals)
    shared: Counter[str] = Counter()
    everywhere: Counter[str] = Counter()
    pairs = 0

    for name in names:
        for token in tokens(name):
            everywhere[token] += 1

    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            value = alpha_correlation(signals[a], signals[b])
            if not np.isfinite(value) or abs(value) < threshold:
                continue
            pairs += 1
            for token in tokens(a) & tokens(b):
                shared[token] += 1

    if not pairs:
        return pd.DataFrame(columns=["token", "in_redundant_pairs", "share", "in_population"])

    rows = [
        {
            "token": token,
            "in_redundant_pairs": count,
            "share": count / pairs,
            "in_population": everywhere[token],
        }
        for token, count in shared.most_common(20)
    ]
    return pd.DataFrame(rows)


def summarise(attribution: pd.DataFrame, pairs_checked: int = 0) -> str:
    """One paragraph a person can read without opening a notebook."""
    if attribution.empty:
        return "no pair above the redundancy threshold — nothing to attribute"
    top = attribution.head(5)
    parts = [f"{r.token} in {r.share:.0%} of redundant pairs" for r in top.itertuples()]
    return "redundancy driven by: " + ", ".join(parts)
