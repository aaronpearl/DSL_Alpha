"""Checking our prices against somebody else's.

`outlier_mask` catches a bad print only when it *reverses* the next day, which is the
right rule for keeping genuine crash and takeover days in the panel — and it means a
sustained error passes silently. A price that is simply wrong from a given date onward,
a mis-applied split, a stale series that never recovers: none of those reverse.

Rank IC lives in the tails, so a handful of bad prints can dominate it. A second source
is the only way to notice.

Stooq is used because it is free, needs no key, and is independent of Tiingo. The check
is a sample rather than the whole universe: the point is to detect a *systematic*
problem — an adjustment convention that disagrees, a survivorship artefact — and fifty
tickers answer that as well as five hundred.

Network-dependent, so it is a command rather than a test.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

STOOQ_URL = "https://stooq.com/q/d/l/?s={symbol}.us&i=d"

#: Relative disagreement above which a date is called a mismatch. Loose enough to absorb
#: differing adjustment conventions on dividend dates, tight enough to catch a real error.
TOLERANCE = 0.02
#: Share of overlapping dates that may disagree before a ticker is reported.
MAX_MISMATCH_RATE = 0.05
#: A single return disagreement this large is a finding on its own. A mis-applied split
#: or a re-based series shows up as *one* enormous mismatch on the day it happens and
#: agreement everywhere else, so a rate threshold alone would never see it.
MAX_SINGLE_GAP = 0.10


@dataclass
class CrossCheck:
    ticker: str
    overlapping: int = 0
    mismatches: int = 0
    max_gap: float = float("nan")
    error: str = ""

    @property
    def rate(self) -> float:
        return self.mismatches / self.overlapping if self.overlapping else float("nan")

    @property
    def suspect(self) -> bool:
        """Either persistent low-level disagreement, or one large one.

        Both matter and they look nothing alike: a wrong adjustment convention disagrees
        a little on many days, while a mis-applied split disagrees enormously on exactly
        one and agrees perfectly on either side of it.
        """
        if not self.overlapping:
            return False
        return self.rate > MAX_MISMATCH_RATE or (
            np.isfinite(self.max_gap) and self.max_gap > MAX_SINGLE_GAP
        )


def fetch_stooq(symbol: str, session: requests.Session | None = None) -> pd.Series | None:
    """Daily closes from Stooq, or None if the symbol is unavailable."""
    session = session or requests.Session()
    try:
        response = session.get(STOOQ_URL.format(symbol=symbol.lower()), timeout=30)
    except requests.RequestException:
        return None
    if response.status_code != 200 or "Date" not in response.text[:200]:
        return None
    frame = pd.read_csv(io.StringIO(response.text))
    if "Close" not in frame or frame.empty:
        return None
    return pd.Series(
        frame["Close"].to_numpy(dtype=float),
        index=pd.to_datetime(frame["Date"]),
        name=symbol,
    ).sort_index()


def compare(ours: pd.Series, theirs: pd.Series, tolerance: float = TOLERANCE) -> CrossCheck:
    """Compare two close series on their overlapping dates.

    Both are compared as *returns*, not levels. Adjustment conventions differ — Stooq and
    Tiingo do not have to agree on how far back a split is applied — but a return series
    is invariant to that, so a disagreement in returns is a real disagreement.
    """
    check = CrossCheck(ticker=str(ours.name))
    joined = pd.concat([ours.rename("ours"), theirs.rename("theirs")], axis=1).dropna()
    if len(joined) < 60:
        check.error = "too little overlap"
        return check

    a = joined["ours"].pct_change().dropna()
    b = joined["theirs"].pct_change().dropna()
    gap = (a - b).abs()
    check.overlapping = len(gap)
    check.mismatches = int((gap > tolerance).sum())
    check.max_gap = float(gap.max())
    return check


def cross_check(
    closes: pd.DataFrame, tickers: list[str], session: requests.Session | None = None
) -> pd.DataFrame:
    """Compare a sample of our closes against Stooq's."""
    session = session or requests.Session()
    rows = []
    for ticker in tickers:
        theirs = fetch_stooq(ticker, session)
        if theirs is None:
            rows.append(CrossCheck(ticker=ticker, error="unavailable"))
            continue
        rows.append(compare(closes[ticker].dropna(), theirs))
    return pd.DataFrame([vars(r) | {"rate": r.rate, "suspect": r.suspect} for r in rows])


def sample_tickers(closes: pd.DataFrame, n: int = 50, seed: int = 0) -> list[str]:
    """A random sample of names with enough history to compare."""
    usable = [c for c in closes.columns if closes[c].notna().sum() > 500]
    rng = np.random.default_rng(seed)
    return list(rng.choice(usable, size=min(n, len(usable)), replace=False))
