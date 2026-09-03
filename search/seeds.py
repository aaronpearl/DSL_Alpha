"""Expressions worth starting from.

The seeding path existed and seeded only from what the search found last time, which is
the feedback loop `--random-fraction` was added to break: the seeds are whatever won the
previous cycle, so the next cycle starts inside the same family and confirms it.

These are hand-written and economically motivated — the cheap, interpretable half of
LLM-assisted generation. Blind search is not asked to rediscover four decades of
published cross-sectional literature; it is asked to refine and recombine it. With
thirty features available a good deal more of that literature is expressible than was
before.

Every entry names what it is trying to capture. An expression nobody can explain is a
liability in a seed set, because it will be recombined into descendants nobody can
explain either.

**On the overlap with `validation/reference.py`.** Six of these are also the reference
alphas the measurement gate scores. That module is authoritative for their *expected
signs*; this one is authoritative for what the search starts from. They are separate
because they answer different questions — "does the harness work" and "where should the
search begin" — and a test asserts the reference expressions all appear here, so the two
cannot drift apart silently.
"""

from __future__ import annotations

from dsl import Expr, parse

#: Each entry is (expression, what it is trying to capture).
SEED_EXPRESSIONS: tuple[tuple[str, str], ...] = (
    # --- the published effects the gate also scores -------------------------
    ("cs_rank(ts_returns(ts_delay(close, 21), 231))", "12-1 momentum, reversal month skipped"),
    ("cs_rank(ts_returns(close, 21))", "one-month reversal"),
    ("cs_rank(ts_returns(close, 5))", "one-week reversal"),
    ("cs_rank(ts_mean(yz_var, 60))", "low volatility"),
    ("cs_rank(log(ts_mean(amihud_illiq, 60)))", "Amihud illiquidity"),
    ("cs_rank(div(dollar_volume, ts_mean(dollar_volume, 60)))", "volume shock"),
    # --- risk-adjusted and scaled versions of the same ideas ----------------
    (
        "cs_rank(div(ts_returns(close, 21), sqrt(ts_mean(yz_var, 21))))",
        "reversal scaled by its own volatility — a move is only large relative to normal",
    ),
    (
        "cs_rank(div(ts_returns(ts_delay(close, 21), 231), sqrt(ts_mean(yz_var, 120))))",
        "risk-adjusted momentum, the Sharpe-style form",
    ),
    (
        "cs_rank(ts_slope(ts_rank(close, 60), 120))",
        "trend in relative position rather than in price",
    ),
    # --- the overnight/intraday split ---------------------------------------
    (
        "cs_rank(ts_mean(overnight_ret, 21))",
        "overnight drift — a distinct and separately documented component",
    ),
    (
        "cs_rank(sub(ts_mean(intraday_ret, 21), ts_mean(overnight_ret, 21)))",
        "the gap between session and overnight returns",
    ),
    # --- volume and flow ------------------------------------------------------
    (
        "cs_rank(ts_corr(ts_returns(close, 1), dollar_volume, 20))",
        "return-volume co-movement: is the move being paid for?",
    ),
    ("cs_rank(ts_mean(cmf, 20))", "Chaikin money flow, accumulation versus distribution"),
    ("cs_rank(ts_delta(obv_norm, 20))", "change in on-balance volume, turnover-scaled"),
    (
        "cs_rank(div(ts_mean(dollar_volume, 5), ts_mean(dollar_volume, 120)))",
        "short-horizon liquidity surge against its own baseline",
    ),
    # --- range and shape ------------------------------------------------------
    ("cs_rank(ts_mean(donchian_pos, 20))", "position within the recent range"),
    ("cs_rank(ts_mean(bollinger_pct_b, 20))", "position within the volatility bands"),
    (
        "cs_rank(div(sub(close, low), sub(high, low)))",
        "where the close sits inside the day's bar",
    ),
    ("cs_rank(neg(ts_mean(rsi, 14)))", "oversold, the bounded reversal proxy"),
    ("cs_rank(ts_mean(adx, 20))", "trend strength regardless of direction"),
    # --- volatility structure -------------------------------------------------
    (
        "cs_rank(div(ts_mean(yz_var, 20), ts_mean(yz_var, 120)))",
        "volatility term structure: is this name unusually calm or unusually jumpy?",
    ),
    (
        "cs_rank(sub(ts_mean(pk_var, 20), ts_mean(rs_var, 20)))",
        "range against drift-free range — the part of the range that is trend",
    ),
    # --- regime conditioning, now that the conditional operators are reachable
    (
        "where(gt(vix, 25.0), cs_rank(ts_returns(close, 5)), cs_rank(ts_returns(close, 21)))",
        "reversal horizon conditioned on the volatility regime",
    ),
    (
        "cs_rank(ts_resid(ts_returns(close, 21), vix, 120))",
        "the part of a move a rolling regression on VIX does not explain",
    ),
    # --- continuous neutralisation --------------------------------------------
    (
        "vector_neut(cs_rank(ts_returns(close, 21)), cs_rank(ts_mean(yz_var, 60)))",
        "reversal with its volatility exposure projected out",
    ),
    (
        "vector_neut(cs_rank(ts_returns(ts_delay(close, 21), 231)), cs_rank(dollar_volume))",
        "momentum with its size exposure projected out",
    ),
)


def seed_expressions() -> list[Expr]:
    """Parse the catalogue. A seed that will not build is a defect in the catalogue.

    Returned in search-canonical form. The catalogue is written the way a person would
    write it — 23 of these 31 are rooted in `cs_rank`, which reads naturally and is what a
    quant would type — but the objective cannot distinguish `cs_rank(x)` from `x`, so
    seeding both forms would spend the population on one idea twice. The text stays
    readable; what enters the search is normalised.
    """
    from .simplify import normalise_for_search

    return [normalise_for_search(parse(text)) for text, _ in SEED_EXPRESSIONS]
