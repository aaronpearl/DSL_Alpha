"""Operator signatures and the input feature namespace.

Signatures are declarative: this module says what an operator accepts and returns,
never how it computes. Evaluation arrives in Phase 1b, and keeping the two apart is
what lets the alpha library store expressions independently of any evaluator.

The operator set follows Kakushadze, "101 Formulaic Alphas" (arXiv:1601.00991) for
the time-series and elementwise primitives, and the group-operator conventions used
by WorldQuant BRAIN and Microsoft Qlib for the cross-sectional ones. Three rules
govern what is admitted:

1. **Causal only.** Every time-series operator reads `[t-w+1, t]` and nothing later.
2. **Non-redundant.** No operator that is a short composition of others. `adv{d}`
   from the paper is `ts_mean(mul(close, volume), d)`; the paper's `min(x, d)`/`max(x, d)`
   are its own `ts_min`/`ts_max`. Aliases would give one computation two canonical
   forms and two hashes, defeating the population dedup the hash exists for.
3. **Meaningful in a sector-neutral cross-section.** An operator that only makes
   sense for an absolute-return, single-name signal is out.

The primitives written infix in the design docs are named here: ``+ - * /`` are
``add sub mul div``, ``> <`` are ``gt lt``, and the paper's ``delta`` / CLAUDE.md's
``diff`` is ``ts_delta``. Function form keeps the canonical text unambiguous to parse.

Deliberately excluded, with reasons:

- ``indneutralize(x, g)`` — used by 18 of the 101. Sector-neutrality here is a
  property of the *language*: `cs_*` operators group by (date, sector) and the
  evaluator normalises at the root. An explicit neutralise operator would let an
  expression opt into a different grouping, or none, which is exactly the guarantee
  the design exists to make unbreakable.
- ``scale(x, a)`` at the root — rescaling to a fixed L1 norm is portfolio
  construction, and the root normalisation makes it a no-op. `cs_scale` is kept for
  use *inside* an expression, where it is not.
- ``==`` on floats — an equality test on continuous data is a footgun.
- ``exp`` — overflows on any realistic price input.

Note for the GA (Phase 4): monotone unary transforms — `log`, `sqrt`, `tanh`,
`inverse` on positive input — are invisible directly beneath `cs_rank`, since rank
is invariant under them. They earn their place deeper in a tree (`log(volume)` minus
its own moving average is not the same as `volume` minus its moving average), so the
search should avoid generating `cs_rank(log(x))` rather than avoid the operators.

The feature namespace is a **whitelist**, and it is the leakage firewall: forward
returns are owned by the evaluation harness and are deliberately absent here, so no
expression can reference its own prediction target.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .types import ReturnRule, Type

#: Anything that can appear on either side of an elementwise operator.
SERIES_LIKE = frozenset({Type.PANEL, Type.MARKET, Type.SCALAR})
#: Inputs to a time-series operator. Scalars have no time axis to reduce over.
TIME_SERIES = frozenset({Type.PANEL, Type.MARKET})
#: Cross-sectional operators need a cross-section; a market series has none.
PANEL_ONLY = frozenset({Type.PANEL})
ANY_BOOL = frozenset({Type.BOOL_PANEL, Type.BOOL_MARKET})


@dataclass(frozen=True)
class Signature:
    name: str
    arg_types: tuple[frozenset[Type], ...]
    returns: Type | ReturnRule
    params: tuple[str, ...] = ()
    #: Bars of history consumed by a "window" param = its value + `lookback_offset`.
    #: A rolling window of w spans [t-w+1, t] and consumes w-1 prior bars;
    #: `ts_delay(x, w)` consumes w. Params not named "window" never contribute.
    lookback_offset: int = 0
    #: Reject all-scalar argument lists, which fold to a constant and carry no signal.
    require_non_scalar: bool = False
    #: True for filters that are linear in their input, and therefore odd:
    #: `L(-x) == -L(x)`. `search/simplify.py` uses this to hoist negations out of a
    #: filter, which is exact.
    #:
    #: **It does not imply the nested form is redundant**, and using it that way was a
    #: defect. Linearity says a composition of linear filters is linear; it does not say
    #: which linear filter, and generally it is a different one. `ts_mean` of `ts_mean`
    #: is a *triangular* filter — measured against every single window from 2 to 15 on
    #: real panels, the closest was `ts_mean(x, 9)` and it still differed by 3.18.
    #: `ts_delta(ts_delta(x, 1), 1)` is a second difference, off by 27.2. Rejecting these
    #: removed nine distinct, reachable filter shapes from the search space to enforce a
    #: simplification that was not one.
    is_linear: bool = False
    #: True when the nested form provably folds to a single application with combined
    #: parameters — `delay(delay(x, a), b) == delay(x, a + b)`. This is the narrow claim
    #: `is_linear` was wrongly carrying. Only `ts_delay` earns it.
    folds_when_nested: bool = False
    #: True when applying the operator twice is the same as applying it once,
    #: `f(f(x)) == f(x)`. Ranking a rank, or taking the absolute value of an absolute
    #: value, changes nothing — so a self-nested form is only a longer spelling.
    is_idempotent: bool = False
    #: True when the operator undoes itself, `f(f(x)) == x`, **on the whole domain**.
    #: `neg` qualifies. `inverse` does not: under protected division
    #: `inverse(inverse(0.0))` is NaN rather than 0.0, so rejecting the pair changes
    #: semantics rather than preserving them.
    is_involution: bool = False

    @property
    def arity(self) -> int:
        return len(self.arg_types)

    @property
    def rejects_self_nesting(self) -> bool:
        """Whether nesting this operator directly in itself is provably pointless.

        Three different identities, one consequence: the nested form is always
        reachable more simply, so allowing it only multiplies the spellings of one
        signal and the search mistakes each for a discovery.

        Each flag must be an identity that holds on the whole domain, including NaN and
        the protected-division boundary. A rule justified by a near-identity silently
        deletes expressions rather than simplifying them.
        """
        return self.folds_when_nested or self.is_idempotent or self.is_involution


def _sig(
    name: str,
    arg_types: Iterable[frozenset[Type]],
    returns: Type | ReturnRule,
    **kw: Any,
) -> Signature:
    return Signature(name=name, arg_types=tuple(arg_types), returns=returns, **kw)


#: A rolling reducer over w bars consumes w-1 bars of history.
_ROLLING = dict(params=("window",), lookback_offset=-1)
#: A shift/difference over w bars consumes w.
_SHIFTING = dict(params=("window",), lookback_offset=0)

_SIGNATURES = [
    # ---- time series, unary: along dates, per asset -------------------------
    _sig("ts_mean", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    _sig("ts_std", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_rank", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_sum", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    _sig("ts_product", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_min", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_max", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    # Position of the window extremum, in bars ago. Scale-free by construction.
    _sig("ts_argmin", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_argmax", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_median", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_zscore", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_skew", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    _sig("ts_kurt", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    # Linearly-decaying weighted mean; the paper's decay_linear.
    _sig("ts_decay_linear", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    # OLS slope of x against time over the window — a trend measure.
    _sig("ts_slope", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    _sig(
        "ts_delay",
        [TIME_SERIES],
        ReturnRule.SAME_AS_FIRST,
        is_linear=True,
        folds_when_nested=True,
        **_SHIFTING,
    ),
    _sig("ts_returns", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_SHIFTING),
    # x_t - x_{t-w}; the paper's delta, CLAUDE.md's diff.
    _sig("ts_delta", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_SHIFTING),
    # ---- time series, binary -------------------------------------------------
    # corr(panel, market) is well-formed and useful: a stock's rolling beta-ish
    # relationship to VIX is a regime signal.
    _sig("ts_corr", [TIME_SERIES] * 2, ReturnRule.BROADCAST, **_ROLLING),
    _sig("ts_cov", [TIME_SERIES] * 2, ReturnRule.BROADCAST, **_ROLLING),
    # ---- cross section: within (date, sector), panel only --------------------
    _sig("cs_rank", [PANEL_ONLY], Type.PANEL, is_idempotent=True),
    _sig("cs_zscore", [PANEL_ONLY], Type.PANEL, is_idempotent=True),
    _sig("cs_demean", [PANEL_ONLY], Type.PANEL, is_idempotent=True),
    _sig("cs_scale", [PANEL_ONLY], Type.PANEL, is_idempotent=True),
    # Clip to +/- max_std standard deviations within the group.
    _sig("cs_winsorize", [PANEL_ONLY], Type.PANEL, params=("max_std",)),
    # ---- elementwise, unary --------------------------------------------------
    _sig("abs", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_idempotent=True),
    _sig("log", [TIME_SERIES], ReturnRule.SAME_AS_FIRST),
    _sig("sign", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_idempotent=True),
    _sig("sqrt", [TIME_SERIES], ReturnRule.SAME_AS_FIRST),
    _sig("neg", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_involution=True),
    # Not an involution: protected division sends 0 to NaN and NaN does not come back,
    # so `inverse(inverse(0.0))` is NaN rather than 0.0. Measured, not assumed.
    _sig("inverse", [TIME_SERIES], ReturnRule.SAME_AS_FIRST),
    # Soft winsoriser, bounded in (-1, 1).
    _sig("tanh", [TIME_SERIES], ReturnRule.SAME_AS_FIRST),
    # sign(x) * |x|**exponent; the paper's signedpower.
    _sig("signed_power", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, params=("exponent",)),
    # ---- elementwise, binary -------------------------------------------------
    _sig("add", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
    _sig("sub", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
    _sig("mul", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
    _sig("div", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
    # Elementwise, unlike the paper's min/max which are time-series reducers.
    _sig("maximum", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
    _sig("minimum", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
    # ---- comparison ----------------------------------------------------------
    _sig("gt", [SERIES_LIKE] * 2, ReturnRule.BROADCAST_BOOL, require_non_scalar=True),
    _sig("lt", [SERIES_LIKE] * 2, ReturnRule.BROADCAST_BOOL, require_non_scalar=True),
    _sig("ge", [SERIES_LIKE] * 2, ReturnRule.BROADCAST_BOOL, require_non_scalar=True),
    _sig("le", [SERIES_LIKE] * 2, ReturnRule.BROADCAST_BOOL, require_non_scalar=True),
    # ---- logical -------------------------------------------------------------
    _sig("and", [ANY_BOOL] * 2, ReturnRule.BROADCAST_BOOL),
    _sig("or", [ANY_BOOL] * 2, ReturnRule.BROADCAST_BOOL),
    _sig("not", [ANY_BOOL], ReturnRule.SAME_AS_FIRST),
    # ---- selection -----------------------------------------------------------
    # The sole consumer of a boolean. Without it the comparisons would be dead
    # operators; with it they express regime conditioning.
    _sig("where", [ANY_BOOL, SERIES_LIKE, SERIES_LIKE], ReturnRule.BROADCAST),
    # `xor` is not derivable from and/or/not without a five-node expansion, and it is
    # the natural way to say "cheap or trending, but not both" — a regime filter that
    # excludes the overlap rather than double-counting it.
    _sig("xor", [ANY_BOOL] * 2, ReturnRule.BROADCAST_BOOL),
    # Hold the alpha while the trigger holds, flatten when the exit fires, otherwise
    # keep yesterday's value. The only stateful operator: it is a turnover brake, and
    # turnover is a property of the *sequence* of signals, not of any single day.
    _sig("trade_when", [ANY_BOOL, PANEL_ONLY, ANY_BOOL], Type.PANEL),
    # ---- exponential smoothing ----------------------------------------------
    # Infinite-impulse-response filters, so genuinely outside the reach of the rolling
    # windows above rather than a rearrangement of them. All are linear in their input.
    _sig("ts_ewma", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    # Lower-lag smoothers. Present as operators rather than compositions because
    # `ts_ewma(ts_ewma(x, w), w)` is rejected as a self-nested linear filter, which is
    # exactly the term these are built from.
    _sig("ts_dema", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    _sig("ts_tema", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    _sig("ts_hull", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, is_linear=True, **_ROLLING),
    # ---- residualisation and shape ------------------------------------------
    # The part of x a rolling regression on y does not explain. The only way to say
    # "the move not accounted for by this stock's market or volatility sensitivity".
    _sig("ts_resid", [TIME_SERIES, TIME_SERIES], ReturnRule.BROADCAST, **_ROLLING),
    # Distributional irregularity: how unevenly the recent values are spread. Catches
    # "this name is behaving unusually" in a way std and skew both miss.
    _sig("ts_entropy", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
    # Suppress day-to-day changes below a threshold, holding the previous value. A
    # direct turnover reducer, applied to the signal rather than to the trade.
    _sig("hump", [PANEL_ONLY], Type.PANEL, params=("min_move",)),
    # ---- continuous neutralisation ------------------------------------------
    # Project x off a continuous risk vector, within sector. `cs_demean` removes a
    # categorical exposure; this removes a graded one (beta, size, VIX sensitivity),
    # which no combination of the categorical operators can express.
    _sig("vector_neut", [PANEL_ONLY, PANEL_ONLY], Type.PANEL),
]

OPERATORS: dict[str, Signature] = {s.name: s for s in _SIGNATURES}

if len(OPERATORS) != len(_SIGNATURES):  # pragma: no cover - guards a typo at import
    raise RuntimeError("duplicate operator name in registry")

#: Pairs (parent, child) where wrapping one normaliser directly in another buys almost
#: nothing. A z-score of a z-score is a z-score with a slightly different window; a rank
#: of a rank is the same ordering. They are not *exactly* idempotent — the windows
#: differ — which is why they escape `rejects_self_nesting`, and that gap was visible in
#: the search output as expressions like `ts_zscore(ts_zscore(high, 252), 10)`: a node
#: spent to buy a hair of in-sample fitness.
REDUNDANT_NESTS = frozenset(
    {
        ("ts_zscore", "ts_zscore"),
        ("ts_rank", "ts_rank"),
        ("ts_zscore", "ts_rank"),
        ("ts_rank", "ts_zscore"),
    }
)

#: Params that consume history. Others (exponents, thresholds) do not.
WINDOW_PARAM = "window"

#: The leakage firewall. An expression may name only what appears here, so a feature
#: that is not on this list cannot be read no matter what the panels happen to contain.
#: The derived entries are computed in `data/derived.py` from adjusted OHLCV.
FEATURES: dict[str, Type] = {
    # --- raw, as the vendor supplies them -----------------------------------
    "open": Type.PANEL,
    "high": Type.PANEL,
    "low": Type.PANEL,
    "close": Type.PANEL,
    "volume": Type.PANEL,
    # --- derived: price and turnover ----------------------------------------
    "typical_price": Type.PANEL,
    "dollar_volume": Type.PANEL,
    "overnight_ret": Type.PANEL,
    "intraday_ret": Type.PANEL,
    "amihud_illiq": Type.PANEL,
    # --- derived: daily variance estimators ---------------------------------
    # Daily rather than windowed on purpose: the search supplies the window.
    "pk_var": Type.PANEL,
    "gk_var": Type.PANEL,
    "rs_var": Type.PANEL,
    "yz_var": Type.PANEL,
    # --- derived: technical indicators ---------------------------------------
    # Precomputed because most are recursive (Wilder smoothing carries state across
    # time) and re-running that recursion inside a mutating tree is both slow and
    # pointless. The unbounded ones are normalised by price or turnover in
    # `data/indicators.py`, so a cross-sectional rank compares like with like rather
    # than ranking market capitalisation.
    "rsi": Type.PANEL,
    "macd_norm": Type.PANEL,
    "bollinger_pct_b": Type.PANEL,
    "bollinger_width": Type.PANEL,
    "atr_norm": Type.PANEL,
    "stochastic_k": Type.PANEL,
    "cci": Type.PANEL,
    "williams_r": Type.PANEL,
    "adx": Type.PANEL,
    "mfi": Type.PANEL,
    "cmf": Type.PANEL,
    "ultimate_osc": Type.PANEL,
    "aroon_osc": Type.PANEL,
    "donchian_pos": Type.PANEL,
    "obv_norm": Type.PANEL,
    "trix": Type.PANEL,
    # --- market context ------------------------------------------------------
    # Computed in `data/market.py`, and shared with the ensemble's context frame rather
    # than defined twice. The DSL had only `vix` while the ensemble conditioned on four
    # more, so the combiner could see the regime and the search could not.
    "vix": Type.MARKET,
    "dispersion": Type.MARKET,
    "market_return": Type.MARKET,
    "market_vol20": Type.MARKET,
    "breadth": Type.MARKET,
}
