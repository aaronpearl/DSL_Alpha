"""Operator signatures and the input feature namespace.

Signatures are declarative: this module says what an operator accepts and returns,
never how it computes. Evaluation arrives in Phase 1b, and keeping the two apart is
what lets the alpha library store expressions independently of any evaluator.

The feature namespace is a **whitelist**, and it is the leakage firewall: forward
returns are owned by the evaluation harness and are deliberately absent here, so no
expression can reference its own prediction target.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import ReturnRule, Type

#: Anything that can appear on either side of an elementwise operator.
SERIES_LIKE = frozenset({Type.PANEL, Type.MARKET, Type.SCALAR})
#: Inputs to a rolling time-series operator. Scalars have no time axis to reduce over.
TIME_SERIES = frozenset({Type.PANEL, Type.MARKET})
ANY_BOOL = frozenset({Type.BOOL_PANEL, Type.BOOL_MARKET})


@dataclass(frozen=True)
class Signature:
    name: str
    arg_types: tuple[frozenset[Type], ...]
    returns: Type | ReturnRule
    params: tuple[str, ...] = ()
    #: Bars of history consumed = param value + `lookback_offset`. A rolling window of
    #: w spans [t-w+1, t] and so consumes w-1 prior bars; `delay(x, w)` consumes w.
    lookback_offset: int = 0
    #: Reject all-scalar argument lists, which fold to a constant and carry no signal.
    require_non_scalar: bool = False

    @property
    def arity(self) -> int:
        return len(self.arg_types)


def _sig(name: str, arg_types, returns, **kw) -> Signature:
    return Signature(name=name, arg_types=tuple(arg_types), returns=returns, **kw)


_ROLLING = dict(params=("window",), lookback_offset=-1)
_SHIFTING = dict(params=("window",), lookback_offset=0)

OPERATORS: dict[str, Signature] = {
    s.name: s
    for s in [
        # --- time series: along dates, per asset -------------------------------
        _sig("sma", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
        _sig("std", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
        _sig("ts_rank", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_ROLLING),
        _sig("delay", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_SHIFTING),
        _sig("returns", [TIME_SERIES], ReturnRule.SAME_AS_FIRST, **_SHIFTING),
        # --- cross section: within (date, sector) ------------------------------
        # PANEL only. Ranking a market-wide series across the cross-section is
        # degenerate (every asset shares the value), so cs_rank(vix) cannot be built.
        _sig("cs_rank", [frozenset({Type.PANEL})], Type.PANEL),
        # --- elementwise arithmetic --------------------------------------------
        _sig("add", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
        _sig("sub", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
        _sig("mul", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
        _sig("div", [SERIES_LIKE] * 2, ReturnRule.BROADCAST, require_non_scalar=True),
        # --- comparison ---------------------------------------------------------
        _sig("gt", [SERIES_LIKE] * 2, ReturnRule.BROADCAST_BOOL, require_non_scalar=True),
        _sig("lt", [SERIES_LIKE] * 2, ReturnRule.BROADCAST_BOOL, require_non_scalar=True),
        # --- selection ----------------------------------------------------------
        # The sole consumer of a boolean. Without it `gt`/`lt` would be dead
        # operators; with it they express regime conditioning.
        _sig("where", [ANY_BOOL, SERIES_LIKE, SERIES_LIKE], ReturnRule.BROADCAST),
    ]
}

#: Canonical names for operators written infix in the design docs.
INFIX_NAMES = {"+": "add", "-": "sub", "*": "mul", "/": "div", ">": "gt", "<": "lt"}

FEATURES: dict[str, Type] = {
    "open": Type.PANEL,
    "high": Type.PANEL,
    "low": Type.PANEL,
    "close": Type.PANEL,
    "volume": Type.PANEL,
    "vix": Type.MARKET,
}
