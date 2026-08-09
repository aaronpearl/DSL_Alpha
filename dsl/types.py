"""The DSL's type system.

Types exist to make ill-formed alphas unconstructable rather than merely wrong at
evaluation time. Two payoffs: the genetic algorithm (Phase 4) can generate only
well-typed trees instead of discarding most of its population, and expressions that
are degenerate by construction — ranking a market-wide series across the
cross-section, say — cannot be written at all.

Shape is part of the type. A `PANEL` value has one number per (date, asset); a
`MARKET` value has one number per date, broadcast across assets; a `SCALAR` is a
literal. Booleans carry their shape too, so that `close > 0` and `vix > 20` are
both expressible and `where` knows what shape it produces.
"""

from __future__ import annotations

from enum import Enum


class Type(Enum):
    PANEL = "panel"
    MARKET = "market"
    BOOL_PANEL = "bool_panel"
    BOOL_MARKET = "bool_market"
    SCALAR = "scalar"

    @property
    def is_panel_shaped(self) -> bool:
        return self in (Type.PANEL, Type.BOOL_PANEL)

    @property
    def is_market_shaped(self) -> bool:
        return self in (Type.MARKET, Type.BOOL_MARKET)

    @property
    def is_bool(self) -> bool:
        return self in (Type.BOOL_PANEL, Type.BOOL_MARKET)

    def __str__(self) -> str:
        return self.value


class ReturnRule(Enum):
    """How an operator's return type depends on its arguments."""

    SAME_AS_FIRST = "same_as_first"
    #: PANEL if any argument is panel-shaped, else MARKET if any is market-shaped.
    BROADCAST = "broadcast"
    #: As BROADCAST, but yielding the boolean counterpart.
    BROADCAST_BOOL = "broadcast_bool"


def broadcast(arg_types: tuple[Type, ...], *, as_bool: bool = False) -> Type:
    """Resolve the shape produced by combining `arg_types` elementwise."""
    if any(t.is_panel_shaped for t in arg_types):
        return Type.BOOL_PANEL if as_bool else Type.PANEL
    if any(t.is_market_shaped for t in arg_types):
        return Type.BOOL_MARKET if as_bool else Type.MARKET
    return Type.BOOL_PANEL if as_bool else Type.SCALAR
