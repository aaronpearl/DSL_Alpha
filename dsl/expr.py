"""Expression trees: representation, type checking, canonical form, identity.

Nodes are immutable and carry no behaviour. Evaluation lives elsewhere (Phase 1b),
which is what lets the genetic algorithm perform structural surgery on trees and lets
the alpha library persist them without dragging an evaluator along.

Every expression is type-checked at construction, so an ill-typed tree cannot exist.
Window sizes are `params` rather than children: that keeps `ts_mean(close, close)`
unconstructable, separates window mutation from structural mutation in the GA, and
makes a tree's maximum lookback statically computable for warm-up trimming.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .registry import FEATURES, OPERATORS, REDUNDANT_NESTS, WINDOW_PARAM, Signature
from .types import ReturnRule, Type, broadcast


class TypeError_(Exception):
    """An expression violates the DSL's typing or arity rules."""


@dataclass(frozen=True)
class Const:
    value: float

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int | float):
            raise TypeError_(f"Const takes a real number, got {self.value!r}")
        object.__setattr__(self, "value", float(self.value))

    @property
    def type(self) -> Type:
        return Type.SCALAR


@dataclass(frozen=True)
class Feature:
    name: str

    def __post_init__(self) -> None:
        if self.name not in FEATURES:
            raise TypeError_(
                f"unknown feature {self.name!r}; known features: {sorted(FEATURES)}. "
                "Forward returns are deliberately absent — they belong to the "
                "evaluation harness, not the DSL."
            )

    @property
    def type(self) -> Type:
        return FEATURES[self.name]


@dataclass(frozen=True)
class Op:
    name: str
    children: tuple[Expr, ...]
    params: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        sig = OPERATORS.get(self.name)
        if sig is None:
            raise TypeError_(f"unknown operator {self.name!r}; known: {sorted(OPERATORS)}")
        if len(self.children) != sig.arity:
            raise TypeError_(f"{self.name} takes {sig.arity} argument(s), got {len(self.children)}")
        if len(self.params) != len(sig.params):
            raise TypeError_(
                f"{self.name} takes params {sig.params}, got {len(self.params)} value(s)"
            )
        for pname, pvalue in zip(sig.params, self.params, strict=True):
            if isinstance(pvalue, bool) or not isinstance(pvalue, int):
                raise TypeError_(f"{self.name}: {pname} must be an int, got {pvalue!r}")
            if pvalue < 1:
                raise TypeError_(f"{self.name}: {pname} must be >= 1, got {pvalue}")

        arg_types = tuple(c.type for c in self.children)
        for i, (got, allowed) in enumerate(zip(arg_types, sig.arg_types, strict=True)):
            if got not in allowed:
                names = ", ".join(sorted(str(t) for t in allowed))
                raise TypeError_(f"{self.name} argument {i} must be one of ({names}), got {got}")
        if sig.require_non_scalar and all(t == Type.SCALAR for t in arg_types):
            raise TypeError_(
                f"{self.name} needs at least one non-scalar argument; "
                "an all-scalar expression folds to a constant and carries no signal"
            )
        nested = [
            child for child in self.children if isinstance(child, Op) and child.name == self.name
        ]
        if sig.rejects_self_nesting and nested:
            raise TypeError_(f"{self.name} {_SELF_NEST_REASON[_nesting_class(sig)]}")
        if sig.is_linear and nested:
            # Linear filters *commute*: ts_mean(ts_mean(x, 2), 10) and
            # ts_mean(ts_mean(x, 10), 2) are the same signal — measured equal to 1e-13 —
            # under two canonical strings, and the search counts each as a discovery.
            #
            # That is a spelling problem, and banning the form was the wrong remedy: it
            # deleted a filter shape rather than a duplicate name. A composition of two
            # moving averages is *triangular*, and no single window reproduces it — the
            # closest to ts_mean(ts_mean(x, 5), 5) over windows 2..15 was ts_mean(x, 9),
            # still off by 3.18. So the nested form stays reachable and only one
            # ordering of the windows is admitted.
            outer = _window_of(sig, self.params)
            for child in nested:
                inner = _window_of(OPERATORS[child.name], child.params)
                if outer is not None and inner is not None and outer < inner:
                    raise TypeError_(
                        f"{self.name} is linear, so nesting it in itself commutes: "
                        f"windows ({inner}, {outer}) is the same signal as "
                        f"({outer}, {inner}). Write the wider window on the outside so "
                        "one signal has one spelling"
                    )

        # Named apart from the `child` bound above, which the comprehension narrowed to
        # `Op`. Reusing the name here rebinds it to the wider `Expr`, so the two loops
        # disagreed about what a child is and the checker could not follow either.
        for argument in self.children:
            if isinstance(argument, Op) and (self.name, argument.name) in REDUNDANT_NESTS:
                raise TypeError_(
                    f"{self.name} of {argument.name} re-normalises an already normalised "
                    "series: the result is the inner form under a slightly different "
                    "window, which costs a node and buys only in-sample fit"
                )

        if sig.returns is ReturnRule.SAME_AS_FIRST:
            rtype = arg_types[0]
        elif sig.returns is ReturnRule.BROADCAST:
            rtype = broadcast(arg_types)
        elif sig.returns is ReturnRule.BROADCAST_BOOL:
            rtype = broadcast(arg_types, as_bool=True)
        else:
            rtype = sig.returns
        object.__setattr__(self, "_type", rtype)

    @property
    def type(self) -> Type:
        return self._type  # type: ignore[attr-defined]


#: Why a given operator gains nothing from being nested in itself. Kept separate from
#: the check so each identity is stated once, in the terms that make it obvious.
_SELF_NEST_REASON = {
    "folding": (
        "folds when nested — delay(delay(x, a), b) equals delay(x, a + b) — so the "
        "nested form is the same signal written with an extra node"
    ),
    "idempotent": (
        "is idempotent — f(f(x)) equals f(x) — so nesting it in itself computes exactly "
        "what the single application already computed"
    ),
    "involution": (
        "undoes itself — f(f(x)) equals x — so the nested pair is a two-node way of "
        "writing its own input"
    ),
}


def _window_of(sig: Signature, params: tuple[Any, ...]) -> int | None:
    """The operator's window parameter, or None when it has none."""
    for name, value in zip(sig.params, params, strict=False):
        if name == WINDOW_PARAM:
            return int(value)
    return None


def _nesting_class(sig: Signature) -> str:
    if sig.folds_when_nested:
        return "folding"
    return "idempotent" if sig.is_idempotent else "involution"


Expr = Const | Feature | Op


def _render_number(v: float) -> str:
    """Canonical numeric text. Integral values lose the redundant '.0'."""
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(v)


def canonical(expr: Expr) -> str:
    """Deterministic textual form. Round-trips through `parse` and backs the hash."""
    if isinstance(expr, Const):
        return _render_number(expr.value)
    if isinstance(expr, Feature):
        return expr.name
    args = [canonical(c) for c in expr.children] + [str(p) for p in expr.params]
    return f"{expr.name}({', '.join(args)})"


def expr_hash(expr: Expr) -> str:
    """Stable identity for deduplication and as the alpha library's key.

    Derived from the canonical form, so two structurally identical trees built by
    different means share a hash. It does not detect *semantic* equivalence:
    `add(a, b)` and `add(b, a)` hash differently.
    """
    return hashlib.sha256(canonical(expr).encode()).hexdigest()


def max_lookback(expr: Expr) -> int:
    """Bars of history the expression consumes before it can produce a value.

    Used to trim the warm-up region, where operators would otherwise emit values
    computed from partial windows.
    """
    if isinstance(expr, Const | Feature):
        return 0
    sig = OPERATORS[expr.name]
    # Only window params consume history. An exponent or a winsorising threshold
    # is a number, not a span of days.
    own = sum(
        value + sig.lookback_offset
        for name, value in zip(sig.params, expr.params, strict=True)
        if name == WINDOW_PARAM
    )
    return own + max((max_lookback(c) for c in expr.children), default=0)


def walk(expr: Expr) -> Iterator[Expr]:
    """Yield every node, parents before children."""
    yield expr
    if isinstance(expr, Op):
        for child in expr.children:
            yield from walk(child)


def size(expr: Expr) -> int:
    """Node count — the complexity measure the GA penalises."""
    return sum(1 for _ in walk(expr))
