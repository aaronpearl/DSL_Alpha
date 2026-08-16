"""Typed random expression generation.

Strongly-typed genetic programming: trees are built so that every node satisfies the
DSL's type rules by construction, rather than generated freely and discarded when they
fail. This is the payoff for adopting the type system in Phase 1 — untyped generation
spends most of its population on trees that cannot even be built.

Generation works bottom-up. A subtree of the required type is produced first, then an
operator is chosen from those that accept it. The alternative, top-down from a target
type, needs an inverted index of which operators can *yield* a type, which the
broadcasting rules make ambiguous: whether `add` returns a panel or a market series
depends on its arguments, not on the operator.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from dsl import FEATURES, OPERATORS, Const, Expr, Feature, Op, Type, TypeError_
from dsl.registry import ANY_BOOL, ReturnRule

#: Windows the search may choose. Spaced roughly geometrically — a week, a fortnight, a
#: month, a quarter, a year — so mutation moves between economically distinct scales
#: rather than between 20 and 21 days.
WINDOWS = (2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 252)
#: Small integers for exponents and winsorising thresholds.
SMALL_PARAMS = (1, 2, 3, 4)
#: Constants worth comparing against; the sign flip matters most.
CONSTANTS = (-1.0, 0.0, 0.5, 1.0, 2.0)

PANEL_FEATURES = tuple(n for n, t in FEATURES.items() if t is Type.PANEL)
MARKET_FEATURES = tuple(n for n, t in FEATURES.items() if t is Type.MARKET)


def random_param(rng: np.random.Generator, name: str) -> int:
    return int(rng.choice(WINDOWS if name == "window" else SMALL_PARAMS))


def random_leaf(rng: np.random.Generator, market_weight: float = 0.12) -> Expr:
    """A feature, occasionally a constant, occasionally the market series."""
    draw = rng.random()
    if draw < 0.08:
        return Const(float(rng.choice(CONSTANTS)))
    if draw < 0.08 + market_weight and MARKET_FEATURES:
        return Feature(str(rng.choice(MARKET_FEATURES)))
    return Feature(str(rng.choice(PANEL_FEATURES)))


#: Compositions common enough to be worth drawing as a single choice, expanded on the
#: spot into the tree they stand for.
#:
#: They are not operators. `ts_volatility(x, w)` *is* `ts_std(ts_returns(x, 1), w)` —
#: adding it to the registry would give one signal two spellings and let the search
#: count each as a discovery, which is precisely what the redundancy rules exist to
#: stop. Expanding at generation time keeps the canonical form and the hash unique
#: while making a three-node idiom cost one draw instead of three lucky ones.
#: Each entry is (height, builder). The height is how many levels the expansion adds,
#: and it is charged against the depth budget — a macro that expanded three levels while
#: costing one would quietly let every tree grow past the limit the search was given.
MACROS: dict[str, tuple[int, Callable[..., Expr]]] = {
    # Realised volatility. The most common pattern in the literature, and one the
    # search reaches only by stumbling on the right nesting.
    "ts_volatility": (
        2,
        lambda child, window: Op("ts_std", (Op("ts_returns", (child,), (1,)),), (window,)),
    ),
    # Volatility-scaled return: the move, in units of how much this name usually moves.
    "ts_sharpe": (
        3,
        lambda child, window: Op(
            "div",
            (
                Op("ts_mean", (Op("ts_returns", (child,), (1,)),), (window,)),
                Op("ts_std", (Op("ts_returns", (child,), (1,)),), (window,)),
            ),
        ),
    ),
}

#: Share of operator draws that instead draw a macro.
MACRO_RATE = 0.08


def random_macro(
    rng: np.random.Generator, max_depth: int, p_leaf: float, attempts: int
) -> Expr | None:
    """Expand a randomly chosen macro, or None if it will not fit or will not type."""
    name = list(MACROS)[int(rng.integers(len(MACROS)))]
    height, build = MACROS[name]
    if max_depth < height:
        return None
    child = random_expr(rng, max_depth - height, p_leaf, attempts)
    try:
        return build(child, random_param(rng, "window"))
    except TypeError_:
        return None


#: Operators whose result is a boolean. A boolean has no *leaf* — nothing in `FEATURES`
#: is one — so the only way to fill a boolean argument slot is to build one of these.
BOOL_PRODUCERS = tuple(
    name
    for name, sig in OPERATORS.items()
    if sig.returns is ReturnRule.BROADCAST_BOOL and sig.arity == 2 and ANY_BOOL not in sig.arg_types
)

#: Connectives that combine conditions. Drawn separately from the comparisons, because a
#: connective's arguments are themselves booleans and so hit the same wall: filling a
#: boolean slot with a blind draw essentially never works.
BOOL_CONNECTIVES_BINARY = ("and", "or", "xor")
BOOL_CONNECTIVES_UNARY = ("not",)

#: Share of conditions that combine two comparisons rather than using one. Kept modest,
#: and deliberately never nested: `search/fitness.py` allows one connective per tree, so
#: a condition built from two of them would be generated only to be rejected.
CONNECTIVE_RATE = 0.25


def random_condition(
    rng: np.random.Generator, max_depth: int, p_leaf: float, attempts: int
) -> Expr | None:
    """Build a boolean subexpression, or None if one will not type here.

    Boolean slots need this because the generator elsewhere draws children blind and
    relies on the type check to reject mismatches. That works when most draws are the
    right shape; it fails completely for booleans, which no leaf produces. Measured
    before this existed: in 8,000 random alphas, `where` appeared 18 times, every
    comparison fewer than 7, and `and`, `or`, `not`, `xor` and `trade_when` — every
    operator needing two boolean arguments — appeared **zero** times.

    Drawing the comparison deliberately rather than hoping for one is the standard
    strongly-typed-GP treatment: fill a slot from the set of operators that can produce
    its type, instead of sampling the whole set and discarding failures.
    """

    # Decide the shape first, so the depth budget can be charged for it. A connective
    # sits above its comparisons, so it costs one level that must come out of theirs.
    use_connective = max_depth >= 3 and rng.random() < CONNECTIVE_RATE
    budget = max_depth - 1 if use_connective else max_depth

    def comparison() -> Expr | None:
        for _ in range(attempts):
            name = BOOL_PRODUCERS[int(rng.integers(len(BOOL_PRODUCERS)))]
            left = random_expr(rng, max(0, budget - 1), p_leaf, attempts)
            right = random_expr(rng, max(0, budget - 1), p_leaf, attempts)
            try:
                return Op(name, (left, right), ())
            except TypeError_:
                continue
        return None

    first = comparison()
    if first is None or not use_connective:
        return first

    # One connective, never two: the fitness cap allows a single one per tree.
    if rng.random() < 0.25:
        try:
            return Op("not", (first,), ())
        except TypeError_:
            return first
    second = comparison()
    if second is None:
        return first
    name = BOOL_CONNECTIVES_BINARY[int(rng.integers(len(BOOL_CONNECTIVES_BINARY)))]
    try:
        return Op(name, (first, second), ())
    except TypeError_:
        return first


def random_expr(
    rng: np.random.Generator,
    max_depth: int = 4,
    p_leaf: float = 0.25,
    attempts: int = 32,
) -> Expr:
    """Build a well-typed tree of at most `max_depth`.

    `p_leaf` stops growth early so the population contains short expressions as well as
    deep ones; without it every individual arrives at maximum depth and the search
    starts from a uniformly over-complex population.
    """
    if max_depth <= 0 or rng.random() < p_leaf:
        return random_leaf(rng)

    names = list(OPERATORS)
    for _ in range(attempts):
        if rng.random() < MACRO_RATE:
            expanded = random_macro(rng, max_depth, p_leaf, attempts)
            if expanded is not None:
                return expanded
        name = names[int(rng.integers(len(names)))]
        sig = OPERATORS[name]

        children = []
        for slot in sig.arg_types:
            # A slot that only accepts booleans is filled deliberately; every other slot
            # is drawn blind, which works because most draws are the right shape.
            if slot == ANY_BOOL:
                # A condition is itself an operator, so it needs a level of its own on
                # top of the one this operator occupies. Without this guard a `where`
                # drawn at the last level produces a tree one deeper than the budget.
                if max_depth < 2:
                    break
                condition = random_condition(rng, max_depth - 1, p_leaf, attempts)
                if condition is None:
                    break
                children.append(condition)
            else:
                children.append(random_expr(rng, max_depth - 1, p_leaf, attempts))
        if len(children) != sig.arity:
            continue

        params = tuple(random_param(rng, p) for p in sig.params)
        try:
            return Op(name, tuple(children), params)
        except TypeError_:
            continue  # wrong shapes are expected while sampling; try another operator
    return random_leaf(rng)


def random_alpha(
    rng: np.random.Generator, max_depth: int = 4, attempts: int = 64, **kwargs: Any
) -> Expr:
    """A tree that is a valid alpha root — it must evaluate to a panel.

    A market-wide series has no cross-section to rank, so it cannot be an alpha however
    well-formed it is.
    """
    for _ in range(attempts):
        expr = random_expr(rng, max_depth, **kwargs)
        if expr.type is Type.PANEL:
            return expr
    return Feature("close")


def initial_population(rng: np.random.Generator, size: int, max_depth: int = 4) -> list[Expr]:
    """A deduplicated starting population spanning a range of depths.

    Depths are ramped so the initial generation carries both simple and elaborate
    candidates — the classic ramped-half-and-half initialisation, which keeps the search
    from starting in one corner of expression space.
    """
    population: list[Expr] = []
    seen: set[str] = set()
    depths = [2 + (i % max(1, max_depth - 1)) for i in range(size * 4)]
    for depth in depths:
        if len(population) >= size:
            break
        expr = random_alpha(rng, max_depth=depth)
        key = expr_key(expr)
        if key not in seen:
            seen.add(key)
            population.append(expr)
    while len(population) < size:  # pragma: no cover - only if dedup starves the pool
        population.append(random_alpha(rng, max_depth=max_depth))
    return population


def expr_key(expr: Expr) -> str:
    from dsl import canonical

    return canonical(expr)
