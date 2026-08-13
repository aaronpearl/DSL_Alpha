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

import numpy as np

from dsl import FEATURES, OPERATORS, Const, Expr, Feature, Op, Type, TypeError_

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
        children = tuple(
            random_expr(rng, max_depth - 1, p_leaf, attempts) for _ in range(sig.arity)
        )
        params = tuple(random_param(rng, p) for p in sig.params)
        try:
            return Op(name, children, params)
        except TypeError_:
            continue  # wrong shapes are expected while sampling; try another operator
    return random_leaf(rng)


def random_alpha(
    rng: np.random.Generator, max_depth: int = 4, attempts: int = 64, **kwargs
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
