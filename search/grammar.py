"""W2 — a productive typed grammar: sample only what can terminate.

The existing generator draws an operator uniformly from all 57, builds its children
blind, and relies on `Op.__post_init__` to reject the mismatches. That works because most
draws happen to be the right shape — but "most" is doing a lot of work. Measured over
4,000 alphas, the realised operator distribution is nothing like the configured one:
`ts_returns` takes 9.02% of operator nodes against a 1.75% uniform share, `ts_std` 7.00%,
and the four boolean connectives sit below a tenth of uniform. A search whose grammar
frequencies are an accident of retry statistics is not searching the space it thinks it is.

Montana's strongly-typed GP prescribes the alternative: fill a slot from the set of
productions that can *yield* its type, rather than sampling everything and discarding
failures.

The obstacle the old module docstring names is real — an inverted "which operators yield
type T" index is ambiguous under broadcasting, because whether `add` returns a panel or a
market series depends on its arguments. The resolution is to index on *(type, remaining
depth)* and resolve broadcasting by enumeration rather than by rule:

    producible[d]  = types constructible within depth d
    productions[T, d] = productions that can return T given producible[d-1]

Both are fixed points computed once and cached. The enumeration is small — maximum arity
three over five types is 125 combinations per operator, 7,125 in total — so exhaustive
resolution is cheaper than being clever, and it cannot disagree with the type checker
because it calls the same constructor.

This grammar is versioned. Changing production sets or priors changes what the search can
reach, which makes stored results incomparable, so `GRAMMAR_VERSION` travels with them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np

from dsl import FEATURES, OPERATORS, Const, Expr, Feature, Op, Type, TypeError_
from dsl.types import ReturnRule, broadcast

from .simplify import normalise_for_search

#: Bumped when production sets, priors or depth accounting change. Stored results
#: generated under different versions are not comparable searches of the same space.
GRAMMAR_VERSION = 1

PANEL_FEATURES = tuple(sorted(n for n, t in FEATURES.items() if t is Type.PANEL))
MARKET_FEATURES = tuple(sorted(n for n, t in FEATURES.items() if t is Type.MARKET))

#: Leaf types and how to build one. A boolean has no leaf — nothing in `FEATURES` is one —
#: which is exactly why boolean slots could never be filled by blind sampling.
LEAF_TYPES: frozenset[Type] = frozenset({Type.PANEL, Type.MARKET, Type.SCALAR})


def return_type(name: str, arg_types: tuple[Type, ...]) -> Type | None:
    """What `name` returns for these argument types, or None if the call is ill-typed.

    Mirrors `Op.__post_init__`'s resolution deliberately rather than importing it, because
    this must answer the question *without building a node* — the whole point is to avoid
    constructing trees that will be thrown away. The equivalence is pinned by a test that
    checks every operator and type combination against the constructor itself.
    """
    sig = OPERATORS.get(name)
    if sig is None or len(arg_types) != sig.arity:
        return None
    for got, allowed in zip(arg_types, sig.arg_types, strict=True):
        if got not in allowed:
            return None
    if sig.require_non_scalar and all(t is Type.SCALAR for t in arg_types):
        return None
    if sig.returns is ReturnRule.SAME_AS_FIRST:
        return arg_types[0]
    if sig.returns is ReturnRule.BROADCAST:
        return broadcast(arg_types)
    if sig.returns is ReturnRule.BROADCAST_BOOL:
        return broadcast(arg_types, as_bool=True)
    return sig.returns


@cache
def producible(depth: int) -> frozenset[Type]:
    """Types constructible in a tree of at most `depth` levels.

    Depth 0 is the leaves. Each further level adds whatever the operators can make from
    what already exists, which converges quickly — booleans appear at depth 1 and nothing
    new appears after that on the current registry.
    """
    if depth <= 0:
        return LEAF_TYPES
    lower = producible(depth - 1)
    out = set(lower)
    for name, sig in OPERATORS.items():
        slots = [sorted(slot & lower, key=lambda t: t.value) for slot in sig.arg_types]
        if not all(slots):
            continue
        for combo in product(*slots):
            result = return_type(name, combo)
            if result is not None:
                out.add(result)
    return frozenset(out)


@dataclass(frozen=True)
class Production:
    """One legal way to build a node of a given type at a given depth."""

    name: str
    #: Complete argument-type tuples that yield the target type, stored **jointly**.
    #:
    #: Not one type-set per slot. A per-slot union loses the correlation between slots and
    #: is wrong under broadcasting: `add` yields PANEL from `(PANEL, MARKET)` and from
    #: `(MARKET, PANEL)`, so the per-slot unions are both `{PANEL, MARKET}` — and sampling
    #: them independently can draw `(MARKET, MARKET)`, which yields MARKET. Measured: that
    #: bug produced 158 non-panel roots in 4,000 alphas. The joint form cannot.
    combos: tuple[tuple[Type, ...], ...]


@cache
def productions_for(target: Type, depth: int) -> tuple[Production, ...]:
    """Operators that can return `target` within `depth`, with their viable slot types.

    Every stored combination is one the type checker accepts *and* which returns exactly
    `target`, with each slot restricted to what is constructible below. So a draw from
    this table always types and always yields the type that was asked for.
    """
    if depth <= 0:
        return ()
    lower = producible(depth - 1)
    out = []
    for name, sig in OPERATORS.items():
        slots = [sorted(slot & lower, key=lambda t: t.value) for slot in sig.arg_types]
        if not all(slots):
            continue
        combos = tuple(c for c in product(*slots) if return_type(name, c) is target)
        if combos:
            out.append(Production(name, combos))
    return tuple(out)


@cache
def can_produce(target: Type, depth: int) -> bool:
    """Whether `target` is reachable at all within `depth` — leaf or operator."""
    if target in LEAF_TYPES:
        return True
    return bool(productions_for(target, depth))


# --- generation ---------------------------------------------------------------

#: Windows the search may choose, spaced roughly geometrically so a mutation moves between
#: economically distinct scales rather than between 20 and 21 days.
WINDOWS = (2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 252)
SMALL_PARAMS = (1, 2, 3, 4)
CONSTANTS = (-1.0, 0.0, 0.5, 1.0, 2.0)

#: Probability a leaf draw yields a constant rather than a feature, and the share of
#: feature draws taken from the market namespace. Declared here so realised frequency can
#: be measured against something.
CONST_RATE = 0.08
MARKET_RATE = 0.12


def random_param(rng: np.random.Generator, name: str) -> int:
    return int(rng.choice(WINDOWS if name == "window" else SMALL_PARAMS))


def random_leaf(rng: np.random.Generator, allowed: frozenset[Type]) -> Expr | None:
    """A leaf whose type is in `allowed`, or None if no leaf can satisfy it."""
    options: list[Type] = [t for t in (Type.PANEL, Type.MARKET, Type.SCALAR) if t in allowed]
    if not options:
        return None
    # Weighted rather than uniform: constants and market series are useful but should not
    # crowd out the panel features that carry the cross-section.
    weights = np.array(
        [
            1.0 - CONST_RATE - MARKET_RATE
            if t is Type.PANEL
            else MARKET_RATE
            if t is Type.MARKET
            else CONST_RATE
            for t in options
        ]
    )
    chosen = options[int(rng.choice(len(options), p=weights / weights.sum()))]
    if chosen is Type.SCALAR:
        return Const(float(rng.choice(CONSTANTS)))
    pool = PANEL_FEATURES if chosen is Type.PANEL else MARKET_FEATURES
    return Feature(str(rng.choice(pool)))


def random_typed(
    rng: np.random.Generator,
    allowed: frozenset[Type],
    max_depth: int,
    p_leaf: float = 0.25,
) -> Expr | None:
    """An expression whose type is in `allowed`, built within `max_depth`.

    Returns None only when nothing of the required type fits the remaining depth, which
    the caller handles by choosing a different production. It never returns an ill-typed
    tree and never needs a retry loop, because every draw comes from a set that was
    computed to be satisfiable.
    """
    leafable = bool(allowed & LEAF_TYPES)
    if max_depth <= 0:
        return random_leaf(rng, allowed) if leafable else None
    if leafable and rng.random() < p_leaf:
        return random_leaf(rng, allowed)

    # Pool every production that can yield any allowed type at this depth.
    pool: list[tuple[Type, Production]] = [
        (target, prod)
        for target in sorted(allowed, key=lambda t: t.value)
        for prod in productions_for(target, max_depth)
    ]
    if not pool:
        return random_leaf(rng, allowed) if leafable else None

    order = rng.permutation(len(pool))
    for index in order:
        _, prod = pool[int(index)]
        sig = OPERATORS[prod.name]
        # One joint combination, so the argument types are drawn together and the result
        # type is guaranteed rather than hoped for.
        combo = prod.combos[int(rng.integers(len(prod.combos)))]
        children: list[Expr] = []
        for wanted in combo:
            child = random_typed(rng, frozenset({wanted}), max_depth - 1, p_leaf)
            if child is None:
                break
            children.append(child)
        if len(children) != sig.arity:
            continue
        try:
            return Op(prod.name, tuple(children), tuple(random_param(rng, p) for p in sig.params))
        except TypeError_:
            # Reachable: construction rules beyond typing — self-nesting, redundant
            # nests, the commuting-window canonical form — are not encoded in the
            # productivity table. They are policy about what is *worth* building rather
            # than what is well-typed, so the table stays a statement about types and
            # this loop simply tries the next production.
            continue
    return random_leaf(rng, allowed) if leafable else None


def random_alpha(rng: np.random.Generator, max_depth: int = 4, p_leaf: float = 0.25) -> Expr:
    """A tree that is a valid alpha root: it must evaluate to a panel.

    Returned in search-canonical form: commutative arguments in a fixed order, and roots
    the objective cannot distinguish from their own child removed. Normalising here rather
    than rejecting at scoring time is what `dsl/registry.py` actually advises — "the search
    should avoid generating" redundant forms — and a rejection would also have fired on the
    23-of-31 hand-written seeds rooted in `cs_rank`.
    """
    expr = random_typed(rng, frozenset({Type.PANEL}), max_depth, p_leaf)
    return normalise_for_search(expr) if expr is not None else Feature("close")


def initial_population(rng: np.random.Generator, size: int, max_depth: int = 4) -> list[Expr]:
    """A deduplicated starting population spanning a range of depths.

    Ramped half-and-half, as in the retry generator: the first generation should carry
    both simple and elaborate candidates rather than starting in one corner of the space.
    """
    from dsl import canonical

    population: list[Expr] = []
    seen: set[str] = set()
    for i in range(size * 4):
        if len(population) >= size:
            break
        depth = 2 + (i % max(1, max_depth - 1))
        expr = random_alpha(rng, max_depth=depth)
        key = canonical(expr)
        if key not in seen:
            seen.add(key)
            population.append(expr)
    while len(population) < size:  # pragma: no cover - only if dedup starves the pool
        population.append(random_alpha(rng, max_depth=max_depth))
    return population
