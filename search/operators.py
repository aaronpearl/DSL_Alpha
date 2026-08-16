"""Crossover and mutation over typed expression trees.

Every operator is closed over the type system: a swap or replacement is attempted, the
result is type-checked by `Op`'s constructor, and rejected candidates are simply
retried. Nothing downstream ever sees a malformed tree.

Trees are immutable, so nothing is edited in place — a modified tree is rebuilt along
the path to the changed node. That keeps parents intact for reuse in the same
generation and makes the whole search reproducible from a seed.
"""

from __future__ import annotations

import numpy as np

from dsl import Const, Expr, Feature, Op, Type, TypeError_

from .generate import random_expr, random_leaf, random_param


def nodes(expr: Expr) -> list[Expr]:
    """Every subtree, parents before children."""
    found = [expr]
    if isinstance(expr, Op):
        for child in expr.children:
            found.extend(nodes(child))
    return found


def replace_at(expr: Expr, target_index: int, replacement: Expr) -> Expr:
    """Rebuild `expr` with the subtree at `target_index` (pre-order) swapped out."""

    counter = 0

    def walk(node: Expr) -> Expr:
        nonlocal counter
        here = counter
        counter += 1
        if here == target_index:
            return replacement
        if isinstance(node, Op):
            return Op(node.name, tuple(walk(c) for c in node.children), node.params)
        return node

    return walk(expr)


def crossover(a: Expr, b: Expr, rng: np.random.Generator, attempts: int = 24) -> Expr:
    """Graft a random subtree of `b` into a random position in `a`.

    Only type-compatible grafts survive, so the pair must agree on the shape at the
    splice point. Retrying is cheaper than computing the compatible positions up front,
    because the type check is a constructor call.
    """
    a_nodes, b_nodes = nodes(a), nodes(b)
    for _ in range(attempts):
        i = int(rng.integers(len(a_nodes)))
        donor = b_nodes[int(rng.integers(len(b_nodes)))]
        if a_nodes[i].type is not donor.type:
            continue
        try:
            child = replace_at(a, i, donor)
        except TypeError_:
            continue
        if child.type is Type.PANEL:
            return child
    return a


def mutate_subtree(
    expr: Expr, rng: np.random.Generator, max_depth: int = 3, attempts: int = 24
) -> Expr:
    """Replace a random subtree with a freshly generated one of the same type."""
    candidates = nodes(expr)
    for _ in range(attempts):
        i = int(rng.integers(len(candidates)))
        wanted = candidates[i].type
        replacement = random_expr(rng, max_depth=int(rng.integers(0, max_depth + 1)))
        if replacement.type is not wanted:
            continue
        try:
            child = replace_at(expr, i, replacement)
        except TypeError_:
            continue
        if child.type is Type.PANEL:
            return child
    return expr


def mutate_window(expr: Expr, rng: np.random.Generator, attempts: int = 24) -> Expr:
    """Change one operator's window or parameter, leaving the structure alone.

    Separating this from structural mutation is why windows are params rather than
    children: it lets the search tune a horizon on a promising shape without destroying
    the shape, which structural mutation almost always does.
    """
    candidates = [i for i, n in enumerate(nodes(expr)) if isinstance(n, Op) and n.params]
    if not candidates:
        return expr
    all_nodes = nodes(expr)
    for _ in range(attempts):
        i = candidates[int(rng.integers(len(candidates)))]
        node = all_nodes[i]
        assert isinstance(node, Op)
        from dsl import OPERATORS

        sig = OPERATORS[node.name]
        slot = int(rng.integers(len(node.params)))
        params = list(node.params)
        params[slot] = random_param(rng, sig.params[slot])
        if tuple(params) == node.params:
            continue
        try:
            child = replace_at(expr, i, Op(node.name, node.children, tuple(params)))
        except TypeError_:
            continue
        if child.type is Type.PANEL:
            return child
    return expr


def mutate_leaf(expr: Expr, rng: np.random.Generator, attempts: int = 24) -> Expr:
    """Swap one input feature or constant for another of the same type."""
    all_nodes = nodes(expr)
    candidates = [i for i, n in enumerate(all_nodes) if isinstance(n, Const | Feature)]
    if not candidates:
        return expr
    for _ in range(attempts):
        i = candidates[int(rng.integers(len(candidates)))]
        replacement = random_leaf(rng)
        if replacement.type is not all_nodes[i].type:
            continue
        try:
            child = replace_at(expr, i, replacement)
        except TypeError_:
            continue
        if child.type is Type.PANEL:
            return child
    return expr


def mutate_hoist(expr: Expr, rng: np.random.Generator) -> Expr:
    """Promote a randomly chosen panel-typed subtree to the root.

    The search could bury a good sub-expression deep inside a mediocre tree and had no
    way to get it out again: subtree mutation replaces a branch, window and leaf
    mutation tweak in place, and crossover moves material *between* trees. Nothing
    extracted a working part from its unhelpful surroundings.

    It is also a parsimony pressure that costs nothing — every hoist strictly shrinks
    the tree.
    """
    candidates = [n for n in nodes(expr) if n.type is Type.PANEL and n is not expr]
    if not candidates:
        return expr
    return candidates[int(rng.integers(len(candidates)))]


#: Structural mutation explores; window and leaf mutation refine; hoisting extracts.
#: Weighted towards refinement, since most structural changes to a working alpha destroy
#: it — and `mutate_subtree` came down from 0.35 because 35% structural churn is too
#: much once a cycle is converging.
MUTATIONS = (
    (mutate_subtree, 0.20),
    (mutate_window, 0.40),
    (mutate_leaf, 0.25),
    (mutate_hoist, 0.15),
)


def mutate(expr: Expr, rng: np.random.Generator) -> Expr:
    draw = rng.random()
    cumulative = 0.0
    for fn, weight in MUTATIONS:
        cumulative += weight
        if draw <= cumulative:
            return fn(expr, rng)
    return mutate_subtree(expr, rng)
