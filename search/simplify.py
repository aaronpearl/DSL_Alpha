"""Rewrites that leave an alpha's meaning unchanged.

The search scores sign-agnostically. `evaluate_fitness` reads `abs(icir)` and orients
monotonicity by the sign of the IC, because an inverted signal is the same forecast
traded the other way round — the portfolio engine is equally happy to go short the top
decile. A negation is therefore free, and two expressions differing only in where a `neg`
sits are one discovery wearing two names.

This was not hypothetical. `ts_slope(close, 20)` and `ts_slope(neg(close), 20)` were both
stored, at train ICIR -0.1368 and +0.1368: the same number twice, occupying two slots in
the library and counting as two trials against the multiple-testing correction.

The rewrite pushes negations up and out. It relies on one fact: **a linear filter is an
odd function**, so `L(-x) == -L(x)` for every operator marked `is_linear`. That lets a
`neg` below such an operator move above it, repeatedly, until it reaches the root — where
a sign-agnostic search can drop it.

Deliberately *not* used by `canonical` or `expr_hash`. Those back the library's primary
key, and folding them would silently rewrite the identity of every alpha already stored.

This lives in `search/` rather than `dsl/` for the same reason: it is a judgement about
what is worth *trying*, which depends on how fitness scores things, not a statement about
what the language can express. Putting it in `dsl/` made the language layer know about
sign-agnostic scoring.
"""

from __future__ import annotations

from dsl import OPERATORS, Const, Expr, Feature, Op, canonical
from dsl.expr import TypeError_


def _fold(expr: Expr) -> tuple[Expr, bool]:
    """Return the expression with negations stripped, and whether the sign flipped.

    Carrying the flip as a bool rather than materialising `neg` nodes is what keeps the
    rewrite legal: `neg` may not nest directly in itself, so building the intermediate
    forms would raise before the outer negation could cancel the inner one.
    """
    if isinstance(expr, Const | Feature):
        return expr, False

    if expr.name == "neg":
        core, flipped = _fold(expr.children[0])
        return core, not flipped

    folded = [_fold(child) for child in expr.children]
    sig = OPERATORS[expr.name]

    # L(-x) == -L(x). Only unary operators qualify: `add` is linear in both arguments,
    # but a negation on one of them cannot be pulled out of the sum.
    if sig.is_linear and len(folded) == 1:
        core, flipped = folded[0]
        return Op(expr.name, (core,), expr.params), flipped

    # Anywhere else the negation has to stay put. `_fold` never returns a `neg` at the
    # top of a core, so re-applying one here cannot produce an illegal `neg(neg(...))`.
    children = tuple(Op("neg", (core,)) if flipped else core for core, flipped in folded)
    return Op(expr.name, children, expr.params), False


#: Binary operators whose arguments may be exchanged without changing the result.
#:
#: Nothing in `dsl/` or `search/` had any notion of commutativity, so `mul(volume, ret)`
#: and `mul(ret, volume)` were two expressions, two evaluations, two library rows — and
#: **two charges against the multiple-testing budget**, which raises the deflated-Sharpe
#: bar every real discovery has to clear, for no reason at all.
#:
#: Read off the implementations rather than assumed: `add` is `a + b`, `mul` is `a * b`,
#: `maximum`/`minimum` are the numpy elementwise pair, `and` is `a * b`, `or` is
#: `(a + b) > 0` and `xor` is `(a + b) == 1`. Every one is symmetric in `a` and `b`,
#: including under the NaN handling, because the underlying arithmetic is.
#:
#: `sub` and `div` are deliberately absent — `a - b` is not `b - a`. That is obvious here
#: and is exactly the kind of thing a "sort all binary children" shortcut would get wrong.
COMMUTATIVE = frozenset({"add", "mul", "maximum", "minimum", "and", "or", "xor"})


def order_commutative(expr: Expr) -> Expr:
    """Put the arguments of commutative operators in a fixed order.

    Applied bottom-up, so `mul(add(b, a), c)` and `mul(c, add(a, b))` reach the same form.
    Ordering is by canonical text, which is total and deterministic — the point is only
    that two spellings agree, not which one wins.
    """
    if isinstance(expr, Const | Feature):
        return expr

    children = tuple(order_commutative(child) for child in expr.children)
    if expr.name in COMMUTATIVE and len(children) == 2:
        children = tuple(sorted(children, key=canonical))
    return Op(expr.name, children, expr.params)


def skeleton(expr: Expr) -> str:
    """The tree's shape with every leaf and window erased.

    `ts_slope(ts_rank(close, 5), 60)` and `ts_slope(ts_zscore(open, 20), 60)` are the
    same idea with substitutions; both reduce to `ts_slope(ts_rank(.))`-shaped strings
    that differ only where the operators genuinely differ.

    This exists because a top-20 dump was twenty printings of two skeletons — `close`,
    `high`, `low` and `open` interchanged, the inner window flipped between 3 and 20,
    `ts_rank` swapped for `ts_zscore`. Fingerprint similarity catches some of that, but
    it is a numeric threshold and these variants sit just under it. The skeleton is
    exact, so it gives a floor on structural diversity that needs no threshold at all.
    """
    if isinstance(expr, Const | Feature):
        return "."
    inner = ", ".join(skeleton(child) for child in expr.children)
    return f"{expr.name}({inner})"


def fold_negations(expr: Expr) -> Expr:
    """Strip the negations a sign-agnostic search cannot distinguish.

    Returns the expression unchanged if the rewrite would not type-check, so a caller
    can apply it unconditionally.
    """
    try:
        core, _ = _fold(expr)
    except TypeError_:
        return expr
    return core


#: Roots that change the signal but **cannot change the score**, so carrying both spellings
#: buys nothing the objective can see.
#:
#: Measured on the `2026-08-17` panel, `bollinger_pct_b` against `cs_rank(bollinger_pct_b)`:
#: the signals are not byte-identical, and the IC difference is **0.000e+00** — exactly
#: zero, both -0.0169888544958394. `cs_rank` is monotone per date, the root contract is
#: affine with positive scale within a sector, and `rank_ic_within_sector` ranks within
#: sector, so the ranks and the correlation are the same while the traded weights differ.
#:
#: Deliberately not `tanh` (1.14e-07 — saturation creates ties), `abs` (3.37e-04, not
#: monotone), `sqrt`/`log` (`x.where(x >= 0)` NaNs part of the domain, and dropping a name
#: from the cross-section changes everyone else's rank) or `inverse` (discontinuous at zero).
#: Only the exactly-zero case is here.
#:
#: The cost, stated plainly: if `cs_rank(x)` would *trade* better than `x`, we will not find
#: out, because the objective cannot see the difference. The remedy for that is a different
#: objective, not paying to score candidates it cannot rank.
SCORE_EQUIVALENT_ROOTS = frozenset({"cs_rank"})


def strip_score_equivalent_root(expr: Expr) -> Expr:
    """Drop roots the objective cannot distinguish from their own child."""
    while isinstance(expr, Op) and expr.name in SCORE_EQUIVALENT_ROOTS and len(expr.children) == 1:
        expr = expr.children[0]
    return expr


def normalise_for_search(expr: Expr) -> Expr:
    """The canonical form of an expression *for the purpose of searching*.

    Applied where candidates enter the search — generation and seeding — rather than as a
    rejection at scoring time. Rejecting looked equivalent and was not: 23 of the 31
    hand-written seeds in `search/seeds.py` are rooted in `cs_rank`, so a rejection rule
    would have silently discarded three quarters of the catalogue and left seeded cycles
    starting from almost nothing.

    Not used by `canonical` or `expr_hash`, for the reason given at the top of this module:
    those back the library's primary key.
    """
    try:
        return order_commutative(strip_score_equivalent_root(expr))
    except TypeError_:
        return expr
