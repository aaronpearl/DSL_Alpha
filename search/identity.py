"""W7 — what makes two evaluations the same work.

The fitness cache keys on canonical expression text. That is right for "is this the same
formula" and wrong for "may I reuse this score", because a score is a function of far more
than the formula: the panels it was computed on, the target and horizon, the evaluator's
semantics, the grammar that produced it, and the scoring arithmetic.

Reusing a score across any of those is not a cache hit, it is a category error. It also
corrupts the trial count — the deflated Sharpe ratio needs the number of *distinct
experiments*, and a cache that merges two different experiments under one key understates
it.

So identity is split in two:

- `expression_identity` — the formula alone. Deduplication within one campaign, and the
  right key for "have I proposed this before".
- `evaluation_identity` — the formula **and** everything that determines what its score
  means. Two evaluations may share a cached result only if these agree exactly.

The second is deliberately strict. A missing component is a silent equivalence claim, so
every field is required and there is no default: constructing an `EvaluationKey` without
the snapshot forces the caller to decide what it is rather than inherit a guess.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from dsl import Expr, canonical

#: Bumped when the meaning of a stored evaluation changes in a way that is not already
#: captured by one of the fields below.
IDENTITY_VERSION = 1


def expression_identity(expr: Expr) -> str:
    """Hash of the canonical formula. Same formula, same value — nothing else considered."""
    return hashlib.sha256(canonical(expr).encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationKey:
    """Everything that has to match before one candidate's score may be reused.

    Every field is required. A default here would be a silent claim that the component
    does not affect the score, which is exactly the assumption that lets a run mix
    incomparable rows under one number.
    """

    #: Canonical expression text — the formula being scored.
    expression: str
    #: Content identity of the panels. Two snapshots with the same as-of date are not
    #: interchangeable; the panels are what the score is a function of.
    snapshot: str
    #: Which dates were scored. A train segment and a validation segment give the same
    #: formula different scores, and both are legitimate.
    segment: str
    #: Forward-return span in sessions. The target, not a detail of it.
    horizon: int
    #: Scoring arithmetic. `FITNESS_VERSION` in `search/fitness.py`.
    fitness_version: int
    #: Which quantity `value` was built from — "icir" or "residual_sharpe". These differ
    #: by an order of magnitude and must never be compared.
    scored_on: str
    #: Grammar that produced the expression. Changes what the search can reach, so it
    #: changes what a population means even when a single formula is unaffected.
    grammar_version: int
    #: Identity of the factor bundle when scoring a residual, "none" otherwise.
    factors: str
    #: This module's own version.
    identity_version: int = IDENTITY_VERSION

    def digest(self) -> str:
        """Stable hash over every field, order-independent and human-auditable."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def compatible_with(self, other: EvaluationKey) -> bool:
        """Whether a score computed under `other` may be reused under this key."""
        return self.digest() == other.digest()


def evaluation_identity(expr: Expr, **fields: object) -> EvaluationKey:
    """Build an `EvaluationKey` for `expr`. Every other field must be supplied."""
    return EvaluationKey(expression=canonical(expr), **fields)  # type: ignore[arg-type]
