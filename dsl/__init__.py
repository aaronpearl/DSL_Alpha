"""The alpha DSL: expression representation, typing, evaluation, serialization."""

from .context import MIN_NAMES_PER_SECTOR, Context, ContextError
from .evaluate import EvaluationError, coverage, evaluate, evaluate_alpha
from .expr import (
    Const,
    Expr,
    Feature,
    Op,
    TypeError_,
    canonical,
    expr_hash,
    max_lookback,
    size,
    walk,
)
from .parser import ParseError, parse
from .registry import FEATURES, OPERATORS
from .types import Type

__all__ = [
    "FEATURES",
    "MIN_NAMES_PER_SECTOR",
    "OPERATORS",
    "Const",
    "Context",
    "ContextError",
    "EvaluationError",
    "Expr",
    "Feature",
    "Op",
    "ParseError",
    "Type",
    "TypeError_",
    "canonical",
    "evaluate",
    "coverage",
    "evaluate_alpha",
    "expr_hash",
    "max_lookback",
    "parse",
    "size",
    "walk",
]
