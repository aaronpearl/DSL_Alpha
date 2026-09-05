"""Genetic search over DSL expression space."""

from .evolve import (
    DEFAULT_GRAMMAR,
    DEFAULT_SPLIT,
    GRAMMARS,
    EvolutionResult,
    Individual,
    adaptive_similarity,
    diverse_top,
    evolve,
    remember,
    shared_fitness,
    slice_context,
    split_context,
    tournament,
)
from .fitness import Fitness, FitnessCache, evaluate_fitness, fingerprint, similarity
from .generate import initial_population, random_alpha, random_expr, random_leaf
from .identity import EvaluationKey, evaluation_identity, expression_identity
from .operators import (
    crossover,
    mutate,
    mutate_hoist,
    mutate_leaf,
    mutate_subtree,
    mutate_window,
    nodes,
    replace_at,
)
from .parallel import ParallelEvaluator
from .random_search import RandomSearchResult, random_search
from .simplify import fold_negations, order_commutative, skeleton

__all__ = [
    "ParallelEvaluator",
    "DEFAULT_SPLIT",
    "EvolutionResult",
    "Fitness",
    "FitnessCache",
    "Individual",
    "crossover",
    "evaluate_fitness",
    "adaptive_similarity",
    "diverse_top",
    "evolve",
    "fingerprint",
    "fold_negations",
    "order_commutative",
    "skeleton",
    "GRAMMARS",
    "EvaluationKey",
    "RandomSearchResult",
    "evaluation_identity",
    "expression_identity",
    "random_search",
    "DEFAULT_GRAMMAR",
    "initial_population",
    "mutate",
    "mutate_hoist",
    "mutate_leaf",
    "mutate_subtree",
    "mutate_window",
    "nodes",
    "random_alpha",
    "remember",
    "random_expr",
    "random_leaf",
    "replace_at",
    "shared_fitness",
    "similarity",
    "slice_context",
    "split_context",
    "tournament",
]
