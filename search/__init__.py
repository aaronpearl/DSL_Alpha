"""Genetic search over DSL expression space."""

from .evolve import EvolutionResult, Individual, evolve, split_context, tournament
from .fitness import Fitness, FitnessCache, evaluate_fitness
from .generate import initial_population, random_alpha, random_expr, random_leaf
from .operators import (
    crossover,
    mutate,
    mutate_leaf,
    mutate_subtree,
    mutate_window,
    nodes,
    replace_at,
)

__all__ = [
    "EvolutionResult",
    "Fitness",
    "FitnessCache",
    "Individual",
    "crossover",
    "evaluate_fitness",
    "evolve",
    "initial_population",
    "mutate",
    "mutate_leaf",
    "mutate_subtree",
    "mutate_window",
    "nodes",
    "random_alpha",
    "random_expr",
    "random_leaf",
    "replace_at",
    "split_context",
    "tournament",
]
