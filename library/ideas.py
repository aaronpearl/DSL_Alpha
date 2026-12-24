"""Which stored formulas are different ideas, worked out for the study that asks.

A converging search stores families: formulas that differ in a window or a price field and
rank the stocks the same way. They are one idea. Counted as several they fill the next
search's starting population with one corner of the space, and make worthless signals beside
them easier to believe.

Nothing here is stored. The answer depends on the rows a study may see and on its search
days, so a study that ends later cannot change what an earlier one is offered.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from backtesting.metrics import alpha_correlation
from dsl import Context, evaluate_alpha, parse
from dsl.context import ContextError
from dsl.evaluate import EvaluationError
from dsl.parser import ParseError

#: Minimum absolute rank correlation for a direct match on the search days.
SAME_IDEA = 0.8
#: Sessions compared, spread evenly over the search days. An average over this many days
#: agrees with one over all of them to about two decimals, at a tenth of the memory.
COMPARED_SESSIONS = 250


@dataclass
class Idea:
    """The strongest formula of a family, and the others that restate it."""

    #: The formula's row, as `best_in_training` returned it.
    row: Any
    #: None for a formula that today's DSL cannot read or evaluate. It is nobody's copy.
    signal: pd.DataFrame | None
    #: The rows of the formulas that restate it, strongest first.
    copies: list[Any] = field(default_factory=list)

    def restated_by(self, signal: pd.DataFrame) -> bool:
        """An inverted formula is the same idea, so the sign of the correlation is dropped."""
        if self.signal is None:
            return False
        return abs(alpha_correlation(signal, self.signal)) >= SAME_IDEA


def _signals(rows: Iterable[Any], searched: Context) -> Iterator[tuple[Idea, pd.DataFrame | None]]:
    """Keep just the sampled days for comparisons, and offer the full panel to searches."""
    step = max(1, len(searched.index) // COMPARED_SESSIONS)
    for row in rows:
        try:
            signal = evaluate_alpha(parse(str(row.expression)), searched)
        except (ParseError, ContextError, EvaluationError) as exc:
            print(f"a stored formula cannot be read: {row.expression} ({exc})")
            yield Idea(row, None), None
            continue
        compared = signal.iloc[::step].copy()  # a view would keep the whole signal in memory
        yield Idea(row, compared), signal


def different_ideas(
    rows: Iterable[Any], searched: Context
) -> Iterator[tuple[Idea, pd.DataFrame | None]]:
    """Stream search seeds and fingerprints, skipping direct matches to stronger choices."""
    found: list[Idea] = []
    for idea, signal in _signals(rows, searched):
        if idea.signal is not None:
            same = next((other for other in found if other.restated_by(idea.signal)), None)
            if same is not None:
                same.copies.append(idea.row)
                continue
            found.append(idea)
        yield idea, signal


def _family(first: int, remaining: set[int], matches: list[set[int]]) -> set[int]:
    """Apply D16 to the strongest remaining formula and its connected component."""
    direct = matches[first] & remaining
    component = direct.copy()
    pending = list(direct - {first})
    while pending:
        new = (matches[pending.pop()] & remaining) - component
        component.update(new)
        pending.extend(new)

    # With three formulas a single blend can link two different predictors. Keep only
    # the leader's direct matches in that case, and for chains without a common match.
    if len(component) >= 4 and any(component <= matches[i] for i in component):
        return component
    return direct


def _matches(formulas: list[Idea]) -> list[set[int]]:
    """For each formula, the positions of those it matches directly, its own included."""
    matches: list[set[int]] = []
    for i, formula in enumerate(formulas):
        matches.append({i})
        for j, other in enumerate(formulas[:i]):
            if formula.signal is not None and other.restated_by(formula.signal):
                matches[i].add(j)
                matches[j].add(i)
    return matches


def _grouped(formulas: list[Idea], matches: list[set[int]], remaining: set[int]) -> Iterator[Idea]:
    """The ideas among the `remaining` formulas, each led by the first of them."""
    for i in sorted(remaining):
        if i in remaining:
            family = _family(i, remaining, matches)
            formulas[i].copies.extend(formulas[j].row for j in sorted(family - {i}))
            remaining.difference_update(family)
            yield formulas[i]


def admission_ideas(rows: Iterable[Any], searched: Context) -> Iterator[Idea]:
    """Group before limiting: even the weakest formula can match every member of a family."""
    formulas = [idea for idea, _ in _signals(rows, searched)]
    yield from _grouped(formulas, _matches(formulas), set(range(len(formulas))))


def place_finds(
    rows: Iterable[Any], ideas: list[Idea], searched: Context
) -> tuple[list[tuple[int, list[Any]]], list[Idea]]:
    """Which of `ideas` earlier finds state, and the ideas among the finds that state none.

    The finds are formulas that `ideas` does not contain, and cannot regroup it. A find belongs to
    an idea if D16 puts it with the leader, beside that idea's formulas and either alone or with
    the other finds: one find can link another to the idea, and cannot cut it off.
    """
    finds = [find for find, _ in _signals(rows, searched)]
    between = _matches(finds)
    left = set(range(len(finds)))
    placed = []
    for i, idea in enumerate(ideas):
        if idea.signal is None or not left:
            continue
        own = [Idea(idea.row, idea.signal), *(copy for copy, _ in _signals(idea.copies, searched))]
        n = len(own)
        touched = [
            {j for j in left if (say := finds[j].signal) is not None and formula.restated_by(say)}
            for formula in own
        ]
        if not any(touched):
            continue
        # The idea's formulas come first, then the finds.
        matches = [a | {n + j for j in b} for a, b in zip(_matches(own), touched, strict=True)]
        for j, others in enumerate(between):
            matches.append({n + k for k in others} | {k for k in range(n) if j in touched[k]})
        mine = set(range(n))
        together = _family(0, mine | {n + j for j in left}, matches)
        joined = {
            j for j in left if n + j in together or n + j in _family(0, mine | {n + j}, matches)
        }
        if joined:
            placed.append((i, [finds[j].row for j in sorted(joined)]))
            left -= joined
    return placed, list(_grouped(finds, between, left))
