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

import numpy as np
import pandas as pd

from backtesting.metrics import MIN_SECTOR_NAMES, rank_correlations, whole_ranks
from dsl import Context, evaluate_alpha, parse
from dsl.context import ContextError
from dsl.evaluate import EvaluationError
from dsl.parser import ParseError

#: Minimum absolute rank correlation for a direct match on the search days.
#: Every search day counts: a relation that returns at a fixed interval can hide from a sample.
SAME_IDEA = 0.8
#: Names both must cover on a day. Admission measures a signal on as few, and may let it in.
MIN_NAMES = MIN_SECTOR_NAMES


@dataclass
class Idea:
    """The strongest formula of a family, and the others that restate it."""

    #: The formula's row, as `best_in_training` returned it.
    row: Any
    #: What it says on every search day, as ranks. None for a formula that today's DSL cannot
    #: read or evaluate. It is nobody's copy.
    signal: np.ndarray | None
    #: The rows of the formulas that restate it, strongest first.
    copies: list[Any] = field(default_factory=list)
    #: Why nobody can say that this is an idea of its own, or empty if it is one.
    not_compared: str = ""


def _compare(first: list[Idea], second: list[Idea]) -> tuple[np.ndarray, np.ndarray]:
    """(which pairs are direct matches, which pairs cannot be compared).

    An inverted formula is the same idea, so the sign of the correlation is dropped. One that
    cannot be read is in neither.
    """
    a = [i for i, idea in enumerate(first) if idea.signal is not None]
    b = a if second is first else [i for i, idea in enumerate(second) if idea.signal is not None]
    left = [say for i in a if (say := first[i].signal) is not None]
    right = left if b is a else [say for i in b if (say := second[i].signal) is not None]
    alike = np.zeros((len(first), len(second)), dtype=bool)
    unknown = alike.copy()
    if a and b:
        rho = rank_correlations(left, right, MIN_NAMES)
        alike[np.ix_(a, b)] = np.abs(rho) >= SAME_IDEA
        unknown[np.ix_(a, b)] = np.isnan(rho)
    return alike, unknown


def _signals(rows: Iterable[Any], searched: Context) -> Iterator[tuple[Idea, pd.DataFrame | None]]:
    """Keep just the ranks for comparisons, and offer the full panel to searches."""
    for row in rows:
        try:
            signal = evaluate_alpha(parse(str(row.expression)), searched)
        except (ParseError, ContextError, EvaluationError) as exc:
            print(f"a stored formula cannot be read: {row.expression} ({exc})")
            yield Idea(row, None), None
            continue
        yield Idea(row, whole_ranks(signal)), signal


def different_ideas(
    rows: Iterable[Any], searched: Context
) -> Iterator[tuple[Idea, pd.DataFrame | None]]:
    """Stream search seeds and fingerprints, skipping direct matches to stronger choices.

    One that cannot be compared is offered too: a start for a search is no discovery.
    """
    found: list[Idea] = []
    for idea, signal in _signals(rows, searched):
        if idea.signal is not None:
            same = np.flatnonzero(_compare([idea], found)[0][0])
            if len(same):
                found[same[0]].copies.append(idea.row)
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


def _matches(alike: np.ndarray) -> list[set[int]]:
    """For each formula, the positions of those it matches directly, its own included."""
    return [{i, *np.flatnonzero(row).tolist()} for i, row in enumerate(alike)]


def admission_ideas(rows: Iterable[Any], searched: Context) -> Iterator[Idea]:
    """Group before limiting: even the weakest formula can match every member of a family.

    Two formulas that cannot be compared may be one idea or two. Only the stronger can be an
    idea, so the weaker says in `not_compared` what it could not be compared with.
    """
    formulas = [idea for idea, _ in _signals(rows, searched)]
    alike, unknown = _compare(formulas, formulas)
    matches = _matches(alike)
    remaining = set(range(len(formulas)))
    known: set[int] = set()
    for i, leader in enumerate(formulas):
        if i in remaining:
            family = _family(i, remaining, matches)
            leader.copies.extend(formulas[j].row for j in sorted(family - {i}))
            remaining.difference_update(family)
            stronger = [j for j in range(i) if j in known and unknown[i, j]]
            if unknown[i, i]:
                leader.not_compared = f"with anything: under {MIN_NAMES} names on every search day"
            elif stronger:
                leader.not_compared = f"with the stronger {formulas[stronger[0]].row.expression}"
            else:
                known |= family
            yield leader


def place_finds(
    rows: Iterable[Any], ideas: list[Idea], searched: Context
) -> Iterator[tuple[int, list[Any]]]:
    """Which of `ideas` earlier finds state: the position of each such idea, and its finds.

    The finds are formulas that `ideas` does not contain, and cannot regroup it. A find belongs to
    an idea if D16 puts it with the leader, beside that idea's formulas and either alone or with
    the other finds.
    """
    finds = [find for find, _ in _signals(rows, searched)]
    between = _matches(_compare(finds, finds)[0])
    left = set(range(len(finds)))
    for i, idea in enumerate(ideas):
        if idea.signal is None or not left:
            continue
        own = [Idea(idea.row, idea.signal), *(copy for copy, _ in _signals(idea.copies, searched))]
        n = len(own)
        touched = [set(np.flatnonzero(row).tolist()) & left for row in _compare(own, finds)[0]]
        if not any(touched):
            continue
        # The idea's formulas come first, then the finds.
        within = _matches(_compare(own, own)[0])
        matches = [a | {n + j for j in b} for a, b in zip(within, touched, strict=True)]
        for j, others in enumerate(between):
            matches.append({n + k for k in others} | {k for k in range(n) if j in touched[k]})
        mine = set(range(n))
        together = _family(0, mine | {n + j for j in left}, matches)
        joined = {
            j for j in left if n + j in together or n + j in _family(0, mine | {n + j}, matches)
        }
        if joined:
            yield i, [finds[j].row for j in sorted(joined)]
            left -= joined


def in_doubt(
    finds: Iterable[tuple[Any, list[Idea]]], judged: list[Idea], searched: Context
) -> Any | None:
    """The first of these finds, strongest first, that may state an idea that counts already.

    A find comes with the leaders it stands under, because D16 tells ideas apart by them. If it
    or one of them cannot be compared with what counts, nobody can say that they are two ideas.
    Copies that do not count themselves are not asked.
    """
    counting = [idea for idea in judged if idea.signal is not None and not idea.not_compared]
    for row, leaders in finds:
        say = [next(_signals([row], searched))[0], *leaders]
        if _compare(say, counting)[1].any():
            return row
        counting += say
    return None
