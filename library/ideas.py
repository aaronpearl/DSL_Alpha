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

#: At or above this absolute rank correlation, two formulas are the same idea.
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


def different_ideas(
    rows: Iterable[Any], searched: Context, known: Iterable[Idea] = ()
) -> Iterator[tuple[Idea, pd.DataFrame | None]]:
    """Each different idea among `rows`, with its whole signal over the search days.

    `rows` come strongest first, so an idea is represented by the first of its family. They
    are read one at a time: a caller that has enough can stop. The copies of an idea are
    complete only once the last row has been read. A row that restates one of `known` becomes
    a copy of that one.
    """
    step = max(1, len(searched.index) // COMPARED_SESSIONS)
    found = list(known)
    for row in rows:
        try:
            signal = evaluate_alpha(parse(str(row.expression)), searched)
        except (ParseError, ContextError, EvaluationError) as exc:
            print(f"a stored formula cannot be read: {row.expression} ({exc})")
            yield Idea(row, None), None
            continue
        compared = signal.iloc[::step].copy()  # a view would keep the whole signal in memory
        same = next((idea for idea in found if idea.restated_by(compared)), None)
        if same is not None:
            same.copies.append(row)
            continue
        found.append(Idea(row, compared))
        yield found[-1], signal
