"""The data an expression is evaluated against.

Panels are wide `(date x asset)` frames sharing one index and one column set,
validated once here rather than re-checked by every operator. Misalignment is the
main way a leak sneaks into a vectorised pipeline: if two frames disagree on their
index and pandas silently reindexes mid-expression, a value can slide across dates
without anything raising. Validating once at the boundary makes that unconstructable
for the same reason the type system makes ill-typed trees unconstructable.

Sector is a `(date x asset)` frame, not a per-asset mapping. A static map would
encode today's classification into every past cross-section, which is look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd

from .registry import FEATURES
from .types import Type

#: A `(date, sector)` group smaller than this yields NaN rather than a rank: ranking
#: a handful of names cross-sectionally carries no information.
MIN_NAMES_PER_SECTOR = 5


class ContextError(Exception):
    """The evaluation data is malformed or misaligned."""


@dataclass(frozen=True)
class Context:
    """Aligned market data for one evaluation.

    `panels` holds `(date x asset)` frames, `market` holds date-indexed series, and
    `sectors` holds the time-varying group labels the `cs_*` operators rank within.
    """

    panels: dict[str, pd.DataFrame]
    market: dict[str, pd.Series]
    sectors: pd.DataFrame
    min_names_per_sector: int = MIN_NAMES_PER_SECTOR
    #: Leading rows that exist only to prime operator state, and are never scored.
    #:
    #: A segment evaluated from a cold start does not produce the signal a continuous
    #: live process would: recursive filters restart, and any expression whose lookback
    #: exceeds the segment length comes out entirely NaN — which reads as "no coverage"
    #: rather than "not measured". `split_context` therefore hands each segment the
    #: history that precedes it and records how many rows of it are prefix.
    #: `evaluate_alpha` blanks exactly those rows, so they inform the operators and
    #: never enter a statistic.
    warmup: int = 0
    _sector_masks: dict[object, pd.DataFrame] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _mask_arrays: tuple[np.ndarray, ...] = field(
        default_factory=tuple, init=False, repr=False, compare=False
    )
    _mask_columns: tuple[np.ndarray, ...] = field(
        default_factory=tuple, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.panels:
            raise ContextError("at least one panel feature is required")

        reference_name, reference = next(iter(self.panels.items()))
        index, columns = reference.index, reference.columns
        if not isinstance(index, pd.DatetimeIndex):
            raise ContextError("panel index must be a DatetimeIndex")
        if not index.is_monotonic_increasing:
            raise ContextError("panel index must be sorted ascending by date")
        if index.has_duplicates:
            raise ContextError("panel index contains duplicate dates")

        for name, frame in self.panels.items():
            if not frame.index.equals(index):
                raise ContextError(f"panel {name!r} index differs from {reference_name!r}")
            if not frame.columns.equals(columns):
                raise ContextError(f"panel {name!r} columns differ from {reference_name!r}")
        for name, series in self.market.items():
            if not series.index.equals(index):
                raise ContextError(f"market series {name!r} index differs from the panels")
        if not self.sectors.index.equals(index) or not self.sectors.columns.equals(columns):
            raise ContextError("sectors must share the panel index and columns")

        declared = set(self.panels) | set(self.market)
        unknown = declared - set(FEATURES)
        if unknown:
            raise ContextError(f"features not in the DSL whitelist: {sorted(unknown)}")
        for name in self.panels:
            if FEATURES[name] is not Type.PANEL:
                raise ContextError(f"{name!r} is declared {FEATURES[name]}, supplied as a panel")
        for name in self.market:
            if FEATURES[name] is not Type.MARKET:
                raise ContextError(f"{name!r} is declared {FEATURES[name]}, supplied as a series")

        # Precompute one boolean mask per sector. Cross-sectional operators then run as
        # ~11 vectorised whole-frame passes instead of a per-date groupby.
        masks = {
            label: self.sectors.eq(label)
            for label in pd.unique(self.sectors.to_numpy().ravel())
            if pd.notna(label)
        }
        object.__setattr__(self, "_sector_masks", masks)
        arrays = tuple(m.to_numpy(dtype=bool) for m in masks.values())
        object.__setattr__(self, "_mask_arrays", arrays)
        # Columns a sector ever contains. Reducing within a sector only has to touch
        # these, rather than ranking the full cross-section with the rest blanked out.
        object.__setattr__(
            self, "_mask_columns", tuple(np.flatnonzero(a.any(axis=0)) for a in arrays)
        )

    @property
    def index(self) -> pd.DatetimeIndex:
        return cast(pd.DatetimeIndex, next(iter(self.panels.values())).index)

    @property
    def score_index(self) -> pd.DatetimeIndex:
        """The dates this context is actually evaluated on, excluding the warm-up prefix.

        `index` still spans the prefix, because every panel, market series and sector
        frame must stay aligned for the operators to run across the join. Anything that
        partitions dates — folds, blocks, coverage counts — should use this instead, or
        it will hand part of its sample to rows that are structurally NaN.
        """
        return cast(pd.DatetimeIndex, self.index[self.warmup :])

    @property
    def columns(self) -> pd.Index:
        return next(iter(self.panels.values())).columns

    @property
    def sector_masks(self) -> dict[object, pd.DataFrame]:
        return self._sector_masks

    @property
    def sector_slices(self) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """(mask, column indices) per sector, for reductions that rank."""
        return tuple(zip(self._mask_arrays, self._mask_columns, strict=True))

    @property
    def sector_mask_arrays(self) -> tuple[np.ndarray, ...]:
        """Sector masks as raw boolean arrays.

        Cross-sectional operators run over these rather than the frames: masking a
        DataFrame per sector churns pandas' block manager and dominated evaluation
        time before this existed.
        """
        return self._mask_arrays

    def empty_panel(self) -> pd.DataFrame:
        return pd.DataFrame(float("nan"), index=self.index, columns=self.columns)

    def lookup(self, name: str) -> pd.DataFrame | pd.Series:
        if name in self.panels:
            return self.panels[name]
        if name in self.market:
            return self.market[name]
        raise ContextError(f"feature {name!r} is not supplied by this context")
