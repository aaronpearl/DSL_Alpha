"""Loading a pinned panel snapshot.

Lives in `data/` because that is what it is: reading stored panels off disk. It sat in
`research/` and made `search/parallel.py` import the orchestration layer in order to load
data, which put a cycle in the import graph — search depended on research, research on
search.

Loading a pinned panel snapshot.

Worker processes cannot inherit a `Context` cheaply — the default start method on macOS
is spawn, so anything sent to a worker is pickled, and pickling a 5,685 x 824 panel per
task would cost far more than the evaluation it carries. Instead each worker loads the
snapshot from disk once when it starts.

Loading from a pinned snapshot rather than rebuilding also means every worker in a run
sees byte-identical inputs. Rebuilding independently would let a corporate action landing
mid-run give two workers different data for the same expression.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dsl import Context

from .derived import with_derived
from .paths import PANEL_DIR  # noqa: F401

#: Fields pinned on disk. Everything else the DSL can name is derived from these at
#: load time, which keeps the snapshot the raw record and lets a new derived feature
#: reach existing snapshots without a re-ingest.
PRICE_FIELDS = ("open", "high", "low", "close", "volume")


def latest_snapshot(directory: Path = PANEL_DIR) -> Path:
    """The most recent pinned snapshot."""
    candidates = sorted(p for p in directory.glob("*") if p.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"no panel snapshot under {directory}. Build one with "
            "`python -c 'from data.panels import build_panels, save_panels; "
            "save_panels(build_panels())'`"
        )
    return candidates[-1]


#: Panels are held as 32-bit floats. Thirty features at float64 is 1.1 GB per process,
#: and every worker in the pool holds its own copy — which is how an eleven-worker run
#: asked for 11 GB. float32 carries about seven significant digits, and everything the
#: DSL does with these is scale-free: ranks within a sector, correlations, ratios. The
#: largest accumulation here is a 252-day rolling sum of prices, where the relative
#: error is around 1e-7 and the values are then ranked, which discards far more
#: precision than that.
#:
#: `close` stays float64. It is the only panel used as a *level* rather than a shape —
#: forward returns and the backtest's position drift are computed from it, and those
#: compound.
PANEL_DTYPE = "float32"
EXACT_PANELS = ("close",)


def load_context(
    snapshot: Path | None = None,
    min_names_per_sector: int = 5,
    dtype: str | None = PANEL_DTYPE,
) -> Context:
    """Rebuild a Context from a pinned snapshot."""
    snapshot = snapshot or latest_snapshot()
    raw = {f: pd.read_parquet(snapshot / f"{f}.parquet") for f in PRICE_FIELDS}
    if dtype:
        # Cast before deriving, not after. Casting afterwards means every intermediate
        # in `with_derived` is built at float64 first, which doubles peak memory during
        # load for no benefit — the values are about to be narrowed anyway.
        raw = {name: frame.astype(dtype) for name, frame in raw.items()}
    panels = with_derived(raw)
    if dtype:
        panels = {
            name: frame if name in EXACT_PANELS else frame.astype(dtype)
            for name, frame in panels.items()
        }
        # `close` is re-read at full precision: it is the only panel used as a level
        # rather than a shape, and forward returns compound from it.
        panels["close"] = pd.read_parquet(snapshot / "close.parquet")
    sectors = pd.read_parquet(snapshot / "sectors.parquet")
    market = pd.read_parquet(snapshot / "market.parquet")
    return Context(
        panels=panels,
        market={c: market[c] for c in market.columns},
        sectors=sectors,
        min_names_per_sector=min_names_per_sector,
    )
