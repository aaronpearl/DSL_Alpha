"""Loading a pinned panel snapshot.

Lives in `data/` because that is what it is: reading stored panels off disk. It sat in
`research/` and made `search/parallel.py` import the orchestration layer in order to load
data, which put a cycle in the import graph — search depended on research, research on
search.

Worker processes cannot inherit a `Context` cheaply — the default start method on macOS
is spawn, so anything sent to a worker is pickled, and pickling a 5,685 x 824 panel per
task would cost far more than the evaluation it carries. Instead each worker loads the
snapshot from disk once when it starts.

Loading from a pinned snapshot rather than rebuilding also means every worker in a run
sees byte-identical inputs. Rebuilding independently would let a corporate action landing
mid-run give two workers different data for the same expression.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dsl import Context

from . import paths
from .derived import with_derived
from .market import market_context

#: Fields pinned on disk. Everything else the DSL can name is derived from these at
#: load time, which keeps the snapshot the raw record and lets a new derived feature
#: reach existing snapshots without a re-ingest.
PRICE_FIELDS = ("open", "high", "low", "close", "volume", "dollar_volume")
#: The last session research may use. The dates after it were read as the reserved
#: segment, so no result on them can count as unseen. Evidence on new dates has to come
#: from sessions that had not happened when a study was frozen.
DEVELOPMENT_END = pd.Timestamp("2021-12-31")
#: Everything research reads. Each of them ends with the development period.
DEVELOPMENT_FILES = (*PRICE_FIELDS, "sectors", "market", "factors", "membership")
SNAPSHOT_MANIFEST = "manifest.json"
#: 2: prices outside the index are kept, and `sectors` alone says who may be ranked.
SNAPSHOT_SCHEMA_VERSION = 2


class SnapshotIntegrityError(RuntimeError):
    """A pinned snapshot is missing, incomplete, or no longer matches its manifest."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_manifest(snapshot: Path) -> dict[str, Any] | None:
    path = snapshot / SNAPSHOT_MANIFEST
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotIntegrityError(f"invalid snapshot manifest at {path}") from exc
    if data.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise SnapshotIntegrityError(
            f"unsupported snapshot schema {data.get('schema_version')!r} at {snapshot}"
        )
    return data


def require_development(path: Path) -> None:
    """Refuse a file with a date after the development period, before any row is read.

    A parquet file says in its footer which dates it holds. Reading the footer reads no row.
    The index has to be a date: the last of a text or of a number says nothing about time.
    """
    try:
        footer = pq.read_metadata(path)
        schema = footer.schema.to_arrow_schema()
        index = (schema.pandas_metadata or {})["index_columns"][0]
        dates = {field.name for field in schema if pa.types.is_temporal(field.type)}
        if not pa.types.is_timestamp(schema.field(index).type):
            raise TypeError("its index is not a date")
        ends = []
        for group in map(footer.row_group, range(footer.num_row_groups)):
            for column in map(group.column, range(group.num_columns)):
                is_index = column.path_in_schema == index
                if is_index and column.statistics.null_count:
                    raise TypeError("a row without a date could be from any day")
                empty = not is_index and column.statistics.num_values == 0
                if column.path_in_schema in dates and not empty:
                    ends.append(pd.Timestamp(column.statistics.max))
        last = max(ends)
    except (pa.ArrowInvalid, AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise SnapshotIntegrityError(f"{path} does not say which dates it holds") from exc
    if not last <= DEVELOPMENT_END:
        raise SnapshotIntegrityError(
            f"{path} holds closed dates, up to {last:%Y-%m-%d}. Research reads only what "
            f"`python -m data.publish` wrote, which ends on {DEVELOPMENT_END:%Y-%m-%d}"
        )


def verify_snapshot(snapshot: Path, *, require_manifest: bool = False) -> dict[str, Any] | None:
    """Verify every pinned file against its immutable manifest.

    Legacy snapshots remain readable so existing research can be migrated, but callers
    deciding whether a snapshot is admissible evidence can require a manifest. A file with
    closed dates is refused before it is hashed, because hashing reads all of it. Each file is
    asked by the name it is opened by: a disk that ignores capitals opens more than a search lists.
    """
    for name in DEVELOPMENT_FILES:
        path = snapshot / f"{name}.parquet"
        if path.exists():
            require_development(path)
    manifest = snapshot_manifest(snapshot)
    if manifest is None:
        if require_manifest:
            raise SnapshotIntegrityError(f"legacy snapshot has no manifest: {snapshot}")
        return None
    listed = set(manifest.get("files") or ())
    expected = {f"{name}.parquet" for name in DEVELOPMENT_FILES}
    if missing := sorted(expected - listed):
        raise SnapshotIntegrityError(f"snapshot manifest omits required files: {missing}")
    # Hashing reads a file whole, and only these have been asked for their dates.
    if unknown := sorted(listed - expected):
        raise SnapshotIntegrityError(f"snapshot manifest lists files nothing reads: {unknown}")
    check_hashes(snapshot, manifest)
    return manifest


def check_hashes(snapshot: Path, manifest: dict[str, Any]) -> None:
    """Read every file of a snapshot in full, and compare it with its manifest."""
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise SnapshotIntegrityError(f"snapshot manifest has no files: {snapshot}")
    for name, expected in files.items():
        path = snapshot / name
        if not path.is_file():
            raise SnapshotIntegrityError(f"snapshot file is missing: {path}")
        actual = _sha256(path)
        if actual != expected.get("sha256"):
            raise SnapshotIntegrityError(f"snapshot file hash mismatch: {path}")
        if path.stat().st_size != expected.get("bytes"):
            raise SnapshotIntegrityError(f"snapshot file size mismatch: {path}")


def newest(directory: Path, made_by: str) -> Path:
    candidates = sorted(p for p in directory.glob("[!.]*") if p.is_dir())
    if not candidates:
        raise FileNotFoundError(f"no snapshot under {directory}. Make one with `{made_by}`")
    return candidates[-1]


def latest_snapshot(directory: Path | None = None) -> Path:
    """The most recent snapshot that research may read."""
    return newest(directory or paths.DEVELOPMENT_DIR, "python -m data.publish")


def load_factors(snapshot: Path) -> pd.DataFrame:
    """The factor returns published with a snapshot, dated by the session they were earned."""
    return _published(snapshot, "factors")


def load_known_membership(snapshot: Path) -> pd.DataFrame:
    """Who was in the index and when, as known on the last day of the development period."""
    return _published(snapshot, "membership").reset_index()


def _published(snapshot: Path, name: str) -> pd.DataFrame:
    path = snapshot / f"{name}.parquet"
    if not path.is_file():
        raise SnapshotIntegrityError(f"{snapshot} has no {name}; run `data.publish`")
    require_development(path)
    return pd.read_parquet(path)


def _content(data: pd.DataFrame | pd.Series) -> str:
    digest = hashlib.sha256(np.asarray(pd.util.hash_pandas_object(data.index)).tobytes())
    if isinstance(data, pd.DataFrame):
        digest.update("\n".join(map(str, data.columns)).encode())
    values = data.to_numpy()
    if values.dtype == object:
        values = np.asarray(pd.util.hash_array(values.ravel()))
    digest.update(str(values.dtype).encode() + np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def fingerprint_inputs(ctx: Context, **others: pd.DataFrame) -> dict[str, str]:
    """A content hash of each input a score or a verdict on `ctx` depends on, by name.

    One per input, so that whoever finds a difference can say which it is. The dates and the
    names, which are the universe, are part of every one of them.
    """
    prints = {name: _content(panel) for name, panel in ctx.panels.items()}
    prints |= {f"market {name}": _content(series) for name, series in ctx.market.items()}
    prints["sectors"] = _content(ctx.sectors)
    prints["smallest sector group"] = str(ctx.min_names_per_sector)
    prints["days before the first score"] = str(ctx.warmup)
    return prints | {name: _content(frame) for name, frame in others.items()}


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
    """Rebuild a Context from a pinned snapshot, which ends with the development period."""
    snapshot = snapshot or latest_snapshot()
    verify_snapshot(snapshot)

    def read(name: str) -> pd.DataFrame:
        return pd.read_parquet(snapshot / f"{name}.parquet")

    raw = {f: read(f) for f in PRICE_FIELDS}

    # Derive at full precision, narrow afterwards. An earlier version narrowed first, to
    # keep the load peak down, and that silently cost the range-based variance
    # estimators: they are differences of logs of nearby quantities, so `ln(H/L)` on a
    # narrow bar leaves few significant digits in float32 and the squared term fewer
    # still. `derive` now forces float64 internally as well, so the guarantee does not
    # depend on this caller getting the order right.
    panels = with_derived(raw, dtype=dtype, exact=EXACT_PANELS)
    if dtype:
        panels = {
            name: frame if name in EXACT_PANELS else frame.astype(np.dtype(dtype))
            for name, frame in panels.items()
        }
    sectors = read("sectors")
    # The pinned market frame carries whatever was fetched (VIX); the derived series are
    # computed from the panels, so a snapshot predating them still gains them.
    stored = read("market")
    market = {name: stored[name] for name in stored.columns}
    market.update(market_context(panels["close"], sectors.notna()))
    return Context(
        panels=panels,
        market=market,
        sectors=sectors,
        min_names_per_sector=min_names_per_sector,
    )
