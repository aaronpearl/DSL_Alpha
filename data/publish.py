"""Cut a full download at the end of the development period.

    python -m data.publish

The prices, sectors and market series of a release, the factor returns and the index membership
are written once more with nothing after the development period in them: no later day, and no
name that is only there because of one. Every other command opens only those files. This is the
only code that opens the full ones after they are built, and it computes nothing from them.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from .factors import FACTOR_CACHE, FACTOR_COLUMNS
from .panels import (
    MEMBERSHIP_TABLE,
    code_version,
    known_membership,
    load_membership,
    write_snapshot,
)
from .panels_io import (
    DEVELOPMENT_END,
    PRICE_FIELDS,
    SNAPSHOT_MANIFEST,
    SNAPSHOT_SCHEMA_VERSION,
    SnapshotIntegrityError,
    check_hashes,
    newest,
    snapshot_manifest,
)
from .paths import DEVELOPMENT_DIR, PANEL_DIR


def publish_development(
    full: Path, factor_file: Path, membership_file: Path, directory: Path
) -> Path:
    """Write the development part of `full` and of the two other files as one new snapshot."""
    manifest = snapshot_manifest(full)
    if manifest is None:
        raise SnapshotIntegrityError(f"{full} has no manifest; build it with `data.release`")
    check_hashes(full, manifest)

    members = load_membership(membership_file)
    known = known_membership(members, DEVELOPMENT_END)
    frames = {"membership": known.set_index("start_date").sort_index()}
    for name in (*PRICE_FIELDS, "sectors", "market", "factors"):
        path = factor_file if name == "factors" else full / f"{name}.parquet"
        frames[name] = pd.read_parquet(path).loc[:DEVELOPMENT_END]
        if frames[name].empty:
            raise SnapshotIntegrityError(f"{path} has nothing up to {DEVELOPMENT_END:%Y-%m-%d}")
    missing = sorted(set(FACTOR_COLUMNS).difference(frames["factors"].columns))
    if missing:
        raise SnapshotIntegrityError(f"{factor_file} has no {', '.join(missing)}")

    # A name that joins the index later has prices from before. Its column would say so, and it
    # shifts whatever samples the cells of a panel. So does the empty column of a name without
    # one price by then.
    later = set(members["ticker"]) - set(known["ticker"])
    closes = frames["close"]
    there = [name for name in closes if name not in later and closes[name].notna().any()]
    for name in (*PRICE_FIELDS, "sectors"):
        frames[name] = frames[name][there]

    close = frames["close"]
    # Only whether the release passed, and why not. Its other numbers cover the closed years.
    quality: dict[str, Any] = manifest.get("data_quality", {})
    return write_snapshot(
        directory / full.name,
        frames,
        {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "code_version": code_version(),
            "as_of": manifest["as_of"],
            "start_date": close.index[0].date().isoformat(),
            "end_date": close.index[-1].date().isoformat(),
            "n_dates": len(close.index),
            "n_tickers": len(close.columns),
            "made_from": hashlib.sha256((full / SNAPSHOT_MANIFEST).read_bytes()).hexdigest(),
            "data_quality": {
                name: quality[name] for name in ("release_passed", "reason") if name in quality
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m data.publish",
        description="Write the files that research reads: a release up to the development end.",
    )
    parser.add_argument("--release", type=Path, help="a full snapshot; defaults to the newest")
    args = parser.parse_args()
    full = args.release or newest(PANEL_DIR, "python -m data.release")
    target = publish_development(full, FACTOR_CACHE, MEMBERSHIP_TABLE, DEVELOPMENT_DIR)
    print(f"published {target}, which ends on {DEVELOPMENT_END:%Y-%m-%d}")


if __name__ == "__main__":
    main()
