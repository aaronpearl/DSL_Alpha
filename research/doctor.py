"""Read-only readiness checks for a research run."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import pandas as pd
import psycopg

from data.factors import FACTOR_COLUMNS
from data.panels_io import (
    SnapshotIntegrityError,
    latest_snapshot,
    load_factors,
    verify_snapshot,
)
from library import LibraryError, connect, require_current_schema


class Readiness(IntEnum):
    """Process exit codes ordered by operational severity."""

    READY = 0
    DEGRADED = 1
    UNSAFE = 2


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: Readiness
    detail: str


def _available_memory_bytes() -> int | None:
    """Best-effort physical-memory estimate without an optional dependency."""
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def run_checks(
    *,
    panel_directory: Path | None = None,
    dsn: str | None = None,
    require_database: bool = True,
    minimum_memory_bytes: int = 2 * 1024**3,
) -> list[DoctorCheck]:
    """Inspect prerequisites without modifying snapshots, factors, or the database."""
    checks: list[DoctorCheck] = []
    try:
        snapshot = latest_snapshot(panel_directory)
        manifest = verify_snapshot(snapshot, require_manifest=True)
        if manifest is None:
            raise SnapshotIntegrityError(f"snapshot has no manifest: {snapshot}")
        checks.append(
            DoctorCheck(
                "snapshot",
                Readiness.READY,
                f"{snapshot.name}, schema {manifest['schema_version']}",
            )
        )
        quality = manifest.get("data_quality", {})
        if quality.get("release_passed", False):
            checks.append(DoctorCheck("data-quality", Readiness.READY, "release passed"))
        else:
            checks.append(
                DoctorCheck(
                    "data-quality",
                    Readiness.UNSAFE,
                    quality.get("reason", "cross-source validation failed"),
                )
            )
        factors = load_factors(snapshot)
        missing = sorted(set(FACTOR_COLUMNS).difference(factors.columns))
        start, end = pd.Timestamp(manifest["start_date"]), pd.Timestamp(manifest["end_date"])
        overlap = factors.loc[start:end].dropna(how="all")
        status = Readiness.READY if len(overlap) and not missing else Readiness.UNSAFE
        detail = f"missing columns: {missing}" if missing else f"{len(overlap)} overlapping rows"
        checks.append(DoctorCheck("factors", status, detail))
    except (OSError, SnapshotIntegrityError, KeyError) as exc:
        checks.append(DoctorCheck("snapshot", Readiness.UNSAFE, str(exc)))

    if require_database:
        connection = None
        try:
            connection = connect(dsn) if dsn is not None else connect()
            version = require_current_schema(connection)
            connection.execute("SELECT 1 FROM data_snapshot LIMIT 1")
            connection.rollback()
            checks.append(DoctorCheck("database", Readiness.READY, f"schema version {version}"))
        except (LibraryError, psycopg.Error) as exc:
            checks.append(DoctorCheck("database", Readiness.UNSAFE, str(exc)))
        finally:
            if connection is not None:
                connection.close()
    else:
        checks.append(DoctorCheck("database", Readiness.DEGRADED, "disabled by request"))

    available = _available_memory_bytes()
    if available is None:
        checks.append(DoctorCheck("memory", Readiness.DEGRADED, "available memory unknown"))
    else:
        status = Readiness.READY if available >= minimum_memory_bytes else Readiness.UNSAFE
        checks.append(DoctorCheck("memory", status, f"{available / 1024**3:.1f} GiB available"))
    return checks


def doctor_exit_code(checks: list[DoctorCheck]) -> int:
    return int(max((check.status for check in checks), default=Readiness.READY))


def format_report(checks: list[DoctorCheck]) -> str:
    overall = Readiness(doctor_exit_code(checks)).name.lower()
    lines = [f"research readiness: {overall}"]
    lines.extend(
        f"[{check.status.name.lower():8}] {check.name}: {check.detail}" for check in checks
    )
    return "\n".join(lines)
