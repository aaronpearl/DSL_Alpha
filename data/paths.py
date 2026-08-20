"""Where cached artefacts live.

A single module for these constants so that the layers which *write* them and the layers
which *clear* them do not have to import each other. `library/reset.py` needs to know
where run checkpoints are in order to delete them, and taking that from `research/runner`
made the library depend on the orchestration layer that depends on the library — a cycle
whose only content was one path string.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parent

#: Immutable inputs. Built once, verified by manifest at load, never written during a run.
#: Gitignored, never a source of truth.
CACHE_DIR = ROOT / "cache"
#: Pinned panel snapshots, one directory per as-of date.
PANEL_DIR = CACHE_DIR / "panels"
#: Raw vendor history, one parquet per symbol.
TIINGO_DIR = CACHE_DIR / "tiingo"

#: Mutable run state, deliberately **outside** `CACHE_DIR`.
#:
#: Checkpoints used to live at `cache/research`, which mixed the one thing a running
#: campaign writes in among the things it must never write. Containerising made the
#: consequence concrete: mounting inputs read-only *inside* a writable volume left Docker
#: creating the nested mount points as root, so the volume root was root-owned and the
#: non-root process could not write its checkpoints at all — a campaign that runs for
#: hours and saves nothing, discovered only when it needed to resume.
#:
#: Separating them means the whole input directory can be mounted read-only, which is a
#: stronger guarantee than mounting parts of it, and the state directory has no nested
#: mounts to confuse ownership.
STATE_DIR = ROOT / "state"
#: Research run state, one JSON per run name.
CHECKPOINT_DIR = STATE_DIR / "research"

#: Logs and telemetry, at the repository root rather than under `data/`.
#:
#: These were at `cache/logs`, inside the immutable inputs — so a containerised campaign
#: died on its first line with `Read-only file system`, and Compose was mounting a log
#: volume at a path no code wrote to. Kept out of `STATE_DIR` as well, so the dashboard can
#: be given the logs alone: it has no business reading checkpoints, and a mount nested
#: inside the state volume would reintroduce the root-owned mount point that cost the
#: checkpoints their write access.
LOG_DIR = ROOT.parent / "logs"
