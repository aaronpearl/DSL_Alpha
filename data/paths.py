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
#: Full releases, one directory per as-of date. They hold closed dates: only `data.release`
#: writes them and only `data.publish` opens them.
PANEL_DIR = CACHE_DIR / "panels"
#: The same releases up to the end of the development period. What research reads.
DEVELOPMENT_DIR = CACHE_DIR / "development"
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
#: Kept out of `CACHE_DIR`, which holds only inputs, and out of `STATE_DIR`, which holds
#: checkpoints.
LOG_DIR = ROOT.parent / "logs"
