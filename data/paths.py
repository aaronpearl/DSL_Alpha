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
#: Scratch. Gitignored, never a source of truth.
CACHE_DIR = ROOT / "cache"
#: Pinned panel snapshots, one directory per as-of date.
PANEL_DIR = CACHE_DIR / "panels"
#: Raw vendor history, one parquet per symbol.
TIINGO_DIR = CACHE_DIR / "tiingo"
#: Research run state, one JSON per run name.
CHECKPOINT_DIR = CACHE_DIR / "research"
