"""PostToolUse: tell Claude when a document has outgrown its line budget."""

import json
import os
import sys
from pathlib import Path

BUDGET = {
    "CLAUDE.md": 80,
    "README.md": 90,
    "docs/STATE.md": 45,
    "docs/CONFORMANCE.md": 90,
    "docs/OPERATIONS.md": 70,
    "docs/DECISIONS.md": 120,
    "docs/RESULTS.md": 80,
    "docs/spec/data.md": 80,
    "docs/spec/dsl.md": 70,
}

event = json.load(sys.stdin)
root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
path = Path(event.get("tool_input", {}).get("file_path", "")).resolve()
if path.is_file() and path.is_relative_to(root):
    name = path.relative_to(root).as_posix()
    lines = len(path.read_text().splitlines())
    if name in BUDGET and lines > BUDGET[name]:
        print(
            f"{name} is {lines} lines; its budget is {BUDGET[name]}. Replace stale text "
            "instead of adding. History belongs in git, numbers in the run store.",
            file=sys.stderr,
        )
        sys.exit(2)
