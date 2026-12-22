"""PreToolUse: refuse the few actions that can destroy evidence. Exit 2 blocks the call.

This is a guard rail against accidents, not a security boundary. The real protection for
the reserve is that no code path can read it (task EV-05).
"""

import json
import os
import re
import sys
from pathlib import Path

BLOCKED_COMMANDS = [
    (r"--segment[= ]+['\"]?holdout", "The reserved segment is closed. Only the owner may open it."),
    (r"\blibrary\s+reset\b", "library reset erases evidence, including reserve-exposure records."),
    (
        r"\b(delete\s+from|truncate|drop\s+table)\b",
        "Evidence rows are never deleted. Supersede them.",
    ),
    (r"\bgit\s+push\b.*(--force\b|\s-f\b)", "No force pushes."),
    (r"\bgit\s+push\b.*\b(main|master)\b", "Push a branch and open a PR. The owner merges."),
    (r"\bgit\s+(add\s+(-A|--all|\.)(\s|$)|commit\s+-\w*a)", "Stage named paths only."),
    (r"\bgit\s+(reset\s+--hard|clean\s+-\w*f)", "This discards work that may not be yours."),
    (r"--no-verify\b", "Do not skip checks."),
]

#: Markdown that may exist. Anything else is how 249 KB of documents happened.
ALLOWED_MARKDOWN = re.compile(
    r"^(CLAUDE\.md|README\.md|MASTER_PLAN\.md|docs/(STATE|CONFORMANCE|OPERATIONS|DECISIONS)\.md"
    r"|docs/spec/(data|dsl)\.md|\.claude/.+\.md)$"
)
FROZEN = {
    "data/reference/thresholds.json": "Frozen legacy record. New calibrations are new rows.",
    "data/reference/quarantined_intervals.csv": "Owner-reviewed data decision. Propose it instead.",
}


def deny(reason: str) -> None:
    print(f"Blocked: {reason}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    event = json.load(sys.stdin)
    tool, given = event.get("tool_name"), event.get("tool_input", {})
    if tool == "Bash":
        command = given.get("command", "")
        for pattern, reason in BLOCKED_COMMANDS:
            if re.search(pattern, command, re.IGNORECASE):
                deny(reason)
        return
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    path = Path(given.get("file_path", "")).resolve()
    if not path.is_relative_to(root):
        return
    relative = path.relative_to(root).as_posix()
    if relative in FROZEN:
        deny(FROZEN[relative])
    new_document = tool == "Write" and path.suffix == ".md" and not path.exists()
    if new_document and not ALLOWED_MARKDOWN.match(relative):
        deny(f"{relative} is not one of the project's documents. Results go in the run store.")


main()
