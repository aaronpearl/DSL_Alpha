"""Stop: if Python changed, the quick checks must pass before the turn ends."""

import json
import os
import subprocess
import sys

event = json.load(sys.stdin)
root = os.environ.get("CLAUDE_PROJECT_DIR", ".")
if event.get("stop_hook_active"):
    sys.exit(0)  # one automatic retry, then let Claude report the failure honestly
changed = subprocess.run(
    ["git", "status", "--porcelain", "--", "*.py"], cwd=root, capture_output=True, text=True
).stdout.strip()
if not changed:
    sys.exit(0)
check = subprocess.run(
    ["bash", "scripts/check.sh", "quick"], cwd=root, capture_output=True, text=True
)
if check.returncode:
    output = (check.stdout + check.stderr)[-3000:]
    print(f"Quick checks fail:\n{output}", file=sys.stderr)
    print("Fix the cause, or say plainly what fails and why.", file=sys.stderr)
    sys.exit(2)
