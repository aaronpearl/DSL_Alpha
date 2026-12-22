"""SessionStart: put the current state in front of Claude, also after a compaction."""

import json
import os
import subprocess
from pathlib import Path

root = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return done.stdout.strip()


state = root / "docs" / "STATE.md"
if state.exists():
    print(state.read_text())
tasks = root / "tasks.json"
if tasks.exists():
    items = json.loads(tasks.read_text())["tasks"]
    done = {t["id"] for t in items if t["status"] in ("done", "dropped")}
    print(f"Tasks closed: {len(done)}/{len(items)}")
    ready = [t for t in items if t["id"] not in done and set(t["needs"]) <= done]
    for task in ready[:3]:
        print(f"- ready: {task['id']} [{task['status']}] {task['title']}")
print("Branch:", git("branch", "--show-current"))
print("Uncommitted:\n" + (git("status", "--short") or "none"))
print("Recent commits:\n" + git("log", "--oneline", "-5"))
