"""Build docs/RESULTS.md from results/, which holds one JSON file per finished run.

    python scripts/results.py            write docs/RESULTS.md
    python scripts/results.py --brief    print one text to give an outside AI

To record a run, add a file with every field in FIELDS and run the script. The files of one
task are numbered in the order of the runs. A detail nobody noted at the time is "not
recorded": never work it out afterwards.

Nothing here can check a run against what really ran, so "synthetic" and "real" are taken on
trust. ST-01 adds the experiment store. From then on real-data runs are read from there, and no
number is kept twice.
"""

import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = (
    "task",
    "tested",
    "date",
    "commit",
    "data",
    "dates_covered",
    "trials",
    "numbers",
    "result",
    "command",
)
ALLOWED = {"data": ("synthetic", "real"), "result": ("pass", "fail", "not recorded")}
#: The day the tag pre-overhaul was set. Every result from before it is void.
OVERHAUL = "2026-12-21"
MAX_LINES = 80

HEAD = """# Results

Built from `results/` by `scripts/results.py`. Do not edit it by hand.

Quote a number from here, not from memory. Each run's file also holds the commit, the days
covered and the exact command. "fail" on old code is the fault being shown before it
was repaired. Nothing from before the tag `pre-overhaul` is here: those results are void.
"""


def once(pairs: list) -> dict:
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError(f"a field is given twice: {[name for name, _ in pairs]}")
    return dict(pairs)


def checked(path: Path, tasks: set) -> dict:
    try:
        run = json.loads(path.read_text(), object_pairs_hook=once)
    except ValueError as error:
        sys.exit(f"{path}: {error}")
    if wrong := sorted(set(run) ^ set(FIELDS)):
        sys.exit(f"{path}: missing or unknown fields: {', '.join(wrong)}")
    if not run["numbers"]:
        sys.exit(f"{path}: numbers is empty")
    for field in FIELDS:
        value = run[field]
        for text in [*value, *value.values()] if field == "numbers" else [value]:
            if not (isinstance(text, str) and text.strip()):
                sys.exit(f'{path}: {field} has an empty text. Write "not recorded" if so.')
            if "\n" in text or ("|" in text and field != "command"):
                sys.exit(f"{path}: {field} may not hold a line break or |, which break the table")
        if field in ALLOWED and value not in ALLOWED[field]:
            sys.exit(f"{path}: {field} must be one of {', '.join(ALLOWED[field])}")
    if run["task"] not in tasks:
        sys.exit(f"{path}: task {run['task']} is not in tasks.json")
    if not re.match(r"[0-9a-f]{7,40}\b|not recorded$", run["commit"]):
        sys.exit(f'{path}: commit must start with a commit hash, or be "not recorded"')
    day = run["date"]
    try:
        past = date.fromisoformat(day).isoformat() == day <= date.today().isoformat()
    except ValueError:
        past = False
    if not past:
        sys.exit(f"{path}: date must be a past day, written like 2026-12-22")
    if day < OVERHAUL:
        sys.exit(f"{path}: from before the tag pre-overhaul, so it is void")
    return {**run, "name": path.stem}


def load(folder: Path = ROOT / "results") -> list:
    """Every recorded run, newest first."""
    tasks = {task["id"] for task in json.loads((ROOT / "tasks.json").read_text())["tasks"]}
    paths = [path for path in folder.iterdir() if path.name != ".DS_Store"]
    if stray := [str(path) for path in paths if not re.fullmatch(r"[\w-]+\.json", path.name)]:
        sys.exit(f"not a result file, so nobody would see it: {', '.join(stray)}")
    runs = [checked(path, tasks) for path in paths]
    return sorted(runs, key=lambda run: (run["date"], run["name"]), reverse=True)


def row(run: dict) -> str:
    numbers = "; ".join(f"{name}: {value}" for name, value in run["numbers"].items())
    link = f"[{run['name']}](../results/{run['name']}.json)"
    cells = (run["date"], link, run["tested"], run["trials"], numbers, run["result"])
    return "| " + " | ".join(cells) + " |"


def page(runs: list) -> str:
    gate = "" if any(run["task"] == "GATE-A" for run in runs) else "GATE-A has not been run yet.\n"
    lines = [HEAD, gate, "| Date | Run | What was tested | Trials | Main numbers | Result |"]
    lines.append("|---|---|---|---|---|---|")
    for data, title in (("real", "Real prices"), ("synthetic", "Made-up (synthetic) prices")):
        rows = [row(run) for run in runs if run["data"] == data]
        lines += [f"| **{title}** | | {'' if rows else 'no result yet'} | | | |", *rows]
    text = "\n".join(line for line in lines if line) + "\n"
    if len(text.splitlines()) > MAX_LINES:
        sys.exit(f"docs/RESULTS.md would pass {MAX_LINES} lines. Join small runs of one task.")
    return text


def brief() -> str:
    documents = [
        (ROOT / f"docs/{name}.md").read_text() for name in ("STATE", "RESULTS", "DECISIONS")
    ]
    tasks = json.loads((ROOT / "tasks.json").read_text())["tasks"]
    listed = "".join(f"- {t['id']}: {t['title']} [{t['status']}]\n" for t in tasks)
    return "\n".join(
        ["Project brief: state, results, decisions, tasks.\n", *documents, "# Tasks\n", listed]
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--brief"]:
        print(brief(), end="")
    elif sys.argv[1:]:
        sys.exit(__doc__)
    else:
        (ROOT / "docs/RESULTS.md").write_text(page(load()))
