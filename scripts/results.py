"""Build docs/RESULTS.md from results/, which holds one JSON file per finished run.

    python scripts/results.py            write docs/RESULTS.md
    python scripts/results.py --brief    print one text to give an outside AI

To record a run, add a file with every field in FIELDS and run the script. The files of one
task are numbered in the order of the runs. A detail nobody noted at the time is "not
recorded": never work it out afterwards.

ST-01 adds the experiment store. From then on real-data runs are read from there, so that no
number is kept twice.
"""

import json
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
OVERHAUL = date(2026, 12, 21)
MAX_LINES = 80

HEAD = """# Results

Built from `results/` by `scripts/results.py`. Do not edit it by hand.

Every number quoted anywhere must be on this page or in its file, which also holds the commit,
the days covered and the exact command. "fail" on old code is the fault being shown before it
was repaired. Nothing from before the tag `pre-overhaul` is here: those results are void.
"""


def checked(path: Path) -> dict:
    run = json.loads(path.read_text())
    if wrong := sorted(set(run) ^ set(FIELDS)):
        sys.exit(f"{path}: missing or unknown fields: {', '.join(wrong)}")
    numbers = run["numbers"]
    if not numbers or not all(isinstance(v, str) and v for v in numbers.values()):
        sys.exit(f"{path}: numbers needs at least one name with its value as text")
    for field in FIELDS:
        if field != "numbers" and not (isinstance(run[field], str) and run[field].strip()):
            sys.exit(f'{path}: {field} is empty. Write "not recorded" if nobody noted it.')
        if field in ALLOWED and run[field] not in ALLOWED[field]:
            sys.exit(f"{path}: {field} must be one of {', '.join(ALLOWED[field])}")
    try:
        day = date.fromisoformat(run["date"])
    except ValueError:
        sys.exit(f"{path}: date must be a day such as 2026-12-22")
    if day < OVERHAUL:
        sys.exit(f"{path}: from before the tag pre-overhaul, so it is void")
    return {**run, "name": path.stem}


def load(folder: Path = ROOT / "results") -> list:
    """Every recorded run, newest first."""
    runs = [checked(path) for path in folder.glob("*.json")]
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
