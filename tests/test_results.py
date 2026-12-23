"""docs/RESULTS.md says what the files in results/ say, and the brief holds nothing else."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import results

ROOT = Path(__file__).resolve().parent.parent

RUN = {
    "task": "EV-04",
    "tested": "twenty worthless signals",
    "date": "2026-12-22",
    "commit": "42f6886",
    "data": "synthetic",
    "dates_covered": "not recorded",
    "trials": "1 set",
    "numbers": {"net Sharpe": "+3.34"},
    "result": "fail",
    "command": "python -m pytest tests/evidence/test_final_strategy.py",
}


def stored(folder, **runs):
    for name, changes in runs.items():
        run = {k: v for k, v in {**RUN, **changes}.items() if v is not None}
        (folder / f"{name}.json").write_text(json.dumps(run))
    return results.load(folder)


def test_the_page_matches_the_files():
    page = (ROOT / "docs/RESULTS.md").read_text()
    assert page == results.page(results.load()), "run python scripts/results.py"


def test_every_run_is_on_the_page_failures_included():
    runs = results.load()
    page = results.page(runs)
    assert all(f"results/{run['name']}.json" in page for run in runs)
    assert {"pass", "fail"} <= {run["result"] for run in runs}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"command": None}, "command"),
        ({"commit": ""}, "commit"),
        ({"numbers": {}}, "numbers"),
        ({"numbers": {"net Sharpe": None}}, "numbers"),
        ({"numbers": {"net Sharpe": " "}}, "numbers"),
        ({"numbers": {"": "+3.34"}}, "numbers"),
        ({"note": "extra"}, "note"),
        ({"data": "made up"}, "data"),
        ({"result": "good"}, "result"),
        ({"date": "not recorded"}, "date"),
        ({"date": "2026-09-04"}, "pre-overhaul"),
        ({"date": "20261222"}, "date"),
        ({"date": "2999-01-01"}, "date"),
        ({"date": "2026-11-31"}, "date must be"),
        ({"task": "gate-a"}, "task"),
        ({"commit": "the latest one"}, "commit"),
        # Either would write its own row, or its own heading, on the page.
        ({"tested": "one | pass |"}, "tested"),
        ({"tested": "one\n| **Real prices** |"}, "tested"),
        ({"numbers": {"net Sharpe": "+3.34 | pass"}}, "numbers"),
    ],
)
def test_a_run_with_a_gap_is_refused(tmp_path, changes, message):
    with pytest.raises(SystemExit, match=message):
        stored(tmp_path, one=changes)


def test_a_field_given_twice_is_refused(tmp_path):
    (tmp_path / "one.json").write_text(json.dumps(RUN)[:-1] + ', "result": "pass"}')
    with pytest.raises(SystemExit, match="result"):
        results.load(tmp_path)


@pytest.mark.parametrize(
    "name", ["one.JSON", "more/one.json", "one.txt", ".one.json", "a | b.json"]
)
def test_a_file_that_would_be_left_out_is_an_error(tmp_path, name):
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_text(json.dumps(RUN))
    with pytest.raises(SystemExit, match="not a result"):
        results.load(tmp_path)


def test_real_and_synthetic_runs_stand_apart_newest_first(tmp_path):
    runs = stored(
        tmp_path,
        old={"date": "2026-12-21"},
        new={"date": "2026-12-23"},
        real={"date": "2026-12-22", "data": "real"},
    )
    page = results.page(runs)
    places = [
        page.index(x) for x in ("Real prices", "real.json", "Made-up", "new.json", "old.json")
    ]
    assert places == sorted(places)


def test_gate_a_is_shown_as_not_run_until_it_has_a_file(tmp_path):
    assert "GATE-A has not been run yet" in results.page(stored(tmp_path, one={}))
    assert "not been run" not in results.page(stored(tmp_path, gate={"task": "GATE-A"}))


def test_a_page_that_outgrows_its_limit_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="80 lines"):
        results.page(stored(tmp_path, **{f"run{n}": {} for n in range(80)}))


def test_the_brief_holds_the_three_documents_and_the_task_list_only():
    done = subprocess.run(
        [sys.executable, "scripts/results.py", "--brief"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    left = done.stdout
    for name in ("STATE", "RESULTS", "DECISIONS"):
        text = (ROOT / f"docs/{name}.md").read_text()
        assert text in left
        left = left.replace(text, "")
    for task in json.loads((ROOT / "tasks.json").read_text())["tasks"]:
        line = f"- {task['id']}: {task['title']} [{task['status']}]\n"
        assert line in left
        left = left.replace(line, "")
    assert len(left.split()) < 60, f"the brief holds more than was asked: {left}"
