"""`scripts/check.sh gate-a` may not say yes when some of its evidence is absent."""

import subprocess

import pytest

from scripts import gate_a

WANTED = [prefix for prefixes in gate_a.CHECKLIST.values() for prefix in prefixes]
NODES = [prefix + "test_x" if prefix.endswith("::") else prefix for prefix in WANTED]


def report(path, nodes, inside=""):
    cases = ""
    for node in nodes:
        classname, name = gate_a.as_reported(node).split("::")
        cases += f'<testcase classname="{classname}" name="{name}">{inside}</testcase>'
    path.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    return path


def test_all_of_it_passed(tmp_path):
    found = gate_a.outcomes([report(tmp_path / "a.xml", NODES)])
    wrong, lines = gate_a.judge(NODES, found)
    assert not wrong and set(lines.values()) == {"pass"}


@pytest.mark.parametrize("state", ["skipped", "failure", "error", "missing"])
def test_one_that_did_not_pass_fails_its_line(tmp_path, state):
    reports = [report(tmp_path / "a.xml", NODES[1:])]
    if state != "missing":
        reports.append(report(tmp_path / "b.xml", NODES[:1], inside=f"<{state}/>"))
    wrong, lines = gate_a.judge(NODES, gate_a.outcomes(reports))
    assert wrong == {NODES[0]: state}
    assert list(lines.values())[0] == f"FAIL ({state})"


def test_a_line_whose_test_was_deleted_fails(tmp_path):
    found = gate_a.outcomes([report(tmp_path / "a.xml", NODES)])
    wrong, lines = gate_a.judge(NODES[1:], found)
    assert list(wrong.values()) == ["missing"]
    assert list(lines.values())[0] == "FAIL (missing)"


def test_the_noise_line_requires_both_models(tmp_path):
    prefix = gate_a.STRATEGY + "test_twenty_noise_alphas_are_rejected"
    missing = prefix + "[0-ridge]"
    collected = [node for node in NODES if not node.startswith(prefix)]
    collected.extend(
        f"{prefix}[{seed}-{model}]"
        for seed in range(9)
        for model in ("trees", "ridge")
        if f"{prefix}[{seed}-{model}]" != missing
    )
    found = gate_a.outcomes([report(tmp_path / "trees-only-for-seed-zero.xml", collected)])
    wrong, lines = gate_a.judge(collected, found)
    assert wrong == {missing: "missing"}
    assert lines["noise pools: none accepted, ridge and trees"] == "FAIL (missing)"


def test_the_names_are_the_ones_pytest_reports(tmp_path):
    """Otherwise every test would be missing."""
    (tmp_path / "tests").mkdir()
    file = tmp_path / "tests" / "test_y.py"
    file.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('a', ['p-1'])\n"
        "def test_x(a): pass\n"
        "class TestZ:\n    def test_w(self): pytest.skip('no')\n"
    )
    command = [gate_a.sys.executable, "-m", "pytest", "-q", "--junitxml=a.xml", "tests"]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    found = gate_a.outcomes([tmp_path / "a.xml"])
    nodes = ["tests/test_y.py::test_x[p-1]", "tests/test_y.py::TestZ::test_w"]
    assert found == {
        gate_a.as_reported(nodes[0]): "passed",
        gate_a.as_reported(nodes[1]): "skipped",
    }


def test_it_refuses_uncommitted_work(monkeypatch, tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / "new.py").touch()
    monkeypatch.setattr(gate_a, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="clean commit(.|\n)*new.py"):
        gate_a.main()
