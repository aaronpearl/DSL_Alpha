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


def test_a_case_taken_out_of_a_test_is_missing(tmp_path):
    dropped = "tests/evidence/test_false_alarms.py::test_false_alarms_are_near_five_percent[0.98]"
    left = [node for node in NODES if node != dropped]
    wrong, lines = gate_a.judge(left, gate_a.outcomes([report(tmp_path / "a.xml", left)]))
    assert wrong == {dropped: "missing"}
    assert lines["false alarms between 2% and 9%"] == "FAIL (missing)"


def test_a_module_that_skipped_itself_is_not_passed_over(tmp_path):
    """Pytest never collects its tests, so only the report knows about it."""
    skipped = report(tmp_path / "b.xml", ["tests/test_new.py::x"], inside="<skipped/>")
    found = gate_a.outcomes([report(tmp_path / "a.xml", NODES), skipped])
    assert gate_a.judge(NODES, found)[0] == {"tests.test_new::x": "skipped"}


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
        "@pytest.mark.parametrize('a', ['p-1', 'b/c.py::d[2]'])\n"
        "def test_x(a): pass\n"
        "class TestZ:\n    def test_w(self): pytest.skip('no')\n"
    )
    command = [gate_a.sys.executable, "-m", "pytest", "-q", "--junitxml=a.xml", "tests"]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    found = gate_a.outcomes([tmp_path / "a.xml"])
    nodes = [
        "tests/test_y.py::test_x[p-1]",
        "tests/test_y.py::test_x[b/c.py::d[2]]",
        "tests/test_y.py::TestZ::test_w",
    ]
    assert found == {
        gate_a.as_reported(nodes[0]): "passed",
        gate_a.as_reported(nodes[1]): "passed",
        gate_a.as_reported(nodes[2]): "skipped",
    }


def test_it_refuses_uncommitted_work(monkeypatch, tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / "new.py").touch()
    monkeypatch.setattr(gate_a, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="clean commit(.|\n)*new.py"):
        gate_a.main()


@pytest.fixture
def project(monkeypatch, tmp_path):
    """A small clean project: `project(source)` commits its tests, `project.run()` is the gate."""

    def git(*command):
        subprocess.run(["git", *command], cwd=tmp_path, check=True, capture_output=True)

    class Project:
        def __call__(self, source):
            (tmp_path / "tests" / "test_y.py").write_text(source)
            self.commit()

        def commit(self):
            git("add", "-A")
            git(
                "-c",
                "user.name=x",
                "-c",
                "user.email=x",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "x",
            )

        def run(self):
            gate_a.main()

    def started():
        raise RuntimeError("the tests started")

    git("init", "-q")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_a(): pass\n")
    (tmp_path / ".gitignore").write_text("__pycache__\n.pytest_cache\ndata\n")
    monkeypatch.setattr(gate_a, "ROOT", tmp_path)
    monkeypatch.setattr(gate_a, "database", started)
    return Project()


THREE_CASES = (
    "import pytest\n"
    "@pytest.mark.parametrize('a', [1, 2])\n"
    "def test_x(a): pass\n"
    "@pytest.mark.slow\n"
    "def test_slow(): pass\n"
    "@pytest.mark.real_data\n"
    "def test_real(): pass\n"
)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (("[1, 2]", "[1]"), "listed, and gone: tests/test_y.py::test_x[2]"),
        (("def test_slow", "def slow"), "listed, and gone: tests/test_y.py::test_slow"),
        (("[1, 2]", "[1, 2, 3]"), "not listed: tests/test_y.py::test_x[3]"),
        (("mark.real_data", "mark.other"), "not listed: tests/test_y.py::test_real"),
        (("import pytest", "import pytest; pytest.skip(allow_module_level=True)"), "test_x[1]"),
    ],
)
def test_the_gate_starts_only_with_exactly_the_tests_in_the_committed_list(project, change, said):
    project(THREE_CASES)
    gate_a.write_list()
    project.commit()
    with pytest.raises(RuntimeError, match="the tests started"):
        project.run()
    kept = gate_a.listed()
    names = ("test_a.py::test_a", "test_y.py::test_slow", "test_y.py::test_x[1]")
    assert kept == [f"tests/{name}" for name in (*names, "test_y.py::test_x[2]")]
    project(THREE_CASES.replace(*change))
    with pytest.raises(SystemExit) as stopped:
        project.run()
    assert said in str(stopped.value)
    assert gate_a.listed() == kept, "the gate may not change the list"


def test_the_gate_does_not_start_without_a_list(project):
    project(THREE_CASES)
    with pytest.raises(FileNotFoundError):
        project.run()
