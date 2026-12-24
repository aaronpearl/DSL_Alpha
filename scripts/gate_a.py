"""Run everything GATE-A asks for on one clean commit. Started by `scripts/check.sh gate-a`.

A deleted test leaves no trace in what pytest collects, so the gate starts only with exactly the
tests in the committed list. `scripts/check.sh list-tests` writes that list; the gate never does.

This is only the command. A gate result is recorded by hand, in a session of its own.

A test that was skipped, or that should exist and does not, fails like one that went wrong:
a gate must not open because its evidence was absent. The database tests run on a server
started here and thrown away, which asks for a password. A server that trusts everybody
would have the password test skipped, and no database of the owner's is touched.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: Every test on made-up prices, one case a line.
TEST_LIST = "tests/synthetic_tests.txt"
#: Parts run at the same time. Each uses two threads and up to 1.5 GB.
WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))

STRATEGY = "tests/evidence/test_final_strategy.py::"
CHAIN = "tests/evidence/test_evidence_chain.py::"


def cases(test: str, *names: object) -> list[str]:
    """Named one by one, so that a case taken out of the test is missing here."""
    return [f"{test}[{name}]" for name in names]


def strategy_cases(test: str, seeds: Iterable[int]) -> list[str]:
    """Both models must run on every prescribed strategy seed."""
    return [f"{STRATEGY}{test}[{seed}-{model}]" for seed in seeds for model in ("trees", "ridge")]


#: The checklist in MASTER_PLAN.md, and the tests that answer each line of it.
CHECKLIST = {
    "noise pools: none accepted, ridge and trees": [
        *strategy_cases("test_twenty_noise_alphas_are_rejected", range(9)),
        *cases(CHAIN + "test_noise_pool_shows_no_edge", *(f"SmallRidge-{i}" for i in range(5))),
        *cases(CHAIN + "test_noise_pool_shows_no_edge", *(f"gbt-{i}" for i in range(1, 5))),
    ],
    "the best 20 of 800 noise signals: none accepted, ridge and trees": [
        *strategy_cases("test_the_luckiest_of_many_noise_alphas_are_rejected", range(6)),
    ],
    "a planted edge: accepted, ridge and trees": [
        *strategy_cases("test_a_planted_edge_is_accepted", (100, 101)),
        *cases(CHAIN + "test_planted_edge_is_found", "SmallRidge", "gbt"),
        *cases(
            CHAIN + "test_the_forecast_is_no_worse_than_the_best_signal_in_it", "SmallRidge", "gbt"
        ),
    ],
    "a pure factor clone is explained": [CHAIN + "test_factor_clone_is_fully_explained"],
    "false alarms between 2% and 9%": [
        *cases(
            "tests/evidence/test_false_alarms.py::test_false_alarms_are_near_five_percent",
            *(0.0, 0.5, 0.9, 0.98, 0.998),
        ),
    ],
    "a forecast for the latest session, and the past stays": [
        CHAIN + "test_latest_date_has_a_forecast_and_labels_were_known",
        CHAIN + "test_future_cannot_change_the_past",
    ],
    "one formula scores the same through every route": ["tests/evidence/test_one_score.py::"],
    "no command opens the reserve": ["tests/evidence/test_reserve_closed.py::"],
    "no reserved row is read (EV-12)": ["tests/evidence/test_reserve_unread.py::"],
    "a study stays apart from later days (EV-09)": ["tests/evidence/test_study_isolation.py::"],
    "judgements are only added (EV-10)": ["tests/evidence/test_judgements.py::"],
    "a resumed run has the inputs it started with (EV-11)": [
        "tests/evidence/test_resume_inputs.py::",
    ],
    "old uses of the reserve keep their dates (EV-13)": [
        "tests/evidence/test_migrating_an_old_library.py::",
    ],
    "a missing comparison rejects (EV-14)": ["tests/test_strategy_tier.py::"],
    "copies are one idea (EV-15)": [
        "tests/evidence/test_ideas_not_copies.py::",
        "tests/evidence/test_admission.py::test_copies_of_a_real_signal_do_not_help_worthless_ones_in",
        "tests/evidence/test_admission.py::test_noisy_copies_of_a_real_signal_do_not_help_worthless_ones_in",
        "tests/evidence/test_admission.py::test_at_most_a_tenth_of_the_signals_let_in_are_worthless",
        "tests/evidence/test_admission.py::test_copies_of_a_known_factor_do_not_let_worthless_signals_in",
    ],
}


def as_reported(node: str) -> str:
    """The name a JUnit report gives to a collected test."""
    test, bracket, case = node.partition("[")  # The name of a case may hold anything.
    path, *names = test.split("::")
    parts = [path.removesuffix(".py").replace("/", "."), *names]
    return "::".join([".".join(parts[:-1]), parts[-1]]) + bracket + case


def outcomes(reports: Iterable[Path]) -> dict[str, str]:
    """What happened to every test in these reports: "passed", or what went wrong instead."""
    found: dict[str, str] = {}
    for report in reports:
        for case in ET.parse(report).iter("testcase"):
            name = f"{case.get('classname')}::{case.get('name')}"
            wrong = [part.tag for part in case if part.tag in ("failure", "error", "skipped")]
            if found.get(name, "passed") == "passed":
                found[name] = wrong[0] if wrong else "passed"
    return found


def judge(collected: Iterable[str], found: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """(every test that did not pass, the state of every line of the checklist)."""
    results = {node: found.get(as_reported(node), "missing") for node in collected}
    wrong = {node: result for node, result in results.items() if result != "passed"}
    # A module that skips itself is reported and never collected.
    known = {as_reported(node) for node in results}
    wrong |= {n: result for n, result in found.items() if result != "passed" and n not in known}
    lines: dict[str, str] = {}
    for line, wanted in CHECKLIST.items():
        bad = []
        for test in wanted:
            answers = [
                result
                for node, result in results.items()
                if node == test or node.startswith(test if test.endswith("::") else f"{test}[")
            ]
            if not answers:
                wrong[test] = "missing"
            bad += [result for result in answers or ["missing"] if result != "passed"]
        lines[line] = f"FAIL ({', '.join(sorted(set(bad)))})" if bad else "pass"
    return wrong, lines


def run(*command: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        command, cwd=ROOT, env=env, check=True, capture_output=True, text=True
    ).stdout


def clean_commit() -> str:
    if changed := run("git", "status", "--porcelain").strip():
        sys.exit(f"gate-a runs on a clean commit. Commit or remove first:\n{changed}")
    return run("git", "rev-parse", "HEAD").strip()


@contextmanager
def database() -> Iterator[str]:
    """An empty PostgreSQL server of our own, which demands a password."""
    with tempfile.TemporaryDirectory(prefix="gate-a-") as name:
        home, password = Path(name), secrets.token_hex(8)
        (home / "password").write_text(password)
        run("initdb", "-D", f"{home}/data", "-U", "postgres", "-A", "scram-sha-256",
            f"--pwfile={home}/password")  # fmt: skip
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        options = f"-p {port} -c listen_addresses=127.0.0.1 -c unix_socket_directories="
        run("pg_ctl", "-D", f"{home}/data", "-w", "-l", f"{home}/log", "-o", options, "start")
        try:
            server = f"postgresql://postgres:{password}@127.0.0.1:{port}"
            run("createdb", f"--maintenance-db={server}/postgres", "gate_a_test")
            yield f"{server}/gate_a_test"
        finally:
            run("pg_ctl", "-D", f"{home}/data", "-w", "-m", "immediate", "stop")


def collect(marks: str) -> list[str]:
    listed = run(sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", marks)
    return [line for line in listed.splitlines() if "::" in line]


def listed() -> list[str]:
    return (ROOT / TEST_LIST).read_text().splitlines()


def write_list() -> None:
    names = sorted(collect("not real_data"))
    (ROOT / TEST_LIST).write_text("\n".join(names) + "\n")
    print(f"{TEST_LIST}: {len(names)} tests. Commit it, so that a removed one shows in the diff.")


def require_the_listed_tests(collected: Iterable[str]) -> None:
    wanted, there = set(listed()), set(collected)
    wrong = [f"listed, and gone: {name}" for name in sorted(wanted - there)]
    wrong += [f"not listed: {name}" for name in sorted(there - wanted)]
    if wrong:
        sys.exit(
            f"FAIL: {len(wrong)} tests differ from {TEST_LIST}. If that is meant, run "
            "`bash scripts/check.sh list-tests` and commit the list:\n" + "\n".join(wrong)
        )


def main() -> None:
    commit = clean_commit()
    collected = collect("not real_data")
    require_the_listed_tests(collected)
    out = ROOT / "data" / "state" / "gate-a" / f"{commit[:7]}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    # The longest first, so that no worker is left alone with one of them at the end.
    slow = sorted(collect("slow and not real_data"), key=lambda node: "test_admission" not in node)
    print(f"commit {commit}: {len(collected)} tests, {len(slow)} of them slow. Results: {out}")

    with database() as dsn:
        env = {
            **os.environ,
            "DSL_ALPHA_TEST_DSN": dsn,
            # The real library is not for a gate on made-up prices.
            "DSL_ALPHA_DSN": "postgresql://127.0.0.1:1/no_such_database_test",
            "OMP_NUM_THREADS": "2",
            "REPORTS": str(out),
        }

        def part(name: str, *command: str) -> tuple[str, int, float]:
            started = time.monotonic()
            with open(out / f"{name}.log", "w") as log:
                code = subprocess.run(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            return name, code, time.monotonic() - started

        with ThreadPoolExecutor(WORKERS) as pool:
            parts = [pool.submit(part, "full", "bash", "scripts/check.sh", "full")]
            for number, node in enumerate(slow):
                label = re.sub(r"\W+", "-", node.split("::", 1)[1]).strip("-")
                name = f"slow-{number:02d}-{label}"
                report = f"--junitxml={out}/{name}.xml"
                parts.append(
                    pool.submit(
                        part, name, sys.executable, "-m", "pytest", "-q", "-s", report, node
                    )
                )
            codes = {}
            for done in as_completed(parts):
                name, codes[name], seconds = done.result()
                print(
                    f"{'pass' if codes[name] == 0 else 'FAIL'}  {seconds:5.0f} s  {name}",
                    flush=True,
                )

    wrong, lines = judge(collected, outcomes(out.glob("*.xml")))
    wrong |= {name: f"exit code {code}" for name, code in codes.items() if code}
    if run("git", "status", "--porcelain") or run("git", "rev-parse", "HEAD").strip() != commit:
        wrong["the commit"] = "changed while the tests ran"
    summary = {"commit": commit, "tests": len(collected), "wrong": wrong, "checklist": lines}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print()
    for line, state in lines.items():
        print(f"{state:<6}{line}")
    for name, reason in wrong.items():
        print(f"  {reason}: {name}")
    print(
        f"\n{commit[:7]}: {'FAIL' if wrong else f'all {len(collected)} tests passed, none skipped'}"
    )
    sys.exit(bool(wrong))


if __name__ == "__main__":
    write_list() if sys.argv[1:] == ["list-tests"] else main()
