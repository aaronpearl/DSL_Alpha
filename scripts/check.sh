#!/usr/bin/env bash
# quick: under two minutes, runs on every Stop.   full: before every PR.
# gate-a: everything GATE-A asks for, on one clean commit.
# list-tests: write the list of tests that gate-a insists on, after adding or removing one.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
if [ "${1:-quick}" = gate-a ]; then
  exec "$PY" scripts/gate_a.py
elif [ "${1:-quick}" = list-tests ]; then
  exec "$PY" scripts/gate_a.py list-tests
fi
"$PY" -m ruff check .
"$PY" -m ruff format --check .
if [ "${1:-quick}" = quick ]; then
  if [ -d tests/evidence ]; then
    "$PY" -m pytest -q -x tests/evidence -m "not slow"
  else
    echo "SKIPPED: tests/evidence is not installed yet (task EV-03)."
  fi
else
  "$PY" -m mypy
  # The same test lane and coverage floor as .github/workflows/tests.yaml. CI also runs the
  # package build, the quick benchmark and the security scans.
  "$PY" -m pytest -q -m "not slow and not postgres and not real_data" \
    ${REPORTS:+"--junitxml=$REPORTS/full-fast.xml"} \
    --cov=dsl --cov=data --cov=backtesting --cov=search \
    --cov=validation --cov=ensemble --cov=library --cov=research \
    --cov=benchmarks \
    --cov-branch --cov-fail-under=81 --cov-report=
  if [ -z "${REPORTS:-}" ]; then
    echo "SKIPPED: slow tests. They use made-up prices; 'check.sh gate-a' runs them."
  fi
  echo "SKIPPED: tests marked real_data. They read the real prices and wait for GATE-B."
  if [ -n "${DSL_ALPHA_TEST_DSN:-}" ]; then
    "$PY" -m pytest -q -m postgres --no-skip-postgres \
      ${REPORTS:+"--junitxml=$REPORTS/full-postgres.xml"}
  else
    echo "SKIPPED: PostgreSQL tests (DSL_ALPHA_TEST_DSN is not set). Say so in the PR."
  fi
fi
