#!/usr/bin/env bash
# quick: under two minutes, runs on every Stop.   full: before every PR.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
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
  "$PY" -m pytest -q -m "not slow and not postgres" \
    --cov=dsl --cov=data --cov=backtesting --cov=search \
    --cov=validation --cov=ensemble --cov=library --cov=research \
    --cov=dashboard --cov=deploy --cov=benchmarks \
    --cov-branch --cov-fail-under=81 --cov-report=
  echo "SKIPPED: slow tests. They read the real price snapshot, and CI does not run them."
  if [ -n "${DSL_ALPHA_TEST_DSN:-}" ]; then
    "$PY" -m pytest -q -m postgres --no-skip-postgres
  else
    echo "SKIPPED: PostgreSQL tests (DSL_ALPHA_TEST_DSN is not set). Say so in the PR."
  fi
fi
