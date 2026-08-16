#!/usr/bin/env bash
# W15 — rent the box, measure it, then decide.
#
# Every cost number in the build plan rests on a per-candidate scoring time measured on a
# laptop and an assumed parallel efficiency of 0.75. This replaces both with observations,
# and reports the only figure that decides instance choice: cost per 10,000 unique
# candidates.
#
# The measurement itself lives in `deploy/benchmark.py` — a module, so it can be imported
# and tested. It used to be an inline heredoc here, which is why it silently did not work.
set -euo pipefail
cd "$(dirname "$0")/.."

# Distinct candidates *per worker*, so every row costs about the same wall time. A fixed
# total made the one-worker row take hours, which is why the old sweep could never have
# finished inside the hour this script is named for.
BUDGET_PER_WORKER="${BUDGET_PER_WORKER:-200}"
RATE="${RATE:-2.00}"                     # dollars per hour for this instance
WORKERS="${WORKERS:-1 2 4 8 16 32}"
PYTHON="${PYTHON:-python}"

cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
echo "host: $(uname -srm)  cores: ${cores}"
if command -v lscpu >/dev/null 2>&1; then
    # A "vCPU" is not always a core. Two threads per core halves the sizing.
    lscpu | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket' || true
fi
echo "budget: ${BUDGET_PER_WORKER} candidates per worker   rate: \$${RATE}/hour"
echo

printf "%-8s %-8s %-9s %-11s %-9s %-11s %-12s\n" \
    "workers" "trials" "seconds" "cand/sec" "peak GiB" "efficiency" "\$/10k cand"

for w in $WORKERS; do
    "$PYTHON" -m deploy.benchmark \
        --workers "$w" \
        --budget-per-worker "$BUDGET_PER_WORKER" \
        --rate "$RATE" \
    | awk -F'\t' '{printf "%-8s %-8s %-9s %-11s %-9s %-11s %-12s\n", $1,$2,$3,$4,$5,$6,$7}'
done

cat <<'MESSAGE'

Read three columns together:

  $/10k cand   the comparison unit across instance types. Wall time flatters the bigger
               box by construction; this says whether the extra cores earned their price.
  efficiency   share of the pool that was busy. Below ~0.7 the workers were idle, which
               on a wide machine almost always means the batch is too small to fill them
               — raise the population rather than renting more cores.
  peak GiB     per-worker memory. Multiply by the worker count to size the next box.

Choose the worker count at the efficiency knee, not the advertised vCPU count, and record
the winning row in docs/STATE.md before authorising W1 at scale.
MESSAGE
