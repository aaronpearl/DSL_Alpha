#!/usr/bin/env bash
# W15 — rent the box, measure it, then decide.
#
# Every cost number in the blueprint rests on a per-candidate scoring time measured on a
# laptop and an assumed parallel efficiency of 0.75. This replaces both with observations,
# and reports the figure that decides instance choice: cost per 10,000 unique candidates.
#
# The measurement itself lives in `deploy/benchmark.py` — a module, so it can be imported
# and tested. It used to be an inline heredoc here, which is why it silently did not work.
set -euo pipefail
cd "$(dirname "$0")/.."

# MODE=fixed scores an identical, hash-verified corpus at every width. That is the only way
# to read a scaling curve: the rows then differ solely in width, so a change in wall time
# is a property of the machine rather than of the workload.
#
# MODE=capacity scales the corpus with the pool for roughly constant wall time per row,
# answering "what does an hour of this machine buy" without claiming corpus identity.
MODE="${MODE:-fixed}"
CORPUS="${CORPUS:-200}"                        # fixed mode: candidates per row
BUDGET_PER_WORKER="${BUDGET_PER_WORKER:-200}"  # capacity mode: candidates per worker
RATE="${RATE:-2.00}"                           # dollars per hour for this instance
WORKERS="${WORKERS:-1 2 4 8 16 32}"
PYTHON="${PYTHON:-python}"
# Scoring matches production — the factor residual — unless RAW_IC=1 asks otherwise. A
# benchmark on the cheaper objective under-prices the campaign it exists to size.
RAW_IC="${RAW_IC:-}"

cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
echo "host: $(uname -srm)  logical CPUs: ${cores}"
if command -v lscpu >/dev/null 2>&1; then
    # A "vCPU" is not always a core. Two threads per core halves every sizing number.
    lscpu | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket' || true
fi
if [ -n "$RAW_IC" ]; then
    echo "objective: RAW IC (diagnostic; production scores the factor residual)"
fi
echo "mode: ${MODE}   rate: \$${RATE}/hour"
echo

printf "%-8s %-8s %-9s %-10s %-10s %-10s %-11s %-18s %-11s\n" \
    "workers" "trials" "seconds" "cand/sec" "poolGiB" "workerGiB" "efficiency" "corpus" "\$/10k"

for w in $WORKERS; do
    args=(--workers "$w" --mode "$MODE" --rate "$RATE")
    if [ "$MODE" = "fixed" ]; then
        args+=(--corpus "$CORPUS")
    else
        args+=(--budget-per-worker "$BUDGET_PER_WORKER")
    fi
    [ -n "$RAW_IC" ] && args+=(--raw-ic)

    "$PYTHON" -m deploy.benchmark "${args[@]}" \
    | awk -F'\t' '{printf "%-8s %-8s %-9s %-10s %-10s %-10s %-11s %-18s %-11s\n", \
                   $1,$2,$3,$4,$5,$6,$7,$8,$9}'
done

cat <<'MESSAGE'

Read four columns together:

  $/10k        the comparison unit across instance types. Wall time flatters the bigger
               box by construction; this says whether the extra cores earned their price.
  efficiency   share of the pool that was busy. Below ~0.7 the workers were idle, which on
               a wide machine almost always means the batch is too small to fill them —
               raise --population rather than renting more cores.
  poolGiB      aggregate peak across parent and all workers. This decides whether the
               configuration fits; keep it under ~75% of RAM so the OS, PostgreSQL and
               page cache have somewhere to live.
  workerGiB    the heaviest single worker. This is the multiplier for the next machine.

In fixed mode every row must show the SAME corpus hash. A differing hash means the rows
scored different work and no speedup can be read from them.

Choose the worker count at the efficiency knee, not the advertised vCPU count, and record
the winning row in docs/STATE.md before authorising a campaign at scale.
MESSAGE
