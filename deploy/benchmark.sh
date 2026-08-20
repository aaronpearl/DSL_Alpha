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

# One BLAS thread per process, set here rather than inherited.
#
# The `Dockerfile` pins these and `tests/test_deployment.py` asserts it, but this script
# was documented to run on the *host*, where nothing sets them — so the tool whose entire
# purpose is a trustworthy cost model ran in the one configuration this project's own
# runbook calls untrustworthy. A pip-installed numpy on Linux links OpenBLAS, which
# defaults to one thread per core: 32 worker processes on a 64-core box then ask for 2,048
# threads, and oversubscription of that order does not degrade gracefully.
#
# A measurement tool controls its own environment. Exported unconditionally rather than
# with `:-` defaults, because the point is that no caller can hand this script a
# configuration that quietly invalidates its output.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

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

# Persist the results here, rather than leaving it to whoever runs this.
#
# An hour of paid compute produces exactly one artefact, and this script used to print it to
# stdout and nothing else — so it survived only if the operator remembered `| tee`, and only
# until someone pointed a `>` at the same path. That is what happened: a completed sweep was
# truncated by a restart command before anyone had read it, and an hour was spent twice.
#
# `logs/` is a mounted volume, so it outlives the `--rm` container. Timestamped so a re-run
# cannot collide with an earlier one, and an existing file is refused rather than appended to
# or overwritten — snapshots in this project are immutable because they are evidence, and a
# benchmark row is evidence every later cost decision cites.
mkdir -p logs
RESULTS="${RESULTS:-logs/benchmark-$(date -u +%Y%m%dT%H%M%SZ).log}"
if [ -e "$RESULTS" ]; then
    echo "benchmark: $RESULTS already exists; results are immutable. Set RESULTS= to another path." >&2
    exit 1
fi
# `tee` rather than a plain redirect: the operator watching the run still sees every row as
# it lands, which is the whole reason anyone sits with it.
exec > >(tee -a "$RESULTS") 2>&1
echo "results: $RESULTS"

# `--all`, because GNU nproc honours OMP_NUM_THREADS — which this script exports as 1 a few
# lines above for the BLAS pinning. A bare `nproc` therefore reported "logical CPUs: 1" on a
# 128-thread machine, in the permanent record of a 64-core scaling curve, and defeated the
# vCPU-versus-core comparison the next few lines exist to make. Measured: with
# OMP_NUM_THREADS=1, `nproc` returns 1 and `nproc --all` returns the true count.
cores=$(nproc --all 2>/dev/null || sysctl -n hw.ncpu)
echo "host: $(uname -srm)  logical CPUs: ${cores}"
if command -v lscpu >/dev/null 2>&1; then
    # A "vCPU" is not always a core. Two threads per core halves every sizing number.
    lscpu | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket' || true
fi
# RAM, not cores, sets the worker count on this workload, and no product page states it
# reliably. Printed next to the core count so the two are read together.
if command -v free >/dev/null 2>&1; then
    free -g | grep -E '^Mem:' || true
fi
if [ -n "$RAW_IC" ]; then
    echo "objective: RAW IC (diagnostic; production scores the factor residual)"
fi
echo "mode: ${MODE}   rate: \$${RATE}/hour"

# Ask the machine how wide it can go *before* spending anything, and say so. Nothing used
# to check this: a row is run at exactly the width asked for, so a ladder ending in 64 on a
# box that can hold 43 was OOM-killed on its last and most expensive row, after every
# cheaper row had already been paid for. FORCE=1 runs the full ladder anyway, which is how
# the per-worker estimate gets corrected by measurement rather than assumed forever.
common=()
[ -n "${SNAPSHOT:-}" ] && common+=(--snapshot "$SNAPSHOT")
[ -n "$RAW_IC" ] && common+=(--raw-ic)

ceiling=$("$PYTHON" -m deploy.benchmark --ceiling "${common[@]}")
echo "memory ceiling: ${ceiling} workers for this snapshot on this machine"
echo

printf "%-8s %-8s %-9s %-10s %-10s %-10s %-11s %-18s %-11s\n" \
    "workers" "trials" "seconds" "cand/sec" "poolGiB" "workerGiB" "efficiency" "corpus" "\$/10k"

for w in $WORKERS; do
    if [ -z "${FORCE:-}" ] && [ "$ceiling" != "unknown" ] && [ "$w" -gt "$ceiling" ]; then
        printf '%-8s %s\n' "$w" "skipped: above the ${ceiling}-worker memory ceiling (FORCE=1 to run it)"
        continue
    fi
    args=(--workers "$w" --mode "$MODE" --rate "$RATE" "${common[@]}")
    [ -n "${FORCE:-}" ] && args+=(--force)
    if [ "$MODE" = "fixed" ]; then
        args+=(--corpus "$CORPUS")
    else
        args+=(--budget-per-worker "$BUDGET_PER_WORKER")
    fi

    # Captured rather than piped so a refusal can be told from a crash. Exit 3 means the
    # row does not fit — worth reporting and carrying on, since the rows below it are
    # still a scaling curve. Anything else is a real failure and stops the sweep.
    status=0
    row=$("$PYTHON" -m deploy.benchmark "${args[@]}") || status=$?
    if [ "$status" = 0 ]; then
        printf '%s\n' "$row" \
        | awk -F'\t' '{printf "%-8s %-8s %-9s %-10s %-10s %-10s %-11s %-18s %-11s\n", \
                       $1,$2,$3,$4,$5,$6,$7,$8,$9}'

        # Re-derive the ceiling from what this row actually cost. The starting estimate is
        # `context x TRANSIENT_FACTOR`, and that constant does not travel: 6.5 was measured
        # on a laptop, the same panel in a Linux container peaked at 11.1x, and the gap is
        # in the direction that kills runs. A completed row is a measurement on *this*
        # machine, so from here on the ladder is guarded by observation. It only ever
        # tightens — see `feasible_width`.
        worker_gib=$(printf '%s\n' "$row" | cut -f6)
        if [ "$worker_gib" != "-" ] && [ -z "${FORCE:-}" ]; then
            measured=$("$PYTHON" -m deploy.benchmark --ceiling --worker-gib "$worker_gib" \
                       "${common[@]}")
            if [ "$measured" != "unknown" ] && [ "$measured" != "$ceiling" ]; then
                echo "         ceiling now ${measured} workers, from ${worker_gib} GiB measured here"
                ceiling="$measured"
            fi
        fi
    elif [ "$status" = 3 ]; then
        printf '%-8s %s\n' "$w" "refused: does not fit in memory (reason above)"
    else
        exit "$status"
    fi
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

Widths above the memory ceiling are skipped rather than attempted, because attempting one
costs the row and everything queued behind it. If workerGiB comes in well under the
estimate the ceiling was computed from, re-run those widths with FORCE=1 — the ceiling is
a projection from a measured constant, and this is the tool that corrects it.

Choose the worker count at the efficiency knee, not the advertised vCPU count, and record
the winning row in docs/STATE.md before authorising a campaign at scale.
MESSAGE
