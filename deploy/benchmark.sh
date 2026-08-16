#!/usr/bin/env bash
# W15 — rent one hour and measure before committing to anything.
#
# Every cost number in the build plan rests on t_c ~= 1.3s measured on a laptop, and on
# an assumed parallel efficiency of 0.75. Neither has been observed on rented hardware.
# This replaces both with measurements, and reports the only figure that actually decides
# instance choice: cost per 10,000 unique candidates.
set -euo pipefail

BUDGET="${BUDGET:-10000}"
RATE="${RATE:-2.00}"          # dollars per hour for this instance
WORKERS="${WORKERS:-1 2 4 8 16 32}"

echo "host: $(uname -srm)  cores: $(nproc 2>/dev/null || sysctl -n hw.ncpu)"
echo "budget: ${BUDGET} unique candidates   rate: \$${RATE}/hour"
echo

python -m validation.survivorship >/dev/null 2>&1 || true

for w in $WORKERS; do
  start=$(date +%s)
  python - "$w" "$BUDGET" <<'PY'
import sys, time, resource
import numpy as np
from data.panels_io import latest_snapshot, load_context
from backtesting.returns import forward_returns
from search import random_search, split_context
from search.parallel import ParallelEvaluator

workers, budget = int(sys.argv[1]), int(sys.argv[2])
ctx = load_context(latest_snapshot())
train, _, _ = split_context(ctx)
fwd = forward_returns(train.panels["close"], 5)
t0 = time.time()
with ParallelEvaluator(train, fwd, processes=workers) as ev:
    result = random_search(train, fwd, budget=budget, seed=0, evaluator=ev)
elapsed = time.time() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
print(f"{workers}\t{result.trials}\t{elapsed:.1f}\t{result.trials/elapsed:.2f}\t{rss:.0f}")
PY
done | awk -v rate="$RATE" -v budget="$BUDGET" '
  BEGIN { printf "%-8s %-8s %-9s %-12s %-9s %-12s\n", "workers","trials","seconds","cand/sec","peak GiB","$/10k cand" }
  { cost = ($3/3600)*rate*(10000/$2); printf "%-8s %-8s %-9s %-12s %-9s %-12.4f\n", $1,$2,$3,$4,$5,cost }'

echo
echo "Choose the worker count at the efficiency knee, not the advertised vCPU count."
echo "Record the winning row in docs/STATE.md before authorising W1 at scale."
