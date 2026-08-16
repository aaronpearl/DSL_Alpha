# Server runbook

Everything here assumes the hourly model: a box rented for a few hours, used, and
destroyed. That is the pattern the budget was chosen for, and it makes two things
non-optional — inputs must be transferable, and a stopped campaign must be resumable.

## Before renting anything

```bash
docker compose build
docker compose --profile research run --rm research research doctor
```

## First command on any host, before anything else

```bash
lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core'
```

**A vCPU is not a core.** If `Thread(s) per core` reads 2, the advertised count is threads
and the physical core count is half of it — every sizing number here halves with it. This
is measured on arrival, never assumed from the product page.

## Rent, benchmark, then decide

Every cost figure in `docs/BLUEPRINT_REVIEW_AND_BUILD_PLAN.md` rests on `t_c ≈ 1.3 s`
measured on a laptop and an assumed parallel efficiency of 0.75. **Neither has been
observed on rented hardware.** Replace both before authorising a campaign:

```bash
./deploy/prepare.sh
BUDGET_PER_WORKER=200 RATE=<your hourly rate> WORKERS="1 2 4 8 16 32" ./deploy/benchmark.sh
```

The budget is *per worker*, so every row costs about the same wall time —
`BUDGET_PER_WORKER x t_c` seconds regardless of width. A fixed total made the one-worker
row take hours, which is why the earlier sweep could not have finished inside the hour
this procedure is named for.

Read three columns together: **`$/10k cand`** is the comparison unit across instance
types, **`efficiency`** is the share of the pool that was busy, and **`peak GiB`** sizes
the next box. Choose the worker count at the efficiency knee — where doubling workers
stops halving the time — rather than the advertised vCPU count, and record the winning row
in `docs/STATE.md`.

The break-even against a monthly dedicated box is `monthly_price / hourly_price`: about
125 hours a month at $1/hour and 42 at $3/hour. If campaigns start exceeding that, a
monthly box is cheaper for the same work.

### Judge a machine on price per *physical* core-hour

Divide the hourly rate by the physical core count, not the vCPU count. At the measured
~7.8 core-hours per 10,000 candidates that is the only figure that predicts what a
campaign costs, and it reorders the market sharply: hourly bare metal has come in around
$0.013/core-hour against $0.017 for large cloud spot, $0.03–0.05 for dedicated-vCPU cloud
instances, and $0.067 for a small dedicated-vCPU VM. The cheap-looking small box is
usually the most expensive way to buy the work.

## What to rent

Measured on the `2026-08-15` panel, and the two numbers that decide the shape:

- **2.32 s per candidate**, single core, raw IC. The factor-orthogonal default costs more.
- **0.54 GiB per loaded context**, and `TRANSIENT_FACTOR = 1.8` on top, so budget
  **~1 GiB per worker**.

That gives a hard rule: **RAM, not cores, sets the worker count.** 32 workers need ~31
GiB, 96 need ~93 GiB, 192 need ~187 GiB. `default_processes` sizes the pool against free
memory, so a 192-core box with 128 GiB quietly runs ~120 workers and the rest of the
cores are decorative.

Take dedicated vCPU, never shared or burstable: a campaign holds every core at 100% for
hours, which is exactly what shared plans throttle.

**At 96 or 192 cores, raise the population before blaming the machine.** The search is
synchronous — each generation scores the whole population, then breeds. At
`--population 400` that is ~392 new candidates, which across 192 workers is two per
worker, so the slowest single candidate paces the generation and the pool sits idle. Ten
to twenty candidates per worker is the target, which means **population ≈ 2,000 at 96
workers and ≈ 4,000 at 192**. `python -m research timing` reports the pool efficiency
that says whether this is what is happening.

**Run inside the container.** 192 workers each spawning 192 BLAS threads is catastrophic
and does not degrade gracefully. The `Dockerfile` pins `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `NUMEXPR_NUM_THREADS=1`, and
`tests/test_deployment.py` asserts it. Bare metal without those exports is slower than a
laptop.

At that width, on-demand pricing leaves the $1–3/hour range — so use spot or preemptible
instances. State is checkpointed after every generation and a resumed run reloads the
fitness cache, so a preemption costs minutes rather than the run.

## Transfer the immutable inputs

The repository is private, so push the working tree from the laptop rather than cloning on
the host — no credentials on a machine you are about to destroy, and the exact tree you
tested is the tree that runs.

```bash
ssh server 'mkdir -p /srv/dsl-alpha'
rsync -a --info=progress2 --exclude .venv --exclude data/cache --exclude .git \
    ./ server:/srv/dsl-alpha/
rsync -a --info=progress2 data/cache/panels/  server:/srv/dsl-alpha/data/cache/panels/
rsync -a data/cache/ff_factors.parquet        server:/srv/dsl-alpha/data/cache/
rsync -a data/reference/                      server:/srv/dsl-alpha/data/reference/

ssh server 'cd /srv/dsl-alpha && ./deploy/prepare.sh'
ssh server 'cd /srv/dsl-alpha && docker compose --profile research run --rm research research doctor'
```

Never copy `.venv` — it is hundreds of megabytes of host-architecture binaries that will
not run on the target anyway. The container builds its own.

`prepare.sh` creates `logs/`, generates `secrets/postgres_password`, and **fails loudly if
an immutable input is missing** rather than letting Docker create a directory where a file
belongs. `doctor` reporting the snapshot as found is the check that proves the whole path
works; run it before anything expensive.

Panels, factors and reference data mount read-only, at the paths `data/paths.py` and
`data/factors.py` resolve to. An immutable input a container can rewrite is not immutable —
and one mounted where no code looks is not an input at all.

## Run

```bash
docker compose up -d postgres
docker compose --profile research run --rm research library migrate
docker compose --profile research run --rm research research --seed 0 --events
```

`--events` writes the append-only telemetry log the dashboard follows and the timing
report reads. Without it a campaign leaves no record of what it cost, which is the whole
point of renting the box in the first place.

## Check the pace while it runs

```bash
docker compose --profile research run --rm research research timing --rate 1.00
```

Three readings, in order of what they change:

- **seconds per candidate** — compare against the `$/10k cand` the benchmark predicted.
  Drifting upward mid-rental means the run is more expensive than the instance was
  chosen for.
- **pool efficiency** — below ~0.7 means the workers were idle. On a wide box that is
  almost always a population too small to fill them; raise `--population`, do not rent
  more cores.
- **p90 against median seconds per generation** — a long tail means stragglers, which a
  bigger machine makes worse rather than better.

## Stop

**One `SIGTERM`, then wait.** `stop_grace_period` is 120 s so the atomic checkpoint
completes; `kill -9` loses the generation in flight and, worse, can leave a checkpoint
that verifies but does not match the cache.

```bash
docker stop --time 120 dsl-alpha-research
```

## Before destroying the rental

In this order, because each step depends on the previous one still existing:

1. stop research gracefully and confirm the checkpoint was written;
2. `pg_dump` the library and copy it **off the host**;
3. copy checkpoints and logs off the host;
4. verify the copies open — a backup nobody has read is a hypothesis;
5. record the final cost and the snapshot hash in `docs/STATE.md`;
6. delete provider disks and snapshots explicitly, then confirm billing shows nothing.

Never test a restore over the only copy.

**Powering off does not always stop the bill.** On some providers — Hetzner Cloud among
them — a stopped server is billed at the full rate for as long as it exists, because the
cores and memory stay reserved; only deleting it stops the charge. Detached primary IPv4
addresses bill too. On those providers the teardown is **snapshot → delete server → delete
the IP**, and the snapshot is what preserves the built image and transferred inputs for
next time, for a fraction of a running server. Check which model applies before assuming a
stopped box is a free box; the assumption runs the wrong way on AWS and Hetzner.
