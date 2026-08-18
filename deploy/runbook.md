# Server runbook

Everything here assumes the hourly model: a box rented for a few hours, used, and
destroyed. That is the pattern the budget was chosen for, and it makes two things
non-optional — inputs must be transferable, and a stopped campaign must be resumable.

## Before renting anything

```bash
docker compose build
docker compose --profile research run --rm research research doctor
```

## First commands on any host, before anything else

```bash
lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\) per core'
free -g
```

**A vCPU is not a core.** If `Thread(s) per core` reads 2, the advertised count is threads
and the physical core count is half of it — every sizing number here halves with it. This
is measured on arrival, never assumed from the product page.

**And RAM, not cores, is what actually limits this workload.** Product listings lead with
the core count; the figure that decides how wide the pool can run is the memory, and on a
dual-EPYC box the two disagree sharply. `benchmark.sh` prints both and then prints the
worker ceiling it derives from them, so this does not have to be done by hand.

## Rent, benchmark, then decide

Every cost figure in `docs/BLUEPRINT.md` rests on `t_c ≈ 1.3 s`
measured on a laptop and an assumed parallel efficiency of 0.75. **Neither has been
observed on rented hardware.** Replace both before authorising a campaign:

```bash
docker compose build
./deploy/prepare.sh
DSL_ALPHA_MEMORY_LIMIT=<most of RAM, e.g. 200G> docker compose --profile benchmark run --rm \
    -e MODE=fixed -e CORPUS=200 -e RATE=<your hourly rate> \
    -e WORKERS="1 2 4 8 16 32 64" benchmark
```

**In the container, not on the host**, and this is not a preference. A host run could not
work on a fresh server — nothing outside the image installs Python or the dependency set —
and if it somehow did, it would measure a different configuration than the one being sized:
different interpreter, unpinned library versions, and no BLAS thread pinning. A cost model
measured somewhere other than where the work happens is not a cost model.

**Raise `DSL_ALPHA_MEMORY_LIMIT` first.** The sweep asks the *cgroup* how much it may use,
so the container's limit decides the worker ceiling — not the machine's RAM. Left at the
6 GiB default, a 256 GiB box would skip every row above the first.

`MODE=fixed` scores an identical, hash-verified corpus at every width, which is what a
scaling curve requires: the rows then differ solely in width. **Every row must print the
same corpus hash**; a differing hash means the rows scored different work and no speedup
can be read from them.

The ladder does not need capping by hand. The script asks the machine for its worker
ceiling before spending anything and skips the widths above it, naming them. Widths above
the ceiling are not a smaller number — they are an `OOMKilled` with no traceback, on the
last and most expensive row, after everything below it has already been paid for.

`MODE=capacity` with `BUDGET_PER_WORKER` remains for the different question of
candidates-per-hour, where every row costs about the same wall time regardless of width
and corpus identity is not asserted.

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

The two numbers that decide the shape:

- **2.32 s per candidate**, single core, raw IC, on the `2026-08-15` panel. The
  factor-orthogonal default costs more. *Not yet re-measured on `2026-08-17`, which is what
  `latest_snapshot()` now loads — the benchmark's first row replaces this figure.*
- **0.54 GiB per loaded context**, and `TRANSIENT_FACTOR = 6.5` on top, so budget
  **~3.5 GiB per worker**.

That factor was 1.8 until `deploy/memory.py` sampled a **3.52 GiB worst worker against a
0.54 GiB context**. The old value, and the "~1 GiB per worker" rule this section used to
state, were wrong by more than 3x **in the direction that kills the run** — a campaign
limited to 3 GiB sized one worker, projected 1.6 GiB, and was `OOMKilled` anyway.

So: **RAM, not cores, sets the worker count**, and it binds far earlier than the old
numbers implied.

| machine | workers memory allows | what the 1.8 factor claimed |
|---|---:|---:|
| 256 GiB / 64 cores | **43** | 157 |
| 128 GiB / 64 cores | **21** | 78 |
| 96 GiB / 48 cores | **16** | 58 |

A 64-core box is **memory-bound at roughly 43 workers**, not core-bound at 64. Buying cores
without the RAM to feed them buys decoration.

6.5 is what has been measured here, not a universal constant — it moves with feature count,
panel length and objective. `benchmark.sh` reports aggregate and per-worker peaks directly,
so **size the next machine from a measured row rather than from this number**, and re-run
skipped widths with `FORCE=1` if the measured `workerGiB` comes in well under it.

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
