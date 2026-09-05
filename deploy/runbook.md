# Server runbook

Everything here assumes the hourly model: a box rented for a few hours, used, and
destroyed. That is the pattern the budget was chosen for, and it makes two things
non-optional — inputs must be transferable, and a stopped campaign must be resumable.

## Before renting anything

```bash
docker compose build
docker compose --profile research run --rm research research doctor
```

**Build for the architecture the server is, not the one your laptop is.** On Apple Silicon
the command above produces a `linux/arm64` image, and a rented box is almost always
`x86_64`. That distinction is load-bearing here because the `Dockerfile` installs with
`--require-hashes` and **no fallback** — a wheel missing for the target architecture is a
hard build failure, and Docker is the first thing you do on a machine that bills by the
hour. Prove it locally instead:

```bash
docker buildx build --platform linux/amd64 --target research -t dsl-alpha:amd64-check .
docker run --rm --platform linux/amd64 dsl-alpha:amd64-check research --help
```

Run and passed on 2026-08-19: the hash-locked install resolves on `linux/amd64`, the image
starts, and numpy 2.5.1, pandas 3.0.5, scipy 1.18.0, pyarrow 25.0.0 and scikit-learn 1.9.0
all import with a working BLAS. `requirements-runtime.lock` carries 40-plus hashes per
native package, which is the full set of PyPI distributions across platforms rather than one
architecture's.

Emulated runs print `<jemalloc>: MADV_DONTNEED does not work` — that is QEMU, not a defect,
and it does not appear on real x86_64 hardware.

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

nohup env DSL_ALPHA_MEMORY_LIMIT=<90% of the `total` from `free -g`> \
  docker compose --profile benchmark run --rm \
    -e MODE=fixed -e CORPUS=200 -e RATE=<your hourly rate> \
    -e WORKERS="1 2 4 8 16 32" benchmark >/dev/null 2>&1 &

tail -f logs/benchmark-*.log      # Ctrl-C stops watching, not the run
```

**Detached, because an hour is longer than an SSH session.** `docker compose run` attaches to
your terminal and takes the container down with it — a dropped connection or a closed laptop
kills the sweep partway through the most expensive row. `nohup ... &` survives it, and you can
reattach with `tail -f` as often as you like.

**No `tee`, no `>`.** The script writes its own timestamped results file under `logs/` and
refuses to overwrite an existing one. Persistence used to be the operator's job, and a
completed sweep was once destroyed by a later redirect at the same path before anyone read it.

**A finished container disappears exactly like a killed one.** `--rm` removes both, so
`docker ps` cannot tell you which happened — read the log instead. If it ends with the
"Choose the worker count at the efficiency knee" block, the sweep completed.

**In the container, not on the host**, and this is not a preference. A host run could not
work on a fresh server — nothing outside the image installs Python or the dependency set —
and if it somehow did, it would measure a different configuration than the one being sized:
different interpreter, unpinned library versions, and no BLAS thread pinning. A cost model
measured somewhere other than where the work happens is not a cost model.

**Set `DSL_ALPHA_MEMORY_LIMIT` from `free -g`, not from what you bought.** The rule is
**90% of the `total` column** — 90 rather than 80 because nothing else runs there; the
benchmark service has no database dependency, so PostgreSQL never starts. The sweep asks the
*cgroup* how much it may use, so this value and not the machine's RAM decides the worker
ceiling. Left at the 6 GiB default, a large box skips every row above the first.

Take the number from the machine because the machine is what is true. A box ordered as
512 GB arrived reporting `Mem: 251` — a limit computed from the order form would have set a
cgroup ceiling at nearly twice physical RAM, and the guard cannot protect a run when the
figure it reads is itself wrong.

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
panel length and objective, and it does not travel: the same panel in a Linux container
plateaued at **11.1x** the context against 5.8x on the macOS host. So **size the machine
from a measured row rather than from this number**.

The sweep does that for you. It starts from the constant, and then each completed row feeds
its measured `workerGiB` into the ceiling for the next width, so only the first row is
guarded by an estimate. The bound only ever tightens — a narrow row understates what a wide
one costs in shared pages — so re-run skipped widths with `FORCE=1` if you want to push past
it deliberately.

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

`benchmark.sh` now exports the same four itself, so a sweep cannot be invalidated by the
environment it was launched from — but the campaign still gets them from the image, which
is one of the reasons the campaign runs there and not on the host.

At that width, on-demand pricing leaves the $1–3/hour range — so use spot or preemptible
instances. State is checkpointed after every generation and a resumed run reloads the
fitness cache, so a preemption costs minutes rather than the run.

## Transfer the immutable inputs

The repository is private, so push the working tree from the laptop rather than cloning on
the host — no credentials on a machine you are about to destroy, and the exact tree you
tested is the tree that runs.

```bash
ssh server 'mkdir -p /srv/dsl-alpha'

# Code and reference data. `--exclude=data/cache` keeps the vendor history out; the three
# credential excludes are the point of pushing a tree rather than cloning one.
rsync -a --progress --chmod=D755,F644 \
    --exclude=.venv --exclude=.git --exclude=data/cache \
    --exclude=secrets --exclude=.env --exclude=logs \
    ./ server:/srv/dsl-alpha/

# rsync does not create intermediate directories, and `data/cache` was just excluded.
ssh server 'mkdir -p /srv/dsl-alpha/data/cache/panels'

# Only the snapshot that will actually be loaded.
rsync -a --progress --chmod=D755,F644 data/cache/panels/2026-08-17/ \
    server:/srv/dsl-alpha/data/cache/panels/2026-08-17/
rsync -a --chmod=F644 data/cache/ff_factors.parquet server:/srv/dsl-alpha/data/cache/

ssh server 'cd /srv/dsl-alpha && ./deploy/prepare.sh'
ssh server 'cd /srv/dsl-alpha && docker compose --profile research run --rm research research doctor'
```

**`--progress`, not `--info=progress2`.** macOS ships openrsync ("rsync version 2.6.9
compatible") and rejects the GNU flag outright, so the documented command failed on the
first line on the machine most likely to be running it.

**`--chmod=D755,F644` is not cosmetic.** `rsync -a` preserves the source modes, and the
container reads these as UID 10001. Snapshots written by `save_panels` were 0700 —
`tempfile.mkdtemp` creates private directories and the atomic rename carried that mode
through — so the first command on a rented box died with `PermissionError` on
`manifest.json` while `ls` as root looked entirely normal. macOS bind mounts translate
ownership and hide this, so it survived every local test. `save_panels` now publishes 0755
and `prepare.sh` refuses inputs the container cannot read, but normalising on transfer means
the source machine's umask never gets a vote.

**The credential excludes are not optional.** `rsync -a ./` does not consult `.gitignore`,
so without them this uploads `.env` — which holds a live `TIINGO_API_KEY` — along with
`secrets/postgres_password` and `secrets/dashboard_password`, to a host whose whole purpose
is being destroyed. The paragraph above promised no credentials on that machine; the command
sent three. The box needs none of them: the benchmark reads panels from disk, never calls
Tiingo, and never opens the database, and `prepare.sh` generates its own passwords there.

`data/reference/` needs no separate command — it is not excluded, so the first transfer
carries it.

Never copy `.venv` — it is hundreds of megabytes of host-architecture binaries that will
not run on the target anyway. The container builds its own.

A `database` verdict of `unsafe` does **not** block the benchmark — the sweep never opens a
connection and the `benchmark` service has no database dependency — but clear it before any
campaign.

`prepare.sh` creates `logs/`, generates every secret `compose.yaml` declares, hands them to
the UID the image runs as, and **fails loudly if an immutable input is missing** rather than letting Docker create a directory where a file
belongs. `doctor` reporting the snapshot as found is the check that proves the whole path
works; run it before anything expensive.

Panels, factors and reference data mount read-only, at the paths `data/paths.py` and
`data/factors.py` resolve to. An immutable input a container can rewrite is not immutable —
and one mounted where no code looks is not an input at all.

## Run

```bash
docker compose up -d postgres
docker compose --profile research run --rm research library migrate

# The campaign itself, as a named long-lived container — not `run --rm`.
DSL_ALPHA_MEMORY_LIMIT=<most of RAM> DSL_ALPHA_WORKER_GIB=<workerGiB from the winning row> \
    docker compose --profile campaign up -d campaign
docker compose --profile campaign logs -f campaign
```

**Through the `campaign` service, not `compose run --rm research`.** `run --rm` creates a
container named `<project>-research-run-<random>` and deletes it on exit, so there is no
stable handle to send `SIGTERM` to and the exit state and logs vanish with the container.
This runbook documented that form for months alongside a stop command naming
`dsl-alpha-research`, which never existed. A campaign you cannot stop cleanly is one that
loses the generation in flight, and possibly the checkpoint that would have resumed it.

One-shot commands — `library migrate`, `research doctor`, `research timing` — are
legitimately ephemeral and stay on `run --rm`.

**Both variables come from the benchmark, and both matter.**

`DSL_ALPHA_MEMORY_LIMIT` defaults to 6 GiB, which on a rented box means a campaign running
one worker on sixty-four idle cores. The pool is sized from the cgroup, so this — not the
machine's RAM — is what decides how wide the campaign runs.

`DSL_ALPHA_WORKER_GIB` is the `workerGiB` column of the row you chose. Without it the pool
is sized from `context x 6.5`, a projection that does not travel: measured here, a campaign
given 10 GiB sized itself to one worker, printed "~4.4 GB of 9.2 GB free", and was
`OOMKilled` anyway — wrong by 2.3x. The benchmark exists to replace that constant with a
number from this machine; this is where the number goes.

`--events` is already in the service's command. It writes the append-only telemetry log the
dashboard follows and the timing report reads; without it a campaign leaves no record of
what it cost, which is the whole point of renting the box.

## If the campaign goes quiet

A campaign that is running but producing nothing used to be indistinguishable from a
healthy one. The kernel OOM killer takes a single scoring worker — each holds its own copy
of the panel, so they are the fattest processes on the box — and `multiprocessing.Pool`
waits forever for a result that will never arrive. Measured here: **0.00% CPU for five
minutes**, `docker inspect` still reporting `running: true`, the last log line perfectly
normal, and the cgroup's own counters saying `oom_kill 1` while nothing in the application
said anything at all.

The pool now raises `WorkerLost` instead, so the container dies visibly and the checkpoint
resumes it. If you see it:

```bash
docker inspect dsl-alpha-campaign --format '{{.State.OOMKilled}}'
docker exec dsl-alpha-campaign cat /sys/fs/cgroup/memory.events   # oom_kill > 0
```

The answer is a narrower pool or a higher ceiling, and the honest input for both is the
benchmark's `workerGiB` — not the `TRANSIENT_FACTOR` projection, which was wrong by 2.3x
here in exactly this scenario.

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

**One `SIGTERM`, then wait.** The run finishes the generation in flight, writes its
checkpoint, and exits 0. `kill -9` loses that generation and, worse, can leave a checkpoint
that verifies but does not match the cache.

This paragraph described a mechanism that did not exist until recently. `stop_grace_period`
was set to 120 s and **nothing caught SIGTERM**, so Python took the OS default: measured on
this stack, `docker stop --time 120` returned in **0 seconds**, the container exited **143**,
and no checkpoint was written. `research.runner.StopRequest` now catches it and stops at the
next generation boundary — the only point where the fitness cache and the population agree.
Measured after the fix, in a container: stop took **4 s** and the process exited **0**.

**So `stop_grace_period` must exceed one generation's wall time.** `research timing` reports
it. At `--population 4000` on a wide box a generation is minutes, and 120 s of grace would
SIGKILL the very checkpoint this is meant to protect. A second `SIGTERM` is deliberately
left to the default handler: pressing it twice means "stop now, I accept the loss".

```bash
docker stop --time 120 dsl-alpha-campaign
docker compose --profile campaign up -d campaign     # resume; nothing is rescored
```

The name is `dsl-alpha-campaign`, set by `container_name` on that service. It read
`dsl-alpha-research` here for months — a container no configuration ever created, so the
documented stop was a no-op and the only way to end a run was the `kill -9` this section
exists to forbid. `tests/test_deployment.py` now checks that every container this runbook
names is one `compose.yaml` actually creates.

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
