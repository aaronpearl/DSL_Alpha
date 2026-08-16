# Server runbook

Everything here assumes the hourly model: a box rented for a few hours, used, and
destroyed. That is the pattern the budget was chosen for, and it makes two things
non-optional — inputs must be transferable, and a stopped campaign must be resumable.

## Before renting anything

```bash
docker compose build
docker compose --profile research run --rm research research doctor
```

## Rent, benchmark, then decide

Every cost figure in `docs/BLUEPRINT_REVIEW_AND_BUILD_PLAN.md` rests on `t_c ≈ 1.3 s`
measured on a laptop and an assumed parallel efficiency of 0.75. **Neither has been
observed on rented hardware.** Replace both before authorising a campaign:

```bash
BUDGET=10000 RATE=2.00 WORKERS="1 2 4 8 16 32" ./deploy/benchmark.sh
```

Read the `$/10k cand` column, not the wall time. Choose the worker count at the
efficiency knee — the point where doubling workers stops halving the time — rather than
the advertised vCPU count. Record the winning row in `docs/STATE.md`.

The break-even against a dedicated box is `monthly_price / hourly_price`: about 125 hours
a month at $1/hour and 42 at $3/hour. If campaigns start exceeding that, dedicated is
cheaper for the same work.

## Transfer the immutable inputs

```bash
rsync -a --info=progress2 data/snapshots/ user@server:/srv/dsl-alpha/data/snapshots/
rsync -a --info=progress2 data/reference/ user@server:/srv/dsl-alpha/data/reference/
ssh user@server 'cd /srv/dsl-alpha && docker compose --profile research run --rm research research doctor'
```

Snapshots and reference data mount read-only. An immutable input a container can rewrite
is not immutable.

## Run

```bash
docker compose up -d postgres
docker compose --profile research run --rm research library migrate
docker compose --profile research run --rm research research --seed 0
```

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
