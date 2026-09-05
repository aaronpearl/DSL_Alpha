# Current State

_Last updated: 2026-09-03 (discovery build, local track)_

DSL_Alpha is a local Python 3.12 quantitative-research platform. It has a typed DSL,
point-in-time market-data assembly, genetic search, statistical validation, ensemble,
portfolio backtesting, PostgreSQL evidence library, CLI orchestration, a container and
benchmark kit, and a private read-only FastAPI dashboard. There is no multi-user
authentication layer and nothing is hosted or publicly reachable.

This paragraph previously said there was no frontend, HTTP API or deployment while later
sections of this same file described all three as built. A document that contradicts
itself within one page cannot be used to decide anything, and the contradiction survived
because sections were appended without re-reading the summary.

## Verified architecture

The package flow is `data/dsl/backtesting -> search/validation/ensemble -> library ->
research`. PostgreSQL, Tiingo, the point-in-time S&P 500 universe, sector-neutral root
contract, three-way temporal split, and existing CLI workflow remain architectural
commitments. See `BLUEPRINT.md` and `CONFORMANCE.md` for the governing contracts.

## 2026-08-15 correctness and reliability remediation

- Purging now derives from the configured label horizon in search workers, validation,
  orchestration, and strategy PBO/CPCV boundaries.
- Snapshots stage atomically, refuse overwrite, carry a versioned manifest with content
  hashes and provenance, and verify every file at load.
- PostgreSQL has ordered migrations, exact schema checks, scoring/code/data provenance,
  segment-scoped verdicts, explicit failed/running/completed runs, and an atomic one-use
  holdout ledger. Historical evaluation rows seed compromised holdouts.
- Candidate selection ranks globally before `LIMIT`, and orientation comes from the same
  winning run.
- Search checkpoints now include complete fitness cache, population, hall of fame, RNG
  state, within-cycle generation progress, snapshot/configuration identity, and fitness
  version. Interrupted/resumed execution has a seeded-equivalence regression test.
- Factor-orthogonal scoring fails closed without factors. Raw IC and non-persistent modes
  require explicit CLI flags.
- PBO/CPCV purges and embargoes around every test block. Symbol-history collisions fail
  panel construction. Delisting returns are never assumed silently; an explicit series
  requires named provenance and is reported separately.
- External symbols and checkpoint names are path-bounded, Tiingo response size/schema is
  validated, DSN credentials are redacted, and raw vendor writes are atomic.
- Runtime/optional/development dependencies and CI lanes are separated. GitHub actions
  and the PostgreSQL image are immutable revisions. PostgreSQL skips fail in its required
  lane; vulnerability, static-security, and secret scans are tracked.
- `python -m research doctor` provides read-only ready/degraded/unsafe preflight checks.
  Migration, least-privilege, backup, recovery, and rollback procedures are documented in
  `OPERATIONS.md`.

## 2026-08-16 Stage A — the scientific correctness firewall

`docs/BLUEPRINT.md` §23 is the active build list, verified against
the comprehensive audit and slotted below `CONFORMANCE.md`. Stage A is **complete**: all
fourteen steps implemented, each with a test shown failing against the unfixed code, and
each with the measurement the plan asked for.

Four of the eight P0 findings were larger or differently located than the audit stated,
and those differences were established by measurement rather than argument:

- **Cold-start segments** were not producing drifted early values, they were producing
  *nothing*: `ts_mean(close, 200)` was 100% NaN on a 155-day validation segment, so
  long-lookback alphas failed the coverage gate regardless of merit. Segments now carry
  all prior history as a masked warm-up prefix, making segment and continuous evaluation
  identical by construction. Costs nothing on the search segment; validation 116 -> 465
  MB and holdout 117 -> 582 MB, both offline and one at a time.
- **`trade_when`** did not merely allow a position to reappear after an exit — it did so
  after *every* exit, permanently. `exit_cond` was a one-day mask.
- **Portfolio neutrality** broke first in `target_weights`, not in the risk transforms
  the audit named: 0% -> 3.05% net-of-gross before any risk step, caused by the
  cap-and-redistribute loop at the shipped `max_weight=0.02`. Now 1.6e-17 at every stage.
- **Structural simplification** was unsound as the audit said, but its original rationale
  was commutation rather than folding, and commutation is real (agreement to 1e-13). The
  rule now canonicalises the spelling instead of banning the filter, so nine operator
  families regained reachable forms.

Two defects were found that neither document identified: `run_loop` had no test at all
(five `log.info(..., flush=True)` calls reached a release and broke every run), and six
`evolve` parameters have no caller, including an `elite` fraction running at 10% where
its pairing with `population_size=2000` implies 2%.

**Survivorship is measured, not assumed.** `validation/survivorship.py` reports it on the
pinned snapshot: 501 of 879 membership intervals (57%) begin at the 2004 reconstruction
floor rather than a real join date, 376 names left the index and 271 of those stopped
trading within five sessions of removal, and leavers contribute 26% of scored cells. The
bound that matters is the IC shift when every leaver's final month is removed: **1.8% for
momentum_12_1 and 0.3% for reversal_1m**. That is what justifies deferring the $630/yr
governed universe rather than buying it now; the trigger to buy is a worst relative shift
above 10%. Every backtest report now prints a `universe:` line beside `delistings:`.

The library must be reset before any run: every stored row was scored through the
defects above. Thresholds in `data/reference/thresholds.json` are equally void — they
were calibrated on panels containing the outlier-mask lookahead.

## Discovery engine build — local track complete

`docs/BLUEPRINT.md` §23 is the active build list. The
packages that need no rented compute are done, each behind a version flag.

| | What it fixes | Measured |
|---|---|---|
| **W2** productive grammar | realised operator frequency was an artefact of retry statistics | deviation from uniform 0.345 → 0.150; connectives 0.30% → 2.22%; `ts_returns` 9.02% → 2.24% |
| **W3** gate ledger | a default `True` and a `None` were indistinguishable from measurements | reproduces the 124-candidate funnel: 1 reached monotonicity, not 124 failures |
| **W4** threshold provenance | `2026-08-09` thresholds silently gating `2026-08-15` panels | fails closed across eleven context fields |
| **W5** experiment registry | choices made after seeing results leave no trace | definition hashed before the run; edits refused |
| **W6** corrected GP | crossover 0.6 + mutation 0.45 = 1.05, so **random immigrants were unreachable** | distribution now 0.50/0.30/0.20; elites a fraction, not a count |
| **W7** evaluation identity | the cache answered "same formula", not "same experiment" | eight components, none with a default |
| **W8** random search | nothing knew whether GP beats undirected sampling | first-class engine, budget in distinct expressions |
| **W11** perturbation robustness | AlphaEval's fifth dimension was absent | zero impossible bars at 3× volatility, Gaussian and heavy-tailed |
| **W12** monotonicity | global quantiles cut across a dimension the signal has none along | within-sector buckets, adjacent consistency, bootstrap interval |
| **W14** deployment kit | no container, no benchmark | Dockerfile, Compose, `deploy/benchmark.sh`, runbook |
| **W16** telemetry | the terminal was the only view of a running campaign | bounded append-only sink; failures cannot raise into the scoring loop |
| **W17/W18** dashboard | nothing could watch a campaign remotely | read-only by grant and by route table — GET and HEAD only |

Seven defects surfaced by writing the tests rather than by reading the code: a per-slot
type union produced 158 non-panel roots per 4,000 alphas; `load_calibrations` bound its
path as a default argument so redirecting it silently did nothing; `rank(method="first")`
invented an ordering from column position, so a constant signal was still being bucketed;
random immigrants were mathematically unreachable at the shipped reproduction rates; a
bare `api_key` value reached the telemetry file while an embedded DSN was correctly
redacted; the SSE generator could not terminate from the inside; and the 400 response for
a rejected sort column echoed the rejected value back.

**Validation is intentionally blocked.** `python -m library validate` now refuses rather
than applying the `2026-08-09` thresholds to the `2026-08-15` snapshot. That is W4 working
as designed; it clears when W13 recalibrates, or when an equivalence policy and its test
are recorded.

**Next needs rented compute:** W15 (one-hour benchmark, replacing all twelve unmeasured
cost inputs) then W1 (objective/gate alignment on frozen corpora), then the W9
random-versus-GP bake-off, then W13 recalibration.

## 2026-08-16 run timing — the campaign reports its own price

Nothing measured how long anything took. `LoopState.elapsed_seconds` was one cumulative
clock for the whole run; the per-generation history recorded fitness, diversity and trial
counts and no time at all; validation recorded which gate rejected a candidate and never
how long any gate ran. Every cost projection in the build plan therefore rested on a
per-candidate figure nobody could check against a run.

`research/telemetry.py` had the matching hole: `EventSink` and every generation-level
event type existed, and **nothing in `research/` ever emitted one.** The only producers
were the tests. Both are now closed by the same change — the timings are what the sink
carries.

| | |
|---|---|
| per generation | `seconds`, `score_seconds`, `breed_seconds`, `scored`, `cached`, `efficiency` in `EvolutionResult.history`, checkpointed with it |
| per pool batch | per-candidate seconds from each worker, and `ParallelEvaluator.efficiency` — the share of the pool that was busy |
| per cycle | own duration, seconds per generation, seconds per candidate, in `LoopState.history` and in `search_run` |
| per validation | per-gate seconds and call counts, aggregated by `LibraryResult.timing()`; per-candidate `eval_seconds` on the verdict |
| reading it back | `python -m research timing --rate <$/hour>`, reporting median and p90 seconds per generation and **$/10k candidates** — the same unit `deploy/benchmark.sh` reports, so a prediction made before renting can be checked against the run that followed |

Two measurements taken while building it, both of which move the build plan's arithmetic:

- **Scoring costs 2.32 s/candidate**, single core, raw IC, on the `2026-08-15` panel — not
  the 1.3 s every cost estimate assumes. The old figure was measured on the six-feature
  panel; the feature set is now thirty. Every dollar projection downstream is optimistic
  by at least 1.8x, more under the factor-orthogonal default.
- **A loaded context is 0.54 GiB** (0.32 GiB for the train slice), so with
  `TRANSIENT_FACTOR = 1.8` a worker needs roughly 1 GiB. RAM, not cores, sets the worker
  count: 96 workers need ~93 GiB and 192 need ~187 GiB, and `default_processes` will
  silently run a narrower pool on a box that cannot feed them.
  > **Superseded.** The factor is 6.5, not 1.8, and a worker needs ~3.5 GiB — see "the
  > corrected sizing was still killed" below. The conclusion above holds and is stronger
  > than stated; only the numbers were wrong, and in the fatal direction.

**Measured end to end on the real panel** (1 cycle, 3 generations, population 60, raw IC,
2 workers — the pool this laptop's free memory allowed):

```
seconds per generation: median 63.3   p90 63.5
time inside scoring   : 100%          pool efficiency 0.95
seconds per candidate : 1.49 wall  (~2.8 core-seconds)
```

Three things that changes. **Breeding is free** — selection, crossover and the diversity
computation are a rounding error against scoring, so the serial fraction is not what
limits a wide machine; batch size relative to worker count is. **The pool saturates
easily at two workers** (0.92–1.00), which says nothing yet about 96 — that measurement
needs the box. And the unit to plan with is **~7.8 core-hours per 10,000 candidates**,
which prices any instance directly: divide the hourly rate by the core count and multiply.

Two invariants, each with a test: **timing cannot change a result** — same seed, identical
best expression, identical fitness — and **timing cannot block a run**, so a sink whose
every write fails still completes the campaign. Telemetry is an argument to `run_loop`
rather than a `LoopConfig` field, because the config is hashed into checkpoint
compatibility and a log path must not decide which runs are resumable.

**A gate that never ran is absent from the timing record, not zero.** The same
distinction `GateStatus.NOT_REACHED` exists to draw: orderings stop at the first
rejection, so most gates never run on most candidates, and charging them zero would
report the pipeline's most expensive gates as its cheapest.

## 2026-08-16 the deployment kit did not work

Preparing the first rented box found that **neither half of the W14 deploy kit
functioned**, and both failures had the same shape as the four `CLAUDE.md` catalogues:
correct-looking code, no caller, no reachability test.

**The container could not find the panels.** `compose.yaml` mounted `./data/snapshots`
read-only — a path **no code reads**; `PANEL_DIR` is `data/cache/panels` — while the named
`cache:` volume masked the real location with an empty directory. The factor cache was
unreachable for the same reason. `tests/test_deployment.py` asserted the read-only mount
of `data/snapshots` and passed throughout, confirming a path the application had never
used. The mounts now bind at the paths `data/paths.py` and `data/factors.py` resolve to,
nested inside the writable volume, and the test **derives its expectation from
`PANEL_DIR`** rather than repeating a string — verified to fail against the old config.

**`deploy/benchmark.sh` had never been run.** It died on its first row:

```
ParallelEvaluator(train, fwd, processes=workers)
→ TypeError: argument should be a str or an os.PathLike object … not 'Context'
```

The constructor takes a snapshot *path*; workers load the panel themselves. Behind that
sat a second defect the first one hid — `random_search(evaluator=…)` wants a callable
returning a list of `Fitness` in batch order, while `ParallelEvaluator` is not callable
and `.score()` returns a dict keyed by canonical text. The root cause was structural: the
Python lived in a shell heredoc, where nothing could import or test it. It is now
`deploy/benchmark.py`, with `tests/test_benchmark_script.py` executing it.

Two further problems that were design errors rather than bugs. **The sweep could not
finish in the hour it was named for** — at the measured 2.32 s/candidate, `BUDGET=10000`
makes the one-worker row 6.4 hours and the six-row sweep 12.6; the budget is now *per
worker*, so every row costs the same wall time. And **pool start-up was charged to
throughput**: each worker loads its own panel copy, so without a warm-up 64 workers pay
that 64 times and wide pools look worse the wider they get, **inverting the comparison the
script exists to make**. Measured at `W=1`: efficiency **0.55 → 1.00**, cost **5.5 → 2.95
s/candidate**. Exactly 1.00 at one worker is the correct answer and was unreadable before.

The script now reports pool efficiency alongside `$/10k candidates`, and produces a
complete table — the first output it has ever produced.

**Planning unit for hardware: price per *physical* core-hour.** A vCPU is frequently a
thread; `lscpu | grep 'Thread(s) per core'` is now the first command in the runbook. At
~7.8 core-hours per 10,000 candidates, that figure reorders the market — hourly bare metal
lands near $0.013/core-hour against $0.017 for large cloud spot and $0.067 for a small
dedicated-vCPU VM, so the cheap-looking box is usually the most expensive way to buy the
work.

## 2026-08-16 documentation consolidated, and three blockers that had never been run

**Eleven documents became four.** `docs/BLUEPRINT.md` is now the single design and
execution document; `CONFORMANCE.md`, `STATE.md` and `OPERATIONS.md` remain separate.
Eight superseded reviews, audits and plans were merged into it and deleted — their
reasoning is in Git history, and `CLAUDE.md`'s precedence chain was rewritten to match.
`CONFORMANCE.md` stays separate and supreme deliberately: it is a stable contract that
gates every commit, and merging it into a plan that changes constantly would let a plan
edit quietly relax an invariant.

Three deployment defects were then verified against the tree. **Each would have stopped a
paid campaign on its first command**, and none was visible to the test suite.

**The Compose stack could not authenticate.** PostgreSQL took its password from
`POSTGRES_PASSWORD_FILE`, `DSL_ALPHA_DSN` carried none, and nothing bridged them. The
failure mode was worse than an outage: `pg_isready` runs *inside the database container*
and reported healthy, so the health check actively concealed a stack where every
application connection was rejected. `library.store.connect` now reads
`DSL_ALPHA_PASSWORD_FILE` at connection time and passes the secret as a separate libpq
parameter, so it never enters the DSN — and therefore never reaches `docker inspect`, the
process table, the rendered Compose config, or a log line that prints the DSN before
redaction. A missing or empty secret file is a named error rather than a fallback to no
password, because falling back reports the database as the problem instead of the typo.

While fixing it, `DEFAULT_DSN` turned out to be **bound at import**, so setting
`DSL_ALPHA_DSN` from a test, a CLI flag or an entrypoint silently did nothing while the
module still looked configurable. That is the third occurrence of this exact shape, after
`load_calibrations` and the `CALIBRATION_FILE` default argument. It resolves at call time
now.

**The Dockerfile contradicted its own comment.** It read "Pinned by digest rather than
tag" directly above `FROM python:3.12-slim` — so a reader checking whether the base was
pinned would have stopped there satisfied. Now pinned to a resolved digest.

**The hash check was decorative.** `pip install --require-hashes -r
requirements-runtime.txt` ran against a file containing **zero** hashes and was followed by
`|| pip install -r requirements-runtime.txt`, which caught the failure. It failed on every
build and installed unverified packages. There is now a real `requirements-runtime.lock`
with 584 hashes and no fallback: a supply-chain control that logs and continues is not a
control.

**The dashboard's sort allowlist named columns that do not exist.** It interpolated
`s.{name}` from a set of eight bare names, three of which were not in the queried relation
— `complexity` and `created_at` belong to `alpha`, and the out-of-sample columns live on
`verdict`, which the query does not join. Sorting by any of them raised a SQL error, and
the allowlist is what made it invisible: every name in it looked approved. It is now a map
from public key to qualified SQL expression, with a test that derives the check from the
query itself. The cursor, previously a bare float, could not represent a text or timestamp
key and omitted the `alpha_hash` tie-break, so a page boundary inside a run of equal values
would skip or repeat rows; it is now an opaque cursor carrying both halves.

## 2026-08-16 the benchmark can now size a machine, and two documented claims were false

**Fixed-corpus mode (B1).** The benchmark scores an identical, hash-verified corpus at
every worker count, and prints that hash on every row. Verified: `W=1` and `W=2` both
report corpus `03659b0273901ead`. The previous per-worker budget made wider rows score
*nested* corpora — defensible statistically, since draws are i.i.d., but it cannot support
the claim "these rows scored the same work", and that claim is exactly what a speedup
number rests on. `capacity` mode remains for candidates-per-hour, where corpus identity is
not asserted.

**Live memory sampling (B2).** `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` reports the
peak of the *single heaviest child*, so added to the parent's peak it was neither a pool
total nor a per-worker figure — and it was the number a 64-core machine would have been
bought on. `deploy/memory.py` samples the process tree on a background thread and reports
**aggregate peak** (does this configuration fit?) and **worst worker** (how many fit on the
next box?) separately, because one figure cannot answer both. Sampling is best-effort by
construction: a worker vanishing between enumeration and inspection is normal, not an
error. `fits_in` leaves 25% headroom, since a pool sized to the last byte swaps rather than
degrading.

**Factor-matched by default (B3).** Production scores the factor residual; the benchmark
scored raw IC, a cheaper computation, so it under-priced the campaign it existed to size.
Now factor-matched unless `--raw-ic` asks otherwise, and missing factor data fails rather
than silently degrading.

**`prepare.sh` validates before it mutates (B8).** It resolves symlinks and refuses paths
escaping the repository, requires a snapshot directory that is not empty, requires the
*newest* snapshot to carry the manifest its loader verifies against, checks free disk, and
runs under `umask 077` so the secret is 0600 from creation rather than chmod-ed afterwards.
Validation precedes creation because a script that generates a credential and *then*
discovers the inputs are missing has left state on a machine whose whole point is being
disposable. Nine subprocess tests, including a path containing spaces.

Writing the manifest check found that the legacy `2026-08-09` snapshot has none — so the
check applies to the newest snapshot only, matching what `latest_snapshot` actually loads.
Demanding one from every directory would reject a valid tree.

**Release surfaces are now packaged (B6).** `dashboard`, `deploy` and `benchmarks` are in
setuptools discovery and in mypy, which raised the checked file count from 81 to 100.

Two documented claims turned out to be false, both found by running the check rather than
reading the document:

- `DEFECT`, **now fixed**: **"Strict mypy passes all 70 production source files"** was
  untrue. Before any change here the original eight packages produced **26 errors in 11
  files**. It now passes across **100 source files**, the release surfaces included, and
  the claim is true for the first time.

  Four were real rather than stub friction. `GRAMMARS` was an untyped tuple, so
  `build_alpha(...)` type-checked as calling a function of unknown type in **three separate
  modules** — a signature change there would have been caught by none of them.
  `dsl/expr.py` rebound a loop variable that an earlier comprehension had narrowed to `Op`,
  so two loops in one function disagreed about what a child is. `research.strategy.assess`
  was annotated `-> tuple[object, dict]`, which made every attribute access on the Tier 2
  verdict unchecked — `.summary`, `.accepted` and `.notes` were all unverified in the CLI
  that prints them. And `configuration_returns` built its equal-weight stream with `sum()`,
  whose implicit `start=0` hands `net()` the integer zero when the pool is empty; the
  caller guards pool size, but a defence resting on a caller's guard is one refactor from
  being none.

  Twelve narrow ignores remain, each scoped to one error code on one line, all pandas or
  numpy stub friction — the stubs type `np.ceil(frame)` as an ndarray and lose the
  DataFrame. With `warn_unused_ignores` on they fail the build once the stubs improve, so
  they expire rather than accumulate. A blanket module exclusion would not.
- Coverage: see the entry below. The reported 77% was stale by two rounds of tests.

## 2026-08-16 the database authentication path, proved against a real server

The Compose fix was tested at the boundary — the secret reaches libpq, and the DSN stays
clean — but nothing had proved it *works*. It now has, and the route was not the one
expected.

Docker is not installed here, so the plan was to defer this to the server. That was
unnecessary: the proof needs a PostgreSQL that **enforces** passwords, not a container.
The first attempt, against the local Postgres.app instance, produced a result worth
recording because of how it failed:

```
correct password from file    CONNECTED
wrong password from file      CONNECTED      <- the test proving nothing
no password file at all       CONNECTED
```

`pg_hba.conf` was `trust` for every host connection, so the server never checked a
password and the negative cases could not fail. **A passing test in that environment would
have been worthless**, which is the more useful finding than the fix itself.

Against an isolated instance configured with `scram-sha-256` — its own data directory and
port, the running server untouched, torn down afterwards:

```
correct password from file    CONNECTED as probe
wrong password from file      REFUSED
no password file at all       REFUSED
empty password file           REFUSED  (named error, not a generic auth failure)
```

`test_authentication_is_real_against_a_password_enforcing_server` makes this permanent and
is deliberately self-diagnosing: it first checks whether the server rejects a *wrong*
password and **skips with the reason** when it does not, rather than reporting a green
result it did not earn. On the Compose stack, where PostgreSQL defaults to
`scram-sha-256`, it is the check that the container can actually get in — the thing
`pg_isready` reports green while every application connection is rejected.

**The required PostgreSQL lane runs.** `pytest --no-skip-postgres` passes with the lane
fail-closed, so the suite's green is not resting on skips.

## 2026-08-16 coverage, measured rather than quoted

The documented 77% was **stale by two rounds of tests**. Measured across all eleven
packages with the PostgreSQL lane required: **83%**, so the gap to the proposed 85 gate was
two points, not eight.

The gap was not spread thin — four modules carried **zero** coverage, and they were the
wrong four: `library/__main__.py` (the dispatcher that decides which command runs),
`library/migrate.py` (schema changes under the owner role), `search/calibration.py` (the
generator null every threshold is set against), and most of `research/logging_setup.py`.
The untested surface was the destructive one, in a repository that has already lost a
library once to a command pointed at the wrong database.

Nineteen tests later, coverage is **84%** and those modules are covered by assertions that
would catch a real fault: that an unknown command runs *nothing* rather than falling
through to a default; that `migrate` closes the owner connection even when the migration
raises; that a subcommand keeps its own arguments through the dispatcher; that `configure`
is idempotent, because the worker pool re-imports the entry point and doubled handlers make
a long campaign's log unreadable exactly when it needs reading back.

**There are two coverage numbers and they are not interchangeable.** The full suite with
the PostgreSQL lane required measures **84%**; the CI unit lane, which deselects those
tests because they run in a separate job, measures **81.6%**. Setting the CI gate to the
higher figure would have failed every build — the concrete form of the rule that a
coverage percentage with a lane skipped is not a release result. Caught by running the
CI-shaped command before committing rather than by reasoning about it.

**The CI gate is therefore 81**, a ratchet at what that lane actually achieves. A gate set
above what the tree reaches is not a gate, it is a number in a document. 90 remains the
target, to be reached by tests that assert invariants; closing a gap with line-touching
tests buys the percentage and no confidence. CI now also byte-compiles and covers
`dashboard`, `deploy` and `benchmarks`, which it previously skipped entirely.

## 2026-08-17 the container stack, proved by running it

Docker was installed locally (Colima) rather than deferring these proofs to the paid
machine. That decision paid for itself three times over: every finding below came from a
real build or a real container, and none of them could have been caught by a test that
reads file contents.

**The build context would have shipped the database password.** No `.dockerignore`,
`COPY . .`, and a real 49-byte `secrets/postgres_password` inside a 1.1 GB context that
also held a 615 MB virtualenv, 476 MB of vendor market data and `.git`. A secret in an
image layer stays readable in `docker history` and in the exported layers even after a
later step deletes it. Now a deny-by-default `.dockerignore` and explicit per-package
`COPY`, with the result measured rather than asserted: **197 MB image, no secret file, no
secret value anywhere in the filesystem, zero occurrences in image history, no `.venv`, no
`.git`, no panels, no vendor cache** — and `data/reference` correctly present. The password
was regenerated regardless; reasoning about exposure is worse than eliminating it.

**The research service was building the dashboard image.** Splitting the Dockerfile into
`research` and `dashboard` targets made `dashboard` the last stage, and `build: .` with no
`target:` builds the last stage — so `library migrate` ran `uvicorn` and died on an
unexpected argument. A file-content assertion would have confirmed both stages existed and
noticed nothing.

**The non-root container could not write its checkpoints.** With the read-only inputs bound
*inside* the writable `data/cache` volume, Docker created those nested mount points as
root, leaving the volume root-owned: `logs` came out `10001:999` and `cache` came out
`0:0`. A campaign would have run for hours and saved nothing, discovered only when it
needed to resume — the worst failure available on a metered box.

The fix is architectural rather than a permission patch. `data/cache` conflated immutable
inputs with the one thing a run writes, so checkpoints moved to **`data/state/`**
(`CHECKPOINT_DIR = STATE_DIR / "research"`). The whole input directory is now mounted
read-only — a stronger guarantee than mounting parts of it — and the state volume has
nothing nested inside it. Verified as UID 10001: **state and logs writable, `data/cache`
and `data/reference` read-only.**

**The stack now runs end to end locally**: `docker compose config` renders, both images
build, PostgreSQL starts from an empty volume, the research container authenticates and
applies all seven migrations, and `research doctor` reports **ready** on every check —
snapshot, data quality, factors, schema version 7, memory. That is the gate that was going
to be the first thing tried on a paid server.

Also hardened: `postgres:17-alpine` pinned by resolved digest, `no-new-privileges` and
`cap_drop: [ALL]` on both services, a dashboard service with its own read-only role and
credential, loopback-only port binding, `read_only` root filesystem and bounded `tmpfs` for
the dashboard, and long-syntax binds with `create_host_path: false` throughout — the short
form silently creates a missing host directory, turning a forgotten `rsync` into an empty
read-only mount and a confusing failure much later.

## 2026-08-17 running a campaign in a container changed the machine sizing

Three faults, each found by starting an actual campaign rather than reasoning about one.

**The documented stop command named a container that never existed.** `compose run --rm`
creates `<project>-research-run-<random>` and deletes it on exit, so `docker stop
dsl-alpha-research` had nothing to signal, and exit state and logs vanished with the
container. There is now a `campaign` service with `container_name: dsl-alpha-campaign`,
composed from a YAML anchor rather than `extends` — which merges list fields, so the
campaign had silently inherited the `research` profile and would have started alongside
it. `restart: "no"` is deliberate: a campaign that restarted itself after a crash would
rescore from its last checkpoint unattended and bill for it.

**Logs were written inside the read-only inputs.** `LOG_DIR` was `cache/logs`, so the
containerised campaign died on its first line with `Read-only file system` — while Compose
mounted a log volume at a path no code wrote to. Logs now live at the repository root,
outside both the inputs and the state volume, so the dashboard can be given the logs alone
without also being handed the checkpoints.

**The pool sized itself from the host's memory, not the container's limit.** `/proc/meminfo`
inside a container reports the machine, not the cgroup, so a pool sized from it on a large
box inside a small container asks for far more than it may have and is killed without a
traceback — the process is not asked, it is shot. Observed as exactly that: `OOMKilled:
true`, log stopping mid-line. `available_memory_bytes` now reads cgroup v2 then v1 and
falls back to the host figure only when genuinely unlimited.

**And then the corrected sizing was still killed, which exposed the more important error.**
`TRANSIENT_FACTOR` was 1.8 and described in its own comment as conservative. It is not:
`deploy/memory.py` had already sampled a **3.52 GiB worst worker against a 0.54 GiB
context**, a factor near **6.5**. A campaign limited to 3 GiB sized one worker, projected
1.6 GiB, and was killed anyway.

This changes the hardware advice materially, and in the expensive direction:

| machine | workers memory allows, measured | what the 1.8 factor claimed |
|---|---:|---:|
| 256 GiB / 64 cores | **43** | 157 |
| 96 GiB / 48 cores | **16** | 58 |

So a 64-core box is **memory-bound at roughly 43 workers**, not core-bound at 64, and the
earlier "~1 GiB per worker" guidance was wrong by more than 3x. 6.5 is what has been
measured here rather than a universal constant — it moves with feature count, panel length
and objective — so `deploy/benchmark.py` reports aggregate and per-worker peaks directly,
and a new machine should be sized from a measured row, not from the constant.

### The checkpoint drill, completed

An interrupted campaign was resumed in a container and **did not rescore anything**:

```
first run    gen 0 ... gen 1   best=+0.1498  tried=43   [killed]
checkpoint   483 KB, owned by 10001: 43 cached scores, 24 population, generation 1
resumed      gen 1             best=+0.1498  tried=43
```

It restarts at generation 1 rather than 0, carries the same 43 cached scores, and reports
an identical best. That is the property a paid campaign depends on: an interruption costs
the generation in flight, not the run.

Two things the drill exposed on the way. `compose run` reuses an existing image, so the
first attempt silently ran pre-change code — the log said `+1.8x transients` while the
source said 6.5, which is worth knowing before trusting any container measurement. And one
worker plus the parent was observed at **2.79 GiB against a 0.54 GiB context**, so the
3 GiB ceiling could not hold even a single-worker campaign; it is now 6 GiB, and the
comment says to size it from a benchmark row rather than a guess.

### The dashboard's read-only role now exists

The dashboard's DSN named `dslalpha_reader` and **nothing created it**, so bringing up that
service would have failed on a missing role. `library/least_privilege.sql` described a
policy no code applied. Same shape as every other capability here that was written,
documented, and never wired to a caller.

`python -m library roles` provisions it, taking the password from the same mounted-secret
mechanism `library.store` uses so no credential reaches a command line or `docker inspect`.
Writing it surfaced a real defect immediately: PostgreSQL **rejects parameter placeholders
in `CREATE ROLE`**, so the password must be a literal in the statement text — composed with
`psycopg.sql.Literal`, because an f-string there would be an injection vector reachable
from a file on disk.

Asserted against a live server rather than by reading the SQL: the reader may `SELECT`, and
is refused `INSERT`, `UPDATE`, `DELETE` and `CREATE TABLE`. That matters because the
dashboard's route table exposing only GET and HEAD is a claim about code as written today,
while a grant is enforced by the database whatever anyone adds later. `ALTER DEFAULT
PRIVILEGES` is part of it: without that, a table added by a later migration is invisible to
the dashboard, which then shows an empty campaign rather than an error — the most
misleading failure available to a monitoring tool.

**Deliberately not done: the full four-role split.** Separate migration-owner, writer,
reader and backup roles is the textbook answer for a multi-tenant service. For a
single-user research system it is three more credentials to provision, rotate and get
wrong, against a threat model of one operator. The reader is the role that carries a real
guarantee, so it is the one that exists.

ShellCheck and Hadolint now run in CI. Both cover release surfaces no Python test reaches,
and both have already shipped defects here — a stop command naming a container that never
existed, and a hash check that could not verify anything.

## 2026-08-17 the benchmark could not have survived its own last row

The sweep the runbook prescribed — `WORKERS="1 2 4 8 16 32 64"` — **would have been
`OOMKilled` on the 64-worker row of any box we were realistically going to rent**, after
every cheaper row had already been paid for. Three things combined, and none of them was
CI, which was the thing being waited on:

`measure` passes `processes=workers` straight into `ParallelEvaluator`, deliberately
bypassing `default_processes`, because a benchmark that silently narrowed the pool would
report a number for a width it never ran. The consequence was that **nothing checked memory
at all**. At 0.54 GiB per context and `TRANSIENT_FACTOR = 6.5` a 64-worker row projects
~225 GiB; this file already recorded a 256 GiB box as memory-bound at 43.

`MemoryReport.fits_in` existed for exactly this question, was tested, and **had no
caller** — the **sixth** instance of this repository's signature failure. It also could not
have been the guard even if called: it judges a row *after* the row has run.

And `deploy/runbook.md` still argued for the sizing that fails — `TRANSIENT_FACTOR = 1.8`,
"budget ~1 GiB per worker", "32 workers need ~31 GiB" — wrong by more than 3x in the fatal
direction, in the document an operator reads at the console.

**The fix, and its caller.** `affordable_processes` splits the memory limit out of
`default_processes`, which now applies the core cap on top of it, so there is one formula
rather than two that can drift: a campaign must respect both limits, a benchmark
legitimately probes past cores but never past RAM. `deploy/benchmark.py` refuses a width it
cannot hold, naming the ceiling in the operator's units; `--ceiling` reports that width
without running anything, and `benchmark.sh` reads it once before the sweep and skips the
rows above it. `--force`/`FORCE=1` overrides, because 6.5 moves with feature count, panel
length and objective, and a guard that cannot be overridden would freeze the constant this
tool exists to replace with a measurement. Exit status 3 distinguishes "too wide for this
box", which is information, from "broken", which stops the sweep.

`context_bytes` moved from `research/runner.py` to `search/parallel.py`, beside the sizing
functions that consume it — reaching it otherwise meant importing the whole campaign runner
into a measurement tool.

**Measured, not asserted.** The benchmark was run end to end against `2026-08-17` for the
first time: 2 workers, 20 candidates, 30.4 s, efficiency 0.94, corpus `7776243f5f06bf87`,
aggregate peak 3.61 GiB, **worst worker 3.13 GiB** against a 0.54 GiB context — a factor of
5.8, so the 6.5 constant holds and is still the conservative direction. A full sweep was
then run through the shell script: identical corpus hash at every width, the width above
the ceiling skipped and named, the sweep completing rather than aborting, and `FORCE=1`
confirmed to run a refused width (116 workers above a 115 ceiling).

The one CI failure that prompted all of this was itself a test defect, not a code defect:
`test_a_tighter_limit_gives_a_smaller_pool` left the core arm of `min(cores, affordable)`
free, so on a two-core runner both branches clamped to one worker and it failed `1 < 1`
while the code was correct. It passed locally only because this machine has enough cores
for memory to be the binding constraint — a test whose verdict depended on the hardware it
ran on.

## 2026-08-17 the benchmark could not have been run on the box at all

Checking whether anything besides CI stood between us and the rental found that **the
documented procedure could not be executed on a fresh server**, and that if it somehow
had been, its numbers would not have described the campaign.

`deploy/benchmark.sh` set none of `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` or `NUMEXPR_NUM_THREADS`. The `Dockerfile` sets all four and
`tests/test_deployment.py` asserts it — but the runbook ran the script **on the host**,
where nothing does, while the same runbook says bare metal without those exports is "slower
than a laptop". A pip-installed numpy on Linux links OpenBLAS, which defaults to one thread
per core: 32 workers on a 64-core box ask for 2,048 threads. The script now exports them
itself; a measurement tool controls its own environment rather than inheriting one.

Neither execution path worked in any case. On the host, nothing outside the image installs
Python or the dependency set. In the container, `ENTRYPOINT ["python", "-m"]` reads a script
path as a module name, so only single rows were reachable, never the sweep. A `benchmark`
service now overrides the entrypoint and runs in the campaign's own image, which is also
what makes its numbers transferable — a cost model measured somewhere other than where the
work happens is not a cost model.

And the container's own 6 GiB limit would have strangled it: `available_memory_bytes` reads
the cgroup, correctly, so on a 256 GiB box the sweep inside that container computed a
ceiling of **1 worker** and skipped every other row. Confirmed by running it. `memory` is
now `${DSL_ALPHA_MEMORY_LIMIT:-6G}` — the instruction "raise it on a larger machine" had
nothing to act on short of editing a committed file on the rented box. Verified wired
rather than merely present: at limits of 4G/6G/11G the container read 3.93/5.95/10.95 GiB.

**The shared service definition moved out of `research` into an `x-research-base` field.**
Anchoring a real service means everything composed from it inherits every field that service
needs, and `depends_on: postgres` is one the benchmark must not have — it reads panels,
writes nothing, and never opens the database. `!reset` does not help: it applies across
override files, not within one file's merge, and it silently broke `yaml.safe_load` for
every test that reads `compose.yaml`. The restructure was verified by diffing the *rendered*
`docker compose config` against the previous one: byte-for-byte identical for `research`,
`campaign` and `dashboard`. That diff is what caught `campaign` losing its database
dependency — the source file looked correct either way.

### The constant does not travel, so the ceiling now measures instead

`TRANSIENT_FACTOR = 6.5` came from this laptop. Running the same panel in the Linux
container, per-worker peak plateaued at **6.02 GiB against a 0.54 GiB context — 11.1x**,
where the host measured 5.8x. The constant under-predicts by 1.7x there, in the direction
that kills runs, which would have let too-wide rows past the guard added earlier today.

It is a plateau, not unbounded growth — measured rather than assumed, because the first
hypothesis was that worker memory grows with candidates scored:

| corpus | worker peak | pool peak |
|---:|---:|---:|
| 8 | 4.69 GiB | 5.97 GiB |
| 20 | 6.02 GiB | 7.30 GiB |
| 40 | 6.02 GiB | 7.30 GiB |

So `feasible_width` now accepts a measured per-worker figure, and `benchmark.sh` feeds each
completed row's `workerGiB` back in before the next width. The ladder is guarded by a
constant only until the first row finishes, and by observation on the actual machine after
that. It only ever tightens: a narrow row understates what a wide one costs in shared pages,
so the measurement may lower the bound and never raise it. Verified at a 60 GiB cgroup
limit — projection 9 workers, a measured 4.69 GiB per worker gives **7**, a measured
1.00 GiB still gives 9.

One defect of mine that CI caught and this laptop could not: resolving the snapshot before
validating arguments made `--rate -1` fail with `FileNotFoundError: no panel snapshot`
instead of a usage error, on every machine without a built snapshot. It passed here because
this one has one.

## 2026-08-17 three failures the rented box would have found instead

Running the whole stack end to end — doctor, migrate, campaign, stop — rather than
reasoning about it turned up three defects, each of which costs money on a metered machine.

### The runbook documented a campaign it could not stop

`## Run` started the campaign with `compose run --rm research`, which names the container
`<project>-research-run-<random>` and deletes it on exit, and `## Stop` then said
`docker stop --time 120 dsl-alpha-research` — a container no configuration has ever
created. `compose.yaml` had already fixed this by adding the `campaign` service with a
stable `container_name`, and the runbook was never updated to match, so the documented stop
was a no-op and the only way to end a run was the `kill -9` that section exists to forbid.
`tests/test_deployment.py` now derives the valid names from `compose.yaml` and checks every
container the runbook stops is one of them.

### `stop_grace_period` was buying nothing, because nothing caught SIGTERM

Measured before: `docker stop --time 120` returned in **0 seconds**, the container exited
**143**, and no checkpoint was written. Both `compose.yaml` and the runbook described an
atomic checkpoint on shutdown that no code implemented.

`research.runner.StopRequest` now installs a handler and the loop stops at the next
generation boundary — after `save_checkpoint`, which is the only point where the fitness
cache and the population agree. It returns rather than re-raising, so the container exits
**0**: a traceback is indistinguishable from a crash to anything reading the exit code.
Measured after, in a container: stop took **4 s**, exit code **0**. A second signal is left
to the default handler on purpose. `CAMPAIGN_INTERRUPTED` gets its first ever caller here;
it was defined and never emitted, so a campaign that ended early looked, in the telemetry,
exactly like one still running.

The consequence for the runbook is that `stop_grace_period` must now exceed **one
generation's wall time** — at `--population 4000` that is minutes, and 120 s would SIGKILL
the checkpoint it exists to protect.

### A dead worker hung the campaign silently — the worst of the three

With a 10 GiB ceiling the cgroup OOM killer took one scoring worker. The campaign did not
crash. It sat at **0.00% CPU for five minutes**, `docker inspect` reporting
`running: true`, the last log line perfectly healthy, memory flat at 2.66 GiB. The cgroup
counters said `oom_kill 1`; nothing in the application said anything. On a rented box that
bills for hours while producing nothing, and the telemetry shows no error.

`multiprocessing.Pool` cannot detect this — it replaces a worker that dies *between* tasks
and waits forever for one that dies *holding* a task. Measured both ways rather than
assumed: killing a worker mid-batch under `Pool` did not complete within 20 seconds;
the same kill against `ProcessPoolExecutor` raises in about one. `ParallelEvaluator` now
uses the executor and converts `BrokenProcessPool` into `WorkerLost`, naming the OOM killer
as the likely cause and the benchmark as the source of the number that prevents it.

### And the projection that caused it

The campaign printed `1 workers x 0.58 GB (+6.5x transients) + parent = ~4.4 GB of 9.2 GB
free` — and was OOM-killed against a 10 GiB limit. The projection was wrong by **2.3x**,
because `TRANSIENT_FACTOR` was measured on a laptop and this was a container.

`DSL_ALPHA_WORKER_GIB` now carries the benchmark's measured `workerGiB` into the campaign,
`affordable_processes` sizes from it when set, and `memory_plan` reports whichever figure it
actually used and says which it is. Verified in the container: the same run now prints
`1 workers x 0.58 GB context (6.46 GB measured) + parent = ~7.0 GB of 9.2 GB free`. A log
line reassuring the reader about a number the run is not using is worse than no log line.

### And a warning, because one worker is not always affordable

`default_processes` floors at one — a campaign that declines to run is not a useful answer —
but one worker does not always fit, and the run then walked straight into the OOM killer.
It now says so first. Verified on the real stack at an 8 GiB ceiling:

```
1 workers x 0.58 GB context (6.46 GB measured) + parent = ~7.0 GB of 7.1 GB free
projected 7.0 GB exceeds the 4.2 GB budget of 7.1 GB available; expect the OOM killer.
```

The projection has one definition — `search.parallel.projected_bytes` — used by both
`memory_plan` and the check. Two copies of that arithmetic is precisely how a log line came
to describe a number the run was not using.

## 2026-08-20 the rented box, measured

A 64-core EPYC 7543 (2 sockets x 32 cores x 2 threads) was rented hourly at $0.799. It
was ordered with 512 GB and **arrived reporting `Mem: 251`** — the machine is authoritative,
and a container limit computed from the order form would have been nearly twice physical RAM.

All five rows carry corpus hash `c9906e13c7a3c6d5`, so they scored identical work:

| workers | seconds | speedup | of ideal | poolGiB | workerGiB | $/10k |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 816.3 | 1.00x | 100% | 21.89 | 20.60 | 9.06 |
| 2 | 432.6 | 1.89x | 94% | 24.82 | 21.09 | 4.80 |
| 4 | 238.1 | 3.43x | 86% | 39.19 | 21.05 | 2.64 |
| 8 | 128.3 | 6.36x | 80% | 38.27 | 21.03 | 1.42 |
| 16 | 70.9 | 11.51x | 72% | 57.43 | 20.88 | 0.79 |

**`t_c` is 4.08 s per candidate**, single core, factor-residual. Every cost figure in the
blueprint descends from 1.3 s measured on a laptop, so they are optimistic by **3.1x**. The
curve never turned over — cost was still halving at 16 workers, and parallel efficiency at
that width beat the 0.75 the model assumed but had never measured.

**The memory model was wrong in a way that matters.** `TRANSIENT_FACTOR = 6.5` projects
3.8 GiB per worker; the worst worker measured **20.6 GiB**, 35x the context. But the
aggregate tells a different story again — the peak is transient and staggered, so workers
never peak together, and the *marginal* worker costs **2.4 GiB** at width. The ceiling guard,
which multiplies the worst worker by the width, therefore cut the sweep off at 6 workers on
a box that comfortably ran 16 in 57 GiB. It stopped an OOM at 38 workers (783 GiB projected
against 251 available) and then over-corrected by roughly 10x. Sizing should use the
aggregate marginal, not the worst single worker.

Five deployment defects were found by running the procedure rather than reading it, and every
one passed the local container drill because that drill ran on macOS, where bind mounts
translate ownership and hide the semantics a Linux host enforces: `prepare.sh` generated one
of the two secrets Compose declares; snapshots were published 0700 by `tempfile.mkdtemp`;
mounted secrets were unreadable by UID 10001; the documented rsync used a GNU-only flag and
would have uploaded a live `TIINGO_API_KEY`; and `benchmark.sh` persisted its results
nowhere, so a completed sweep was destroyed by a later redirect before anyone read it.

## 2026-09-02 W9, at last: does the genetic algorithm earn its cost?

The bake-off has been on the build list since the search was written and had never run. It
matters more than a benchmark: a GA generates a large number of *correlated* trials, and
every deflated-Sharpe threshold is harder to clear because of the count.

`benchmarks/bakeoff.py` runs both engines at an identical budget of distinct canonical
expressions, one grammar, one fitness configuration, one evaluator. It compares **distinct
alphas per 1,000 trials**, not best score — a GA always wins on best training score because
that is what selection does, and that is precisely the number the overfitting literature
calls uninformative.

**The first result was a harness artefact and the correction is the lesson.** It reported the
GA finding "4.09x the distinct alphas per 1,000 trials". But `EvolutionResult.best` is the
accumulated hall of fame and grows past `keep_best`, while `RandomSearchResult.best` is
exactly `keep_best` — so it compared **206 genetic candidates against 60 random ones**, and
most of the 4.09x was 3.4x the candidates. The integration test checked that the trial
budgets matched and never checked the returned set sizes. Both are now truncated to a common
count, ranked by value, with regression tests naming the bug.

Corrected, 3 seeds x 300 distinct trials, top 60 from each:

| engine | trials | distinct | distinct/1k | best value |
|---|---:|---:|---:|---:|
| genetic | 277.3 | 53.3 | 192.3 | **0.058** |
| random | 300.0 | 51.0 | 170.0 | **0.150** |

**On diversity, a tie**: 1.13x sits inside the seed-to-seed range (GA 49-56, random 49-53).
**On the best alpha, random wins 2.6x on every seed**, hitting exactly 0.149778 all three
times — it reliably finds one expression the GA converges away from. The crowding penalty
applies only to selection (the hall "ranks candidates on their own merit"), so `value` is raw
and the comparison is sound.

**The caveat was tested and rejected.** At budget 300 with population 60 the GA received
only **5 generations**, which is barely any selection, so the shallow comparison
disadvantaged the thing under test. The fair variant — population 20, 15 generations at the
same budget — changed nothing that matters:

| GA depth | trials | distinct | best value |
|---|---:|---:|---:|
| 5 generations | 277 | 53.3 | 0.058 |
| **15 generations** | 215 | **49.7** | **0.058** |
| random, no selection | 300 | 51.0 | **0.150** |

Tripling the selection left the best value **identical** and cut absolute distinct ideas by
**7%**. The deeper run's headline 1.36x per-1k is an artefact of a 22% smaller denominator —
a small population produces more duplicate proposals, so it scored fewer distinct trials. It
did not find more; it searched less.

Across six GA runs the algorithm never once found the 0.149778 alpha. Random found it in all
six.

**W9 is answered.** At this budget on this panel the genetic algorithm does not earn its
cost: no more distinct ideas per trial, a 2.6x worse best alpha, and a large volume of
correlated trials that raises the deflated-Sharpe bar every real discovery must clear. Much
larger budgets remain untested and a GA could behave differently there.

**The corollary matters more than the recommendation.** Random search returns roughly 51
behaviourally distinct alphas in its top 60. The library held 91 rows containing 2-3 distinct
ideas. That was a property of the search algorithm, not of the market — the library was never
a fair sample of what the space contains, and the earlier reading that the space is empty was
not supported by it.

This connects to the Gate 0 measurement: a 400-candidate random draw contains **241
behaviourally distinct** alphas at |rho| < 0.9, so the generator was never the constraint and
the collapse to 2-3 ideas in the library happens in *selection*. If the deeper run confirms
the shallow one, the reading is that the GA is costing compute, finding worse alphas, and
inflating the correlated-trial count all at once.

## 2026-09-03 both Gate 1 blockers were missing callers

W9 measured that random search finds a 2.6x better best alpha than the genetic algorithm at
the same budget. Acting on that turned out to be impossible, for two reasons that are the
same reason.

**The better engine could not be selected.** `search/random_search.py` was built by W8 as "a
first-class engine" and had **no production caller** — `research/runner.py` only ever called
`evolve` and the CLI offered no choice. Now `--engine {genetic,random}`, dispatched in the
cycle loop. It needed `RandomSearchResult.cache`: `best` is truncated to `keep_best` after
every batch, so it was the shortlist rather than a record of what the budget bought, and a
campaign cannot checkpoint, resume without rescoring, or count trials for the
multiple-testing correction without the full set. That gap is part of why the engine had no
caller. Verified end to end: two cycles, 59 trials, checkpoint written and loadable.

**The thresholds could not be regenerated.** `validation/calibration.py` could compute them
since it was written and `calibrate()` was called **only by tests**, so `thresholds.json`
still identified snapshot `2026-08-09` while the panel had moved to `2026-08-17` — and
`require_compatible` fails closed, blocking every acceptance decision. `research/calibrate.py`
is the caller.

It lives in `research/` and not `validation/` because the random-alpha null needs the search's
generator and `CONFORMANCE.md` section 3 does not permit `validation -> search`. The first
version sat in `validation/` and `test_the_import_graph_matches_the_declared_contract` caught
it — the architecture test doing exactly its job.

**W13 is done, and it raised the bar rather than lowering it:**

| statistic | 2026-08-09 | 2026-08-17 | change |
|---|---:|---:|---:|
| `abs_icir` | 0.137773 | **0.175531** | **+27%** |
| `abs_icir_shuffled_returns` | 0.078887 | 0.081371 | +3% |

A candidate now needs |ICIR| >= 0.176 to beat a random draw on this panel, against 0.138
before. Recalibration is not a route to acceptances and should not be read as one.

**Gate 1 is now unblocked**: run a campaign with `--engine random` against the recalibrated
thresholds and see whether anything survives validation. That is the first time the question
has been askable.

## 2026-09-03 Gate 1: the search is fixed and there is still nothing there

With the genetic algorithm's convergence removed as a confound, the question the whole plan
was built around became askable. It has been answered.

**The campaign.** `--engine random`, 1,200 distinct candidates, factor-residual objective, the
`2026-08-17` panel, thresholds recalibrated the same day. 48.8 minutes at 2.44 s/candidate on
one worker. The library grew 91 -> 115.

**The validation.** 60 alphas judged on the reserved validation segment. **0 accepted.** Every
one stopped at `gate_ic` — "weak out-of-sample ic" — the first and most basic gate. Not the
deflated Sharpe, not multiple testing, not redundancy. There was no predictive power to lose
to a statistical correction.

Across 151 validation verdicts:

| quantity | value |
|---|---:|
| best **in-sample** \|ICIR\| | 0.1914 |
| best **out-of-sample** \|ICIR\| | **0.1004** |
| median out-of-sample | 0.0223 |
| calibrated threshold | 0.1755 |
| clearing it | **0 of 151** |
| clearing the older, lower 0.1378 bar | **0 of 151** |

**The verdict does not depend on the threshold.** Nothing clears the recalibrated bar and
nothing clears the previous one either. The best out-of-sample alpha reaches 0.10 against a
random-draw null of 0.176 — it is below what a thesis-free expression reaches *in sample* on
this panel. In-sample 0.19 decaying to out-of-sample 0.10 with a median of 0.022 is textbook
overfitting decay, and detecting it is what the pipeline exists for.

**A units error, recorded because it changed the reading.** The first account of this run
compared the campaign's best `fitness` (0.0652) against the `abs_icir` threshold (0.1755) and
concluded the search "never got close". `fitness` is the penalised composite
`edge x churn_factor x size_factor`; the threshold governs `|ICIR|`. In the right units the
campaign did produce in-sample candidates above the bar — 0.1914 and 0.1867 — which simply did
not survive out of sample. The same error made the earlier bakeoff figure (0.1498, also a
`fitness`) look like a contradiction of the campaign's 0.0652 when the two were never
comparable to a threshold at all.

**What this closes.** The plan named this outcome in advance: ">=10 distinct ideas tried, none
survive — strong evidence there is no edge in this universe at this horizon". Random search
returns roughly 51 behaviourally distinct alphas per 60, so the diversity precondition was
met. The result cost a 50-minute local run rather than another rental.

## Current verification status

- Baseline before remediation: 779 passed, 19 PostgreSQL skips; Ruff, formatting,
  byte-compilation, and `pip check` passed.
- The complete hermetic lane passes 817 tests (29 PostgreSQL/slow tests deselected) in
  465 seconds. Combined line coverage is 77%; combined branch coverage is approximately
  86%. The CI line ratchet is 77%, while 90% remains the explicit target.
- Strict mypy passes all 70 production source files without blanket module exclusions.
- Targeted package suites pass: DSL 275, data 172, search 96, validation 67, ensemble
  32, backtesting 36, research orchestration 44, and pure library tests 10.
- The slow reference-alpha lane passes its three selected tests. A deterministic quick
  benchmark now records operator evaluation, candidate scoring, validation resampling,
  and backtesting time, peak memory, and numerical checksums.
- `pip-audit` reports no known vulnerabilities in `requirements-runtime.txt`.
- The PostgreSQL lane still requires a reachable `dsl_alpha_test` service locally; CI now
  supplies it and treats unavailability as failure.
- A fresh immutable `2026-08-15` panel was released after 50 independent Yahoo price
  checks. The release explicitly excludes vendor-reported cash actions and quarantines
  only the dated, cross-source-inconsistent legacy DD history. A one-cycle seeded search
  smoke run completed on it with factor-residual scoring. PostgreSQL unavailability
  prevents a local persisted search -> validation -> ensemble -> backtest evidence run.
- Validation monotonicity is now stored on verdicts and reported from the exact latest
  validation row. Historical verdicts correctly remain unavailable until revalidated.

## Remaining measured work

0. **Stage B onward in the renovation plan.** Stage A closed the correctness firewall;
   Stages B-E (governed data, calibrated discovery, strategy evidence, hardening) have
   not started. Two of them wait on purchase decisions — a point-in-time security master
   and delisting returns — and the ten independent fixed-budget searches in Stage C are
   the first thing that does not fit an 18 GB laptop.
1. Raise the measured 77% combined hermetic coverage ratchet to the target 90% line/85%
   branch policy with invariant tests, not low-value line execution.
2. Complete independent equation/reference verification for every quantitative primitive
   and persist calibration/cross-source data-quality reports.
3. Complete sector verification and add a governed VIX3M source on a future immutable
   snapshot; the current snapshot cannot be overwritten to retrofit it.
4. Establish reviewed full-size benchmark baselines, including real-panel load and
   ensemble fitting, and enforce the documented 10% regression policy.
5. Run the required PostgreSQL lane and a persisted end-to-end evidence run against a
   newly governed reserve. The historically exposed holdout cannot support a final claim.
