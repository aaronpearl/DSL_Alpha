# DSL_Alpha

An end-to-end alpha generation system for U.S. equities (S&P 500), built around a custom
DSL for expressing sector-neutral, cross-sectional trading signals. A genetic algorithm
searches the space of DSL expressions; survivors are validated for predictive power,
redundancy and factor exposure before being combined into a forecast.

- **[docs/BLUEPRINT.md](docs/BLUEPRINT.md)** — architecture decisions and design rationale.
  Settled decisions; changes get flagged before they're made.
- **[docs/STATE.md](docs/STATE.md)** — current progress, open questions, what's next.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements-lock.txt
cp .env.example .env      # then add your Tiingo API token
createdb dsl_alpha        # the alpha library
createdb dsl_alpha_test   # the suite truncates, so it needs its own
.venv/bin/python -m library migrate
.venv/bin/python -m research doctor
```

Every command below assumes `.venv/bin/python`. Activate the virtualenv first if you'd
rather type `python`.

## Operating the system

The pipeline runs in order. Steps 1–3 are one-off (repeat them to refresh data); 4–8 are
the research loop you'll run repeatedly.

### 1. Reference data — who was in the index, and in which sector

```bash
.venv/bin/python -m data.universe
```

Writes point-in-time membership and sector tables to `data/reference/`. These are
**committed** curated inputs, so you only need this when refreshing the universe. Details
and the gap-filling workflow are in [Reference data](#reference-data) below.

### 2. Price history — download it once, keep it

```bash
.venv/bin/python -m data.ingest        # every ticker ever in the index
.venv/bin/python -m data.ingest 25     # first 25 only, to check the token works
```

Pulls daily OHLCV plus `divCash`/`splitFactor` from Tiingo into `data/cache/tiingo/`.
Needs `TIINGO_API_KEY` in `.env`. Storing it locally is a correctness requirement, not a
speed one: Tiingo restates history on every corporate action, so an alpha scored in
January and rescored in June would see different inputs from an unpinned source. Resumable
— rerunning skips what's current.

### 3. Panel snapshot — pin the inputs the search will see

```bash
.venv/bin/python -m data.release
```

Builds aligned `open/high/low/close/volume` panels, the sector map and the VIX series,
then pins them immutably under `data/cache/panels/<as-of-date>/`. A manifest hashes every
file and records schema, source provenance, fields, dtypes, and date coverage. Release
also compares a deterministic sample against Stooq and refuses systematic discrepancies;
the complete report is part of the hashed snapshot. Thirty
panel features and five
market series are **derived from these at load time**, so a new feature reaches an
existing snapshot without a re-ingest — nine in `data/derived.py`, sixteen technical
indicators in `data/indicators.py`, and the market context in `data/market.py`. Adjustment is computed from
a forward total-return index built out of dividends and split factors — never the vendor's
`adjClose`, which is restated. Every later step loads the most recent snapshot, so the
whole search is reproducible against a fixed input.

### 4. Search — evolve candidate alphas

```bash
.venv/bin/python -m research
.venv/bin/python -m research --cycles 20 --generations 40 --population 600   # a longer run
```

| Flag | Default | What it does |
|---|---|---|
| `--cycles` | 8 | How many search cycles to run |
| `--generations` | 25 | Generations per cycle, before convergence checks |
| `--population` | 400 | Individuals per generation |
| `--patience` | 4 | Generations without improvement before a cycle is declared converged |
| `--min-diversity` | 0.05 | Population diversity below this also ends a cycle |
| `--random-fraction` | 0.75 | Share of cycles starting from a fresh random population rather than seeding |
| `--crowding-prior` | 50 | Library alphas in the crowding reference set. `0` lets every cycle rediscover what the library already holds |
| `--no-seed-catalogue` | off | Start seeded cycles blind instead of from the 26 hand-written expressions |
| `--raw-ic` | off | Score raw IC instead of the residual the known factors cannot explain |
| `--no-library` | off | Explicit diagnostic mode without PostgreSQL persistence |
| `--no-restart` | off | Continue from the converged population instead of restarting |
| `--processes` | free memory | Worker processes. Unset, the pool is sized against *free* RAM, not total |
| `--name` | `default` | Checkpoint name; keeps concurrent runs apart |
| `--seed` | 0 | Reproducibility |
| `--quiet` | off | Warnings only |

`python -m research --help` is authoritative — the defaults above come from `LoopConfig`
and the parser reads them from it, so the two cannot drift.

The run prints its memory plan before starting, e.g. `4 workers x 0.58 GB (+1.8x
transients) + parent = ~4.8 GB of 11.9 GB free`, and re-checks free memory between
generations: below 1.5 GB it stops the cycle cleanly rather than swapping the machine.
Progress also goes to `data/cache/logs/<name>.log` with timestamps and levels.

A cycle ends early once it stops learning. The working population is discarded and a fresh
one generated, while the hall of fame persists to the library — that's how the search
leaves a local optimum without losing what it found. Runs checkpoint every generation to
`data/cache/research/`, so interrupting one and rerunning the same `--name` resumes without
rescoring cached candidates. RNG state, hall of fame, snapshot identity, scoring version,
and configuration are verified before resume.

**The search only ever sees the training segment.** It scores in-sample and stores whatever
it finds. Nothing it writes has been tested until you run step 5.

### 5. Validate — test what the search stored

```bash
.venv/bin/python -m library validate                    # the validation segment
.venv/bin/python -m library validate --limit 500        # more than the default 300
.venv/bin/python -m library validate --segment holdout  # spends the final reserve
```

Runs each stored alpha through **nine gates** on data the search never loaded: coverage,
out-of-sample IC, orientation, quantile monotonicity, a permutation test, window
sensitivity, walk-forward agreement, Fama-French attribution, and redundancy against
what's already accepted. Records a verdict for each — including which gate stopped it —
plus train and out-of-sample metrics, so per-alpha decay is visible.

This is **Tier 1**: pool admission, which asks *"is this noise?"*. It deliberately omits
the deflated Sharpe, because at a bar of ~2.0 annualised that gate asks *"would I trade
this alpha alone?"* — a question nobody intends to answer yes to about one weak signal,
and the reason a permissive pool never formed. **Tier 2** (`validation/strategy.py`) asks
it of the combined net-of-cost forecast instead, together with PBO via combinatorial
purged cross-validation and the Harvey-Liu-Zhu t > 3.0 hurdle.

Thresholds are calibrated against a null rather than chosen, and recorded in
`data/reference/thresholds.json` with the null, snapshot, segment and date. The old round
numbers sat at or below the median of what a random expression scores — the IC gate was
admitting half of pure noise.

Defaults to the **validation** segment, not the holdout. A holdout keeps its meaning only
while unexamined, and this command is meant to be re-run; `--segment holdout` is for the
final check. PostgreSQL atomically claims each snapshot's holdout and rejects a second
access; historically exposed reserves are marked compromised. Other flags: `--horizon`
(default 5 days), `--permutations` (default 1000 — 200 cannot separate p=0.04 from p=0.06),
`--quiet`.

### 6. Strategy — combine the pool and ask whether it is worth trading

```bash
.venv/bin/python -m research strategy                  # Tier 2 on the validation segment
.venv/bin/python -m research strategy --require-hlz    # add the t > 3.0 hurdle
```

Combines every accepted alpha into one forecast, trades it net of costs, and puts the
result through **Tier 2**: deflated Sharpe, probability of backtest overfitting via
combinatorial purged cross-validation, and optionally the Harvey-Liu-Zhu hurdle. This is
the question Tier 1 deliberately does not ask — *would I trade this?* — asked once, of
the combined thing that would actually be deployed.

Needs at least three accepted alphas. Below that it would be answering the per-alpha
question the two-tier split exists to avoid, and it says so rather than guessing.

Under `research` rather than `library` because this composes stages — `library` owns
persistence, `research` owns orchestration.

### 7. Prune — collapse alphas that restate one another

```bash
.venv/bin/python -m library prune --dry-run       # see what would be superseded
.venv/bin/python -m library prune --threshold 0.8
```

Keeps the better of any pair correlating above the threshold (`--limit` caps how many
alphas are considered, default 500; `--quiet` drops the progress bar). Run **after**
validating:
ties break on the out-of-sample verdict where one exists and in-sample fitness where none
does, and in-sample fitness is exactly the quantity the search inflated. Losers are marked
`superseded_by`, never deleted — deleting them would shrink the recorded trial count and
make every survivor look more significant than it is.

### Choosing a search engine

```bash
.venv/bin/python -m research --grammar productive     # default
.venv/bin/python -m research --grammar retry          # pre-W2 behaviour, for comparison
.venv/bin/python -m research --crossover-rate 0.5 --mutation-rate 0.3 --elite-fraction 0.02
```

The grammar is versioned because it changes what the search can reach. `productive`
samples only productions that can terminate, so realised operator frequency follows a
declared prior; under `retry` it followed retry statistics, which put 9% of operator nodes
on `ts_returns` against a 1.75% uniform share and left the boolean connectives at 0.30%.

`crossover_rate + mutation_rate` must not exceed one — the remainder is the
random-immigrant share, and at the old defaults of 0.6 and 0.45 it was mathematically
unreachable.

Typed random search is available as the control every directed method has to beat:

```python
from search import random_search  # budget counts distinct expressions, not proposals
```

### 8. Inspect — read the library

```bash
.venv/bin/python -m library show                  # top candidates by search fitness
.venv/bin/python -m library show --accepted       # those that cleared validation
.venv/bin/python -m library show --rejections     # which gate stopped the rest
.venv/bin/python -m library show --runs           # search run history and trial counts
.venv/bin/python -m library show --alpha 167b5e   # everything known about one alpha
```

`--limit N` on any of them.

### Starting over

```bash
.venv/bin/python -m library reset                  # asks first
.venv/bin/python -m library reset --yes
.venv/bin/python -m library reset --keep-checkpoints
```

Clears the database **and** the run checkpoints together. Clearing one without the other
doesn't reset anything: the next run resumes mid-cycle and writes the same alphas back.

### Checking the measurement layer

```bash
.venv/bin/pytest tests/test_reference_alphas.py -q
```

Six published effects — 12-1 momentum, one-month and one-week reversal, low volatility,
Amihud illiquidity, volume shock — implemented as DSL expressions and scored end to end,
plus three controls: a random signal and a misaligned alpha that must be flat, and a
**leaking canary** built from the forward return that must score overwhelmingly. Without
that last one, "the reference alphas were flat" and "this harness cannot detect anything"
are the same observation.

The controls run anywhere; the published effects need the pinned snapshot and skip without
one. This is the canary for every future change to the data layer — if published alphas
stop recovering, the problem is the data or the plumbing and no search result means
anything.

### How much of the edge is survivorship?

```bash
.venv/bin/python -m validation.survivorship
```

The universe is reconstructed backwards from a mutable Wikipedia change log, and no
delisting returns are modelled. Both are real limitations, and this measures what they
are worth rather than leaving them as a disclaimer. On the pinned snapshot: 57% of
membership intervals begin at the 2004 reconstruction floor rather than a real join date,
376 names left the index with 271 of those ceasing to trade within five sessions, and
leavers contribute 26% of scored cells — yet removing every leaver's final month moves
the reference alphas by only **1.8% and 0.3%**.

That is why a governed point-in-time universe (Norgate Platinum, $630/yr) is deferred
rather than bought. **Re-run this after any data change; above a 10% shift, buy it.**

The limitation is also printed with every result — `BacktestResult.report()` always ends
with a `universe:` line beside `delistings:`, so a number cannot be quoted without it.

Two more checks have no CLI and are called directly, because both are slow and neither
belongs in a run:

```python
from validation.calibration import shuffled_return_null  # recompute a threshold's null
from search.calibration import random_alpha_null  # the null a search actually faces
from data.crosscheck import cross_check, sample_tickers  # our closes against Stooq's
```

## Watching a campaign

```bash
.venv/bin/pip install -r requirements-dashboard.txt
.venv/bin/uvicorn dashboard.app:app --host 127.0.0.1 --port 8080
ssh -L 8080:127.0.0.1:8080 user@server      # from your laptop
```

**The dashboard is read-only and cannot be made otherwise.** There are no `POST`, `PUT`,
`PATCH` or `DELETE` routes — a test asserts the whole route table exposes only `GET` and
`HEAD` — and it connects with a database role that has no write privilege. Stopping it,
restarting it or never starting it has no effect on a running campaign.

That is deliberate rather than unfinished. Control would mean identity, sessions and CSRF
for a single-user tool, and it would put the one irreversible operation this system has —
claiming the holdout — one click away.

Bind to loopback and reach it over an SSH tunnel or Tailscale. Never publish the port, and
never publish PostgreSQL.

## Development

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/pytest -m "not slow and not postgres"
DSL_ALPHA_TEST_DSN=postgresql:///dsl_alpha_test REQUIRE_POSTGRES_TESTS=1 \
  .venv/bin/pytest -m postgres
.venv/bin/pip-audit -r requirements-runtime.txt
.venv/bin/bandit -q -lll -r dsl data backtesting search validation ensemble library research
```

CI has separate hermetic, required-PostgreSQL, and security lanes. Tests point at
`dsl_alpha_test` and truncate it, so they
must never be pointed at the working library — there's a guard test enforcing that.
See [docs/OPERATIONS.md](docs/OPERATIONS.md) for migration, recovery, and rollback.

## Where things live

| Path | Contents |
|---|---|
| `data/reference/` | Committed curated reference data — membership, sectors |
| `data/cache/tiingo/` | Raw downloaded price history (gitignored) |
| `data/cache/panels/<date>/` | Pinned panel snapshots the search scores against |
| `data/cache/research/` | Run checkpoints, one per `--name` |
| `data/cache/logs/` | Research run logs, one per `--name`, with timestamps and levels |
| `data/reference/thresholds.json` | Calibrated acceptance thresholds, with the null and date each came from |
| PostgreSQL `dsl_alpha` | Alpha library: expressions, metrics, verdicts, run history |

Override the database with `DSL_ALPHA_DSN`, and the test database with
`DSL_ALPHA_TEST_DSN`.

`ensemble/` and `backtesting/` have no command line yet — they're imported by the
validation pipeline and exercised by the test suite. See [docs/STATE.md](docs/STATE.md)
for what's still to come.

## Reference data

Point-in-time S&P 500 membership and sector classifications live in `data/reference/` and
are **committed** — they are curated inputs, not cache. Regenerate with:

```bash
.venv/bin/python -m data.universe
```

This scrapes Wikipedia for index membership and current GICS sectors, and queries SEC
EDGAR for sector *suggestions* on departed names. It writes:

| File | Contents |
|---|---|
| `sp500_membership.csv` | `(ticker, start_date, end_date)` membership intervals since 2004 |
| `sp500_sectors.csv` | Authoritative sectors only — `manual` and `wikipedia_gics` |
| `sector_gaps.csv` | Names still needing a sector, some with a suggestion to verify |
| `ticker_renames.csv` | Index renames Wikipedia doesn't log, needing completion |
| `sectors_manual.csv` | Hand-curated overrides; wins over every other source |

Sector data is never guessed at. EDGAR's SIC codes are emitted as suggestions rather than
written through, because two-digit SIC groups don't align with GICS and because EDGAR
resolves tickers to their *current* registrant — so a recycled ticker returns a different
company entirely. A wrong sector silently breaks the sector-neutrality invariant by
ranking a stock against the wrong peer group; a missing one is visible. See
[BLUEPRINT](docs/BLUEPRINT.md#sector-reference-data).

`data/cache/` is scratch and gitignored. Everything under `data/reference/` is tracked.
