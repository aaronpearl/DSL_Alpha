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
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # then add your Tiingo API token
createdb dsl_alpha        # the alpha library
createdb dsl_alpha_test   # the suite truncates, so it needs its own
```

Every command below assumes `.venv/bin/python`. Activate the virtualenv first if you'd
rather type `python`.

## Operating the system

The pipeline runs in order. Steps 1–3 are one-off (repeat them to refresh data); 4–7 are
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
.venv/bin/python -c 'from data.panels import build_panels, save_panels; save_panels(build_panels())'
```

Builds aligned `open/high/low/close/volume` panels, the sector map and the market series
(VIX), then pins them under `data/cache/panels/<as-of-date>/`. Adjustment is computed from
a forward total-return index built out of dividends and split factors — never the vendor's
`adjClose`, which is restated. Every later step loads the most recent snapshot, so the
whole search is reproducible against a fixed input.

### 4. Search — evolve candidate alphas

```bash
.venv/bin/python -m research
.venv/bin/python -m research --cycles 50 --generations 35 --population 350 --patience 15
```

| Flag | Default | What it does |
|---|---|---|
| `--cycles` | 20 | How many search cycles to run |
| `--generations` | 10 | Generations per cycle, before convergence checks |
| `--population` | 120 | Individuals per generation |
| `--patience` | 4 | Generations without improvement before a cycle is declared converged |
| `--min-diversity` | 0.05 | Population diversity below this also ends a cycle |
| `--random-fraction` | 0.75 | Share of cycles starting from a fresh random population rather than seeding from the library |
| `--no-restart` | off | Continue from the converged population instead of restarting |
| `--processes` | all cores | Worker processes for scoring |
| `--name` | `default` | Checkpoint name; keeps concurrent runs apart |
| `--seed` | 0 | Reproducibility |
| `--quiet` | off | Suppress per-generation output |

A cycle ends early once it stops learning. The working population is discarded and a fresh
one generated, while the hall of fame persists to the library — that's how the search
leaves a local optimum without losing what it found. Runs checkpoint every cycle to
`data/cache/research/`, so interrupting one and rerunning the same `--name` resumes it.

**The search only ever sees the training segment.** It scores in-sample and stores whatever
it finds. Nothing it writes has been tested until you run step 5.

### 5. Validate — test what the search stored

```bash
.venv/bin/python -m library validate                    # the validation segment
.venv/bin/python -m library validate --limit 500        # more than the default 300
.venv/bin/python -m library validate --segment holdout  # spends the final reserve
```

Runs each stored alpha through every acceptance gate on data the search never loaded:
out-of-sample IC, deflated Sharpe against the effective trial count, permutation test,
window sensitivity, walk-forward, Fama-French attribution, and redundancy against what's
already accepted. Records a verdict for each — including which gate stopped it — plus
train and out-of-sample metrics, so per-alpha decay is visible.

Defaults to the **validation** segment, not the holdout. A holdout keeps its meaning only
while unexamined, and this command is meant to be re-run; `--segment holdout` is for the
final check. Other flags: `--horizon` (default 5 days), `--permutations` (default 200),
`--quiet`.

### 6. Prune — collapse alphas that restate one another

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

### 7. Inspect — read the library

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

## Development

```bash
.venv/bin/pytest tests/           # test suite (network-free)
.venv/bin/ruff check .            # lint
.venv/bin/ruff format .           # format
```

CI runs all three on every PR. Tests point at `dsl_alpha_test` and truncate it, so they
must never be pointed at the working library — there's a guard test enforcing that.

## Where things live

| Path | Contents |
|---|---|
| `data/reference/` | Committed curated reference data — membership, sectors |
| `data/cache/tiingo/` | Raw downloaded price history (gitignored) |
| `data/cache/panels/<date>/` | Pinned panel snapshots the search scores against |
| `data/cache/research/` | Run checkpoints, one per `--name` |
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
