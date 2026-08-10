# Current State
_Last updated: 2026-08-09_

All nine phases are built and merged. 441 tests, lint and format clean, CI green.
`python -m research` is the entry point.

## What exists

| Package | What it does |
|---|---|
| `dsl/` | Expression representation, static type system, 47 operators, evaluation, sector-neutral root contract |
| `data/` | Point-in-time S&P 500 universe, sectors, Tiingo ingest, PIT adjustment, panel assembly |
| `backtesting/` | Forward returns, IC/decay/turnover metrics, Monte Carlo validation, portfolio simulation with costs |
| `search/` | Strongly-typed genetic search, parallel scoring |
| `validation/` | Fama-French attribution, PCA redundancy, the acceptance pipeline |
| `library/` | PostgreSQL alpha library: expressions, metrics, provenance |
| `ensemble/` | Gradient-boosted combiner with purged, embargoed cross-validation |
| `research/` | The long-running loop: checkpointing, library seeding, orchestration |

Leakage is guarded structurally at three layers, each with its own property test: the
DSL's causality check, the evaluation harness's execution gap, and the portfolio engine's.

## The honest gap
**No alpha has ever cleared validation.** Two searches have run; both produced candidates
that collapsed out of sample. Everything downstream — library, ensemble, backtest — is
verified machinery waiting on inputs.

The most recent changes were aimed squarely at this and have not yet been tested by a
real run:
- Multiple-testing correction now charges *effective* trials rather than raw ones, since a
  converging search does not produce independent draws. The gate was previously
  unclearable at realistic effect sizes.
- Selection now penalises resemblance to better-ranked candidates, so the search stops
  spending its budget re-deriving one idea.
- Scoring runs across a process pool (measured 4.5x including start-up), runs checkpoint
  every cycle, and each cycle seeds from the library so repeated runs compound.

## How to run it
```bash
# Search. Stops a cycle once it converges, then restarts from a fresh population.
python -m research --cycles 50 --generations 15 --population 120 --patience 4 --random-fraction 0.75

# Look at what it found.
python -m library show                 # top candidates by search fitness
python -m library show --accepted      # those that cleared validation
python -m library show --rejections    # which gate stopped the rest
python -m library show --alpha 167b5e  # everything known about one alpha

# Collapse alphas that merely restate one another.
python -m library prune --dry-run      # see what would be superseded
python -m library prune --threshold 0.8

# Start over. Clears the database and the run checkpoints together — clearing one
# without the other does not reset anything.
python -m library reset
```
A cycle ends early when it stops learning — `patience` generations without improvement,
or population diversity collapsing. The working population is then discarded and a fresh
one generated, while the hall of fame persists to the library. That is how the search
leaves a local optimum without losing what it already found. `--no-restart` continues
from the converged population instead.

Alphas live in PostgreSQL (`dsl_alpha`). Tests use a separate `dsl_alpha_test` database,
because the suite truncates.

### Keeping the search broad
The first long run ended with **49% of 1,460 candidates rooted in `ts_slope`** — 83 of
the top 100. Three compounding causes, all now addressed:
- **Seeding was a feedback loop.** Every cycle started from the best-known alphas, which
  were whatever won last time, so each cycle began inside the same family and confirmed
  it. `--random-fraction 0.75` now starts three cycles in four from a completely fresh
  random population; the seeded minority exists to refine what blind search turns up.
- **Elites were the top k by raw fitness**, which quietly undid the crowding penalty:
  selection was discouraged from favouring one family while the elites carried it into
  every following generation regardless. Elites are now chosen for diversity.
- **Library seeds are spread across operator families**, capped at 25% per root operator,
  so the seed set surveys what has worked rather than repeating one lineage.

**No operator may nest directly in itself when doing so provably changes nothing.** `ts_slope` is a linear filter,
so nesting it commutes — `ts_slope(ts_slope(x, 2), 10)` and `ts_slope(ts_slope(x, 10), 2)`
are the same signal under different canonical strings, which is why some stored pairs
correlate at exactly 1.000000. Each spelling counted as a separate discovery; 27% of
`ts_slope` alphas in the library were nested forms of one another. `ts_mean`, `ts_sum`,
`ts_delta`, `ts_delay` and `ts_decay_linear` share the property, so all six are marked
`is_linear` and rejected at construction. Two further classes were found the same way and
are rejected on the same grounds: **idempotent** operators, where `f(f(x)) == f(x)` —
`abs`, `sign`, `cs_rank`, `cs_zscore`, `cs_demean`, `cs_scale` — and **involutions**, where
`f(f(x)) == x` so the nested pair is a two-node way of writing its own input — `neg`,
`inverse`. Fourteen operators in total. Only a *direct* self-nest is blocked —
`ts_slope(ts_mean(x, 5), 20)` remains reachable, and normalising indirect compositions
away would need algebra. The hall of fame also now dedups by signal fingerprint, so one
idea cannot occupy several slots in the reported top-N.

Worth being clear that `ts_slope` was not winning through a bug: it genuinely scored
higher on |ICIR| (0.094 against 0.073) and monotonicity, and turnover explained only
0.0036 of a 0.0232 fitness gap. The problem was that the search never explored widely
enough to find out what else was there.

**Three cross-sectional operators do nothing at the root.** `evaluate_alpha` already
demeans and L1-normalises every alpha within `(date, sector)`, which subsumes `cs_zscore`,
`cs_demean` and `cs_scale` exactly — output measured byte-identical with and without them.
Around 5% of random alphas were rooted in one, each paying a full panel evaluation for zero
effect; `search/fitness.py` now rejects them structurally, before evaluating, as
`"redundant root"`. They stay legal and useful *inside* a tree, so this is a search rule
rather than a language rule.

`cs_rank` is deliberately not in that set: ranking is non-affine and genuinely changes the
signal (correlation 0.9613 against the bare alpha). It is also not encouraged. Wrapping
five real alphas in it *lowered* IC in four of five, because it discards the magnitude the
raw signal carries. The Alpha101 convention of wrapping everything in `rank(...)` exists
because that framework has no automatic normalisation; ours does, so the convention does
not carry over.

Correlated alphas are **marked superseded, not deleted**. The deflated Sharpe ratio needs
the true count of candidates examined; deleting the losers of each comparison would
shrink that count and make every survivor look more significant than it is.

## Next
1. **Run the search properly.** `python -m research --cycles 50 --generations 15
   --population 120 --random-fraction 0.75`. This is the first configuration where acceptance is achievable.
2. **Push survivors through the pipeline** — validation, library, ensemble, backtest. That
   is the first genuine end-to-end pass and the first net-of-costs number.
3. **If it still finds nothing**, the remaining lever is the feature set. Only six inputs
   exist, and 43% of the Alpha101 reference alphas use `vwap`, which Tiingo EOD cannot
   provide. A `typical_price` proxy `(high+low+close)/3` would make a large family of
   structures reachable in one node instead of five, which matters under a complexity
   penalty.

## Known limitations
- **354 sectors are `suggested_unverified`** in `data/reference/sectors_manual.csv` —
  model-supplied, awaiting review. The tag is provenance, not a defect: if an alpha
  behaves oddly inside one sector, it says where to look first.
- **11 ticker renames** remain in `data/reference/ticker_renames.csv`. Until filled, both
  old and new tickers can appear as simultaneous members.
- **The September 2018 GICS restructure is not encoded.** The schema is time-varying but
  every row currently spans all history, so names moved into Communication Services sit in
  the wrong sector before 2018.
- **The symbol map has no date dimension**, so 11 intervals are excluded rather than
  remapped. `IR` is the clearest cost — a current member dropped entirely, because old
  Ingersoll-Rand's history lives under `TT`.
- **Early history is thin and non-randomly so.** Median names per date runs 394 in 2004 to
  511 in 2026 against a real index of ~500 throughout, and 28 of the 33 tickers with no
  price data exited by 2013 — disproportionately companies that failed or were acquired.
  Treat pre-2010 results as indicative, not evidential.
- **The holdout is partly spent.** Alphas were scored on it before the three-way split
  existed. The validation segment now absorbs threshold tuning.

## Notes
- The 16 skills under `.claude/skills/` come from `JoelLewis/finance_skills`, mostly its
  `wealth-management` plugin. Relevant here: `factor-investing`, `equities`,
  `volatility-modeling`, `performance-metrics`, `historical-risk`, `data-quality`,
  `market-data`. The rest are noise. `skills-lock.json` is managed by external tooling and
  should be pruned through that, not by deleting symlinks.
- A spawned process pool means any script constructing one must guard `__main__`, or each
  worker re-imports the caller and the process tree grows without bound.
