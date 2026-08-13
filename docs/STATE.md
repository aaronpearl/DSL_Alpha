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
**No alpha has ever cleared validation, and now we know by how much.** Until
`python -m library validate` existed, the acceptance pipeline had never been run against
the stored library at all: 638 alphas, zero verdicts, zero evaluations. The search writes
to the library directly, and nothing downstream read the segments `split_context` reserves.

The first real validation run, over the 300 highest-fitness alphas on the validation
segment:

```
accepted 0 of 300
  fails multiple-testing correction  193
  weak out-of-sample ic              107

in-sample |ICIR| 0.145  ->  out-of-sample 0.042      (29% survives; 4 of top 40 flip sign)
best out-of-sample long-short Sharpe            1.25 annualised
bar implied by the correction                  ~2.0 annualised
population redundancy (80 alphas)               0.85 — about 13 independent ideas
trials charged                        9,964 raw -> 1,625 effective
```

Two things are worth separating. The alphas really are weak: a median annualised spread
Sharpe of 0.23 is not a portfolio. But the bar is also genuinely high, because ten
thousand trials cost what they cost — that is the correction working, not misfiring.

**Resolved: what the multiple-testing gate is charged.** The 9,964 trials were spent
searching the *training* segment, and performance is measured on a segment the search never
loaded. Selection on training data consumes no degrees of freedom on an independent
segment; what inflates results there is the number of candidates scored *there*. The gate
now charges the effective independent count of the tested set, with the search's count kept
as a reported cross-check.

**Fixed: the orientation leak.** The pipeline chose which way round to trade each alpha
from its *out-of-sample* IC — a binary degree of freedom taken on the test segment, worth
roughly a doubling of the trial count and awarded silently. Orientation now comes from the
in-sample sign, and an alpha whose out-of-sample IC contradicts it is rejected rather than
turned around. Where no in-sample sign is available the charged trials double.

**Fixed: the seam between segments.** `split_context` cut train/validation/holdout with no
gap, so a 5-day forward label on the last training date was built from validation prices —
the search could see, through its own target, data it was supposed to be blind to.
Segments are now purged by the label horizon.

Earlier changes aimed at the same gap, still untested by a real run:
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

# Test what the search stored. Nothing is validated until this runs.
python -m library validate             # judge on the validation segment
python -m library validate --limit 500
python -m library validate --segment holdout   # spends the final reserve; use once

# Collapse alphas that merely restate one another. Validate first: pruning breaks ties on
# the out-of-sample verdict where one exists, and on in-sample fitness where none does.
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

### What the search is no longer allowed to waste time on
Three classes of expression are provably indistinguishable from a simpler one, and are
rejected before they cost a panel evaluation:
- **Self-nesting** of an operator that is linear (`f∘f` is another linear filter, and they
  commute), idempotent (`f(f(x)) == f(x)`), or an involution (`f(f(x)) == x`) — 14 in all.
- **`cs_zscore`, `cs_demean`, `cs_scale` at the root**, which the evaluator's sector-neutral
  normalisation already performs. Measured byte-identical.
- **Hoistable negations.** Fitness reads `abs(icir)`, so `ts_slope(neg(close), 20)` is
  `ts_slope(close, 20)` under another name — both were in the library, at ICIR ∓0.1368.
  A negation below a linear operator hoists out, because a linear filter is odd.

### The portfolio has a risk model now
Weights were proportional to the sector-normalised signal with a per-name cap and nothing
else. That treats a unit of signal in a 48%-volatility name as interchangeable with one in
a 16%-volatility name — and on the real panel that spread is threefold, 10th to 90th
percentile. Every sector also received equal gross exposure regardless of how much it
moves, so the book's risk landed wherever volatility happened to be highest.

None of it is compensated. A cross-sectional alpha ranks *within* sector and has no view
on volatility, so risk taken from volatility differences is uncompensated by construction.

Measured on the validation segment with `ts_slope(low, 252)` — the one alpha that held up
out of sample:

```
                        net Sharpe   realised vol   beta     maxDD
no risk model (old)        -0.29         5.8%      -0.096   -13.6%
+ inverse-vol sizing       -0.18         5.1%      -0.051   -11.7%
+ sector risk parity       -0.13         5.0%      -0.055   -11.5%
+ capacity enforced        -0.13         5.0%      -0.055   -11.5%
```

Realised volatility down 14%, drawdown down 15%, and **beta roughly halved** — the same
forecast, carrying less uncompensated risk. This is the ten-line version, not the convex
optimiser; for a daily-rebalanced book turnover and costs dominate the optimiser choice,
so the ordering is to remove the free concentration first.

Three costs the first net number was missing: impact now scales with each name's
volatility rather than a flat market-wide coefficient (a flat charge overcharges quiet
mega-caps and undercharges volatile names, which is where the tail positions sit), the
short book is financed at 40bp/yr, and `capacity_estimate` is now enforced rather than
merely reported. Backtests also report realised beta, effective name count, sector
concentration, and how often the turnover cap binds.

### The ensemble sees the regime, and has something to beat
Four changes, all aimed at the same thing — making the combiner's score mean something.

- **Market-context columns.** The booster saw only the alpha signals, so it could not do
  the one thing a tree is uniquely good at here: condition alpha weights on regime. It
  now also sees VIX and its change, cross-sectional return dispersion, sector, and
  month.
- **Samples weighted towards the tails of the book.** A market-neutral book is built from
  the top and bottom of the ranking; the middle is never traded and is where the noise
  lives, yet uniform squared error spent most of the model's capacity there. This is the
  cheap, robust half of the learning-to-rank idea — a lambdarank objective would go
  further, but NDCG-style gains over-weight the top of the book and a long-short book
  needs both tails.
- **Boosting length fitted rather than guessed.** `max_iter` was pinned at 300 with early
  stopping off. It is now chosen by scanning a grid on the purged folds.
- **Baselines and error bars.** Every fit reports what an equal-weighted average of its
  inputs scores and what the best single alpha scores, so "the ensemble adds value" is
  checkable rather than assumed. Permutation importance went from 3 repeats to 10 and
  reports a standard deviation.

The embargo went from 5 sessions to 10: five matched the label span but not the serial
correlation around it. LightGBM is supported as an optional backend and is **not**
required — the gain reported for it is mostly the ranking objective, and the cheap half
of that needs no new dependency.

**Benchmarked, not assumed:** on synthetic signals the four variants score within 0.0002
of each other, which is what should be expected — the synthetic data has no regime
structure for context features to find and no tail asymmetry for the weighting to
exploit. The real comparison needs real accepted alphas, of which there are still none.

### Breaking the monoculture
A top-20 dump was twenty printings of two skeletons: `ts_slope(ts_norm(price, short), 60)`
with `close`/`high`/`low`/`open` interchanged and the inner window flipped. Every one had
negative ICIR of similar magnitude, and every one used the same outer window of 60. Read
together those three facts say the search had converged on a single axis — and that axis
is slow price momentum, one of the most documented and most crowded premia in equities.

Not classically overfit: the trees are shallow, the windows are round, there is no deep
boolean nesting. Overfit at the *population* level, which produces the same outcome —
feed twenty of these to the ensemble and it has one feature with twentyfold redundancy.

Four changes, in rough order of force:

- **Fitness is scored on what the factors cannot explain.** Fama-French attribution ran
  at validation time, by which point thousands of trials had already been spent
  rediscovering momentum. Each candidate's daily long-short return is now regressed on
  the factor matrix during the search, and the score uses the residual. A momentum clone
  keeps its ICIR and loses its residual, so the twentieth is worth what the first was
  worth minus everything the first already claimed.
- **A hard cap of three elites per structural skeleton.** Fingerprint similarity is a
  numeric threshold and cosmetic variants sit just under it; the skeleton — the tree with
  leaves and windows erased — is exact. When a population really is one shape it now
  yields fewer elites rather than more copies, and the generation loop turns the
  difference into offspring.
- **A sub-period stability term.** The training window is cut into three contiguous
  blocks and the score is discounted by the weakest. A slow price trend is exactly the
  kind of signal that lives in one regime.
- **Stacked time-series normalisation is rejected at construction.**
  `ts_zscore(ts_zscore(high, 252), 10)` had reached the top twenty; a z-score of a
  z-score is the inner form under a slightly different window.

Plus a hoist mutation — the search could bury a good sub-expression in a mediocre tree
and had no way to extract it — and a mutation rate that rises when diversity falls.

`skeleton_diversity` is reported per generation. Two skeletons in a top-20 scores 0.10;
healthy is nearer 0.4.

**Measured after the changes, on the real panel.** Structural diversity moved first and
behavioural diversity did not, which is worth recording because the two are easy to
confuse:

```
                              before      after
distinct skeletons, top 20      2           9      (target >= 8)
median pairwise |corr|        0.85        0.64     (target < 0.5)  <- still failing
```

The alphas had stopped looking alike and had not stopped behaving alike, and only the
second matters to an ensemble. The cause was the elite similarity screen sitting at 0.9
while the population's median correlation was 0.64 — it almost never fired. Measured over
six seeds, lowering it to 0.6 takes mean top-ten correlation from 0.454 to 0.350 (lower in
five of six) with mean best fitness unchanged at 0.115; a four-seed run at full size now
gives **mean median |corr| 0.386, inside the target**, at 8 distinct skeletons of 12.

The screen is also now hard rather than advisory. It used to skip near-identical
individuals and then backfill the same slots with them, so a population that was one idea
still filled every elite seat. A population with no variety now yields *fewer* elites, and
the generation loop fills the shortfall with offspring — convergence buys exploration
instead of buying more of itself.

### Sectors are time-varying now
`build_panels` loaded one sector per ticker and broadcast it across twenty years, even
though the reference tables carry `valid_from`/`valid_to`. The September 2018 GICS
restructure makes the cost concrete: Communication Services did not exist before
2018-09-24, when the whole Telecommunication Services sector was renamed into it and
twenty-three names moved across from Information Technology and Consumer Discretionary —
Alphabet, Facebook, Disney, Comcast, Netflix among them, several of the largest weights
in the index.

A static map labelled those names Communication Services back to 2004. That is wrong
twice: they were ranked against a peer group that did not exist, and the sectors they
actually belonged to were left without them. Sector-neutrality is the invariant the whole
system rests on and it is only as good as the peer groups, so this was not a refinement.
The movers are recorded in `data/reference/gics_2018_restructure.csv` and applied by
`sector_frame`.

A name with no sector in the reference tables stays unclassified rather than being half
corrected — `CTL` and `CBS` are the two current cases.

### The feature set
The DSL ran on six inputs — OHLCV and VIX — which is a rich operator set applied to
almost nothing. `data/derived.py` adds nine more, computed from adjusted OHLCV at load
time so existing pinned snapshots gain them without a re-ingest:

| Feature | Why it could not be reached before |
|---|---|
| `typical_price` | Seven nodes to express, and the complexity penalty charges for all seven |
| `dollar_volume` | The `adv{d}` base of ~20 Alpha101 formulas; also the stationary form of `volume` |
| `overnight_ret`, `intraday_ret` | **Unreachable at any cost**: no composition pairs today's open with yesterday's close |
| `pk_var`, `gk_var`, `rs_var`, `yz_var` | Daily range-based variance; up to ~14x the efficiency of close-to-close |
| `amihud_illiq` | Priced illiquidity |

Daily estimators, not windowed operators — the search supplies the window with the same
mutation it uses everywhere else, which keeps the operator set orthogonal and the
redundancy rules provable.

Eleven operators joined them: `ts_ewma`/`ts_dema`/`ts_tema`/`ts_hull` (infinite-impulse
filters, genuinely outside the reach of the rolling windows), `ts_resid` (the part of a
move a rolling regression on another series cannot explain), `vector_neut` (projection
off a *continuous* risk vector, where `cs_demean` only removes a categorical one),
`ts_entropy`, `hump` and `trade_when` (turnover brakes), and `xor`.

`hump` is worth a note: its threshold is a multiple of *today's typical move*, not a
percentage of the signal's level. The obvious version held back exactly nothing on a
`cs_rank` output in [0, 1]; rebased on the typical move it cuts churn from 0.151 to
0.042 across its parameter range.

### Technical indicators
Sixteen more, in `data/indicators.py`, bringing the DSL from 5 panel features to 30. They
are features rather than operators for a specific reason: RSI, ATR and ADX are built on
Wilder smoothing, which is *recursive* — today's value depends on yesterday's value of
the indicator itself. Re-running that recursion inside a mutating tree is slow and
pointless, since it has no free parameter worth evolving.

What matters more than the formulas is making them comparable across the cross-section.
The bounded oscillators — RSI, %K, Williams %R, MFI, %b, CMF, Ultimate, Aroon, Donchian
position, ADX — already are. The unbounded ones are not, and are normalised here: OBV is
a running total whose scale follows share count and listing age, so a `cs_rank` on raw
OBV would rank market capitalisation; MACD and ATR are divided by price.

Wilder smoothing needed care. `ewm(adjust=False)` starts the recursion from the first
observation, while the published formula starts from the simple mean of the first
`period` bars — a fixed offset, largest exactly where the indicator first becomes
readable. Each column is seeded at its own first valid bar, since names join the panel on
different dates.

### Macros, and what is deliberately not an operator
`ts_volatility(x, w)` **is** `ts_std(ts_returns(x, 1), w)`. Registering it would give one
signal two spellings and let the search count each as a discovery. It is instead a
*macro*: drawn as one choice and expanded before hashing, so a three-node idiom costs one
draw rather than three lucky ones, while the canonical form stays unique. Random alphas
containing the volatility idiom went from near-zero to ~20%.

Also skipped on purpose: `clip` (`cs_winsorize` already is it), a `ts_wma` operator
(`ts_decay_linear` already is the weighted moving average), and fractional differencing
(`cs_rank` and the root contract already absorb the scale it preserves).

### Conditional nesting is capped
Deep `where`/boolean trees are the main overfitting vector in formulaic genetic
programming: each logical node carves history into cases, and enough of them memorise
which episodes to trade. Arithmetic bloat is charged by the complexity penalty; logical
nodes are now capped separately at two per tree, because a logical node buys far more
overfitting per node than an arithmetic one.

### The window-sensitivity gate
A real effect sits on a plateau: nudge the window and it weakens smoothly. An overfit one
is a spike at whichever value happened to fit the training noise. `validation/sensitivity.py`
perturbs one window at a time by ±40-50% and rejects an alpha whose neighbours lose more
than half its |IC| or disagree on direction.

This is deliberately the *inverse* of optimising the constants. The search already swept
those windows — `ts_slope(close, ...)` at 10, 15 and 20 all reached the library, 15 won
in-sample and retained 23% out of sample, while `ts_slope(low, 252)` retained 111%. Tuning
on training data would have kept the spike, discarded the plateau, and spent degrees of
freedom the multiple-testing correction never learns about. Read as a rejection rule the
same arithmetic costs nothing, because it can only ever remove candidates.

The gate is unit-tested but has not yet fired on real data: every candidate so far dies at
an earlier, cheaper gate.

## Module layering
The import graph is now acyclic and one-directional, and a test enforces it:

```
dsl          -> (nothing)
backtesting  -> (nothing)
data         -> dsl
search       -> backtesting, data, dsl
validation   -> backtesting, dsl
ensemble     -> backtesting, dsl
library      -> backtesting, data, dsl, search, validation
research     -> data, dsl, library, search
```

Four moves got it there. `backtesting/validation.py` (permutation, bootstrap,
walk-forward) became `validation/resampling.py` — a permutation test is not a simulation
of trading. `backtesting/report.py` became `validation/report.py` for the same reason,
and because leaving it forced `backtesting` to import `validation`, which imports it
back. `research/panels_io.py` became `data/panels_io.py`, since reading pinned panels off
disk is data access, and its old home made `search` import the orchestration layer to
load data. And `dsl/simplify.py` became `search/simplify.py`: negation folding is a
judgement about what is worth *trying*, which depends on how fitness scores things, not a
statement about what the language can express.

Two genuine cycles existed before this: `search` <-> `research`, and `library` <->
`research` — the second consisting entirely of one path string, now in `data/paths.py`.

There is also now one integration test. Every other test in the suite is a unit test,
which leaves a specific hole: nothing notices when two modules stop agreeing on an
interface, because each side keeps its own tests green while the seam between them rots.
It runs search -> validate -> ensemble -> backtest and asserts each stage hands the next
something usable.

Dependencies are pinned exactly for numpy, pandas, scikit-learn and scipy. The
sector-neutral invariant is asserted byte-identical and the deflated-Sharpe arithmetic is
compared against fixed thresholds, so a minor-version change in how a reduction
accumulates can move a result without breaking a test.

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
