# What changed in response to the master review

Everything done since `DSL_Alpha_Master_Review.md` landed. Eight pull requests, plus four
follow-up commits that fixed problems the first real run exposed.

**Totals:** 55 files, +4,455 / −235 lines. Tests 478 → **725**. Operators 47 → **57**.
Panel features 5 → **30**.

The review is not treated as a checklist to be ticked. Part XIV of it argues *against*
several ideas, and I took those as decisions rather than tasks. Where I departed from the
review's recommendations I say so, with the reason, in [Departures](#departures).

---

## How to read this

The eight PRs are stacked — each is based on the previous one, so they must merge
bottom-up. `#20 → #21 → #22 → #23 → #24 → #25 → #26 → #27 → #28 → #29 → #30`.
(#20–#22 predate the review and were already open.)

| PR | Branch | Theme |
|---|---|---|
| [#23](https://github.com/aaronpearl/DSL_Alpha/pull/23) | `feature/validation-statistics` | Three statistical leaks |
| [#24](https://github.com/aaronpearl/DSL_Alpha/pull/24) | `feature/dsl-features` | Features and operators |
| [#25](https://github.com/aaronpearl/DSL_Alpha/pull/25) | `feature/data-correctness` | Point-in-time sectors, data hygiene |
| [#26](https://github.com/aaronpearl/DSL_Alpha/pull/26) | `feature/break-the-monoculture` | Part XV, the monoculture |
| [#27](https://github.com/aaronpearl/DSL_Alpha/pull/27) | `feature/ensemble-upgrade` | The combiner |
| [#28](https://github.com/aaronpearl/DSL_Alpha/pull/28) | `feature/portfolio-risk` | The missing risk model |
| [#29](https://github.com/aaronpearl/DSL_Alpha/pull/29) | `feature/technical-indicators` | 16 indicators |
| [#30](https://github.com/aaronpearl/DSL_Alpha/pull/30) | `feature/structure` | Layering, plus the post-run fixes |

---

## PR #23 — Three statistical leaks

### The orientation leak

`validate()` chose which way round to trade each alpha using its **out-of-sample** IC,
then fed the resulting Sharpe to the deflated-Sharpe gate. Picking whichever sign makes
the test-segment Sharpe positive is a selection made on the test segment: one binary
degree of freedom, worth roughly a doubling of the trial count, awarded silently.

Orientation now comes from the in-sample IC, which the search already recorded. An alpha
whose out-of-sample sign contradicts its in-sample sign is a **failed forecast** and is
rejected rather than turned around and kept.

> **Measured:** on the real library, 16 alphas were rejected for flipping sign out of
> sample. The leak had been silently rescuing all 16.

### The unpurged seam

`split_context` produced contiguous segments. That stops data flowing backwards through
the panel but not through the *target*: a 5-day forward label on the last training date
is built from the first days of validation, so the search could see, through its own
labels, data it was supposed to be blind to. Segments are now purged by the label
horizon — the same correction `ensemble/cv.py` already applied between its folds.

### The wrong trial count

The multiple-testing gate was charged the search's 9,964 raw candidates (1,625
effective). Those were spent on the *training* segment, and selecting on training data
consumes no degrees of freedom on a segment the search never loaded. What inflates
results there is the number of candidates scored *there*.

> **Measured:** charged trials 1,625 → **33**. Max deflated Sharpe 0.18 → **0.81**
> against a 0.95 bar. Still nothing accepted, but the bar is now honest.

**Supporting changes:** the deflated Sharpe receives the *measured* dispersion of Sharpe
ratios across the tested population rather than falling back to the sampling error of a
single estimate; `pca_report` shrinks the correlation matrix before eigendecomposition,
because noise spreads the spectrum, inflating effective rank and so *understating*
redundancy — an error that runs against us by raising the bar; the walk-forward result
was computed and never gated on, and is now a threshold; permutations 200 → 1000.

**A pre-existing bug found here:** your uncommitted `elite=40` default exceeded small
population sizes, making every individual an elite. The search produced no offspring and
stopped evolving while still reporting progress. Now clamped to a quarter of the
population.

---

## PR #24 — Giving the DSL something to work with

The operator set was rich and the feature set was five columns. That is not a small
language; it is a large one pointed at almost nothing.

### Nine derived features

Computed in `data/derived.py` from adjusted OHLCV **at load time**, so existing pinned
snapshots gain them without a re-ingest.

| Feature | Why it was out of reach |
|---|---|
| `typical_price` | Seven nodes to express; the complexity penalty charges for all seven |
| `dollar_volume` | The `adv{d}` base of ~20 Alpha101 formulas; also the stationary form of `volume` |
| `overnight_ret`, `intraday_ret` | **Unreachable at any price** — no composition pairs today's open with yesterday's close |
| `pk_var`, `gk_var`, `rs_var`, `yz_var` | Daily range-based variance, up to ~14× the efficiency of close-to-close |
| `amihud_illiq` | Priced illiquidity |

These are *daily estimators*, not windowed operators. The search already knows how to
wrap `ts_mean(gk_var, w)` and mutate `w`; a `ts_garman_klass(window)` operator would
duplicate that machinery and break the orthogonality the redundancy rules depend on.

### Eleven operators

`ts_ewma`, `ts_dema`, `ts_tema`, `ts_hull` — infinite-impulse filters, genuinely outside
what rolling windows can express. They exist as operators rather than compositions
precisely because `ts_ewma(ts_ewma(x, w), w)` is rejected as a self-nested linear filter,
and that is the term DEMA and TEMA are built from.

`ts_resid` says "the part of this move a rolling regression on that series does not
explain". `vector_neut` projects off a *continuous* risk vector, which no combination of
the categorical operators reproduces. `hump` and `trade_when` are turnover brakes;
`ts_entropy` and `xor` fill smaller gaps.

### Macros

`ts_volatility(x, w)` **is** `ts_std(ts_returns(x, 1), w)`. Registering it as an operator
would give one signal two spellings and let the search count each as a discovery. It is
drawn as one choice and expanded before hashing, charged its full expanded depth against
the budget.

> **Measured:** alphas containing the volatility idiom went from near-zero to ~20%.

### A cap on conditional nesting

Deep `where`/boolean trees are the main overfitting vector in formulaic GP — each logical
node carves history into cases. Capped at two per tree, budgeted separately from
arithmetic complexity, because a logical node buys far more overfitting per node.

---

## PR #25 — Point-in-time sectors

`build_panels` loaded one sector per ticker and broadcast it across twenty years, though
the reference tables have carried `valid_from`/`valid_to` all along.

The September 2018 GICS restructure is what makes that expensive. Communication Services
did not exist before 2018-09-24; on that date the whole Telecommunication Services sector
was renamed into it and twenty-three names moved across from Information Technology and
Consumer Discretionary — **Alphabet, Facebook, Disney, Comcast and Netflix among them.**

A static map labels all of those Communication Services back to 2004. That is wrong in
both directions: they get ranked against a peer group that did not exist, and the sectors
they actually belonged to lose members they had. Every `cs_*` value in every backtest
spanning 2018 is affected, and sector-neutrality is the invariant the whole system rests
on.

Movers are recorded in `data/reference/gics_2018_restructure.csv`. A name the reference
tables cannot classify at all is left unclassified rather than half-corrected — `CTL` and
`CBS` are the two current cases.

**Also:** a liquidity floor (the zombie filter caught prices that stopped moving, nothing
caught names that still move but cannot absorb a trade — and a cross-sectional alpha puts
all its capital in the tails); outlier rejection *before* the DSL sees anything, dropping
only moves that **reverse**, which keeps genuine crash days in the panel; request spacing
with retries; VIX from cache by default.

---

## PR #26 — The monoculture (Part XV)

Your top twenty were twenty printings of two skeletons, all with negative ICIR of similar
magnitude and all with an outer window of 60. Not classically overfit — shallow trees,
round windows, no boolean nesting — but **overfit at the population level**, which
produces the same outcome. And the axis it had converged on is slow price momentum: real,
documented, and purchasable in an ETF.

### Fitness scores what the factors cannot explain

Fama-French attribution existed but ran at *validation* time, long after the search had
spent thousands of trials rediscovering the premium. Each candidate's daily long-short
return is now regressed on the factor matrix during scoring, and the residual information
ratio replaces the raw ICIR.

> **A bug I introduced and caught here:** the first version subtracted the fitted
> intercept along with the factor exposures. OLS forces the residual mean to exactly
> zero, so every candidate scored precisely `0.0000`. The intercept **is** the alpha.

### A hard cap of three elites per skeleton

Fingerprint similarity is behavioural and catches trees that do the same thing; it is
also a numeric threshold, and cosmetic variants sit just under it. The *skeleton* — the
tree with every leaf and window erased — is exact and needs no threshold.

**Also:** a sub-period stability term (an alpha that works in one regime has a fine
average and no future); `ts_rank`/`ts_zscore` may no longer wrap one another, having
reached the top twenty as `ts_zscore(ts_zscore(high, 252), 10)`; a hoist mutation, since
a good sub-expression buried in a mediocre tree previously had no way out; a mutation
rate that rises when diversity falls.

---

## PR #27 — The ensemble

Four changes, none altering its shape — a pooled cross-sectional booster on a
within-sector rank target with purged folds was already right.

**It could not see the regime.** The model was shown alpha signals and nothing else,
which denies a tree the one thing it is uniquely suited to here: conditioning alpha
weights on market state. It now also receives VIX and its change, cross-sectional
dispersion, sector, and month — all same-date, with a causality test to keep them so.

**It spent capacity on the untraded middle.** A long-short book is built from the tails;
the middle is never a position and is where the noise concentrates, yet uniform squared
error fit it just as hard. Samples are weighted by distance from mid-book, with a floor
so the middle is downweighted rather than discarded.

**Its boosting length was a guess** — `max_iter` fixed at 300 with early stopping off.

> **A bug I introduced and caught here:** my first fix read `n_iter_` off the fitted fold
> models. With early stopping disabled `n_iter_` is *always* exactly `max_iter`, so it
> "selected" 300 every time and selected nothing. Replaced with an explicit purged grid
> scan, which now picks 200 over 300 on test data.

**It had nothing to beat.** Every fit now reports the equal-weighted-inputs score and the
best-single-alpha score, so "the ensemble adds value" is a claim that can fail.
Permutation importance went from 3 repeats to 10 with a standard deviation.

Embargo 5 → 10 sessions. LightGBM is an **optional** backend, not required.

> **Benchmarked, not assumed:** on synthetic signals the four variants land within 0.0002
> of each other — the expected result, since synthetic data has no regime structure to
> condition on. The comparison that matters needs real accepted alphas, of which there
> are still none.

---

## PR #28 — The risk model

Weights were the sector-normalised signal with a per-name cap, and nothing else. That
treats a unit of signal in a 48%-volatility name as interchangeable with one in a
16%-volatility name — and on the real panel that spread is threefold between the 10th and
90th percentile.

None of that risk is compensated. A cross-sectional alpha ranks *within* sector and has
no view on volatility, so anything the book picks up from volatility differences is
uncompensated by construction.

> **Measured** on the validation segment with `ts_slope(low, 252)`, the one alpha that
> held up out of sample:
>
> ```
>                         net Sharpe   realised vol   beta     maxDD
> no risk model (old)        -0.29         5.8%      -0.096   -13.6%
> + inverse-vol sizing       -0.18         5.1%      -0.051   -11.7%
> + sector risk parity       -0.13         5.0%      -0.055   -11.5%
> + capacity enforced        -0.13         5.0%      -0.055   -11.5%
> ```
>
> Volatility −14%, drawdown −15%, **beta roughly halved.**

Deliberately the ten-line version, not the convex optimiser: for a daily-rebalanced book
turnover and costs dominate the optimiser choice, so remove the free concentration first.

**Three costs the first net number was missing:** impact scaled with a flat market-wide
coefficient, but the empirical law is `impact ~ Y·σ·√(trade/ADV)`, so a flat charge
overcharges quiet mega-caps and undercharges volatile ones — exactly where the tail
positions sit; the short book was financed at nothing; and `capacity_estimate` reported a
ceiling nothing acted on, so a backtest could print a capacity number alongside positions
exceeding it.

Backtests now also report realised beta (flagged past 0.10 — sector-neutral is **not**
beta-neutral), effective name count, sector concentration, and how often the turnover cap
binds.

> **A bug I introduced and caught here:** `book_beta` divided a `ddof=1` covariance by a
> `ddof=0` variance, biasing the result by `(n−1)/n`.

---

## PR #29 — Technical indicators

Sixteen, taking the DSL from 14 panel features to 30: RSI, MACD, Bollinger %b and width,
ATR, Stochastic %K, CCI, Williams %R, ADX, MFI, Chaikin money flow, Ultimate Oscillator,
Aroon, Donchian position, OBV, TRIX.

Features rather than operators because RSI, ATR and ADX are built on Wilder smoothing,
which is **recursive** — today's value depends on yesterday's value of the *indicator*.
Re-running that recursion inside a mutating tree is slow and buys nothing, since it has
no free parameter worth evolving.

Comparability across the cross-section matters more than the formulas. Bounded
oscillators already compare directly. Unbounded ones do not: raw OBV is a running total
whose scale follows share count and listing age, so `cs_rank` over it would rank **market
capitalisation** rather than accumulation. OBV is differenced and divided by turnover;
MACD and ATR by price.

> **A bug I introduced and caught here:** `ewm(alpha=1/n, adjust=False)` seeds the
> recursion from the *first observation*, while Wilder's published formula seeds from the
> mean of the first `n` bars. The gap is a fixed offset, largest exactly where the
> indicator first becomes readable. Each column is now seeded at its own first valid bar,
> since names join the panel on different dates.

---

## PR #30 — Layering, then the post-run fixes

### The import graph

Two genuine cycles existed: `search` reached into `research` to load a snapshot while
`research` imported `search`; and `library` took a path constant from `research` while
`research` wrote to the library.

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

Four moves got it there, each the same argument. `backtesting/validation.py` →
`validation/resampling.py` (a permutation test is not a simulation of trading).
`backtesting/report.py` → `validation/report.py` (same reason, and the actual source of
the tangle). `research/panels_io.py` → `data/panels_io.py` (reading pinned panels off
disk is data access). `dsl/simplify.py` → `search/simplify.py` (negation folding is a
judgement about what is worth *trying*, which depends on how fitness scores things).

A test enforces acyclicity, so this cannot rot.

**Also:** deduplicated `correlation_matrix`, which existed in two places with quietly
different missing-value behaviour — both right for their caller, now one implementation
with the policy as an argument. Pinned numpy, pandas, scikit-learn and scipy exactly. And
**the integration test the suite did not have**: every other test is a unit test, which
leaves a specific hole — nothing notices when two modules stop agreeing on an interface,
because each side keeps its own tests green while the seam between them rots.

### Then the first real run exposed four more problems

**The factor matrix never reached the search.** `evaluate_fitness` accepted `factors`,
`evolve` and `ParallelEvaluator` forwarded it, and `research/runner.py` never supplied
one. Every real search still scored raw IC. This is the same failure the repo already had
once, when the entire validation pipeline sat unwired while the library filled with 638
untested alphas. **A feature with passing unit tests and no caller looks finished from
every angle except the one that matters.**

**Every candidate scored negative.** Turnover and complexity were flat subtractions,
which worked while the first term was the raw |ICIR| of ~0.1–0.2. Scoring the factor
residual dropped that by an order of magnitude while the penalties kept their old scale —
`0.30 × churn` is ~0.15, `0.01` per node is 0.05 on a five-node tree. Both dwarfed the
signal, the ordering inverted, and the search began ranking by **cheapness**. It returned
a bare `cmf` — three nodes, no windows, no edge — as its best result. Penalties are now
fractions of the edge rather than subtractions from it.

**An alpha with no values reached the booster.** One whose lookback exceeds the segment
evaluates to an empty column; sklearn then failed deep inside its own parallel code with
an error naming neither the alpha nor the segment.

**And the run took your machine down.** See below.

---

## The memory problem

Three crashes on an 18 GB laptop. My first attempt at a fix was wrong in three separate
ways, and the failure mode is not graceful — it swaps, then the machine dies.

1. **I budgeted against total memory.** 19.3 GB total, 9 GB actually free. A pool sized
   against 19.3 GB was doomed before it started.
2. **I did not count the parent**, which holds a full context of its own, already
   resident, before a single worker starts.
3. **I did not count transients.** Evaluating a tree allocates an intermediate panel per
   node and pandas does not hand that back promptly.

Underneath all three: I had taken the DSL from 6 features to 30 without noticing that
every pool worker holds a full copy. That turned a 225 MB context into 1.13 GB, silently,
five PRs earlier.

| | before | now |
|---|---|---|
| context per process | 1.13 GB | **0.58 GB** |
| workers | 10 | **4** |
| total | **11.3 GB** | **4.8 GB of 11.9 free** |

Panels are float32 except `close`. Everything the DSL does with them is scale-free —
ranks within sector, correlations, ratios — so seven significant digits is ample; the
worst accumulation is a 252-day rolling sum at ~1e-7 relative error, and the result is
then *ranked*, which discards far more precision than that. `close` stays float64 as the
one panel used as a **level**: forward returns and position drift compound from it.

Free memory is read from `vm_stat`/`MemAvailable`, and **checked between generations** —
a start-time budget is useless if you open a browser mid-run. Below 1.5 GB free the cycle
stops cleanly. That is deliberately not counted as convergence: the search was still
learning and was interrupted, so restarting from scratch would discard a working
population for the wrong reason.

---

## Did any of it work?

The review's Part XV.5 specifies three diagnostics. Measured on the real panel:

| Diagnostic | Before | After #26 | Now |
|---|---|---|---|
| Distinct skeletons in top 20 (want ≥8) | 2 | **9** ✅ | 8 of 12 ✅ |
| Median pairwise \|corr\| (want <0.5) | 0.85 | 0.64 ❌ | **0.386** ✅ |
| Sign spread | 20/0 | 19/1 | 20/0 |

**#26 fixed structural diversity and did not fix behavioural diversity** — the alphas
stopped *looking* alike without starting to *behave* differently, and only the second
matters to an ensemble.

I first guessed the cause was fitness reading `abs(icir)`. **Testing that directly showed
I was wrong:** an alpha and its negation are already rejected as sign duplicates, and the
IC sign varies between alphas, so sign is a property of each alpha rather than an
artefact of scoring.

The real cause was the elite similarity screen sitting at **0.9** while the population's
median correlation was 0.64 — it almost never fired. Over six seeds, lowering it to 0.6
took mean top-ten correlation from 0.454 to 0.350 (lower in five of six) with mean best
fitness **unchanged** at 0.115. Verified at full size over four seeds: **0.386**.

The screen was also advisory rather than hard — it skipped near-identical individuals and
then backfilled the same slots with them. My own inconsistency: I had made the skeleton
cap hard and left this one soft.

**Sign spread remains one-sided and I have not explained it.** It is the one XV.5 target
still failing.

---

## Departures

Where I did not do what the review says, and why.

| Item | Decision |
|---|---|
| Fractional differencing | Skipped — Part XIV's own argument: `cs_rank` and the root contract already absorb the scale it preserves |
| NSGA-II, PPO/RL | Deferred — Part XIV: wrong bottleneck for this stage |
| SQLite for the library | Skipped — Part II marks it optional and low-priority; Postgres works |
| `clip` operator | Skipped — `cs_winsorize(x, max_std)` already is it |
| `ts_wma` operator | Skipped — `ts_decay_linear` already *is* the weighted moving average |
| LightGBM as the default | Made **optional**. The reported gain is mostly the ranking objective, and the cheap half of that (tail weighting) needs no new dependency. NDCG-style gains over-weight the top of the book; a long-short book needs both tails |
| Windowed volatility operators | Daily *features* instead, per Part XIV and the review's own Part III principle |

---

## Still outstanding

**Part II refactors** — `logging` instead of `print` (38 sites); splitting
`validation/pipeline.py` into composable gates; unifying `AlphaReport`; splitting
`data/panels.py`.

**Part V items needing a panel rebuild** — the dated symbol map (`resolve(ticker, date)`,
which the review estimates recovers thousands of bar-dates); `raw_volume`; the VIX3M/VIX
term-structure ratio. All three need a re-ingest, so they belong with one.

**The two-tier acceptance restructure (Part I).** This is the review's *headline*
recommendation and I have not done it. Tier-1 pool admission plus Tier-2 strategy-level
DSR/PBO on the net-of-cost ensemble. I judged it premature: it is a change to acceptance
*philosophy*, and it is worth making once there is a population worth admitting. Nothing
currently clears even a permissive bar, and the honest reading of that is that the alphas
are weak rather than that the gate is wrong — the median out-of-sample spread Sharpe is
0.23. Worth revisiting after a full search on the expanded feature set.

**`--segment holdout` has never been run.** The final reserve is still unspent, which is
the correct state until there is something worth spending it on.

---

## The pattern worth noting

Five of the bugs above were mine, introduced in this work, and **every one was caught by
measuring rather than by tests passing**:

- the factor regression scoring exactly `0.0000` for every candidate
- `hump` holding back precisely zero cells
- the iteration selector "choosing" the maximum every time
- `book_beta` biased by `(n−1)/n`
- the memory budget computed against total rather than free RAM

Two test-fixture defects were found the same way: `open` set to yesterday's close made
every overnight return exactly zero, and symmetric high/low made every money-flow
multiplier zero. Both would have left a feature looking implemented and untested.

The suite was green throughout. Tests confirm that code does what it was written to do;
they do not notice when what it was written to do is wrong.
