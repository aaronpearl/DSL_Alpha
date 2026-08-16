# DSL_Alpha — Conformance Reference

**What this document is.** The target state. Every rule below is a property the system
must have, stated so it can be checked. This is not a plan and not a review — it is the
thing a review is run *against*.

**How to use it.** Before accepting any change, walk the checklist in §11. When a rule and
the code disagree, the code is wrong unless this document is edited first, with the reason
recorded. When a rule is unverifiable — no test, no measurement — that is itself a
conformance failure, not a gap to note and move past.

**The governing principle.** From the project's own post-mortem: *tests confirm that code
does what it was written to do; they do not notice when what it was written to do is
wrong.* Every rule below therefore names either a **test** (does the code do the thing) or
a **measurement** (is the thing the right thing). Rules with neither are aspirations.

---

## 1. The invariants

These are the properties the whole system rests on. Each is absolute: a change that
weakens one is rejected regardless of what it buys.

### I1 — Causality

Every time-series operator reads `[t−w+1, t]` and nothing later. Every derived feature and
every technical indicator obeys the same rule.

> **Test:** perturb the panel at `t+1..T`; output at `t` must be bit-identical. Runs over
> randomly generated trees *and* over every entry in `FEATURES`. A feature computed at
> panel-build time is exactly where a lookahead hides, so the property test must cover
> `data/derived.py` and `data/indicators.py`, not only `dsl/operators.py`.

### I2 — Sector neutrality

The root contract normalizes within `(date, sector)`. Every alpha, and the ensemble
forecast, nets to approximately zero inside every sector on every date.

> **Test:** property test over random trees asserting per-`(date, sector)` sums ≈ 0.

### I3 — Segment isolation

The search loads the training segment and nothing else. Segments are contiguous **and
purged by the label horizon**, because a 5-day label on the last training date is built
from validation prices.

> **Test:** `split_context` must not return overlapping or adjacent-within-`horizon`
> segments. A test asserts the search cannot construct a context spanning the seam.

### I4 — No forward returns in the feature namespace

`Feature` resolves against a whitelist that structurally excludes forward returns. The
evaluation harness owns them; the DSL never sees them.

### I5 — Orientation is decided in sample

Which way round an alpha trades is a property fixed on training data and carried with the
alpha. An out-of-sample sign that contradicts it is a **failed forecast and a rejection**,
never a free flip.

> **Test:** validate an alpha whose sign flips; assert it is rejected, not re-oriented.
> Assert the reported Sharpe is not silently made positive.

### I6 — The holdout is spent once

`--segment holdout` runs once, at the end, with no parameter touched afterward.

> **Enforcement:** a counter in the library records holdout accesses and fails loudly on
> the second. A date boundary that relies on discipline is not an invariant.

### I7 — Point-in-time everything

Prices reconstructed from raw OHLCV + `divCash` + `splitFactor`, never from vendor
`adjClose`. Sectors time-varying. Membership reconstructed, not current-snapshot.
Snapshots pinned with an as-of stamp, and stored metrics meaningless without it.

### I8 — Reproducibility

`numpy`, `pandas`, `scikit-learn`, `scipy` pinned exactly. A stored metric is
reproducible from its `(alpha_hash, snapshot_id)` pair alone.

---

## 2. The measurement contract

Everything downstream reads these numbers. They must be right before anything is tuned.

### M1 — IC is measured inside the sector

A sector-neutralized signal has **zero cross-sector variance by construction**. Correlating
it against raw whole-universe forward returns puts all of the cross-sector return variance
in the denominator, where it is noise. If sector effects carry a fraction `f` of
cross-sectional return variance, measured IC is depressed by roughly `√(1−f)`.

The per-sector L1 scaling in the root contract makes it worse: it divides each sector by a
different constant, which is monotone *within* a sector but reshuffles ranks *across*
sectors for no informational reason.

**Required:** the default IC is computed within `(date, sector)` and aggregated weighted by
group size. Whole-universe IC may be reported alongside as a diagnostic — the gap between
the two is a useful number — but it must not be the quantity any gate reads.

### M2 — The fitness magnitude term and its multipliers measure the same object

If the magnitude term is a factor residual, the monotonicity and stability multipliers are
computed **on that residual**, not on the raw signal. Mixing them means a factor clone
keeps a high raw-IC stability multiplier while the residual it is being scored on
collapses — the multipliers stop measuring the thing being scored.

### M3 — Names mean what they say

A quantity called `icir` is an information ratio of an information-coefficient series. A
per-period Sharpe ratio of a residual return stream is called a Sharpe ratio. The two
differ by an order of magnitude in scale, and every penalty calibrated against one is wrong
against the other.

### M4 — Aggregations that can silently fabricate zeros are forbidden

`np.nansum` over an all-NaN row returns `0.0`, not `NaN`, and `np.isfinite` will not catch
it. Any reduction over a panel that can be entirely missing on a date must use an explicit
`min_count`, or mask the row before reducing.

### M5 — Thresholds are calibrated, not chosen

Every numeric acceptance threshold has a stated derivation. `ICIR_SCREEN`, `min_abs_icir`,
`max_correlation`, `min_window_retention` are currently round numbers.

**Required:** block-bootstrap the actual return data to get the empirical null distribution
of each statistic; set the threshold at its 95th percentile and record the calibration
date and the sample it was computed on.

### M6 — The timing contract

Signal computed from data through close *t*. Position entered at close *t+1*. Return
measured close *t+1* → close *t+2*. Unchanged, and correct.

---

## 3. Layer contracts

The import graph is acyclic and matches the pipeline direction:

```
dsl          -> (nothing)
backtesting  -> (nothing)
data         -> dsl
search       -> backtesting, data, dsl
validation   -> backtesting, dsl
ensemble     -> backtesting, data, dsl
library      -> backtesting, data, dsl, search, validation
research     -> backtesting, data, dsl, ensemble, library, search, validation
```

> **Test:** a test asserts this exact edge set, not merely acyclicity. Acyclicity alone
> is too weak — a `validation -> search` edge introduces no cycle and still inverts the
> pipeline direction, which is how one slipped in unnoticed.

**Amendment, 2026-08-15.** `ensemble -> data` was added. The ensemble's context features
and the DSL's market series were two implementations of the same quantities — "cross
sectional dispersion" computed twice, free to drift apart — which §3's own rule against
duplicated primitives forbids. Unifying them on `data/market.py` gives the ensemble a
dependency on `data`, which is a downward edge in the same direction every other layer
already takes and does not invert the pipeline. The document was incomplete rather than
the code wrong.

**Amendment, 2026-08-16.** `research -> ensemble, backtesting, validation` was added, and
the reason is more interesting than the edge.

§1 describes a pipeline that ends at a Tier 2 verdict on the combined net-of-cost
forecast, and §11 requires every capability to have a caller. Composing that verdict
means touching `ensemble`, `backtesting` and `validation` in one place. **No package was
permitted to do so.** `library` could not import `ensemble`; `research` could import
neither `ensemble`, `backtesting` nor `validation`. So the document simultaneously
mandated the final stage of the pipeline and forbade the only edge that could deliver it
— which is the actual reason Tier 2 sat unwired through four reviews while every
component of it was implemented, unit-tested and exported.

The edges go to `research` and not to `library` because the ownership table below already
assigns `research` "orchestration only" and `library` persistence. Composing stages is
orchestration. All three are downward edges in the pipeline's own direction and introduce
no cycle.

This was found by the import-graph test rejecting a first attempt that put the command in
`library/`. The test was right and the placement was wrong; the contract was also wrong,
and both had to change.

**Ownership rules:**

| Concern | Owner | Not |
|---|---|---|
| Language, types, evaluation | `dsl/` | Anything about what is worth *trying* |
| Search-time simplification (negation folding, skeletons) | `search/` | `dsl/` |
| Statistical testing (permutation, walk-forward, resampling) | `validation/` | `backtesting/` |
| Trading simulation (engine, costs, risk) | `backtesting/` | `validation/` |
| Reading pinned panels off disk | `data/` | `research/` |
| Orchestration only | `research/` | Any analysis |

**No module may define a second implementation of a shared primitive.** Where two callers
need different behaviour, the difference is an argument, not a copy.

---

## 4. Every added capability has a caller

This is the failure mode the project has hit three times: a validation pipeline that sat
unwired while the library filled with 638 untested alphas; a factor matrix that
`evaluate_fitness` accepted, `evolve` forwarded, and `runner.py` never supplied; a
`capacity_estimate` that was reported and never acted on.

**Required for any new operator, feature, gate, or parameter:**

1. **A reachability test.** Not "does it compute the right answer" — *can the system
   actually produce it end to end?* For an operator: can the generator emit it, does it
   survive the construction rules, does it survive `evaluate_fitness`? For a gate: does the
   production caller invoke it with real arguments?
2. **A wiring test.** Assert the production entry point passes the argument. A default of
   `None` that silently disables a feature is indistinguishable from the feature being
   absent.
3. **A measurement, not just a test.** After wiring, measure the thing changing: how often
   the operator appears in the population, how often the gate fires, how much the parameter
   moves the result. A feature that fires zero times is not implemented.

**The specific trap:** structural rejection rules interact. An operator can be legal in the
type system, emittable by the generator, correct in its implementation, and still
unconditionally rejected by an unrelated cap in the fitness function. The reachability test
is what catches that; a unit test on the operator will not.

---

## 5. The search contract

| Property | Requirement |
|---|---|
| Scored on | Training segment only, purged from validation |
| Magnitude term | Factor residual — the search is paid only for what FF5+MOM does not explain |
| Stability term | Worst contiguous sub-period, measured on the same object as the magnitude term |
| Penalties | Fractions of the edge, never subtractions from it, so the trade-off means the same thing at any signal scale |
| Diversity — structural | Hard cap on elites per skeleton |
| Diversity — behavioural | Hard fingerprint-similarity screen, set where it actually fires (below the population's median correlation, not above it) |
| Diversity — pool-aware | Crowding reference includes the **library's** fingerprints, not only the current generation's. Without this the search rediscovers what the library already holds, every cycle |
| Structural rejections | Self-nests (linear/idempotent/involution), redundant roots, hoistable negations, normalisation stacks (`ts_zscore∘ts_zscore`, `ts_rank∘ts_rank`, and the mixed pairs) |
| Seeding | 15–30 hand-written economically-motivated expressions, so blind search is not asked to rediscover the literature |
| Mutation | Includes hoist. Rate adapts to measured diversity |

**Diversity targets, measured every cycle:**

| Metric | Target |
|---|---|
| Distinct skeletons in the top 20 | ≥ 8 |
| Median pairwise \|correlation\| in the top 20 | < 0.5 |
| Sign spread in the top 20 | Both signs represented |
| Median factor R² in the top 20 | Low |

These are the early-warning system for monoculture. They are reported automatically, not
read off a table by eye.

---

## 6. The acceptance contract — two tiers

Judging alphas one at a time when the value of a pool is collective is what produces a
library of thousands and zero acceptances.

### Tier 1 — pool admission (per alpha, permissive)

The question is *"is this noise?"*, not *"would I trade this alone?"*

| Gate | Threshold |
|---|---|
| Sufficient OOS dates | ≥ 250 |
| OOS sign agrees with in-sample sign | Hard rejection on disagreement |
| Minimum OOS ICIR | Calibrated per M5 |
| Permutation p | < 0.05, ≥ 1000 iterations |
| Window-sensitivity plateau | Retention ≥ 0.5, sign agreement ≥ 0.6 |
| Walk-forward fold agreement | ≥ 0.5 |
| Factor attribution | alpha t-stat ≥ 2.0 |
| Redundancy against pool | < 0.7 |
| Deflated Sharpe | Relaxed or dropped — this is a Tier-2 question |

### Tier 2 — strategy acceptance (per ensemble, strict)

Applied to the **net-of-cost backtest of the combined ensemble forecast**, where the trial
count is small, the effect size is larger, and the number is the one you would deploy on.

| Gate | Threshold |
|---|---|
| Deflated Sharpe | ≥ 0.95, with the empirical trial-Sharpe dispersion |
| PBO via combinatorial purged CV | < 0.5, target < 0.3 |
| Harvey-Liu-Zhu hurdle | t > 3.0 for anything described externally as a discovered factor |
| Net-of-cost | All of the above computed after costs, not before |

### Trial accounting

Charge the **effective independent count of the set actually scored on the segment being
judged**. Not the search's trial count: those were spent selecting on training, and
selection on segment A does not consume degrees of freedom on disjoint segment B.

The search's raw count stays as a reported cross-check. If orientation is ever chosen out
of sample, the charge doubles — but that path should not be reachable in production.

---

## 7. The portfolio contract

| Property | Requirement |
|---|---|
| Risk scaling | Positions sized in units of risk, not conviction — signal divided by trailing volatility, floored |
| Sector risk | Gross exposure per sector inverse to that sector's volatility. Equal gross per sector is a statement about conviction, not risk |
| Capacity | The liquidity ceiling **caps positions**; reporting it while exceeding it is not a risk control |
| Beta | Sector-neutral is not beta-neutral. Realised beta reported every backtest, alarmed past 0.10 |
| Concentration | Effective name count (inverse Herfindahl), max single-name weight, max sector share, and % of days the turnover cap binds |
| Costs | Spread + square-root impact **scaled by the name's own volatility** + short borrow. A flat impact coefficient overcharges quiet mega-caps and undercharges volatile ones — exactly where the tails sit |
| Baseline | Every optimized backtest reports a decile-sort baseline alongside. An optimizer that does not beat it is adding estimation error |

---

## 8. The ensemble contract

| Property | Requirement |
|---|---|
| Shape | One pooled cross-sectional model, sector as a feature, neutrality as a constraint |
| Target | Within-sector rank of forward return |
| CV | Purged, embargoed, contiguous. Embargo exceeds the label horizon |
| Iterations | Selected on the folds, never pinned. A selector that can only return the maximum has selected nothing |
| Capacity | Weighted toward the tradeable tails, with a floor so the middle is downweighted rather than discarded |
| Context | Sees market state — VIX and its change, cross-sectional dispersion, sector, seasonality — because conditioning alpha weights on regime is the one thing a tree is uniquely suited to here |
| Baselines | Every fit reports the equal-weighted-inputs score and the best-single-alpha score. "The ensemble adds value" must be a claim that can fail |
| Importances | ≥ 10 permutation repeats with a standard deviation, so "A beats B" is distinguishable from noise |

---

## 9. Documentation contract

**A module docstring that describes code that no longer exists is a defect, not a cosmetic
issue.** It is the first thing a reader — human or agent — trusts, and it is load-bearing in
a codebase where the docstrings carry the reasoning.

Required:

- Any change to what a function optimizes, rejects, or returns updates that module's
  docstring in the same commit.
- Any change to a parameter's *semantics* while keeping its *name* gets an explicit note.
  A penalty that changes from subtraction to multiplication while keeping the name
  `turnover_penalty` and the value `0.30` means something different in every stored config,
  checkpoint, and CLI invocation that carries it.
- `BLUEPRINT.md` records rationale. `STATE.md` records current state and honest gaps.
  Neither duplicates `dsl/registry.py`, which is authoritative for operators.
- Every "Known limitation" in `STATE.md` is either fixed, scheduled, or explicitly accepted
  with a reason. None sits indefinitely.

---

## 10. Operational contract

| Property | Requirement |
|---|---|
| Logging | `logging.getLogger(__name__)`, not `print`. An hours-long run wants levels, timestamps, and a file |
| Memory | Budget against **free** memory, not total; count the parent process; count evaluation transients; re-check between generations, not once at start |
| Interruption | Checkpoint every generation. A memory stop is recorded as an interruption, not as convergence — the search was still learning |
| Integration | At least one end-to-end test (search → validate → ensemble → backtest) on synthetic fixtures. Unit tests cannot notice two modules disagreeing about an interface |
| Fixtures | Test fixtures must not accidentally zero out the thing under test. `open` set to yesterday's close makes every overnight return exactly zero; symmetric high/low makes every money-flow multiplier zero. Both leave a feature looking implemented and untested |

---

## 11. The conformance checklist

Run this against any proposed state of the repo. Each line is pass/fail.

**Invariants**
- [ ] Causality property test covers operators, derived features, and indicators
- [ ] Sector-neutrality property test passes over random trees
- [ ] `split_context` purges by the label horizon; a test asserts the seam
- [ ] Forward returns are structurally unreachable from `Feature`
- [ ] Orientation comes from in-sample IC in **every** validation path
- [ ] Holdout access is counted and fails on the second
- [ ] Dependencies pinned exactly

**Measurement**
- [ ] IC is computed within sector by default; whole-universe IC reported separately
- [ ] Fitness magnitude term and its multipliers are computed on the same object
- [ ] No quantity is named for something it is not
- [ ] No `nansum`/`nanmean` over a possibly-empty row without `min_count`
- [ ] Every acceptance threshold has a recorded calibration

**Layering**
- [ ] Import graph acyclic and matches §3
- [ ] No duplicated implementation of a shared primitive

**Reachability**
- [ ] Every operator in `registry.py` can be emitted, constructed, evaluated, and scored —
      verified by a test that runs the full path, not by unit tests on the operator
- [ ] Every gate is invoked by the production caller with real arguments
- [ ] Every parameter added in the last change is passed by the production entry point
- [ ] Usage frequency of new operators and firing rate of new gates is measured after a run

**Search**
- [ ] Factor matrix reaches `evaluate_fitness` in a real run (measured, not asserted)
- [ ] Library fingerprints are in the crowding reference set
- [ ] Penalties are fractional
- [ ] Skeleton cap and similarity screen are both hard
- [ ] Seed expressions exist and are used
- [ ] The four diversity metrics are reported every cycle and meet target

**Acceptance**
- [ ] Tier 1 and Tier 2 are distinct code paths with distinct thresholds
- [ ] Trials charged = effective independent count of the set scored on that segment
- [ ] PBO computed at strategy level
- [ ] `build_library` and `validate_library` cannot diverge — one shared path

**Portfolio**
- [ ] Risk scaling, sector risk parity, capacity cap all wired into the engine
- [ ] Beta, concentration, and turnover-cap binding rate reported
- [ ] Impact scaled by name volatility; borrow charged
- [ ] Decile-sort baseline reported alongside every optimized backtest

**Ensemble**
- [ ] Iterations selected on folds, with a test that the selector can return a
      non-maximal value
- [ ] Baselines reported and the comparison can fail
- [ ] Context features present and their ablation measured

**Operational**
- [ ] `logging`, not `print`
- [ ] Memory budgeted against free RAM and re-checked between generations
- [ ] End-to-end integration test exists
- [ ] Module docstrings match the code they describe

---

## 12. What "good" looks like at the end

The system is conformant when all of the above pass **and** the following are true of a
real run, not a synthetic one:

1. Six published reference alphas (12-1 momentum, 5-day reversal, 1-month reversal,
   low-volatility, Amihud illiquidity, volume shock) recover with expected signs on the
   training segment. If they do not, the measurement layer is wrong and nothing downstream
   means anything.
2. Negative controls — a random signal, a backward-shifted alpha — are flat, and a
   deliberately-leaking canary is strongly positive, proving the harness could detect a
   leak if one existed.
3. Tier 1 admits 20–60 alphas from a few hundred candidates. Zero means miscalibration or
   worthless alphas, and only the reference-alpha test distinguishes those. Several hundred
   means the gates are too loose.
4. The ensemble beats both baselines out of sample.
5. The net-of-cost strategy clears Tier 2.
6. The holdout is run once and the number is recorded whatever it is.

A net Sharpe of 0.8–1.5 is the realistic target. Anything above 2.0 on daily S&P 500
cross-sectional data is treated as a bug until proven otherwise.
