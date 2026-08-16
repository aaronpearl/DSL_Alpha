# DSL Alpha: Comprehensive Engineering and Quantitative Critique

**Review date:** 2026-08-15
**Scope:** every production package, the test suite, database schema and migrations,
configuration, CI, documentation, the newly pinned panel snapshot, and the supplied
search/validation transcript
**Status:** review and recommendations only; this document does not authorize the changes
described below

## 1. Executive verdict

DSL Alpha has a unusually thoughtful foundation for a personal quantitative-research
system. It has a real typed expression language, a point-in-time ambition, explicit temporal
segments, sector-neutral signals, immutable snapshots, factor-aware search, two validation
tiers, portfolio costs, PostgreSQL provenance, deterministic seeds, and a large test suite.
The remediation completed before this review materially improved the system: label-horizon
purging, atomic snapshots, one-time holdout claims, versioned migrations and fitness,
coherent candidate selection, recoverable checkpoints, fail-closed factor configuration,
strict production typing, credential redaction, a doctor command, pinned dependencies, and
CI lanes now exist.

It is not yet ready to support a strong empirical claim or capital allocation. The largest
remaining risks are not whether a GA population should be 400 or 800. They are correctness
and research-governance problems that can turn a plausible result into a false one:

1. `data.panels.outlier_mask` uses tomorrow's return to decide whether today's observation
   is valid. That is direct lookahead in the feature panel.
2. Expressions are evaluated on each temporal segment from a cold start. Long-window and
   recursive features therefore lose history and change state at boundaries; validation is
   not measuring the same signal that a continuous live process would produce.
3. `trade_when` can resurrect a position on the day after an exit because the forward fill
   occurs before exits are blanked.
4. The permutation test uses whole-universe ranks and whole-universe shuffling while the
   acceptance statistic is within-sector IC. The observed statistic and its null are not the
   same experiment.
5. Walk-forward training is not purged at fold boundaries for overlapping labels and reports
   an ICIR annualized with horizon 1 regardless of the actual horizon.
6. Ensemble CV trains on dates both before and after a validation block, selects boosting
   iterations and reports performance on the same folds, evaluates a flattened panel
   correlation instead of mean daily within-sector IC, and compares CV model performance to
   in-sample baselines.
7. Portfolio risk scaling, capacity clipping, drift, and turnover limiting can break the
   sector/dollar-neutrality contract. Position drift also omits normalization by portfolio
   NAV.
8. Tier 2, the ensemble, and the backtest are tested components but are not wired into the
   production CLI. The claimed search-to-strategy workflow is therefore not operational.
9. Historical S&P 500 membership is reconstructed backward from a mutable current Wikipedia
   table. That is not a sufficiently governed point-in-time security master for a final claim.
10. PostgreSQL records search and per-alpha verdicts, but there is no first-class validation,
    ensemble, backtest, or release-run entity tying every input, threshold, seed, artifact,
    and output into one immutable lineage graph.

The right next move is to fix and regression-test those issues before changing thresholds or
expanding the operator zoo. The zero-acceptance run is not evidence that the validation rules
are too strict. It is evidence that one small search did not discover a signal that survived
the first two out-of-sample gates.

## 2. Evidence and limitations of this review

### 2.1 Repository coverage

The review covered the complete set of production modules under `dsl/`, `data/`,
`backtesting/`, `search/`, `validation/`, `ensemble/`, `library/`, and `research/`: 70 Python
files and 12,667 lines. It also covered 7,897 test lines, all schema/migration/CI/configuration
files, README, architecture/state/conformance/operations documentation, the previous code
review, and the user's captured run. Static searches covered exception handling, warning
suppression, reachability, imports, duplicated primitives, persistence boundaries, and CLI
entry points.

This is a system-level review, not a claim that every mathematical formula has been
independently rederived from first principles. Where a formula needs a numerical reference
implementation, this document calls for a golden test instead of asserting correctness from
inspection.

### 2.2 Measured baseline after the remediation work

| Check | Result |
|---|---:|
| Hermetic non-slow/non-PostgreSQL tests | 817 passed, 29 deselected |
| Hermetic wall time | 465.29 seconds |
| Aggregate line/branch coverage report | 77.19% |
| Slow reference-alpha lane | 3 passed, 7 deselected |
| Integration and reachability | 11 passed |
| Ruff lint and formatting | pass |
| Strict mypy over all production packages | pass, 70 files |
| Byte compilation and `pip check` | pass |
| Non-isolated package build | pass |
| `pip-audit` | no known vulnerabilities |
| Bandit and tracked-file secret scan | pass |
| Fresh snapshot | `data/cache/panels/2026-08-15` |
| Fresh smoke search | 48 trials; best fitness +0.0554 |

The claimed 90% line/85% branch target has **not** been met; CI currently ratchets at 77%.
The local PostgreSQL service was unavailable, so PostgreSQL tests and a persisted end-to-end
run could not be completed locally. The fail-closed PostgreSQL lane was verified to error
instead of silently skip. These are explicit limitations, not passing results.

### 2.3 Research used

Recommendations were checked against primary papers, official project documentation, and
official index/data methodology where possible. Community discussions were read only for
practical failure modes; they are not treated as statistical evidence. Key sources are linked
throughout and collected in section 23.

## 3. What happened in the supplied run

The supplied transcript says:

- 116 live alphas from one search run;
- zero accepted;
- 115 rejected for weak out-of-sample IC;
- one rejected for an out-of-sample sign flip; and
- `monotonicity` printed as `None` for the search ranking table.

### 3.1 `None` monotonicity was a display/provenance defect

Monotonicity is a validation statistic, not a current search-fitness term. The old `show`
query read it from an obsolete or unpopulated search-side field, so it printed `None` before
validation evidence was joined correctly. The persistence/reporting remediation now stores
validation monotonicity and selects it from the exact winning search row and latest verdict.

Most importantly, monotonicity did **not** reject those 116 candidates. Validation stops at
the first failed gate. The 115 candidates never got past minimum out-of-sample IC, and the
remaining candidate reversed sign. They therefore never reached monotonicity.

### 3.2 Is monotonicity a good metric?

Yes, as a validation diagnostic and possibly a calibrated gate. No, as an unquestioned
fitness multiplier.

An IC can be driven by a few extreme ranks even when the rest of the cross-section is flat.
Ordered quantile returns test whether higher signal generally corresponds to higher future
return. That is economically useful because a broad monotone response is more robust to
position limits and capacity than a single lucky tail.

The present implementation still needs improvement:

- form quantiles **within sector**, matching the signal and IC contract;
- aggregate sector results with documented weights;
- return an uncertainty interval, not just one rank correlation;
- treat insufficient/NaN evidence as indeterminate or rejection, not a pass;
- calibrate the threshold on sector-preserving null signals and reference alphas;
- distinguish a monotone response from a profitable top-minus-bottom spread; and
- report each quantile's count, return, standard error, turnover, and sector composition.

Do not require perfect monotonicity and do not optimize it directly. A sensible gate is a
positive lower confidence bound or performance above a calibrated null percentile. The exact
cutoff must come from this data and horizon, not a universal number.

### 3.3 Why zero accepted is plausible

A small population, few generations, and one cycle explore little of a large symbolic search
space. Most random technical expressions should have no persistent out-of-sample edge. A zero
yield from 116 finalists is not surprising, especially after selecting those finalists from
many related trials. McLean and Pontiff found published anomalies declined out of sample and
more after publication; the general lesson is that in-sample discovery systematically
overstates deployable performance ([paper](https://doi.org/10.1111/jofi.12365)).

Before relaxing anything:

1. fix the validation-statistic inconsistencies in this review;
2. run positive reference alphas and negative controls through the identical pipeline;
3. calibrate gate false-positive and false-negative rates on the pinned snapshot;
4. run several independent seeded searches with a meaningful budget;
5. inspect gate attrition by expression family, lookback, turnover, and coverage; and
6. only change a threshold if it rejects a known positive control or admits too many nulls.

## 4. Priority map

### P0 — results are not trustworthy until fixed

| Finding | Completion evidence |
|---|---|
| Tomorrow-dependent outlier filtering | Causality property test perturbs all future bars and every panel mask remains unchanged at or before the perturbation |
| Cold-start temporal segments | Continuous full-history evaluation equals warm-started segment evaluation on every scored target date |
| `trade_when` exit resurrection | State-machine tests cover enter, hold, exit, day-after-exit, simultaneous enter/exit, NaN, and re-entry |
| Inconsistent permutation null | Observed statistic equals the production within-sector IC; shuffles occur inside `(date, sector)`; null calibration passes |
| Unpurged/wrong-horizon walk-forward | No training label overlaps test data and ICIR uses the configured horizon |
| Ensemble temporal/evaluation leakage | Nested forward-only evaluation, foldwise baselines, and daily within-sector score |
| Portfolio constraint breakage | Neutrality/exposure constraints hold after every transform and after realized drift |
| Unwired Tier 2 workflow | A production command completes search → persistence → validation → ensemble → backtest → Tier 2 with immutable run records |

### P1 — required before a final empirical claim

- governed security identifiers and licensed/archived point-in-time membership;
- complete dated GICS history and verified classifications;
- delisting return data or prominently separated sensitivity results;
- full snapshot identity including sectors, market series, DQ report, reference tables, and
  transformation version;
- fail-closed factor residual scoring on degenerate factor data;
- strategy-selection PBO computed from all eligible configurations with correct purging;
- validation/ensemble/backtest run ledgers and immutable attempt history;
- exact self-financing portfolio accounting and exposure reporting; and
- fresh reference/control/null calibration after all correctness changes.

### P2 — meaningful research-quality improvements

- grammar-driven, productive strongly typed generation;
- multiobjective selection rather than a fragile scalar/crowding subtraction;
- factor and behavioral diversity maps;
- stock-level risk exposure controls;
- better covariance/redundancy estimation;
- operator-specific parameter priors;
- fault injection, mutation testing, and a higher coverage ratchet; and
- profiling-backed memory and throughput work.

### P3 — enhancements to test experimentally

- VIX3M term structure;
- additional robust operators and factor controls;
- LightGBM/CatBoost/ExtraTrees comparisons;
- island or MAP-Elites search;
- conditional/portfolio-level alpha contribution models; and
- vendor-quality fundamentals and short-borrow data.

## 5. Architecture and intended product behavior

The layer direction is sensible:

```text
raw/reference data -> immutable panel snapshot -> typed DSL evaluation
                    -> genetic search -> candidate persistence
                    -> per-alpha validation -> admitted pool
                    -> ensemble -> constrained net backtest -> Tier 2
```

The actual production path currently stops after per-alpha library validation. Ensemble,
backtest, and Tier 2 have unit/integration tests but no production caller. This violates the
repository's own “every capability has a caller” contract.

### Recommended orchestration model

Introduce one immutable experiment manifest and one explicit state machine:

```text
CREATED -> SEARCHING -> SEARCHED -> VALIDATING -> VALIDATED
        -> ENSEMBLING -> BACKTESTING -> TIER2_COMPLETE
        -> HOLDOUT_CLAIMED -> FINAL

any active state -> FAILED or INTERRUPTED
```

Each transition should atomically write:

- parent run ID and stage-specific run ID;
- full snapshot content identity;
- code commit/tree hash and dirty status;
- normalized typed configuration;
- random seeds and dependency lock identity;
- input candidate/configuration IDs;
- artifacts with hashes;
- start/end timestamps and status;
- structured warnings/rejections; and
- verification summary.

The CLI should orchestrate only. Quantitative implementation remains in its owning package.
Avoid a large “god runner”; stage objects with typed inputs/outputs make resumption and testing
much easier.

## 6. Data layer and bias control

### 6.1 Direct lookahead in outlier detection

`outlier_mask` labels a large move as a bad print if the next return reverses it. The next
return is future information. Even if the final corrected panel looks economically sensible,
an alpha at day `t` is being told whether day `t+1` validates day `t`.

Preferred fixes, in order:

1. preserve immutable vendor vintages and use explicit vendor correction/corporate-action
   records;
2. cross-check the bar against an independent source available at the same timestamp;
3. quarantine suspicious bars prospectively once evidence arrives, with `known_at` and
   `effective_for_research_after` timestamps; or
4. keep the bar and use robust operators, while reporting sensitivity with it excluded.

Never revise historical availability silently. A revised research snapshot can incorporate a
later correction, but the manifest must record the correction's knowledge date.

### 6.2 Survivorship and identity

Ticker is not a durable security identifier. Reusing a ticker can splice two companies;
renames and share-class changes can break a continuous company; mergers can create ambiguous
returns. The current symbol map is improved, but membership reconstructed backward from the
current Wikipedia constituent table remains mutable and incomplete.

Adopt an internal security/entity model:

| Entity | Key fields |
|---|---|
| Security | immutable internal ID, vendor IDs, exchange ID, share class |
| Issuer | immutable issuer ID and parent history |
| Symbol interval | security ID, ticker, exchange, valid-from/to, knowledge timestamp |
| Index membership | index ID, security ID, announcement time, effective time, removal reason |
| Classification | security/issuer ID, GICS level, valid-from/to, source, knowledge time |

Define whether an announced change is effective before open or after close. Ensure a removed
security and its replacement cannot both be active unless the official index convention says
so. The official [S&P U.S. Indices methodology](https://www.spglobal.com/spdji/en/methodology/article/sp-us-indices-methodology/)
should govern eligibility and composition semantics; a web table should be a diagnostic, not
the golden source.

### 6.3 Sector history

The reference table has dated fields, but general `valid_from`/`valid_to` application is not
complete; a special 2018 restructuring path is not a general history model. That can leak a
company's present classification backward and distort sector-neutral ranks.

Required report by year:

- active names and classification coverage;
- unverified/quarantined names;
- point-in-time sector changes;
- thin-sector exclusions;
- sector gross/risk allocation; and
- predecessor/successor collision checks.

### 6.4 Delistings

Omitting distressed delisting returns biases results upward. Shumway documented large omitted
negative delisting returns ([Journal of Finance](https://doi.org/10.1111/j.1540-6261.1997.tb03818.x)).
The current explicit “not modelled” provenance is honest but not sufficient for a final result.

Do not silently insert a fixed loss into the primary result. Prefer actual delisting returns and
provenance. If unavailable, publish a sensitivity panel with multiple literature-grounded
assumptions, affected names/dates, and the change in IC, turnover, Sharpe, drawdown, and
acceptance. The primary claim must remain qualified.

### 6.5 Price, volume, and corporate actions

For every raw series, validate:

- unique, monotonic, exchange-calendar dates and timezone;
- positive prices and nonnegative volume;
- `low <= min(open, close) <= max(open, close) <= high`;
- split/dividend domains and action identity;
- duplicates and missing intervals;
- suspicious zero volume/stale price runs;
- adjustment continuity around actions; and
- vendor revision hashes.

Incremental refresh cannot detect a vendor rewriting old history unless the tail contains an
action. Schedule full-history hash reconciliation and retain raw vintages. Independently verify
the causal share-basis volume adjustment around splits.

### 6.6 Cross-source validation

Yahoo is a useful independent sanity check but not an authoritative golden source. The release
gate should compare like with like: raw close to raw close or total-return series to total-return
series. Excluding every nonzero cash-dividend date is too broad and can hide systematic issues.
Classify action dates by type/materiality and reconcile them explicitly.

Persist discrepancy distributions by symbol, date, action type, and direction. Release-blocking
rules should distinguish broad systematic adjustment failures from a bounded vendor exception.
Every exception needs an owner, reason, expiry, and review state, following the data-quality
dimensions of accuracy, completeness, timeliness, consistency, validity, and uniqueness.

### 6.7 Snapshot identity

The database panel fingerprint covers price/feature panels but not all sectors, market context,
DQ evidence, or reference inputs. A changed sector table can therefore alter a result without
altering the governed identity.

The snapshot ID should be the hash of a canonical manifest containing hashes for:

- every panel, sectors, market series, and DQ report;
- membership, symbol, classification, and quarantine reference files;
- raw vendor objects/vintage IDs;
- calendar and timezone rules;
- transform/adjustment code version;
- schema and dtype metadata; and
- build configuration.

Use `date-contentprefix` or a build ID so multiple immutable same-day releases are possible.
Holdout governance should key on full reserve content plus exact boundaries, not an arbitrary
as-of label.

### 6.8 VIX and VIX3M

VIX ingestion needs the same size, schema, content, hash, and atomic-write checks as equity
data, plus a maximum forward-fill staleness rule. Add the official Cboe VIX3M series only in a
new immutable snapshot. Cboe explicitly defines VIX3M as the three-month volatility index in
its [selected SPX volatility methodology](https://cdn.cboe.com/api/global/us_indices/governance/Volatility_Index_Methodology_Selected_SPX_Target_Expected_Volatility_Term_Indices.pdf).

Candidate context features:

- `log(VIX / VIX3M)` or normalized term slope;
- daily VIX change;
- realized/implied spread using causally estimated realized variance;
- capped VIX percentile based only on trailing history; and
- staleness/missing indicators.

Do not assume these improve alpha. Treat them as conditioning variables and demand nested
out-of-sample lift.

## 7. DSL semantics and operators

### 7.1 `trade_when` is not a correct state machine

The implementation forms entries, forward-fills them, then blanks exit dates. The forward
fill has already crossed the exit. Unless a new entry arrives, the pre-exit state can reappear
the next day.

Specify precedence and implement sequentially per asset:

1. if unavailable, output missing and decide whether state is cleared;
2. if exit is true, clear state;
3. else if entry is true, replace state with current alpha;
4. else retain state;
5. output the resulting state.

The simultaneous entry/exit rule must be explicit. Exit-first is safer. Test re-entry,
delisting/missingness, and behavior at segment warm-up boundaries.

### 7.2 `vector_neut` needs centered regression

Projecting raw `x` on raw `v` through the origin is not equivalent to residualizing with an
intercept. Demeaning the root afterward does not repair a biased slope. Inside every
date-sector group, center both variables or solve a regression with an intercept; require
minimum observations and variance; verify residual mean and covariance are approximately
zero. For multiple exposures, use a stable least-squares/QR solve with rank diagnostics.

### 7.3 Warm-up and operator state

`max_lookback` under-describes recursive filters such as EWM/DEMA/TEMA, whose state depends on
more than `window - 1` observations. Hull constructions also combine windows. Evaluating a
segment from scratch makes its early outputs differ from continuous evaluation.

Each operator should declare:

- finite minimum lookback;
- recommended stabilization history;
- whether it is recursive/stateful;
- NaN propagation policy;
- causal timestamp semantics; and
- parameter domain.

Load a warm-up prefix from the prior segment, evaluate continuously, then mask all labels and
scores before the target boundary. A full-history-versus-segment equivalence property test is
mandatory.

### 7.4 Structural simplification must be mathematically valid

The registry treats broad classes of nested “linear” filters as redundant. Nested rolling
means/sums/slopes generally create triangular or multiscale filters; they are not equivalent to
one simple window, particularly with warm-ups and missing values. Restrict structural rejection
to proven identities with matching NaN/warm-up semantics.

Examples:

- `delay(delay(x,a),b)` may fold to `delay(x,a+b)`;
- `neg(neg(x))` is safe;
- `abs(abs(x))` is safe;
- `inverse(inverse(x))` is **not** exact at zero/missing values under protected division;
- normalization nests are only redundant if masks and group definitions are identical; and
- rolling filters should stay unless an exact symbolic rule is proven and tested.

### 7.5 Operator inventory: keep, change, add, and avoid

Keep the current compact arithmetic, rolling, ranking, volatility, conditional, and robust
normalization families. A compact orthogonal language is better than a hundred correlated
indicators.

Change or constrain:

| Operator/family | Recommendation |
|---|---|
| `trade_when` | Fix state semantics before allowing generation |
| `vector_neut` | Center/regress with intercept; support multiple exposures later |
| entropy | Disallow tiny windows; five bins with window 2 or 3 has no meaningful estimate |
| skew/kurtosis | Require materially larger windows and robust minimum observations |
| DEMA/TEMA/Hull | Declare stabilization history and warm-start state |
| inverse/log/sqrt | Retain protected domains and make algebraic rules domain-aware |
| raw price leaves | Downweight in priors; ranks of nominal prices can proxy share denomination/issuance |
| boolean branches | Keep strict complexity limits; record branch occupancy and regime coverage |

High-value additions to test:

- robust rolling median absolute deviation and robust z-score;
- signed log/`log1p(abs(x))*sign(x)`;
- rolling regression beta, residual, and residual volatility;
- industry/subindustry/size/beta neutralization;
- within-sector quantile/rank primitive;
- drawdown/distance-from-high with causal windows;
- turnover-aware `hump`/decay variants with explicit state;
- lagged volume-price divergence and volume surprise;
- stable cross-sectional winsorized return; and
- optional fundamentals only with filing/availability timestamps.

Avoid adding a generic indicator zoo, options features without governed data, or operators whose
economic meaning is inseparable from future information. Every addition needs a generator path,
reachability test, null behavior, use-frequency measurement, and marginal OOS contribution.

### 7.6 Parameter domains

There is no universal best window. Use operator-specific priors:

| Family | Initial experimental grid/prior |
|---|---|
| one-day change/delay | 1, 2, 3, 5 |
| short reversal/micro trend | 2, 3, 5, 10, 15, 20 |
| medium trend/volatility | 20, 30, 45, 60, 90 |
| long trend/regime | 90, 120, 180, 252 |
| correlation/regression | minimum 20; emphasize 60–252 |
| skew/kurtosis/entropy | minimum 20–30; emphasize 60–252 |
| recursive filters | span 5–120 plus declared warm-up multiplier |

These are experiment ranges, not recommended production values. Weight priors by operator
semantics and empirical productivity. Treat windows within a neighborhood as related trials
when charging multiple testing.

## 8. Fitness function

### 8.1 What is good now

The current fitness improved in several important ways:

- IC is within sector;
- the factor residual is explicitly named `residual_sharpe`;
- scoring semantics are versioned and stored;
- stability is measured on the same series as magnitude;
- turnover and complexity are multiplicative discounts rather than scale-dependent flat
  subtractions; and
- monotonicity moved to validation, where it belongs.

### 8.2 Remaining correctness defects

If factors are supplied but residual construction returns `None` or a degenerate series,
fitness silently falls back to raw ICIR. That violates factor-orthogonal fail-closed semantics.
When factor mode is selected, reject the candidate with a structured factor-data reason.

`block_stability` says short evidence receives a neutral value but returns 1.0/full credit. The
default minimum-date path currently makes this uncommon, yet the semantic contract is wrong and
could become reachable through configuration. It also contains a duplicated `values =
series.dropna()` assignment, a small sign of insufficient review in a critical path.

Fixed-position fingerprint subsampling can alias periodic structure and missingness. Use a
deterministic, snapshot-seeded stratified date/asset sample or random projection, store the
scheme/version, and test approximation error against full correlations.

### 8.3 Do not force everything into one scalar

A single score hides trade-offs and makes units difficult to calibrate. Recommended candidate
objectives:

1. predictive strength: median block within-sector IC and a bootstrap lower bound;
2. factor-orthogonal strength: residual alpha t-stat/Sharpe with uncertainty;
3. temporal robustness: worst block, sign agreement, regime dispersion;
4. implementability: expected net spread, turnover, capacity, and coverage;
5. novelty: marginal effective rank or portfolio contribution;
6. parsimony: semantic complexity and fragile branching; and
7. data robustness: vendor/action/missingness sensitivity.

Use Pareto selection (for example NSGA-II) or MAP-Elites by lookback, family, turnover, and
factor exposure. A final deterministic tie-break may prefer simplicity, coverage, and lower
turnover.

If a scalar is operationally required, normalize every component against a versioned empirical
null and use robust bounded transforms. An example to **test**, not adopt blindly:

```text
score = z(lower_bound_sector_IC)
      + 0.5 * z(factor_residual_strength)
      + 0.3 * z(worst_block_strength)
      - 0.25 * z(expected_cost_and_turnover)
      - 0.15 * z(instability)
      - 0.10 * normalized_complexity
```

Clip extreme z-scores, record every component, and validate ranking stability across bootstrap
samples. Orientation should be fixed in sample and never flipped out of sample.

### 8.4 Crowding penalty scale

Selection subtracts `crowding_penalty * correlation` from raw fitness. With fitness around
0.01–0.10 and a 0.25 penalty, diversity can dominate quality almost completely. Normalize both,
use lexicographic/Pareto selection, or enforce diversity through niches rather than mixing
unrelated units. The 0.99 duplicate threshold is also too close to identity to manage a
correlated alpha pool; calibrate behavioral clusters from the actual population.

### 8.5 Trial accounting

The database persists hall-of-fame candidates, not every distinct evaluated candidate despite
documentation suggesting otherwise. Multiple-testing correction needs the effective search
process, including rejected trials and hyperparameter attempts. Persist at least batched
candidate telemetry:

- canonical hash and skeleton;
- fitness components/version;
- rejection reason;
- family/lookback/coverage;
- parent/variation operator;
- generation/cycle/seed; and
- behavioral-cluster ID.

Full signal panels need not be stored. A compressed candidate ledger and aggregate rejection
histograms are enough for audit and search improvement.

## 9. Genetic programming and search

### 9.1 The generator is only partially strongly typed

The expression nodes have types, but generation is largely top-down trial and retry. For types
with few producers—especially boolean expressions—this wastes attempts and biases the realized
operator distribution away from configured probabilities. Strongly typed GP exists precisely to
constrain operators to productive type-compatible programs; Montana's foundational paper notes
the search-time and generalization cost of unconstrained types
([paper](https://doi.org/10.1162/evco.1995.3.2.199)).

Build a grammar/productivity table by return type and remaining depth. Sample only productions
that can terminate. Record requested versus realized production frequency.

### 9.2 Search defaults are inconsistent

Loop defaults and direct `evolve` defaults use different population sizes. One typed search
configuration should own all defaults, validation, serialization, checkpoint compatibility,
CLI help, and database provenance.

### 9.3 Recommended search design

Use progressive fidelity:

1. structural/type checks and synthetic canaries;
2. cheap training subsample/null screen;
3. full training evaluation for survivors;
4. diversity archive update;
5. validation only after a cycle/run is frozen; and
6. strategy-level selection after a diverse pool exists.

Consider an island model with distinct priors—momentum, reversal, volatility/liquidity,
conditional/regime, and unconstrained discovery—with occasional migration. MAP-Elites can keep
the best candidate per behavioral cell instead of allowing one family to occupy the population.

### 9.4 Population, generations, cycles, and seeds

There is no universally best setting. For this repository, a defensible next calibration range
is:

- population: 400, 800, 1,200, 2,000;
- generations: 20, 40, 60;
- independent restarts/seeds: at least 10 for a serious comparison;
- cycles: enough to exercise library-aware novelty, initially 5–10;
- elites: small fixed fraction, capped by skeleton/behavioral cluster;
- crossover/mutation: adapt from realized diversity, not fixed folklore; and
- stop: statistical lack of improvement and diversity collapse, not `1e-9` absolute change.

Use a fixed compute budget and compare discovery efficiency: unique viable candidates per CPU
hour, validation survival per 10,000 trials, effective rank, and best bootstrap lower bound.
Choose the smallest budget on the performance plateau. A single lucky seed is not a result.

### 9.5 Seeds and economically motivated priors

Seeds are useful anchors and positive controls, not privileged truths. Include simple,
interpretable families:

- medium-term momentum excluding the most recent days;
- short-term reversal;
- volatility and idiosyncratic-volatility effects;
- liquidity/Amihud-style effects;
- overnight versus intraday decomposition;
- price/volume divergence; and
- industry-neutral low-risk/quality only when governed inputs exist.

Track whether evolved children beat their seed after costs and validation. Do not let a seed
catalog turn into uncharged manual data mining.

### 9.6 Checkpointing

Generation-level atomic checkpoints and cache restoration are now present. Extend compatibility
identity to the full snapshot manifest and grammar/operator version. A deterministic interruption
test should compare the entire final archive, fitness components, trial counts, and RNG states—not
only the best expression.

## 10. Validation and statistical testing

### 10.1 Make the permutation null match the target

The production gate measures within-sector IC, but `permutation_test` ranks and shuffles across
the whole universe. This changes both the observed statistic and exchangeability assumptions.

Required algorithm:

1. align signal, forward return, membership, and sector at each date;
2. rank within each eligible sector;
3. compute the same group-weighted daily IC used by the gate;
4. permute signal assignments within `(date, sector)` only;
5. preserve missingness and group counts; and
6. use the identical aggregation for every null draw.

For overlapping labels or persistent signals, test a block/date-shift null as an additional
robustness check. Sequential Monte Carlo can stop early when the p-value is clearly far from or
inside the decision boundary, while reporting its resolution.

### 10.2 Walk-forward is a stability report, not model training

An expression has no fitted coefficients, so the current “train” section merely measures its
past sign and strength. Rename it temporal forward stability unless a fitted stage exists. Purge
the last `horizon` training labels before each test boundary. Pass the actual horizon into ICIR.

Report expanding and rolling results separately. Expanding folds over-weight early history;
rolling folds answer regime persistence. Include fold dates, counts, sector coverage, IC,
bootstrap interval, turnover, and spread.

### 10.3 Monotonicity and quantiles

Global quantiles conflict with sector-neutral signals. Use within-sector quantiles, then aggregate
returns. Require adequate names in each quantile and sector. Report:

- ordered mean return and confidence interval;
- top-minus-bottom spread and Newey-West/block-bootstrap inference;
- Spearman correlation between quantile number and return;
- fraction of sector-dates with the expected order;
- quantile turnover and capacity; and
- dependence on number of bins (3, 5, 10 where sample size allows).

NaN must not pass a gate. Use `PASS`, `FAIL`, and `INDETERMINATE`, with policy making
`INDETERMINATE` fail closed for admission.

### 10.4 Multiple testing

Harvey, Liu, and Zhu argue that a newly discovered factor needs a t-statistic above 3 because
ordinary `t > 2` ignores the factor search
([NBER working paper](https://www.nber.org/papers/w20592)). Bailey and López de Prado's
Deflated Sharpe Ratio corrects selection bias, non-normality, and backtest overfitting
([paper](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)). These tools answer
different questions:

- Tier 1 asks whether an alpha is useful enough to join a pool;
- Tier 2 asks whether the selected, net strategy supports a deployment/public claim;
- DSR is a probability in this formulation, not a “deflated Sharpe number”; and
- trial count must include the effective search/configuration process, not only survivors.

Add Hansen's Superior Predictive Ability test as a strategy-family robustness report when many
related strategies are compared; it was designed to be less sensitive than White's Reality
Check to irrelevant alternatives ([paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=264569)).

Do not mechanically apply every correction at every stage. Calibrate pool admission for useful
diversity, then make the final strategy claim strict.

### 10.5 PBO/CPCV

The code's PBO implementation is not fully production-ready:

- purge/embargo default to fixed 5 rather than an explicit strategy horizon/configuration;
- ranks include NaN/ineligible configurations after merely marking them;
- sampled 250 partitions have no uncertainty or repeated-seed analysis;
- every configuration actually considered must be present; and
- Tier 2 is not operationally called.

Bailey et al. describe CSCV/PBO as a model-free way to estimate how often in-sample selection
underperforms out of sample ([open-access paper](https://escholarship.org/uc/item/4w1110bb)).
Implement the paper's eligible common configuration universe, finite ranks, logit diagnostics,
stochastic uncertainty, and full configuration ledger. Keep forward walk-through as a separate
deployment simulation; CPCV robustness does not make future-trained models deployable.

### 10.6 Sensitivity tests

Window sensitivity currently runs multiple implicit variants without treating them as selection
attempts. Log every variant and charge it to the research budget. Prefer plateau criteria chosen
on training data, then one frozen validation test. Add sensitivities for:

- universe source and membership timing;
- corporate actions/delistings;
- independent price source;
- liquidity floor and execution delay;
- sector taxonomy;
- label horizon;
- transaction costs/borrow;
- factor model;
- missingness policy; and
- pre/post-publication eras for literature-derived signals.

## 11. Factor models and attribution

FF5 plus momentum is a reasonable baseline, and the Kenneth French library documents factor
construction and historical series ([official data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)).
It is not a complete risk model.

### 11.1 Attribution correctness

The OLS attribution computes an intercept and Newey-West significance of an intercept-shifted
residual series. Add golden regression tests against `statsmodels` HAC for coefficients,
standard errors, t-statistics, R-squared, missing alignment, and collinearity. Select NW lags from
the holding horizon/data frequency by a versioned rule rather than a universal 5.

The Kalman beta model omits an intercept state and uses fixed/default observation and drift
variance without likelihood/CV calibration. It should be labeled exploratory until validated.
Estimate state noise on training data, include alpha/intercept if appropriate, use a numerically
stable covariance update, and report credible intervals and filter sensitivity.

### 11.2 Broader factor controls

Test, rather than automatically require, controls for:

- q-factor investment and profitability;
- quality-minus-junk;
- betting-against-beta/low volatility;
- short-term reversal and liquidity;
- industry portfolios; and
- a stock-level commercial risk model if available.

Hou, Xue, and Zhang's q-factor work shows investment/profitability factors absorb many anomalies
([paper](https://theinvestmentcapm.com/uploads/1/2/2/6/122679606/houxuezhang2015rfs.pdf)).
Broader controls prevent rediscovery, but an enormous factor set can also explain away the thing
being researched and add unstable multicollinearity. Maintain a core model, several challenger
models, and report attribution stability rather than declaring one ontology true.

### 11.3 Time-series factors are not stock-level neutrality

Regressing a realized portfolio return on factor returns tests whether its return stream is
explained ex post. It does not constrain daily stock-level beta, size, value, volatility, or
industry exposures. Add point-in-time cross-sectional exposure estimates and either neutralize
the signal/portfolio or report constrained and unconstrained versions.

### 11.4 Factor data must fail closed

When factor-orthogonal search is selected, unavailable or degenerate factor data must reject/stop
with persisted evidence. Silent raw-IC fallback produces incomparable rows and defeats the mode's
purpose.

## 12. PCA, redundancy, and diversification

### 12.1 Current shrinkage is not Ledoit-Wolf

`shrink_correlation` uses the heuristic intensity `n_alphas / n_obs` toward identity while its
docstring calls it Ledoit-Wolf. Ledoit and Wolf estimate an optimal shrinkage intensity from the
data; the current formula is not that estimator. Rename it honestly or implement a real estimator
from an observation matrix. The original work motivates shrinkage because sample covariance is
unstable in portfolio problems ([paper](https://www.ledoit.net/ole2.pdf)).

### 12.2 Pairwise alpha correlation may not be a valid matrix

Average daily pairwise rank correlations with different missing samples are not guaranteed
positive semidefinite. Clipping negative eigenvalues hides this. Define a common observation
matrix—daily alpha returns, standardized fingerprints, or stacked rank signals with a missingness
policy—then estimate covariance/correlation jointly. Otherwise use a documented nearest-correlation
projection and report the adjustment magnitude.

### 12.3 Redundancy should be marginal

A hard pairwise `|rho| >= 0.7` gate can reject a candidate that adds a new direction conditional
on the pool, or admit a candidate redundant with a combination of several alphas. Report:

- pairwise maximum correlation;
- incremental effective rank;
- residual variance after regressing on the pool;
- incremental foldwise equal-weight/net portfolio performance;
- risk contribution and concentration; and
- stability of these results across time/regimes.

PCA describes variance, not expected return. Do not select alphas because they load on low-variance
components without demonstrating predictive and portfolio contribution.

## 13. Ensemble and “gradient boosted forest”

The current default is histogram gradient boosting, not a random forest. The distinction matters:
boosting fits sequential residuals; a random forest averages decorrelated trees. Scikit-learn's
HGB supports native missing values and categorical features
([official documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)).

### 13.1 Critical evaluation issues

1. Purged folds train on all dates outside validation, including the future. Call this purged
   K-fold robustness, not forward CV.
2. `select_iterations` chooses on folds that `fit_ensemble` immediately reuses to report CV
   performance. That is selection/report double dipping.
3. Fold score is one Spearman correlation over flattened date-asset rows. It is not mean daily
   within-sector IC and can exploit time-level distribution shifts.
4. Full-sample in-sample equal-weight/best-alpha baselines are compared to model CV scores.
5. Permutation importance is computed in sample on the final fit. Official guidance stresses
   evaluating predictive power on held-out data before interpreting importance
   ([scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance)).
6. Sector is factorized into a numeric code; tree thresholds invent ordinal relationships and
   mappings may drift. Scikit-learn notes native categorical handling is preferable to treating
   nominal categories as continuous
   ([guide](https://scikit-learn.org/stable/modules/ensemble.html#categorical-features-support)).
7. Month is an ordinal integer with a December/January discontinuity.
8. Rows from dates with more eligible names receive more total loss weight.
9. `min_features=1` lets model availability/missingness become a potentially leaky predictor.

### 13.2 Recommended evaluation

Use nested, forward-only folds for model/hyperparameter selection and honest reporting:

```text
outer expanding train -> future test
    inner purged expanding folds -> choose iterations/hyperparameters
    refit outer train -> score untouched outer test
```

Score mean daily within-sector rank IC, its block-bootstrap interval, and the net portfolio
return induced by predictions. Weight each date equally. Compute equal-weight, best-single,
regularized-linear, and simple IC-weighted baselines on each outer fold. Compare paired fold
differences.

Use the one-standard-error rule or choose the smallest iteration count on the performance
plateau. Compute permutation/group importance on outer test folds, permuting within date and
appropriate groups. Correlated alpha families need grouped or conditional importance.

### 13.3 Model ladder

Evaluate in this order:

1. equal weight;
2. training-only IC or inverse-covariance-constrained weight;
3. ridge/ElasticNet linear model;
4. shallow HGB;
5. random forest/ExtraTrees as a nonlinear bagging challenger;
6. LightGBM only if it adds reliable nested OOS lift; and
7. more complex neural/ranking models only after a much larger governed dataset.

Gu, Kelly, and Xiu find trees and neural networks can capture useful nonlinear interactions in
large cross-sectional data, while emphasizing penalization and conservative model selection
([NBER](https://www.nber.org/papers/w25398)). That supports testing trees; it does not prove a
booster on this smaller alpha-feature dataset beats a linear baseline.

LightGBM's paper is chiefly about computational improvements such as GOSS and exclusive feature
bundling ([NeurIPS](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)).
It should earn the added dependency through measured speed or OOS quality, not reputation.

### 13.4 Feature encoding

- use stable GICS/category IDs and native categorical type or one-hot encoding;
- encode month cyclically (`sin`, `cos`) or categorically;
- add explicit availability indicators only if their causal meaning is documented;
- require a minimum alpha availability fraction and test a common-support version;
- normalize sample weights so dates contribute equally; and
- prohibit any context computed using the full evaluation interval.

## 14. Portfolio construction and backtesting

### 14.1 Preserve constraints after every transformation

Inverse-vol scaling changes names differently and breaks within-sector net zero. Sector risk
parity rescales groups but does not necessarily repair neutrality. Capacity clipping can clip
long and short sides asymmetrically. Turnover blending with drifted holdings propagates exposure.

Use one constraint projection/optimizer after every target transformation—or one constrained
optimizer that handles them together. Enforce and report:

- dollar neutrality;
- sector/industry neutrality;
- gross and net bounds;
- single-name and sector bounds;
- beta/style exposures;
- turnover;
- position and trade participation; and
- borrowability.

Property tests should assert constraints for random signals, missing data, binding caps, and
severe return moves.

### 14.2 Self-financing drift

After returns, portfolio weights are approximately

```text
w_i(t+1) = w_i(t) * (1 + r_i) / (1 + portfolio_return)
```

with cash, shorts, financing, and costs accounted consistently. The current multiplication by
`1 + realized` omits the NAV denominator and uses fixed capital for costs. Implement exact dollar
holdings/cash/NAV or a rigorously derived weight simulation. Add accounting identities: ending NAV
equals starting NAV plus P&L minus costs, and weights reconcile to holdings.

### 14.3 Capacity and liquidity

Position capacity and trading capacity are different:

- position/ADV estimates liquidation days and crowding;
- trade/ADV drives daily participation and impact.

Missing ADV currently becomes infinite capacity, and missing trailing liquidity passes the
liquidity mask. Both are fail-open. Require minimum history or quarantine the name. Report capacity
at multiple capital levels and participation limits.

The square-root impact form has empirical support for metaorders
([Tóth et al.](https://doi.org/10.1103/PhysRevX.1.021006)), but its coefficient is not universal.
Calibrate spread/impact by liquidity, volatility, era, side, and execution style; publish low/base/
high scenarios. Avoid implying end-of-day OHLCV can identify actual implementation shortfall.

### 14.4 Costs and borrow

`CostModel.charge` and engine cost arithmetic are duplicated and differ in volatility scaling.
Create one source of truth returning component-level costs. Include:

- half-spread and fees;
- nonlinear impact;
- short borrow by name/date where available;
- hard-to-borrow exclusion/recall sensitivity;
- financing/cash return;
- delayed/partial execution; and
- turnover caused by corporate actions and universe changes.

### 14.5 Timing

The intended close-`t` signal, close-`t+1` execution, and `t+1` to `t+2` return is conservative
and clear. Ensure cost/liquidity inputs correspond to what was knowable at order time. Using day
`t` ADV/volatility is causal; execution-day close/spread is unknown when the signal is formed and
must be simulated rather than selected.

### 14.6 Metrics

The current “annual return” is arithmetic mean daily return times 252, not CAGR. Rename it or
compute geometric CAGR. Report at minimum:

- CAGR and arithmetic annualized mean;
- volatility, Sharpe, Sortino, Calmar;
- max drawdown and duration;
- skew, tail loss, historical VaR/expected shortfall;
- turnover and cost decomposition;
- gross/net exposure, beta, sector/style exposure;
- concentration/effective names;
- capacity sensitivity; and
- block-bootstrap confidence intervals.

Metrics must use consistent risk-free/benchmark/MAR conventions and clearly distinguish gross
from net.

## 15. Database and provenance

### 15.1 What is now good

Ordered migrations, migration tracking, fitness/scoring provenance, actual seed/generation data,
holdout claim ledger, explicit run states, atomic transactions, coherent winning-run orientation,
and reset coverage are material improvements.

### 15.2 Add first-class run entities

Create immutable `validation_run`, `ensemble_run`, `backtest_run`, `tier2_run`, and
`data_release_run` tables. A verdict should belong to a validation run rather than have a nullable
generic run ID. Store gate order, thresholds, calibration IDs, permutations, seed, factor hash,
snapshot hash, code version, and attempts.

Do not overwrite prior verdict evidence. Keep attempt history with `created_at`, status, and
supersession; a current-state view can select the latest compatible attempt.

### 15.3 Prevent incomparable queries

`accepted`, rejection summaries, top alphas, and pruning can mix segment, snapshot,
`fitness_version`, `scored_on`, and old validation evidence unless every query partitions
explicitly. A query should require an experiment/snapshot context or refuse ambiguity. Never take
`max(oos_icir)` across historical snapshots as if it were one comparable result.

### 15.4 Constraints and migrations

Add database checks/FKs for:

- status and scoring enums;
- finite/range-constrained statistics where appropriate;
- date ordering and nonnegative counts;
- non-null provenance for completed rows;
- registered fitness/schema/calibration versions; and
- full reserve identity uniqueness.

Migration execution should use an advisory lock, one transaction where PostgreSQL permits, and
checksums of immutable migration files. Bootstrap schema should be the earliest clean schema plus
migrations—not a second evolving schema definition that can drift.

### 15.5 Holdout governance

The ledger prevents a second claim on a registered snapshot. Strengthen it against copying the
same reserve under a new as-of name: reserve identity should include full data/sector/context
content and exact date boundaries. Historical exposure remains compromised; a newly governed
reserve is required for a final claim.

## 16. Reliability, errors, and security

### 16.1 Error taxonomy

Broad exceptions remain in ingestion, panel loading, parallel workers, validation, library CLIs,
and orchestration. Candidate-local arithmetic failure can be a structured rejection. These must
stop the stage:

- corrupt/mismatched snapshot;
- persistence/transaction failure;
- selected factor mode without valid factors;
- configuration/invariant violation;
- incomplete release evidence; and
- checkpoint compatibility failure.

Use typed exceptions such as `CandidateRejected`, `DataIntegrityError`, `PersistenceError`,
`ConfigurationError`, and `InvariantViolation`. Store candidate rejection codes separately from
system failures. Never turn a database outage into an “offline run is better” fallback unless the
user explicitly selected a no-library mode before execution.

### 16.2 Warning handling

Global `warnings.filterwarnings("ignore")` remains in parallel/library entry points. Remove global
suppression. Expected numerical warnings should be narrowly scoped around the operation and tested;
unexpected warnings should surface once with context. CI can promote selected warning classes to
errors.

### 16.3 Credentials and paths

Credential redaction and safe checkpoint validation now exist. Continue testing that DSNs/API keys
never enter exceptions, logs, manifests, checkpoints, reports, process arguments, or reprs. External
responses need maximum size, content type, schema, and domain/redirect validation. Resolve every
user-controlled path under an approved root and reject traversal/symlink escape.

### 16.4 PostgreSQL least privilege

The tracked role script should be exercised in CI: runtime search/validation must not create roles,
databases, or modify migration history; a separate migrator role owns DDL. Test backup/restore and
revocation. There is no need to invent web authentication for a single-user CLI system.

## 17. Testing strategy

### 17.1 Highest-value missing tests

Add regression tests first for every P0 item. Then add:

- full-history versus warm-start segment equivalence for every operator/feature;
- sector-preserving permutation calibration;
- all fold-boundary/horizon/embargo combinations;
- post-transform portfolio neutrality and self-financing identities;
- factor residual fail-closed behavior;
- nested ensemble selection without fold reuse;
- daily within-sector ensemble scoring;
- full snapshot identity sensitivity to every component;
- reserve-copy/rename holdout bypass attempts;
- DB rollback/fault injection at every persistence statement;
- filesystem crash points before/after fsync/rename;
- security ID/ticker reuse and classification interval properties;
- delisting and corporate-action golden cases; and
- migration checksum/concurrency behavior.

### 17.2 Mathematical golden tests

Compare against trusted independent implementations for:

- Wilder indicators, DEMA/TEMA/Hull, rolling regression, entropy;
- range volatility estimators;
- within-sector IC/ICIR and quantile returns;
- Newey-West/HAC, DSR, PBO/CSCV;
- OLS/Kalman attribution;
- cost/impact/capacity calculations; and
- self-financing backtest accounting.

Use generated analytic cases with known answers, not only production-like random frames.

### 17.3 Property, metamorphic, and mutation testing

Core properties:

- future perturbations cannot alter past features/signals/masks;
- column permutation with matched sector metadata permutes outputs identically;
- positive scaling of a ranked signal does not change rank-based statistics;
- sign flip changes orientation predictably but not absolute discovery strength;
- duplicating a candidate does not improve effective diversity;
- serialization/resume is deterministic; and
- transaction/filesystem failure never publishes partial state.

Mutation testing is particularly valuable for timing shifts, signs, `min_count`, inequalities,
and gate comparisons. A test suite can reach 90% while missing exactly those scientific errors.

### 17.4 Coverage

77.19% is a credible measured baseline, not the promised 90%. Raise the gate gradually while
targeting risk, not easy lines. Largest priorities are data release/ingest, library store/CLI,
runner failure paths, ensemble orchestration, and database integration. Track line and branch
coverage separately; do not describe aggregate coverage as both.

### 17.5 CI lanes

Keep:

- fast hermetic unit/property/integration;
- required PostgreSQL service lane where skips fail;
- scheduled slow reference/real-panel lane;
- security/dependency/secret checks; and
- deterministic benchmarks.

Add Linux and at least a periodic macOS lane because local multiprocessing/BLAS behavior matters.
Pin timezone, locale, thread counts, and deterministic seeds. Save calibration/benchmark artifacts.

## 18. Performance

Profile before optimizing. Candidate evaluation and large panel copies are likely dominant;
database micro-optimizations are not.

Measure separately:

- snapshot load, validation, and peak RSS;
- expression parse/evaluate by operator family/lookback;
- cache hit rate and serialization size;
- candidates/second per worker count;
- process startup/shared-memory duplication;
- validation permutations/bootstrap;
- ensemble design/fitting/forecast;
- backtest runtime and memory; and
- database batch insert/query latency.

Potential experiments:

- shared read-only memory or memory-mapped arrays for worker panels;
- compact ndarray execution plans rather than repeated DataFrame alignment after the context is
  proven aligned;
- expression DAG/common-subexpression caching;
- batching candidate persistence;
- vectorized sector group maps;
- sequential permutation stopping; and
- reusing rolling primitives across related expressions.

Require numerical equivalence and reject >10% regressions without review. Store hardware,
dependency lock, snapshot identity, parameters, wall time, CPU time, and peak RSS with baselines.

## 19. Dependencies, packaging, and repository structure

The runtime/optional/dev split, reviewed lock, hashes, and scans are good. Decide whether this is an
installable library or a repository application. The current static `0.1.0`, inclusion of tests in
source distributions, and absence of console entry points are ambiguous.

Recommended medium-term layout:

```text
src/dsl_alpha/
    dsl/
    data/
    search/
    validation/
    ensemble/
    portfolio/
    persistence/
    orchestration/
tests/
    unit/
    property/
    integration/
    postgres/
    reference/
benchmarks/
docs/
migrations/
```

Do not restructure merely for aesthetics. First add characterization/import-contract tests, then
move one bounded layer at a time. A `src/` layout prevents accidentally importing the checkout
instead of the installed package. Console scripts such as `dsl-alpha`, `dsl-alpha-library`, and
`dsl-alpha-doctor` can replace multiple `python -m` spellings while preserving compatibility.

Generated/review artifacts should have lifecycle rules. The deleted `combined_repo.txt` should not
return as tracked source. Documentation counts and state claims should be generated or checked in
CI where possible.

## 20. Documentation and product behavior

README, STATE, BLUEPRINT, CONFORMANCE, CLI help, schema docs, and operations instructions must
distinguish:

- implemented and production-wired;
- implemented library component only;
- experimentally validated;
- planned; and
- blocked by unavailable data/service.

Current documentation overstates the operational pipeline because Tier 2 is not called. The
conformance rule says every capability needs a caller; the docs should fail their own check until
that is true.

For every quantitative statistic document:

- equation/object being measured;
- units and annualization;
- timing/horizon;
- grouping/weighting/missingness;
- threshold/calibration version;
- factor/data identity; and
- known limitations.

## 21. Recommended staged roadmap

### Stage A — scientific correctness firewall

Complete when:

- all P0 findings have failing-then-passing regression/property tests;
- future perturbation cannot change any historical panel output;
- continuous and warm-start segment evaluation match;
- validation null and observed metrics are identical in definition;
- ensemble evaluation is nested, forward, and foldwise comparable;
- portfolio accounting and constraints reconcile; and
- one production command reaches Tier 2.

Verification additions:

```bash
.venv/bin/pytest tests/test_causality.py tests/test_operators.py \
  tests/test_validation.py tests/test_ensemble.py tests/test_portfolio.py
.venv/bin/pytest tests/test_integration.py tests/test_reachability.py
```

### Stage B — governed research data

Complete when:

- full-manifest snapshot identity is used everywhere;
- point-in-time membership/security/classification source is pinned and audited;
- delisting policy has real data or explicit sensitivity qualification;
- cross-source and corporate-action reports pass release thresholds; and
- a new reserve is registered and remains unclaimed.

### Stage C — calibrated discovery

Complete when:

- positive references, negative controls, and randomized nulls run identically;
- every gate has false-positive/false-negative calibration evidence;
- factor mode never degrades silently;
- productive grammar and operator priors are measured;
- at least 10 independent fixed-budget searches establish yield/diversity distributions; and
- no gate is loosened solely to create acceptances.

### Stage D — portfolio/strategy evidence

Complete when:

- simple baselines and model challengers use nested forward evaluation;
- all configuration attempts feed DSR/PBO/trial accounting;
- net cost/capacity/borrow/delisting sensitivities are reported;
- Tier 2 is immutable and reproducible; and
- only then is the new holdout claimed once.

### Stage E — engineering hardening

Complete when:

- PostgreSQL lane passes in a clean service environment;
- risk-weighted coverage reaches at least 90% line and 85% branch;
- mutation/fault-injection tests cover critical boundaries;
- benchmark regressions are enforced;
- restore/rollback/recovery drills pass; and
- docs match observed state automatically.

## 22. Module-by-module review index

This compact index records the primary review conclusion for every production module.

### `dsl/`

| Module | Principal conclusion |
|---|---|
| `context.py` | Strong alignment contract; add warm-up/score-boundary representation and full snapshot identity |
| `evaluate.py` | Root sector neutrality is valuable; require post-evaluation continuous/segment equivalence and explicit thin-sector policy |
| `expr.py` | Clean immutable AST; version canonical serialization and domain-aware algebra |
| `operators.py` | Broad useful set; fix `trade_when`, centered `vector_neut`, and exact operator-state/lookback semantics |
| `parser.py` | Typed parsing is solid; fuzz resource limits and hostile depth/size inputs |
| `registry.py` | Good leakage whitelist; remove unproven rolling-filter redundancy and add operator-specific parameter domains |
| `types.py` | Simple effective type layer; grammar productivity should be derived from it |

### `data/`

| Module | Principal conclusion |
|---|---|
| `adjust.py` | Causal reconstruction is preferable to vendor adjusted close; expand golden corporate-action/volume cases |
| `crosscheck.py` | Repeatable DQ report is good; strengthen like-for-like action comparison and golden-source governance |
| `derived.py` | Useful causal daily primitives; verify Yang-Zhang/window interpretation and all equations independently |
| `factors.py` | FF5+momentum baseline is useful; fail closed and version/archive source data and construction changes |
| `indicators.py` | Wilder seeding care is good; segment cold-start and large effective warm-ups remain material |
| `ingest.py` | Needs stronger response/schema/vintage/revision handling and more fault coverage |
| `market.py` | Shared primitive ownership is good; add staleness limits and VIX3M in a new snapshot |
| `panels.py` | Critical future-dependent outlier mask; missing liquidity passes fail-open; membership/sector caveats |
| `panels_io.py` | Atomic immutable manifests are a major improvement; identity must include all transformation/reference inputs |
| `paths.py` | Central paths help; enforce resolved-root/symlink boundaries everywhere |
| `release.py` | Correct release concept; make every exception owned/expiring and prevent partial evidence |
| `sic_gics.py` | Useful fallback mapping, not authoritative classification; quarantine uncertainty |
| `symbols.py` | Mapping improved; migrate from ticker-centric to immutable security IDs |
| `thresholds.py` | Central constants help; bind every threshold to calibration metadata/version |
| `tiingo.py` | Retry/redaction improvements good; validate full OHLCV/action schema, response size, and historical revisions |
| `universe.py` | Explicit dated intervals are right; current-source backward reconstruction is not final-claim quality |

### `backtesting/`

| Module | Principal conclusion |
|---|---|
| `costs.py` | Reasonable scenario model; consolidate duplicated charge arithmetic and calibrate coefficients |
| `engine.py` | Timing is explicit; exact self-financing accounting and post-transform constraints are required |
| `metrics.py` | Useful core metrics; independently verify HAC/DSR and fix annual-return naming |
| `returns.py` | Central return timing/min-count ownership is good; expand delisting/action edge cases |
| `risk.py` | Helpful diagnostics; inverse-vol/parity/capacity can violate neutrality and missing ADV fails open |

### `search/`

| Module | Principal conclusion |
|---|---|
| `calibration.py` | Null calibration direction is correct; persist all draws/configuration and match production statistic |
| `evolve.py` | Functional GA/checkpoint core; normalize defaults, statistical stopping, and diversity units |
| `fitness.py` | Much improved coherence; factor fallback, stability neutral value, fingerprints, and scalar design remain |
| `generate.py` | Replace retry-heavy top-down generation with productive typed grammar and measured priors |
| `operators.py` | Mutation/crossover useful; verify depth/type/productivity and record lineage/operator success |
| `parallel.py` | Candidate isolation is appropriate; remove global warning suppression and distinguish pool/system failures |
| `seeds.py` | Good economic anchors; treat as charged hypotheses and monitor seed-family monoculture |
| `simplify.py` | Negation folding valuable; every rule needs exact NaN/domain property tests |

### `validation/`

| Module | Principal conclusion |
|---|---|
| `attribution.py` | Sound OLS intent; HAC golden tests and calibrated/intercept-aware Kalman model needed |
| `attribution_report.py` | Useful reporting; bind output to immutable validation/factor run identity |
| `calibration.py` | Correct principle; expand to every gate and record null/statistic/version |
| `gates.py` | Explicit gate order is excellent; tri-state insufficient evidence and exact metric consistency needed |
| `pipeline.py` | Good first-failure audit; add validation-run entity, warm-up context, and fail-closed optional inputs |
| `redundancy.py` | Effective rank useful; heuristic is mislabeled Ledoit-Wolf and pairwise matrix may be non-PSD |
| `reference.py` | Essential controls; make them release-blocking canaries with pinned expected intervals |
| `report.py` | Preserve full gate evidence, uncertainty, compatibility context, and attempt history |
| `resampling.py` | Critical sector-null mismatch and unpurged/wrong-horizon walk-forward |
| `sensitivity.py` | Good robustness intent; variants are trials and need nested/frozen selection rules |
| `strategy.py` | Right Tier-2 concepts; fix eligible PBO ranks/horizon/uncertainty and wire production caller |

### `ensemble/`

| Module | Principal conclusion |
|---|---|
| `cv.py` | Purging works around blocks but training includes future; rename/use CPCV robustness or implement forward folds |
| `features.py` | Sector-ranked target is sound; categorical/month/date weights/missingness need redesign |
| `model.py` | Regularized HGB baseline is reasonable; nested selection, daily metric, foldwise baselines/importances required |

### `library/`

| Module | Principal conclusion |
|---|---|
| `__main__.py` | Useful CLI; orchestration still stops before ensemble/backtest/Tier 2 |
| `migrate.py` | Ordered migrations good; add advisory lock and immutable checksums |
| `progress.py` | Helpful UX; ensure progress never masks failure or pollutes machine-readable output |
| `prune.py` | Conservative behavior good; partition every query by evidence compatibility |
| `reset.py` | Ledger reset coverage fixed; destructive scope/confirmation and backup guidance remain important |
| `show.py` | Winning-run/monotonicity reporting fixed; make snapshot/segment/version context unavoidable |
| `store.py` | Atomic persistence improved; create full stage run graph and immutable verdict attempts |
| `validate.py` | Batch validation useful; remove global warning suppression and broad silent candidate damage paths |

### `research/`

| Module | Principal conclusion |
|---|---|
| `__main__.py` | Config validation improved; expose a governed end-to-end command and machine-readable manifest |
| `doctor.py` | Valuable read-only preflight; extend to full identity, migrations, role permissions, and reserve status |
| `logging_setup.py` | Structured/redacted logs are important; add run/stage IDs and warning taxonomy |
| `runner.py` | Search orchestration/checkpoints improved; too many broad fallbacks and no Tier-2 path |

## 23. Research references and community perspective

Primary/official sources that should guide implementation and calibration:

1. Bailey, Borwein, López de Prado, and Zhu, [The Probability of Backtest Overfitting](https://escholarship.org/uc/item/4w1110bb).
2. Bailey and López de Prado, [The Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
3. Harvey, Liu, and Zhu, [“… and the Cross-Section of Expected Returns”](https://www.nber.org/papers/w20592).
4. Hansen, [A Test for Superior Predictive Ability](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=264569).
5. McLean and Pontiff, [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365).
6. Gu, Kelly, and Xiu, [Empirical Asset Pricing via Machine Learning](https://www.nber.org/papers/w25398).
7. Hou, Xue, and Zhang, [Digesting Anomalies](https://theinvestmentcapm.com/uploads/1/2/2/6/122679606/houxuezhang2015rfs.pdf).
8. Kenneth French, [official factor data library and construction descriptions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
9. Ledoit and Wolf, [Improved Estimation of the Covariance Matrix of Stock Returns](https://www.ledoit.net/ole2.pdf).
10. Montana, [Strongly Typed Genetic Programming](https://doi.org/10.1162/evco.1995.3.2.199).
11. Ke et al., [LightGBM](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
12. Scikit-learn, [histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), [categorical support](https://scikit-learn.org/stable/modules/ensemble.html#categorical-features-support), and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance).
13. Shumway, [The Delisting Bias in CRSP Data](https://doi.org/10.1111/j.1540-6261.1997.tb03818.x).
14. S&P DJI, [S&P U.S. Indices methodology](https://www.spglobal.com/spdji/en/methodology/article/sp-us-indices-methodology/).
15. Cboe, [selected SPX volatility-index methodology including VIX3M](https://cdn.cboe.com/api/global/us_indices/governance/Volatility_Index_Methodology_Selected_SPX_Target_Expected_Volatility_Term_Indices.pdf).
16. Tóth et al., [Anomalous Price Impact and the Critical Nature of Liquidity](https://doi.org/10.1103/PhysRevX.1.021006).

Community discussions on r/quant and r/algotrading repeatedly emphasize effective trial counts,
point-in-time data, delistings, and how easy it is to misuse DSR/PBO. That is useful evidence about
where practitioners become confused, not evidence for a formula or threshold. One especially
relevant community point is that DSR in the Bailey/López de Prado formulation is bounded as a
probability; reports above one usually indicate that a different “haircut Sharpe” statistic has
been mislabeled. The repository correctly uses a probability threshold, and documentation should
keep making that distinction.

## 24. Final recommendation

Do not respond to zero accepted alphas by lowering validation thresholds or making monotonicity a
fitness reward. First repair causality, temporal warm-up, validation-null consistency, ensemble
evaluation, portfolio accounting/constraints, and production reachability. Then calibrate with
references and nulls on a new pinned snapshot. Run multiple independent fixed-budget searches and
measure the yield distribution.

If those corrected searches still produce zero candidates, that is a scientifically valuable
result: the present data, feature language, universe, horizon, and cost model did not demonstrate
an edge. The correct response would be to improve governed inputs or formulate economically
motivated hypotheses—not to weaken the experiment until something passes.

The project should aim to make a false positive difficult, a negative result legible, and every
final claim reproducible from immutable code/data/configuration evidence. That is a better product
than an alpha factory that always finds something.
