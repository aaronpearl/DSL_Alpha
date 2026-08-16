# DSL Alpha: Alpha-Discovery, Research Dashboard, and Server-Execution Master Blueprint

**Status:** design and implementation blueprint; no changes described here are implemented merely
because they appear in this document.  
**Repository examined:** `renovation/stage-a`, working tree as observed on 2026-08-16.  
**Evidence cutoff:** sources accessed 2026-08-16.  
**Intended reader:** the owner of DSL Alpha and the engineers implementing its next research phase.  
**Primary objective:** discover reproducible, interpretable, sector-relative U.S. equity signals
without turning repeated historical search into a machine for manufacturing false discoveries.

---

## 0. How to read this blueprint

This is deliberately a blueprint, not a claim that a profitable strategy exists. The system has a
valuable foundation: a typed formula language, point-in-time index membership, immutable panel
releases, purged temporal splits, factor-aware scoring, a PostgreSQL evidence library, controlled
holdout access, deterministic checkpoints, validation gates, an ensemble layer, and a cost-aware
backtester. The supplied search result nevertheless shows that the current discovery objective and
the first validation decision may be pulling in different directions. The right response is not to
weaken validation or buy a larger server immediately. It is to align the research question,
measurement, search, validation, and reporting, then compare algorithms under the same budget.

Every material statement uses one of these labels:

- **CURRENT** — verified in the checkout.
- **OBSERVED** — measured in the supplied run, database, logs, snapshot, or benchmark.
- **DEFECT** — a verified incorrect, misleading, or fail-open behavior.
- **RECOMMENDED** — the preferred implementation after its prerequisites are satisfied.
- **EXPERIMENT** — plausible, but it must beat a declared baseline before adoption.
- **REJECTED** — considered and not recommended for the current product.
- **BLOCKED** — cannot be completed honestly without data, licensing, hardware, or a decision.

The source hierarchy is equally important. Peer-reviewed papers, primary proceedings, official
documentation, and original repositories carry the most weight. An arXiv paper is a useful research
lead, not independent replication. Reddit and X are used only to collect practitioner failure modes;
an anonymous backtest, screenshot, or profitability claim is not evidence.

### Executive verdict

**RECOMMENDED:** retain symbolic search, but evolve the architecture from a single scalar-fitness GP
into a common evaluation platform with four proposal sources: pure typed random search, corrected
typed GP, quality-diversity/Pareto GP, and later RL/MCTS challengers. Use the same candidate ledger,
same training data, same compute budget, and same reusable validation for all of them. Let equal
weight and ridge be the ensemble baselines; let gradient boosting earn promotion. Let an LLM suggest
hypotheses but never score, orient, validate, or see holdout feedback.

**RECOMMENDED:** build the dashboard as a read-only observability surface. It should make campaign,
cycle, generation, candidate, threshold, gate, and resource state legible. It must not become a
second orchestration path or a button that spends the holdout. Run it on the official Ubuntu server,
bind it to localhost, publish it privately with Tailscale Serve, and keep SSH port forwarding as the
fallback.

**OBSERVED:** the population-400 campaign is disappointing but informative. It does not justify
lower gates. It shows weak validation generalization, very early convergence, confusing metric
presentation, a threshold provenance mismatch, and a material mismatch between the quantity being
optimized and the first quantity required in validation.

### Priority order

1. **Scientific contract:** align objective, validation, threshold identity, and gate state.
2. **Honest telemetry:** persist every distinct attempt and campaign/generation history.
3. **Search baseline:** prove corrected GP beats pure random search per evaluation and per dollar.
4. **Diversity:** add Pareto selection and a quality-diversity archive without leaking validation.
5. **Dashboard:** expose the evidence through a read-only private web application.
6. **Server:** benchmark scaling, then run independent fixed-budget seeds on Linux.
7. **Challengers:** add RL, MCTS, LLM proposals, and nonlinear ensembles only through the common
   harness.
8. **Final evidence:** freeze everything, run Tier 2, then claim a new reserve once.

---

## 1. Present architecture and behavior

### 1.1 End-to-end data flow

```text
committed membership / sector history
              +
       Tiingo raw OHLCV
              |
              v
 immutable panel release + manifest + cross-source report
              |
              v
 derived point-in-time panels and market context
              |
              v
 typed DSL expression -> sector-neutral evaluated signal
              |
              v
 training-only GP + factor-aware fitness + cache
              |
              v
 PostgreSQL alpha/search evidence library
              |
              v
 validation segment: coverage -> IC -> orientation -> monotonicity
                    -> permutation -> sensitivity -> walk-forward
                    -> attribution -> redundancy
              |
              v
 accepted pool -> prune/supersede -> ensemble -> Tier 2 -> backtest
              |
              v
 one-time governed reserve after the complete method is frozen
```

**CURRENT:** the repository is a Python 3.12 single-user research application. It has no current web
service, multi-user identity model, or hosted deployment. Its trust boundaries are local files,
PostgreSQL, external data, environment secrets, the CLI user, and any future server administrator.

**CURRENT:** panel releases are versioned and hashed. Search uses only the training segment;
validation is a separate CLI action. Validation defaults to the reusable middle segment. Holdout
access is transactionally claimed in PostgreSQL. Checkpoints record RNG state, population, cache,
fitness version, snapshot identity, and configuration compatibility.

**CURRENT:** `LoopConfig` defaults to eight cycles, 25 generations per cycle, population 400,
horizon five, maximum depth four, 30 retained best candidates, crowding penalty 0.25, patience four,
minimum diversity 0.05, 75% blind random cycles, factor-orthogonal scoring, 50 library crowding
references, and persistent results. Direct `evolve()` still advertises different defaults, including
population 2,000 and 20 generations. There should be one authority.

### 1.2 What one generation does

In simplified form:

```text
score initial population, using the cache for known expressions

for each generation:
    sort by fitness
    copy viable top candidates into the hall of fame
    record fitness, viability, diversity, skeletons, and trial count
    stop if memory is unsafe
    stop if patience or diversity says the population converged
    calculate crowding-adjusted parent-selection scores
    select diverse elites
    until the next population is full:
        draw a random number
        crossover two tournament winners, or
        mutate one tournament winner, or
        create a random alpha
    score unseen offspring
    checkpoint state and cache

return the viable hall of fame and complete resume state
```

Tournament selection samples `k` population positions and chooses the greatest adjusted score.
With `k=1`, selection is random. Larger `k` increases pressure and decreases the chance that a weak
individual reproduces. It does not increase evaluation cost materially, but it can rapidly erase
lineages. `k=3` is a defensible starting value, not a fact of nature.

Elites bypass reproduction. That preserves good work and reduces regression, but it also preserves
noise and consumes population slots. Elitism should therefore be expressed as a small fraction,
bounded by behavioral cluster, rather than a fixed number whose effective percentage changes with
population. The experimental starting point in this blueprint is 2%, capped at 5%.

### 1.3 Reproduction probability defect

**DEFECT:** ordinary reproduction uses one draw with these branches:

```python
if draw < 0.60:
    crossover()
elif draw < 0.60 + effective_mutation:
    mutate()
else:
    random_alpha()
```

The nominal mutation rate is 0.45, so under ordinary diversity the second threshold is 1.05. The
random branch has zero probability. Under high diversity mutation falls to 0.3375, leaving only
6.25% random offspring. Under low diversity mutation is clipped to 0.40, again leaving no random
branch. Comments say each generation includes fresh trees; arithmetic says otherwise.

**RECOMMENDED:** make reproduction a categorical distribution whose probabilities are validated to
sum to one. Start experiments at 50% crossover, 30% mutation, 15% random immigrants, and 5% archive
mutation. Record requested and realized counts each generation. Do not silently renormalize invalid
configuration; reject it.

### 1.4 Multiprocessing and runtime

**CURRENT:** each spawned worker loads its own panel context once. Expressions cross the process
boundary as canonical text. Candidate evaluation is embarrassingly parallel, but pandas
intermediates and one context per worker make memory—not core count—the first limit. The sizing model
uses 60% of available memory and a measured transient multiplier of 1.8.

**OBSERVED:** repository commentary estimates about 1.3 seconds per full-panel candidate and about
0.58 GB per worker context. The local cache is about 478 MB on disk, but compressed Parquet size is
not the in-memory requirement. Three workers were projected at roughly 3.7 GB including the parent
against 6.4 GB free. Official server selection must use measured steady-state RSS and throughput,
not vendor vCPU count alone.

### 1.5 Persistence terminology

**DEFECT:** the user starts one eight-cycle research run, but each completed cycle becomes one
`search_run` database row. The CLI then reports “2 search runs” after two cycles. This is internally
consistent with the table and externally confusing.

**RECOMMENDED:** use this hierarchy:

```text
experiment_definition
  research_campaign
    search_cycle
      search_generation
        candidate_attempt
```

An experiment definition freezes the scientific question. A campaign is one invocation/config/seed
series. A cycle is a restart unit. A generation is one population transition. A candidate attempt
is one distinct canonical formula evaluated under one versioned measurement contract.

---

## 2. Population-400 campaign: forensic case study

### 2.1 Reconciled facts

| Item | Observed value |
|---|---:|
| Configured population | 400 |
| Configured cycles | 8 |
| Configured maximum generations/cycle | 25 |
| Completed real cycles | 2 |
| Actual generations, cycle 1 | 5 |
| Actual generations, cycle 2 | 9 |
| Distinct trials, cycle 1 | 1,614 |
| Distinct trials, cycle 2 | 2,925 |
| Approximate total distinct trials | 4,539 |
| Live persisted hall-of-fame alphas | 124 |
| Validation PCA sample | 80 expressions, about 53 seconds |
| Validation duration | about 35m52s |
| Accepted | 0 |
| Rejected: weak OOS IC | 123 |
| Rejected: unstable across folds | 1 |

Both cycles stopped for stagnation under patience four. Population 400 therefore did not mean
`400 * 25 * 2 = 20,000` newly evaluated expressions. Caching, elites, duplicates, and early stop
reduced the realized distinct evaluation count to about 4,539.

The active absolute ICIR cutoff is 0.1377726348, the stored 95th percentile of 283 generator-random
alphas. Only one candidate exceeded it on validation, at about 0.1584, and that candidate later
failed walk-forward stability.

### 2.2 What `None` monotonicity means

**OBSERVED:** 123 candidates stopped at the IC gate. The remaining candidate stopped at walk-forward
stability. No candidate reached a successful final path that made monotonicity informative in the
top-table presentation. `None` is therefore not “monotonicity failed.” It is “no stored value,”
usually because the gate did not run or did not persist a measurement.

**DEFECT:** `sign_agrees` can retain a default `True` while `orientation` is null because the IC gate
returned first. A default boolean must not masquerade as a measurement.

**RECOMMENDED:** persist one row per candidate/gate with `status`, `metric`, `threshold`, `reason`,
`started_at`, `finished_at`, and implementation version. Valid statuses are:

```text
PASS
FAIL
NOT_REACHED
NOT_APPLICABLE
INSUFFICIENT_DATA
ERROR
```

The alpha-level summary may denormalize the last result for speed, but the gate ledger is the source
of truth.

### 2.3 Objective/gate alignment warning

The 124 candidates share `scored_on='residual_sharpe'`: search magnitude is the absolute Sharpe of a
daily alpha-return stream after time-series factor contributions are removed. The first substantive
validation gate is the absolute ICIR of a raw five-day within-sector cross-sectional rank-IC series.
Those are different random variables, frequencies, horizons, units, and economic questions.

Measured across the 124 candidates:

| Relationship | Value |
|---|---:|
| Mean search fitness | 0.0440 |
| Mean raw training ICIR | -0.1033 |
| Mean raw validation ICIR | -0.0185 |
| Correlation: search fitness vs validation ICIR | -0.2880 |
| Correlation: raw training ICIR vs validation ICIR | +0.5622 |

The signs are not themselves defects because formula orientation may be negative. The correlations
are a warning that the optimized ranking may not predict the first validation decision. With 124
selected observations, selection dependence, shared formula families, and reuse of one period make
these descriptive statistics—not causal proof.

**RECOMMENDED EXPERIMENT:** replay a much larger, predeclared candidate set and score every candidate
under three contracts without changing the set:

1. raw five-day within-sector IC objectives;
2. dual raw-IC and factor-residual objectives;
3. factor-residual objective with a matching residual validation metric.

Freeze the validation threshold and compare rank correlation, top-decile survival, viable yield,
family mix, turnover, and incremental ridge contribution. Use bootstrap intervals clustered by
behavioral family. Do not choose the contract on the final holdout.

### 2.4 Threshold provenance and uncertainty

**DEFECT:** `data/reference/thresholds.json` identifies snapshot `2026-08-09`; the supplied candidates
were validated on `2026-08-15`. Even if the underlying panels are nearly identical, the loader should
not assume equivalence.

Every threshold key must include:

```text
statistic
null_definition
snapshot_manifest_hash
target_definition
segment
horizon
purge
embargo
grammar_version
fitness_version
validation_version
universe_policy
sector_policy
seed_set
sample_count
quantile
confidence_interval
computed_at
```

An exact mismatch should fail closed. A deliberately reusable threshold needs a versioned policy
and an equivalence test whose result is stored. “The dates are close” is not a policy.

The empirical 95th percentile from 283 observations also has meaningful sampling uncertainty.
Recalibrate with at least several thousand generator-random formulas per relevant grammar, repeated
seeds, and bootstrap confidence intervals. Keep a shuffled-target null too. The random-expression
null answers “what does this generator find by chance?”; the shuffled-target null answers “what does
this statistic do under broken association?” They are complementary, not interchangeable.

### 2.5 Interpretation

Zero accepted after this campaign is plausible. The search was small, converged early, and searched
a vast grammar. It is also plausible that selection optimized the wrong proxy for the first gate.
Both can be true. There is no evidence here that the validation cutoff should be lowered. A gate at
the median of noise would make the acceptance count happier and the research worse.

The immediate action is measurement alignment and controlled calibration—not population 3,000.

---

## 3. Scientific contract: what counts as an alpha?

An expression is not an alpha merely because its training fitness is positive. In this system, a
defensible candidate must satisfy four layers:

1. **Semantic validity:** typed, causal, finite, reproducible, and supported by governed data.
2. **Predictive evidence:** sector-relative forward association with uncertainty, not only a point
   estimate.
3. **Novelty and implementation:** not a trivial known-factor clone or duplicate; survives costs,
   turnover, liquidity, and capacity tests appropriate to its use.
4. **Selection-aware evidence:** trial count, method choices, hyperparameter attempts, and reusable
   validation are included in the inferential burden.

Factor regression should be interpreted carefully:

\[
r_{\alpha,t}=a+\beta_{M}MKT_t+\beta_S SMB_t+\beta_H HML_t+
\beta_R RMW_t+\beta_C CMA_t+\beta_U UMD_t+\epsilon_t.
\]

The intercept and residual evidence help distinguish known premia from unexplained returns. They do
not prove skill. Noise is also orthogonal to factors. Conversely, a useful stock-selection alpha may
have some exposure to a broad time-series factor and still add net portfolio value. The research
contract should report raw efficacy, factor efficacy, and portfolio contribution separately.

Harvey, Liu, and Zhu’s multiple-testing analysis is a warning against the ordinary `t > 2` habit in
a factor zoo, not a magical universal `t > 3` switch. The search process tests far more ideas than a
paper proposing one theory. The ledger must therefore count rejected formulas, manual seeds, LLM
proposals, algorithm variants, null recalibrations, and model-selection attempts.

---

## 4. Recommended hybrid alpha-discovery architecture

### 4.1 Why no single algorithm is “definitely best”

Formula trees are discrete, typed, variable-length programs. Genetic programming fits that shape.
Gradient boosting fits fixed tabular predictors. Backpropagation fits differentiable parameters.
Bayesian optimization works best on a modest structured hyperparameter space. LLMs provide semantic
priors. MCTS and RL can learn proposal policies. Each answers a different question.

**RECOMMENDED:** one evaluator, many proposal engines:

```text
typed random generator -----------+
corrected typed GP ---------------+
quality-diversity / Pareto GP ----+--> candidate ledger --> common staged evaluator
economic seed catalogue ----------+                            |
LLM proposal queue (later) -------+                            v
RL / MCTS challenger (later) -----+                     diverse frozen library
                                                              |
                                     equal weight -> ridge -> boosting challengers
                                                              |
                                                     Tier 2 and backtest
```

The generator proposes. It never validates itself. Every engine gets the same snapshot, target,
grammar, maximum complexity, unique-evaluation budget, compute accounting, and seed count.

### 4.2 Pure random search

**RECOMMENDED:** make pure typed random search a first-class algorithm, not the GP’s accidental else
branch. Random search is trivially parallel, explores without winner feedback, and reveals whether
selection/mutation/crossover add value. Bergstra and Bengio show why random search is a strong
hyperparameter baseline when only some dimensions matter; DSL Alpha needs its own empirical result.

```text
for trial in fixed_budget:
    expression = productive_typed_sample(grammar, depth_prior, rng)
    if canonical_hash already seen:
        record duplicate proposal
        continue
    score through common evaluator
    update behavior archive
```

GP earns its complexity only if it produces more validated, diverse, implementable candidates per
10,000 unique evaluations, CPU-hour, and dollar across multiple seeds.

### 4.3 Productive strongly typed GP

The existing AST is typed, but generation still relies on top-down choices and retries. Montana’s
strongly typed GP work motivates enforcing compatible operations during construction, reducing
invalid search and potentially improving generalization.

Build a productivity table:

```text
productive[return_type, remaining_depth] -> productions that can terminate
```

Sampling an operation is legal only if every argument type has a productive continuation within the
remaining depth. Constants, features, and windows receive typed priors. Record configured and
realized frequencies because retry logic and simplification can change the actual grammar.

### 4.4 Pareto selection and NSGA-II

One scalar hides incompatible units. NSGA-II provides nondominated sorting and diversity across a
Pareto front. Start with no more than five objectives to avoid making nearly everything
nondominated:

1. maximize bootstrapped lower bound of raw sector IC;
2. maximize factor-residual evidence;
3. maximize worst-block strength;
4. minimize expected cost/turnover;
5. minimize behavioral redundancy and complexity via a deterministic tie-break.

Complexity can be a hard bound plus tie-break rather than a full objective. Coverage can be a hard
minimum. The chosen objective set and transforms are versioned. Dashboard views must expose the
front rather than pretending rank one is a single winner.

### 4.5 MAP-Elites and quality diversity

MAP-Elites keeps a high-quality representative in cells defined by meaningful behavior. It is a
better conceptual fit for a library than a population dominated by variants of one signal.
Candidate descriptors to test include:

- horizon family: short, medium, long;
- economic family: momentum, reversal, volatility, liquidity, volume/price, conditional;
- turnover bucket;
- complexity bucket;
- known-factor exposure bucket;
- coverage bucket;
- behavioral cluster based on out-of-training-blind fingerprints.

Do not use too many axes: an almost-empty combinatorial grid is expensive theater. Begin with two or
three stable descriptors, measure coverage and occupancy, and refine hierarchically. Cell assignment
uses training information only.

```text
function archive(candidate):
    cell = descriptor_bins(candidate.training_metrics)
    incumbent = map[cell]
    if incumbent is absent or candidate dominates incumbent:
        map[cell] = candidate
```

### 4.6 Islands and migration

**EXPERIMENT:** run independent islands with distinct grammar priors: blind/unconstrained,
momentum, reversal, volatility/liquidity, conditional/regime, and seed refinement. Every fifth
generation, offer a small number of diverse elites to another island. Migrants must enter through
deduplication and do not receive free trials.

Islands parallelize naturally across servers. Prefer one seed/island group per machine over a
distributed shared population: shared state, network failure, and global synchronization are not
justified until independent campaigns stop scaling.

### 4.7 Lexicase selection

**EXPERIMENT:** lexicase selection chooses parents by randomized sequences of cases rather than one
aggregate score. Years, regimes, or purged training blocks could be cases, potentially preserving
specialists that aggregate tournament selection erases. It can also over-preserve regime-specific
noise. Compare it under the same budget; never define cases using the reusable validation segment.

### 4.8 RL, MCTS, and LLM challengers

AlphaGen optimizes formula sets with an RL generator and downstream combination contribution.
RiskMiner uses risk-seeking MCTS. Deep Symbolic Regression learns a distribution over expressions.
Recent LLM-guided MCTS work proposes formula refinement and frequent-subtree avoidance. These are
valuable challenger designs, not proof of transfer to this universe and governance regime.

Promotion requirements:

- use the DSL parser/type checker rather than executable generated code;
- no validation or holdout feedback in the proposal loop;
- count every proposal and refinement;
- fixed token/API dollar budget in addition to CPU budget;
- log model, prompt, temperature, context, and response hash;
- deterministic replay where the provider permits it;
- compare novelty, validity yield, and validation survival against random and GP;
- treat model upgrades as a new algorithm version.

**REJECTED:** asking an LLM to inspect accepted/rejected validation outcomes repeatedly and “improve”
the formula. That converts validation into training through conversation.

---

## 5. Search configuration and parameter handbook

### 5.1 Proposed authoritative configuration

```python
@dataclass(frozen=True)
class SearchConfig:
    algorithm: Literal["random", "gp", "qd_gp", "nsga2", "island_gp"] = "qd_gp"
    cycles: int = 8
    generations_per_cycle: int = 40
    population_size: int = 800
    horizon: int = 5
    seed: int = 0
    max_depth: int = 4
    max_nodes: int = 30
    tournament_k: int = 3
    elite_fraction: float = 0.02
    crossover_probability: float = 0.50
    mutation_probability: float = 0.30
    random_immigrant_probability: float = 0.15
    archive_mutation_probability: float = 0.05
    patience: int = 8
    random_cycle_fraction: float = 0.75
    migration_interval: int = 5
    migration_fraction: float = 0.02
    processes: int | None = None
```

This is experimental code shape, not code to paste into production without migrations and tests.
All probabilities must be finite, nonnegative, and sum to one within a strict numerical tolerance.

### 5.2 Parameter table

| Parameter | Current | Initial experiment | Valid/calibration range | Main effect | Main risk |
|---|---:|---:|---:|---|---|
| cycles | 8 | 8 | 5–10 | independent restarts and library feedback | repeated feedback/data mining |
| generations | 25 | 40 | 20, 40, 60 | local refinement | wasted trials after convergence |
| population | 400 | 800 | 400, 800, 1,200, 2,000 | lineage breadth | memory and quadratic crowding |
| horizon | 5 | 5 | hypothesis-specific | label and purge | changing the scientific question |
| max depth | 4 | 4 | 3, 4, 5 | interaction capacity | bloat and fragile expressions |
| max nodes | 30 | 30 | 15–40 | hard semantic complexity | excluding useful compact interactions |
| tournament k | implicit 3 | 3 | 2, 3, 5 | selection pressure | lineage collapse |
| elite fraction | fixed 16 in `evolve` | 2% | 1%, 2%, 5% | retention | preserving lucky noise |
| crossover | 0.60 | 0.50 | 0.40–0.60 | subtree recombination | destructive/duplicate children |
| mutation | 0.45 threshold | 0.30 | 0.20–0.40 | local exploration | random walk or premature convergence |
| immigrants | accidental | 0.15 guaranteed | 0.10, 0.15, 0.20 | global exploration | discarding refinement budget |
| archive mutation | none | 0.05 | 0–0.10 | exploit diverse winners | archive feedback loop |
| patience | 4 | 8 | 4, 8, 12 | early stop | too early or wasted compute |
| random cycles | 0.75 | 0.75 | 0.50–1.00 | blind discovery | less seed refinement |
| migration interval | none | 5 | 5, 10 | share innovations | homogenized islands |
| crowding prior | 50 | 50 initially | 0, 25, 50, 100 | avoid rediscovery | quality overwhelmed by mismatched units |

### 5.3 How to calibrate rather than guess

Use sequential experiments, not a full Cartesian grid. First compare population and immigrants while
holding other values fixed. Then compare selection/elitism. Then depth. Every arm gets ten seeds and
a fixed number of unique evaluations. Primary response is validation survivors per 10,000 trials;
secondary responses are diverse viable yield, lower-bound strength, throughput, memory, and cost.

Stop increasing a parameter when its confidence interval lies on the performance plateau. A 1%
point estimate improvement with doubled cost is not automatically worthwhile.

### 5.4 Why 3,000 is premature

Pairwise crowding scales approximately as \(P(P-1)/2\). Moving from 1,200 to 3,000 increases pair
work by roughly:

\[
\frac{3000^2}{1200^2}=6.25.
\]

The memory held by evaluated signals and fingerprints also grows. A population of 3,000 is justified
only if batched normalized fingerprints or approximate neighbors make crowding subquadratic in
practice, worker memory is controlled, and 2,000 has not reached the yield plateau.

---

## 6. Fitness Function Version 3

### 6.1 Hard constraints first

Reject before predictive ranking when a candidate has a parse/type failure, causality violation,
invalid target configuration, insufficient coverage/dates, constant output, non-finite contamination,
excessive complexity, resource limit, factor-mode failure, structural duplicate, or incompatible
snapshot/grammar/fitness/threshold identity. Candidate-local mathematical failures remain structured
rejections; corrupt data and invariant failures stop the campaign.

### 6.2 Objectives

Recommended measured components are:

- raw sector-relative IC median and uncertainty;
- block/stationary-bootstrap lower confidence bound;
- factor-residual alpha/Sharpe with uncertainty;
- worst training block and sign agreement;
- regime dispersion;
- coverage;
- expected turnover, spread, impact, and borrow costs;
- capacity/liquidity footprint;
- behavioral novelty and marginal ensemble contribution;
- semantic complexity and fragile branching;
- cross-source/missingness sensitivity.

Do not optimize all of them at once. Use hard floors for coverage and validity, a small Pareto set for
scientific objectives, and deterministic tie-breaks for simplicity and turnover.

### 6.3 Conservative strength

For an IC series \(IC_t\), a simple conservative score is:

\[
LCB = \widehat{\mu}_{IC}-q_{0.95}\widehat{SE}_{block}(\widehat{\mu}_{IC}).
\]

Use a block scheme long enough to preserve label overlap and serial dependence. Record the bootstrap
seed, block length, draws, and missingness policy. Newey–West standard errors are a useful report,
not a substitute for checking regime stability.

### 6.4 Three alignment contracts to test

1. **Raw-first:** search on conservative raw IC; use factor attribution and residual performance as
   later objectives/gates.
2. **Dual:** search on a Pareto pair of raw IC and factor-residual strength.
3. **Residual-matched:** search on factor residual and validate the same residual object before raw
   IC becomes a diagnostic.

The supplied data make dual scoring the preferred hypothesis, not the predetermined winner. It
preserves evidence that raw training IC predicts raw validation IC while still discouraging known
factor clones.

### 6.5 Multiple testing

Persist all attempted candidates. Structural duplicates still count as proposals, though effective
trial estimation may account for dependence. Persist algorithm comparisons and parameter searches.
Use DSR/PBO at the strategy/configuration level and consider White’s Reality Check or Hansen-style
superior-predictive-ability tests when comparing a large declared family against a benchmark.
Never retroactively define the family after seeing winners.

---

## 7. Monotonicity, orientation, and quantile behavior

Monotonicity tests whether increasingly strong signal ranks correspond to increasingly strong
future returns. It is useful when the strategy uses the full ordering. It is not necessary for a
tail-only event signal, and it is meaningless with sparse or collapsed buckets.

For \(Q\) mean bucket returns \(\bar r_q\), report:

\[
M_\rho=\rho_{Spearman}([1,\ldots,Q],[\bar r_1,\ldots,\bar r_Q]),
\]

\[
M_{adj}=\frac{1}{Q-1}\sum_{q=1}^{Q-1}
1\{\bar r_{q+1}-\bar r_q\text{ has expected sign}\},
\]

and a Newey–West or block-bootstrap significance estimate for \(\bar r_Q-\bar r_1\).

Store bucket counts, coverage, confidence intervals, annual/regime results, and one of `PASS`,
`FAIL`, `INSUFFICIENT_DATA`, `DEGENERATE_BUCKETS`, `NOT_REACHED`, or `ERROR`. Keep monotonicity out
of primary search fitness. A tail-alpha classification requires predeclared tail portfolio rules and
must not be invented after seeing a nonmonotone middle.

Orientation is decided on training data. If validation reverses sign, it is a failed forecast—not a
free opportunity to flip. If no training orientation exists, choosing it on validation doubles a
degree of freedom and must be charged and labeled.

---

## 8. Operator and feature policy

### 8.1 General admission rules

An operator belongs in blind search only if it has a precise causal definition, bounded resource
cost, stable missingness semantics, meaningful typed inputs, productive generation support,
mathematically valid simplification, and adversarial tests. More operators do not necessarily find
more alpha; they expand the trial burden and generate equivalent syntax.

### 8.2 Core policy table

| Family | Decision | Recommended domain | Notes |
|---|---|---|---|
| delay/delta/returns | keep | 1,2,3,5,10,20,60,120,252 by meaning | define close-to-close timing exactly |
| rolling mean/sum | keep | 2–252 semantic grid | sum and mean can be equivalent under rank; simplify carefully |
| rolling std/downside std | keep/add | 5,10,20,60,120,252 | returns, not price levels, unless explicitly normalized |
| rolling rank/z-score | keep | 5–252 | enforce adequate nonmissing history |
| min/max/argmin/argmax | keep with limits | 3–120 | ties and NaNs need fixed semantics |
| correlation/covariance | keep with minimum window | 20–252 | pairwise missingness and centered inputs |
| regression slope/residual | keep/change | 20–252 | centered regression, stable denominator, timing tests |
| EWM/decay | keep | span 5–120 | declare initialization and warm-up multiplier |
| skew/kurtosis/entropy | quarantine-heavy | 20–252 | high estimation error and computational cost |
| product | restrict | very short windows | overflow, scale dependence, and redundancy |
| safe divide/log/sqrt/power | keep protected | bounded semantics | record protection; avoid artifacts around zero |
| rank/zscore/winsorize | keep | sector-aware by contract | root neutrality must remain after transformations |
| trade_when | change/test | explicit state machine | exit must not resurrect stale state |
| boolean conditionals | restrict | max branches/connectives | fragile partitions and sparse support |
| market regime condition | seed/experiment | predeclared lagged context | do not mine dozens of thresholds freely |

### 8.3 Feature families to add or strengthen

- overnight return `open_t / close_{t-1} - 1` and intraday `close_t / open_t - 1` with executable
  timing stated;
- 12–1 and residual momentum, plus short reversal;
- idiosyncratic and downside volatility estimated only from past data;
- Amihud-style illiquidity, volume surprise, dollar-volume trend, and price/volume divergence;
- gap, high-low range, close location, and volatility compression;
- rolling market beta and beta residuals using training-history-only estimates;
- regime context from lagged market volatility and breadth;
- sector/industry neutral operations after dated classification is trustworthy.

**BLOCKED:** point-in-time fundamentals until filing acceptance dates, restatements, identifiers,
and missingness policy are governed. **BLOCKED:** borrow, analyst, options, order-book, and intraday
microstructure features until licensed point-in-time data exist.

### 8.4 Window priors

Use semantic grids rather than every integer:

| Meaning | Candidate windows |
|---|---|
| one-day change/delay | 1, 2, 3, 5 |
| short reversal/micro trend | 2, 3, 5, 10, 15, 20 |
| medium trend/volatility | 20, 30, 45, 60, 90 |
| long trend/regime | 90, 120, 180, 252 |
| regression/correlation | minimum 20, emphasize 60–252 |
| higher moments/entropy | minimum 20–30, emphasize 60–252 |

Every accepted formula receives neighborhood sensitivity: nearby semantically valid windows should
not collapse. Sensitivity is evidence, not permission to choose the best neighbor on validation.

---

## 9. Algorithm bake-off specification

### 9.1 Competitors

1. productive typed random search;
2. current GP as characterization baseline;
3. corrected-probability GP;
4. NSGA-II/Pareto GP;
5. MAP-Elites quality-diversity GP;
6. island GP;
7. deep symbolic regression;
8. AlphaGen-style RL;
9. RiskMiner-style MCTS;
10. LLM-guided MCTS only after the deterministic harness is established.

### 9.2 Fixed experimental contract

All engines receive the exact snapshot manifest, target/horizon, train dates, purge, embargo,
universe, sectors, grammar, complexity limit, evaluator, cache semantics, nulls, unique-evaluation
budget, CPU/dollar budget, and ten declared seeds. Candidate identity is canonical DSL text. A failed
or invalid proposal is counted. No engine sees reusable validation during generation.

Stage one uses 100,000 unique full-fidelity equivalents per seed. Progressive-fidelity screens must
report equivalent cost and false-negative audits so an engine cannot appear efficient by rejecting
more candidates cheaply. Stage two expands only methods whose uncertainty intervals lie on the
quality/cost Pareto frontier.

### 9.3 Metrics

- unique viable candidates per 10,000 attempts;
- unique viable candidates per CPU-hour and dollar;
- validation survival per 10,000 attempts;
- best and median bootstrap lower bound;
- effective rank and behavioral-cell coverage;
- top-20 pairwise correlation and family concentration;
- incremental equal-weight and ridge validation contribution;
- net strategy lift after cost;
- peak RSS, wall time, and failure rate;
- seed dispersion and worst seed.

The final holdout is not an algorithm-selection metric.

---

# Part III — Models, validation, data, and engineering

## 10. Model ladder: earn complexity

**RECOMMENDED.** The project should treat an ensemble model as a separately selected strategy, not
as a harmless post-processing step. Feature selection, imputation, scaling, PCA, hyperparameter
tuning, alpha orientation, and model choice all consume research degrees of freedom. Each must be
fit inside the training portion of every forward fold. The ordered ladder is: oriented equal weight,
risk-normalized equal weight, ridge, elastic net, PCA plus ridge, Extra Trees/random forest,
histogram gradient boosting, LightGBM, and only then a small regularized neural network. A challenger
advances only if it improves reusable-validation performance after costs and uncertainty, not merely
in-sample fit.

### 10.1 Common evaluation contract

Every rung receives the identical, point-in-time alpha matrix and forward-return target. Dates are
the sampling unit: a date with 450 securities must not receive 450 times the weight of a date with
one observation. Within each outer forward fold, perform imputation, winsorization, scaling, feature
selection, PCA, and hyperparameter selection using only its inner training history. Purge by the
five-day label horizon and embargo where the selection process could otherwise exploit adjacent
dependence. Record predictions for the untouched outer fold exactly once.

Report daily within-sector rank IC, ICIR with dependence-aware uncertainty, top-minus-bottom spread,
turnover, gross and net portfolio returns, capacity proxy, factor attribution, drawdown, and the
increment over the best individual alpha. Preserve the prediction vector and fold assignment so the
result can be audited. Hyperparameter configurations are trials in the experiment ledger.

### 10.2 Baselines and linear models

**CURRENT.** The ensemble layer contains PCA and gradient-boosted machinery, but the comparison must
not assume that sophistication is beneficial.

**RECOMMENDED.** Oriented equal weight is the primary baseline because it has low estimation error.
Risk-normalized equal weight divides each alpha by a training-only volatility or robust dispersion
estimate, with a floor. Ridge handles correlated alphas and should usually be the first fitted model.
Elastic net may produce a smaller operational library, but its extra hyperparameter and unstable
selection under correlated features require stability reporting. Search a small, pre-registered
logarithmic regularization grid; do not optimize hundreds of near-equivalent values.

### 10.3 PCA

**RECOMMENDED.** PCA is a compression experiment, not proof of economic factors. Fit it fold-locally
after training-only centering and scaling. Record component loadings, explained variance, effective
rank, reconstruction error, and sign conventions. Choose component count by an inner-forward rule or
a small fixed grid. Never fit PCA once on the full train-plus-validation alpha matrix. Compare PCA
plus ridge against ridge on original alphas; reject PCA when it destroys sparse but useful signals or
adds no validation lift. The 53-second supplied PCA sampling stage is an operational measurement,
not evidence that PCA improved prediction.

### 10.4 Trees and boosting

Random forests and Extra Trees capture interactions with moderate tuning but can dilute weak smooth
signals. Histogram gradient boosting and LightGBM can exploit nonlinearities and missingness patterns,
which also makes them dangerous: a missingness pattern may encode universe entry, vendor coverage, or
the future. Restrict depth/leaves, minimum leaf dates, learning rate, number of rounds, row/feature
subsampling, and early stopping. Early stopping must observe only an inner-forward validation slice.
Compare calibrated predictions, turnover, regime stability, and feature-importance stability.
Permutation importance must be computed on an untouched fold and grouped for correlated alphas;
split-gain importance alone is misleading.

**EXPERIMENT.** LightGBM enters only after its dependency, deterministic settings, categorical policy,
and CPU-thread interaction are reproducible. Bayesian optimization is appropriate only for a small
fixed hyperparameter domain inside training. The optimizer's entire trial count is charged, and it
never sees the final reserve.

### 10.5 Neural models and asset-pricing evidence

Gu, Kelly, and Xiu show that nonlinear methods can add value in a large characteristic panel, but
their result does not establish that a small library of evolved technical signals needs a neural
network. **EXPERIMENT:** a compact multilayer perceptron with weight decay, dropout, early stopping,
and multiple seeds may be tested after the simpler ladder. Require material validation lift, stable
calibration, and a cost-adjusted benefit. **REJECTED:** deep end-to-end architecture search before a
strong linear baseline, because it expands the multiple-testing surface without addressing data
quality or target alignment.

### 10.6 Factor models

Factor orthogonalization answers “is this return stream incremental to the specified factor set?” It
does not answer “does this expression predict the raw cross-section?” Preserve both measurements.
Use a versioned factor bundle with dates, construction convention, source, hash, units, and coverage.
Estimate exposures only from past data, define regression windows and missing-factor policy, and
report alpha, beta, residual volatility, residual Sharpe, R-squared, and uncertainty. Factor-model
failure is fatal in factor mode; silently using raw IC changes the experiment.

Known-factor attribution should include market and the committed Fama–French/momentum set, while
making clear that academic long-short factors may not represent implementable exposures. Test
alternative windows and robust regression only as registered sensitivity analyses. Factor crowding
is a diagnostic—high exposure concentration or similarity to public factors reduces novelty—but is
not proof that a signal will decay.

## 11. Overfitting, leakage, and bias threat model

The following table is the minimum release checklist. “Owner” means the layer that must prevent the
problem, rather than relying on a reviewer to notice it.

| Threat | Failure mechanism | Required control | Adversarial test | Owner |
|---|---|---|---|---|
| direct lookahead | feature reads future rows | causal operator contract and maximum lookback | perturb all future values; past output is invariant | DSL |
| label overlap | training labels include validation prices | purge equal to configured horizon | boundary examples for every horizon | splitter |
| warm-up leakage | rolling state begins before permitted history incorrectly | explicit observation/warm-up policy | truncated-history equivalence | panel/DSL |
| reusable-validation reuse | repeated choices fit the validation set | experiment ledger and final governed reserve | claim/audit test | governance |
| hyperparameter leakage | preprocessing sees outer fold | fold-local pipelines | sentinel values outside fold cannot change fit | ensemble |
| LLM feedback leakage | holdout scores enter prompt/context | proposal service receives grammar only | provenance and prompt audit | experiment runner |
| survivorship | present constituents backfilled | dated membership intervals | historical membership fixtures | reference data |
| delistings | failed firms disappear without return | explicit sourced policy and sensitivity | delisting fixtures | data/backtest |
| ticker reuse | two issuers become one series | permanent security ID plus dated aliases | predecessor/successor overlap rejection | identity |
| corporate-action restatement | vendor's later adjustment changes old snapshot | immutable raw/snapshot lineage | hash mismatch and revision report | ingestion |
| sector hindsight | current GICS assigned historically | dated sector intervals | point-in-time join tests | reference data |
| publication lag | fundamentals used before public | availability timestamp, not period end | late filing fixtures | data |
| MNAR data | missingness reveals membership/vendor state | missingness diagnostics and availability flags | source sensitivity | validation |
| universe selection | liquidity filters use future info | date-local filters with lagged inputs | boundary and perturbation tests | panel |
| omitted costs | paper alpha is untradeable | spread/impact/borrow scenarios | zero/high-cost sensitivity | backtest |
| multiple testing | winner selected from thousands | trial ledger, nulls, DSR/PBO/RC/SPA/FDR | injected-null campaign | governance |
| researcher freedom | rules changed after results | preregistered experiment definition | immutable definition hash | governance |
| best-seed reporting | lucky seed presented | report all seeds and intervals | incomplete-seed rejection | reporting |
| regime selection | favorable dates chosen afterward | frozen dates and regime definitions | manifest comparison | registry |
| ensemble leakage | alpha/model selected on same outer fold | nested forward selection | synthetic leakage fixture | ensemble |
| holdout compromise | reserve queried repeatedly | transaction-safe one-time ledger | concurrent second claim fails | database |

### 11.1 Experiment registry

**RECOMMENDED.** Before execution, insert an immutable `experiment_definition` containing hypothesis,
snapshot and factor hashes, grammar/fitness/target versions, horizon, dates, purge, embargo, nulls,
seeds, budgets, metrics, gates, model-selection rule, acceptance criteria, code commit, dirty-tree
state, and declared comparisons. Changes create a new version; they do not edit the old row. The run
stores the definition hash. An after-the-fact exploratory analysis is permitted but labeled
exploratory and cannot silently become confirmatory.

White's Reality Check, SPA-style tests, false-discovery procedures, deflated Sharpe, and PBO/CPCV
answer related but different questions. None rescues contaminated data. Apply them at the level of
the actual search family and selection process; computing a correction only on the final 20 winners
understates the number of opportunities tried. Preserve rejected, duplicate, crashed, and superseded
attempts so the denominator exists.

## 12. Data, database, testing, security, and repository design

### 12.1 Point-in-time data contract

**RECOMMENDED.** A security has a permanent internal ID. Tickers, exchange listings, company names,
sector classifications, and index membership are dated relationships with nonoverlapping validity
intervals. Enforce exclusion constraints or transaction checks so predecessor and successor cannot
both occupy one identity interval. Raw Tiingo payloads are immutable, content-addressed inputs;
normalized prices retain vendor adjustment metadata. Store raw volume and document whether adjusted
volume is derived. VIX and VIX3M carry source and calendar rules.

Delisting returns require an explicit policy: sourced delisting return when available; otherwise the
observation is marked missing in the primary result. Assumed-loss scenarios are sensitivity reports,
never silently substituted. Corporate actions must reconcile adjusted-price continuity and raw-price
events. Sector coverage, thin sectors, membership count, liquidity exclusions, and identifier changes
are reported by year.

Snapshot publication is build-then-commit: write a temporary sibling directory, fsync files as
appropriate, create a canonical manifest with schema/version/dates/fields/dtypes/source hashes, verify
all hashes, then atomically rename. A same-name destination is immutable. Loading verifies every
manifest entry before returning a panel. A release report compares another licensed source where
possible and blocks systematic price discrepancies above predeclared thresholds.

### 12.2 Threshold governance

A threshold key is at least `(metric, null_type, quantile, snapshot_hash, factor_hash,
grammar_version, fitness_version, implementation_version, horizon, segment, start, end)`. Exact match
is the default. A reuse policy, if scientifically justified, is a versioned record with allowed
differences and a stability analysis. The current 2026-08-09 threshold must not silently govern the
2026-08-15 snapshot. Quantile calibration reports sample count, order statistic, bootstrap interval,
seed-to-seed interval, and sensitivity to random-expression and shuffled-target nulls. Increase far
beyond 283 draws until the 95th-percentile interval is decision-useful.

### 12.3 Proposed schema

```text
experiment_definition 1 ── * research_campaign 1 ── * search_cycle
research_campaign     1 ── * research_event
research_campaign     1 ── * resource_sample
search_cycle          1 ── * search_generation 1 ── * candidate_attempt
candidate_attempt     1 ── * candidate_parent
candidate_attempt     1 ── * candidate_metric
candidate_attempt     1 ── * candidate_gate_result
candidate_attempt     * ── * behavioral_cluster
algorithm_variant     1 ── * research_campaign
```

`candidate_attempt` is append-only and includes expression/canonical hash, status, failure taxonomy,
seed, operator, parents, worker, start/end, cache key, resource estimate, and provenance. A cache hit
still creates an attempt pointing to the original evaluation. `candidate_metric` stores name, value,
unit, segment, estimator, orientation, sample count, and implementation version. Gate results store
status enum, measured value, threshold identity, explanation, and reached/completed timestamps.
Generation aggregates include best/median fitness, trials, unique expressions, cache hits, viable
count, diversity, skeleton diversity, family histogram, restart state, throughput, and checkpoint ID.

Use ordered migrations and a schema-version table. Campaign creation, cycle completion, candidate
result persistence, and validation result batches each use defined transaction boundaries. On error,
roll back and persist a separate failed/interrupted state; never leave a “completed” parent with
missing children. Holdout claim uses a row lock/unique constraint in one transaction. Seed the ledger
from historical exposure and mark the old reserve compromised.

### 12.4 Structured failures and observability

Candidate-local parse, domain, coverage, or numerical failures become structured rejections. Snapshot
corruption, persistence failure, provenance mismatch, factor-mode failure, and invariant violation
stop the operation. Every broad catch must either rethrow a classified fatal exception or attach a
candidate-local reason; no silent fallback. Logs are structured, redact secrets, and include campaign,
cycle, generation, attempt, and event IDs. Telemetry is rate-limited and aggregated so observation
does not materially perturb the search.

### 12.5 Test and CI lanes

- Fast hermetic unit/property/integration lane: operator algebra, causal perturbation, generation,
  fitness, gate state, checkpoint serialization, APIs, and pure database adapters.
- Required PostgreSQL lane: service database, migrations, transactions, locks, read-only role,
  holdout races, and telemetry. A skip is failure in this lane.
- Slow reference lane: real pinned panel, controls, null calibration, reference alphas, ensemble, and
  backtest. Scheduled or manually approved.
- Security/operations lane: dependency/secret/static scans, container linting, shell syntax, Compose
  validation, credential redaction, path boundaries, and least privilege.

Start coverage at 90% line/85% branch, but never substitute coverage for invariant tests. Add
deterministic benchmarks for panel load, candidate evaluation, throughput, RSS, crowding, ensemble,
validation, and backtest. Compare numerical outputs before accepting optimization; reject unexplained
wall-time or RSS regression greater than 10%.

### 12.6 Repository layout recommendation

**RECOMMENDED, incremental:** keep compatibility import shims while converging on
`src/dsl_alpha/{dsl,data,search,validation,ensemble,backtesting,library,dashboard,ops}`; put migrations
under `migrations/`, deployment templates under `deploy/`, and fixtures under `tests/fixtures/`.
Centralize `SearchConfig`, `RunIdentity`, `SnapshotIdentity`, `MetricValue`, and `GateResult`. Remove
dead/generated duplicate documentation only after reachability tests. Avoid a broad rewrite: move one
ownership boundary at a time behind characterization tests.

---

# Part IV — Read-only research dashboard

## 13. Scope and stack

**RECOMMENDED.** Version 1 is a private monitoring application. It cannot start, stop, resume,
validate, prune, reset, migrate, edit configuration, or claim a holdout. There are no mutation routes
and no Docker socket. Search remains correct and continues if the dashboard is stopped.

Use FastAPI, Uvicorn, Jinja2, HTMX, server-sent events, Pydantic response models, and Plotly or Apache
ECharts. A small local CSS layer avoids a Node build. Server-rendered tables and fragments suit this
workload; SSE provides one-way event delivery and reconnect semantics without WebSocket complexity.
All ordinary pages poll cached aggregates at conservative intervals. PostgreSQL access uses a
dedicated read-only role with statement timeout and connection limits.

## 14. Information architecture

### 14.1 Overview and Live Run

Overview presents campaign state, snapshot/factor/code/fitness/grammar/schema versions, dirty-tree
flag, active cycle/generation, completion, elapsed time, an ETA interval, trials, unique candidates,
cache hits, viable/HOF/validated/accepted counts, and warning banners. ETA is a distribution based on
recent generation durations and remaining configured work; convergence makes it conditional, so do
not show false precision.

Live Run charts best and median viable fitness, throughput, unique-trial/cache-hit rates, population
and skeleton diversity, viable count, family/operator/depth/complexity/turnover distributions, CPU,
RSS, worker state, estimated cost, restarts, patience counter, checkpoints, and redacted structured
events. A generation row is the refresh unit; individual candidate updates are sampled.

### 14.2 Alpha Explorer and detail

The server-paginated explorer contains hash, escaped expression, family, nodes/depth/lookback, search
fitness and semantics, raw training IC/ICIR, residual Sharpe, stability, turnover, coverage,
validation IC/ICIR, monotonicity status/value, permutation/sensitivity/walk-forward/attribution/
redundancy state, final verdict, gate, campaign/cycle/generation/seed, parents, and variation operator.
Filters cover every requested dimension; allowlisted sort fields prevent SQL injection.

Detail renders the parsed tree, genealogy, attempts, segment metrics, gate timeline, train-validation
comparison, IC/rolling-IC series, quantile returns, monotonicity diagnostics, turnover, coverage,
factor regression, nearest neighbors, window sensitivity, yearly/regime breakdown, and full
provenance. Holdout values are absent unless a legitimate claim already produced a stored report and
the user deliberately selects it. No page action can perform a claim.

### 14.3 Validation Funnel and diagnostic pages

The funnel is `library → coverage → IC → orientation → monotonicity → permutation → sensitivity →
walk-forward → attribution → redundancy → accepted`. For each gate show reached, pass, fail,
not-reached, insufficient-data, error, threshold/provenance, null distribution, and candidate metric
distribution. The supplied fixture must display 124 at entry, 123 weak-IC failures, one later
fold-stability failure, zero reaching monotonicity, and zero accepted. It must not imply 124
monotonicity failures.

Search-versus-validation diagnostics include search fitness versus validation ICIR, raw train ICIR
versus validation ICIR, residual Sharpe/stability/complexity/turnover versus validation decay, rank
agreement, family/operator survival, decay histogram, cutoff overlay, and random-null overlay. Every
plot includes `n`, estimator, interval, missingness, and a warning that correlation is not causal.

### 14.4 Compare, diversity, ensemble, system, and provenance

Campaign comparison normalizes configuration/algorithm/seed/hardware outcomes per 10,000 unique
trials, CPU-hour, wall hour, dollar, and peak RSS. Diversity shows behavioral cells, sampled
correlation heatmaps, effective rank, PCA spectrum, family/operator/lookback/turnover composition,
cluster representatives, crowding, duplicates, and lineage. Expensive matrices are materialized or
computed on request with bounds—not refreshed continuously.

Ensemble/Strategy shows equal-weight, ridge, and nonlinear challengers; folds, hyperparameters,
importance stability, prediction correlations, gross/net returns, costs, capacity, drawdowns, PBO,
CPCV, deflated Sharpe, attribution, and individual-alpha comparison. System shows CPU/RAM/swap/disk/
I/O, workers, PostgreSQL, snapshot/factors, checkpoint health, log/backup age, cost estimates, and
doctor state. Data/Provenance shows manifest hashes, coverage, sector/data-quality reports, factor and
threshold versions, commit/dirty state, grammar/fitness/migration versions, and holdout-ledger status.

## 15. API, telemetry, security, and tests

### 15.1 Read-only API contract

```text
GET /api/v1/health
GET /api/v1/summary
GET /api/v1/campaigns
GET /api/v1/campaigns/{campaign_id}
GET /api/v1/campaigns/{campaign_id}/cycles
GET /api/v1/campaigns/{campaign_id}/generations
GET /api/v1/campaigns/{campaign_id}/events
GET /api/v1/campaigns/{campaign_id}/resources
GET /api/v1/campaigns/{campaign_id}/validation-funnel
GET /api/v1/campaigns/{campaign_id}/diagnostics
GET /api/v1/alphas
GET /api/v1/alphas/{alpha_hash}
GET /api/v1/thresholds
GET /api/v1/snapshots
GET /api/v1/system
GET /api/v1/events/stream
```

No `POST`, `PUT`, `PATCH`, or `DELETE` route exists. Collection responses use `items`, `next_cursor`,
`limit`, and `total` only where a bounded count is cheap. Default/max limits are 50/500. Cursor values
are opaque signed encodings of an allowlisted sort tuple; ties use a stable ID. Filters are repeated
typed query parameters, never raw SQL. UTC timestamps use RFC 3339 with `Z`; hashes are lowercase hex;
metrics return decimal strings where round-trip precision matters plus unit and estimator metadata.

Null is not a gate state. A gate response is `{status, value, threshold_id, reason, evaluated_at}` and
status is one of `PASS`, `FAIL`, `NOT_REACHED`, `NOT_APPLICABLE`, `INSUFFICIENT_DATA`, `ERROR`.
Errors use `{error:{code,message,request_id,details}}`; details contain no SQL, paths, DSNs, or secrets.
Reject query strings above 8 KiB, unrecognized sort/filter keys, page limits above 500, and diagnostic
requests exceeding configured cells/dates.

SSE uses monotonically increasing database event IDs in the `id:` field, named event types, JSON data,
heartbeat comments, and `retry: 5000`. On `Last-Event-ID`, replay newer authorized events up to a
bound; if history expired, emit `resync_required` and let the client reload summary state. Events are
committed before publication, so reconnect cannot observe an uncommitted generation.

### 15.2 Telemetry producer

Persist `campaign_started`, `cycle_started/completed`, `generation_started/completed`, candidate-batch
submitted/completed, `checkpoint_written`, `restart_triggered`, memory/persistence warning,
validation started/completed, gate-batch completed, and campaign interrupted/failed/completed. Each
event has ID, campaign coordinates, UTC time, severity, schema version, safe structured payload, and
redaction status. Per-generation aggregates replace terminal redraws. Resource sampling defaults to
15 seconds and rolls up old detail. Writes are batched and separately bounded so telemetry failure is
visible but cannot corrupt candidate transactions.

### 15.3 Access and hardening

Bind Uvicorn to `127.0.0.1:8080`. Put the host on Tailscale and use private HTTPS/Serve for normal
access; retain `ssh -L 8080:127.0.0.1:8080 user@server`. Never expose PostgreSQL or the dashboard port
publicly. The container receives only a read-only DSN, no Tiingo token, migration credential, Docker
socket, or host filesystem. Use read-only root filesystem, writable tmpfs, non-root UID,
`no-new-privileges`, dropped capabilities, memory/CPU/PID limits, CSP, escaped templates, no database
HTML, allowlisted log IDs, credential redaction, connection pool bounds, and statement timeout.
Public login/HTTPS is **REJECTED** for v1 because it creates identity, session, CSRF, patching, and
internet-exposure obligations without benefit to the single-user system.

### 15.4 Dashboard acceptance suite

Unit-test queries and redaction; schema-test every response; test pagination, filters, numeric/null
semantics, gate states, SSE replay/order/gap, allowlists, and no mutation routes. PostgreSQL tests use
the read-only role and prove `INSERT/UPDATE/DELETE/DDL` fail. Browser tests cover overview, explorer,
detail, funnel, responsive layout, keyboard navigation, accessible labels/contrast, empty/no-active/
interrupted states, corrupt checkpoint, stale threshold, compromised holdout, and database-unavailable
degradation. Load tests use at least one million attempt rows and enforce p95 budgets for paginated
tables and summaries. The supplied 124-candidate fixture is mandatory. An integration test kills the
dashboard during a search and proves search state and throughput remain healthy.

---

# Part V — Ubuntu server and dashboard kit

## 16. Deployment model

**RECOMMENDED.** Official runs target Ubuntu 24.04 LTS, Python 3.12, x86_64 unless an ARM benchmark
passes, local NVMe, encrypted persistent storage, a dedicated non-root `dslalpha` account, and Docker
Engine/Compose. PostgreSQL resides only on the Compose network. Distinct volumes hold PostgreSQL,
raw cache, immutable snapshots, checkpoints, logs, benchmarks, and backups. Multi-server campaigns
run independent seeds and merge append-only results by identity; a distributed shared population is
not justified until single-host scaling is measured.

The following are proposed future files embedded for implementation review. They are not created by
this document-only task and depend on the future `dashboard` package, migration command, and unified
CLI. Placeholders are deliberately non-secret.

### 16.1 `Dockerfile` (proposed complete content)

```dockerfile
# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements-runtime.txt ./
RUN pip install --require-hashes -r requirements-runtime.txt
COPY . /src
RUN pip install --no-deps /src

FROM python:3.12-slim-bookworm AS runtime
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN groupadd --system --gid 10001 dslalpha \
 && useradd --system --uid 10001 --gid dslalpha --home /app --shell /usr/sbin/nologin dslalpha
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
RUN mkdir -p /data/raw /data/snapshots /data/checkpoints /data/logs /data/benchmarks \
 && chown -R dslalpha:dslalpha /app /data
USER 10001:10001
ENTRYPOINT ["python", "-m"]
CMD ["research", "doctor"]
```

### 16.2 `.dockerignore` (proposed complete content)

```text
.git
.venv
__pycache__
*.py[cod]
*.log
.env
.env.*
!.env.example
data
snapshots
checkpoints
logs
backups
.pytest_cache
.mypy_cache
.ruff_cache
```

### 16.3 `compose.yaml` (proposed complete content)

```yaml
name: dsl-alpha
services:
  postgres:
    image: postgres:16.4-bookworm
    restart: unless-stopped
    environment:
      POSTGRES_DB: ${POSTGRES_DB:-dsl_alpha}
      POSTGRES_USER: ${POSTGRES_ADMIN_USER:-dslalpha_owner}
      POSTGRES_PASSWORD_FILE: /run/secrets/postgres_admin_password
    secrets: [postgres_admin_password]
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./deploy/postgres-init.sql:/docker-entrypoint-initdb.d/10-init.sql:ro
    networks: [private]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $$POSTGRES_USER -d $$POSTGRES_DB"]
      interval: 10s
      timeout: 5s
      retries: 10
    security_opt: [no-new-privileges:true]

  research:
    build: .
    profiles: [research]
    init: true
    stop_grace_period: 2m
    env_file: [.env]
    environment:
      OPENBLAS_NUM_THREADS: "1"
      OMP_NUM_THREADS: "1"
      MKL_NUM_THREADS: "1"
      NUMEXPR_NUM_THREADS: "1"
    secrets: [tiingo_token, research_db_dsn]
    volumes:
      - raw_data:/data/raw
      - snapshots:/data/snapshots:ro
      - checkpoints:/data/checkpoints
      - logs:/data/logs
      - benchmarks:/data/benchmarks
    networks: [private]
    depends_on:
      postgres: {condition: service_healthy}
    security_opt: [no-new-privileges:true]
    cap_drop: [ALL]

  dashboard:
    build: .
    command: ["dashboard", "--host", "127.0.0.1", "--port", "8080"]
    restart: unless-stopped
    environment:
      DASHBOARD_DSN_FILE: /run/secrets/dashboard_db_dsn
    secrets: [dashboard_db_dsn]
    ports: ["127.0.0.1:8080:8080"]
    read_only: true
    tmpfs: [/tmp:size=64m,noexec,nosuid,nodev]
    networks: [private]
    depends_on:
      postgres: {condition: service_healthy}
    security_opt: [no-new-privileges:true]
    cap_drop: [ALL]
    pids_limit: 128
    mem_limit: 1g
    cpus: 1.0

networks:
  private:
    internal: true
volumes:
  postgres_data: {}
  raw_data: {}
  snapshots: {}
  checkpoints: {}
  logs: {}
  benchmarks: {}
secrets:
  postgres_admin_password: {file: ./secrets/postgres_admin_password}
  research_db_dsn: {file: ./secrets/research_db_dsn}
  dashboard_db_dsn: {file: ./secrets/dashboard_db_dsn}
  tiingo_token: {file: ./secrets/tiingo_token}
```

**DEFECT in the illustrative Compose interaction:** an internal-only Docker network cannot publish a
container port to the host on some configurations, and a process bound to container loopback is not
reachable through Docker's port forwarding. During implementation, use a second non-internal ingress
network and bind Uvicorn to the container interface while publishing exclusively to host
`127.0.0.1`. The invariant is host-private binding, not container-loopback. This explicit caveat must
be resolved and tested before copying the file into production.

### 16.4 Server `.env.example`

```dotenv
POSTGRES_DB=dsl_alpha
POSTGRES_ADMIN_USER=dslalpha_owner
DSL_ALPHA_SNAPSHOT=/data/snapshots/OFFICIAL_SNAPSHOT_NAME
DSL_ALPHA_CHECKPOINT_DIR=/data/checkpoints
DSL_ALPHA_LOG_DIR=/data/logs
DSL_ALPHA_WORKERS=28
DSL_ALPHA_SERVER_HOURLY_COST=0.00
```

Secrets are files under `secrets/`, mode `0600`, never values in `.env`, Compose output, checkpoints,
reports, or shell history.

### 16.5 PostgreSQL initialization and least privilege

```sql
-- deploy/postgres-init.sql; substitute generated passwords through an audited provisioning step.
REVOKE ALL ON DATABASE dsl_alpha FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
CREATE ROLE dslalpha_migrator NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
CREATE ROLE dslalpha_research NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
CREATE ROLE dslalpha_dashboard NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
GRANT CONNECT ON DATABASE dsl_alpha TO dslalpha_migrator, dslalpha_research, dslalpha_dashboard;
GRANT USAGE ON SCHEMA public TO dslalpha_research, dslalpha_dashboard;
ALTER DEFAULT PRIVILEGES FOR ROLE dslalpha_migrator IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO dslalpha_research;
ALTER DEFAULT PRIVILEGES FOR ROLE dslalpha_migrator IN SCHEMA public
  GRANT USAGE, SELECT ON SEQUENCES TO dslalpha_research;
ALTER DEFAULT PRIVILEGES FOR ROLE dslalpha_migrator IN SCHEMA public
  GRANT SELECT ON TABLES TO dslalpha_dashboard;
ALTER ROLE dslalpha_dashboard SET default_transaction_read_only = on;
ALTER ROLE dslalpha_dashboard SET statement_timeout = '5s';
ALTER ROLE dslalpha_dashboard SET idle_in_transaction_session_timeout = '10s';
ALTER ROLE dslalpha_dashboard CONNECTION LIMIT 10;
```

Create login roles separately with randomly generated secret-file passwords and membership in exactly
one group. Test privileges after every migration because default privileges do not retroactively
cover existing objects.

### 16.6 Shell scripts (proposed complete content)

`deploy/bootstrap-ubuntu.sh`:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
if [[ ${EUID} -ne 0 ]]; then echo "run as root" >&2; exit 2; fi
apt-get update
apt-get install -y ca-certificates curl git rsync ufw jq python3.12 python3.12-venv
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
printf '%s\n' "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
id dslalpha >/dev/null 2>&1 || useradd --create-home --shell /bin/bash dslalpha
usermod -aG docker dslalpha
ufw default deny incoming
ufw default allow outgoing
ufw allow OpenSSH
ufw --force enable
```

`deploy/run-search.sh`:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
umask 077
docker compose up -d postgres
docker compose --profile research run --rm --name dsl-alpha-search research \
  research search --config /app/config/official-search.toml "$@"
```

`deploy/run-dashboard.sh`:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
docker compose up -d postgres dashboard
docker compose ps
echo 'Use Tailscale private HTTPS or: ssh -L 8080:127.0.0.1:8080 user@server'
```

`deploy/verify-server.sh`:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
docker compose config --quiet
docker compose run --rm research research doctor
docker compose run --rm research python -m pytest -m 'not slow and not postgres'
docker compose exec -T postgres pg_isready
df -h /var/lib/docker
free -h
```

`deploy/backup.sh`:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
umask 077
stamp=$(date -u +%Y%m%dT%H%M%SZ)
dest="backups/${stamp}"
install -d -m 0700 "$dest"
docker compose exec -T postgres pg_dump -Fc -U "${POSTGRES_ADMIN_USER:-dslalpha_owner}" "${POSTGRES_DB:-dsl_alpha}" > "$dest/database.dump"
rsync -a --delete-delay data/reference/ "$dest/reference/"
rsync -a data/factors/ "$dest/factors/"
rsync -a data/snapshots/ "$dest/snapshots/"
rsync -a checkpoints/ "$dest/checkpoints/"
git rev-parse HEAD > "$dest/code-commit.txt"
find "$dest" -type f -print0 | sort -z | xargs -0 sha256sum > "$dest/SHA256SUMS"
echo "$dest"
```

`deploy/restore.sh` intentionally requires a fresh destination and explicit confirmation:

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
if [[ $# -ne 1 ]]; then echo "usage: $0 BACKUP_DIR" >&2; exit 2; fi
backup=$1
[[ -f "$backup/database.dump" && -f "$backup/SHA256SUMS" ]] || { echo "invalid backup" >&2; exit 2; }
(cd "$backup" && sha256sum -c SHA256SUMS)
read -r -p "Restore into an empty maintenance database? type RESTORE: " answer
[[ $answer == RESTORE ]] || exit 3
echo "Create a fresh database, run migrations, then use pg_restore --clean only against that verified maintenance target."
echo "Automatic destructive restore is deliberately not implemented."
exit 4
```

The refusal is a safety feature: a genuinely complete restore tool must resolve and validate the
exact database/container/volume target without broad variables before destructive action.

### 16.7 Native systemd fallback

```ini
# /etc/systemd/system/dsl-alpha-search@.service
[Unit]
Description=DSL Alpha research campaign %i
After=network-online.target postgresql.service
[Service]
Type=simple
User=dslalpha
Group=dslalpha
WorkingDirectory=/srv/dsl-alpha
EnvironmentFile=/etc/dsl-alpha/research.env
Environment=OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ExecStart=/srv/dsl-alpha/.venv/bin/python -m research search --config /etc/dsl-alpha/%i.toml
KillSignal=SIGTERM
TimeoutStopSec=120
Restart=no
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths=/srv/dsl-alpha/checkpoints /srv/dsl-alpha/logs
[Install]
WantedBy=multi-user.target
```

```ini
# /etc/systemd/system/dsl-alpha-dashboard.service
[Unit]
Description=DSL Alpha read-only dashboard
After=network-online.target postgresql.service
[Service]
User=dslalpha-dashboard
Group=dslalpha-dashboard
WorkingDirectory=/srv/dsl-alpha
EnvironmentFile=/etc/dsl-alpha/dashboard.env
ExecStart=/srv/dsl-alpha/.venv/bin/python -m dashboard --host 127.0.0.1 --port 8080
Restart=on-failure
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadOnlyPaths=/srv/dsl-alpha
[Install]
WantedBy=multi-user.target
```

Log rotation should use journald size/retention limits or a `/etc/logrotate.d/dsl-alpha` rule with
daily rotation, 14 files, compression, `copytruncate` only if the application cannot reopen logs, and
mode `0640`. A systemd timer runs backup daily and verify weekly; successful backup is not declared
until checksum verification and an automated restore drill to an isolated database pass.

## 17. Sizing, timing, and cost

Use measured quantities:

\[
T_g \approx T_{selection} + \frac{N_{new}t_c}{\eta(W)W} + T_{crowding}
      + T_{checkpoint} + T_{database}
\]

\[
RAM \approx C + W(1.8C) + RAM_{PostgreSQL}+RAM_{dashboard}+RAM_{OS}.
\]

Here `C` is measured in-memory context RSS, not Parquet bytes; `W` is workers; `eta` is measured
parallel efficiency; and `N_new` excludes cache hits. With documented `t_c≈1.3s`, 400 entirely new
candidates require 520 CPU-seconds. At 8 workers and ideal `eta=1`, evaluation is 65 seconds; at
`eta=.75`, 87 seconds, before selection/crowding/checkpoint/database. For 800 candidates at 28 workers
and `.75`, evaluation is about 50 seconds. These are estimates, not rental promises.

Using documented `C≈0.58 GiB`, 28 workers contribute roughly 29.2 GiB under the conservative 1.8
multiplier, plus context, PostgreSQL, dashboard, and OS; 64 GiB is plausible, while 128 GiB provides
headroom for forks, matrices, and validation. Measure proportional-set size because copy-on-write may
share read-only pages. Set BLAS threads to one so 28 processes do not each start a thread pool.

Profiles: smoke 4–8 vCPU/16 GiB; development 16 vCPU/32 GiB; serious search 32 vCPU/64–128 GiB local
NVMe; large 64 vCPU/≥128 GiB only after scaling tests. Population 3,000 is **REJECTED for now** until
crowding, shared panel memory, reproduction, and the 800–2,000 plateau are measured. At $1–$3/hour,
cost is `wall_hours × rate`; display uncertainty and storage/egress separately. Spot instances need
SIGTERM-aware atomic checkpoints, a two-minute interruption budget, and frequent off-host backup.

Benchmark x86_64 and ARM64 with the exact wheels and numerical tolerances. Rent for one hour first:
load snapshot, evaluate a fixed 10,000-candidate corpus, measure throughput/RSS/eta at W=1,2,4,8,...,
run validation sample, verify hashes, and calculate viable candidates per dollar. Choose workers at
the efficiency knee, not at advertised vCPU count.

## 18. Operations runbook

Provision and secure:

```bash
sudo bash deploy/bootstrap-ubuntu.sh
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up --ssh
sudo install -d -o dslalpha -g dslalpha -m 0750 /srv/dsl-alpha
sudo -u dslalpha git clone REPOSITORY_URL /srv/dsl-alpha
cd /srv/dsl-alpha
install -d -m 0700 secrets backups
cp .env.example .env
docker compose build --pull
docker compose up -d postgres
docker compose run --rm research research migrate
docker compose run --rm research research doctor
```

Transfer immutable inputs, then verify manifests:

```bash
rsync -a --partial --info=progress2 data/raw/ user@server:/srv/dsl-alpha/data/raw/
rsync -a --partial --info=progress2 data/snapshots/ user@server:/srv/dsl-alpha/data/snapshots/
rsync -a --partial --info=progress2 data/reference/ data/factors/ user@server:/srv/dsl-alpha/data/
ssh user@server 'cd /srv/dsl-alpha && docker compose run --rm research research doctor'
```

Start and observe:

```bash
./deploy/run-dashboard.sh
ssh -L 8080:127.0.0.1:8080 user@server
./deploy/run-search.sh --seed 0
docker compose logs -f --tail=200 research
docker stats
```

Interrupt with one `SIGTERM` and wait for the atomic checkpoint; do not use `kill -9` unless the
process is irrecoverable. Resume only after `research checkpoint verify` proves snapshot, config,
fitness, grammar, code compatibility, and cache completeness. Then run validation and pruning as
separate CLI actions; neither occurs between cycles automatically:

```bash
docker stop --time 120 dsl-alpha-search
docker compose --profile research run --rm research research checkpoint verify CHECKPOINT_ID
docker compose --profile research run --rm research research search --resume CHECKPOINT_ID
docker compose --profile research run --rm research library validate --campaign CAMPAIGN_ID
docker compose --profile research run --rm research library prune --campaign CAMPAIGN_ID
./deploy/backup.sh
```

For disaster recovery, provision a fresh server, install the same reviewed commit, verify backup
hashes, restore into a new database/volumes, run migrations only when the documented upgrade path
requires them, run doctor and integration tests, then switch. Never test restore over the sole copy.
Before destroying a rental, stop research gracefully, verify off-host PostgreSQL/snapshot/checkpoint
backups, record final cost and manifest, revoke ephemeral access keys, delete provider disks/snapshots
explicitly, and confirm billing resources are gone.

---

# Part VI — Ordered implementation roadmap

## 19. Work packages and gates

Every item begins with a failing test or frozen characterization, produces migration/backward-
compatibility notes, and can be reverted by disabling its version/variant rather than rewriting old
results. “Local” means fast/fixture work; “server” means real-panel or multi-seed compute.

1. **Freeze baseline.** Record commit, dirty state, environment, snapshot/factor hashes, DB schema,
   supplied-run fixture, numerical outputs, throughput, and RSS. Tests: characterization and manifest
   snapshot. Accept when a clean clone reproduces the fixture within declared tolerances. Rollback:
   none—this is evidence. Compute: local plus one server benchmark.
2. **Campaign vocabulary.** Add `research_campaign → search_cycle → search_generation`, map legacy
   `search_run` rows, and keep compatibility views. Test migrations both directions and CLI wording.
   Accept when one eight-cycle command has one campaign ID and unambiguous cycle IDs. Local.
3. **Structured telemetry.** Add event/resource/generation aggregates and redaction. Test transaction
   ordering, failure, and rate limits. Accept when terminal and database reconcile exactly and killing
   the consumer has no search effect. Rollback via feature flag. Local/server smoke.
4. **Correct reproduction.** Replace overlapping thresholds with an enum distribution whose
   probabilities validate and sum to one. Test boundary draws statistically and deterministically.
   Accept 0.50/0.30/0.15/0.05 rates within seeded tolerance. Legacy engine remains versioned. Local.
5. **Unify configuration.** One typed `SearchConfig` drives CLI/API/checkpoint/DB/docs. Test every
   invalid range and round trip. Accept no divergent defaults. Compatibility parser warns once. Local.
6. **Explicit gates.** Migrate results to status enum; preserve legacy null as `NOT_REACHED` only when
   sequence proves it. Test the 124-candidate funnel and default-boolean trap. Accept no unevaluated
   value renders as measured. Local/PostgreSQL.
7. **Threshold provenance.** Exact version key and fail-closed loader. Test 2026-08-09 versus
   2026-08-15 mismatch. Accept mismatch blocks validation with actionable error. Emergency override
   requires versioned policy, never a CLI boolean. Local/PostgreSQL.
8. **Objective/gate experiment.** Implement raw-first, dual-objective, and residual-first/matching-
   gate variants using the supplied corpus. Test evaluator identity and blinded selection. Accept a
   written result across ≥10 seeds; do not lower a gate. Server.
9. **Expand null calibration.** Random-expression and shuffled-target nulls, repeated seeds, quantile
   intervals, selection-process accounting. Accept stable decision interval under registered sample
   target. Rollback retains old threshold as historical, not active. Server.
10. **Productive grammar.** Typed production rules, feasibility by remaining depth, operator policy,
    and property tests. Accept zero avoidable type-invalid trees and documented generation frequency.
    Preserve old grammar version. Local/server distribution test.
11. **Fingerprints.** Hash canonical AST, evaluator semantics, data/factor identity, target, and code.
    Test collisions/cross-version cache refusal. Accept identical work deduplicates and incompatible
    work never does. Local.
12. **Optimize crowding.** Profile, introduce bounded neighbor/embedding or incremental archive, and
    characterize exact behavior. Accept numerical policy equivalence or versioned experimental policy
    with >20% wall/RSS gain and no >10% regression. Server.
13. **Random baseline.** Implement budget-identical typed random search and ledger. Accept deterministic
    100k-candidate runs and reporting per unique trial/CPU-hour/dollar. Local/server.
14. **Pareto selection.** Version objective directions, normalization, nondominated sort, and tie
    policy. Test synthetic fronts. Accept deterministic fronts and no hidden scalar dominance. Local.
15. **MAP-Elites.** Version behavioral descriptors/cells and archive insertion. Test boundary/tie/
    replacement. Accept improved coverage without worse fixed-budget survival uncertainty. Experiment,
    removable as an algorithm variant. Server.
16. **Islands.** Independent RNG streams, topological migration, deduplication, and checkpoint state.
    Test no-migration equivalence and deterministic resume. Accept diversity/yield improvement at equal
    budget. Server.
17. **Progressive fidelity.** Cheap-to-full stages with audited false negatives and equivalent-cost
    accounting. Test a bypass corpus. Accept throughput gain with predeclared false-negative ceiling.
    Server.
18. **Monotonicity redesign.** Add explicit states, bucket Spearman, adjacent consistency, spread/NW
    t, counts, bootstrap, yearly/regime reports, and tail-alpha classification. Test degenerate ties.
    Accept supplied candidates show `NOT_REACHED`, never failure. Local/server sample.
19. **Dashboard data layer.** Read-only repository, typed responses, bounded queries, cache, timeout.
    Test role enforcement and million-row performance. Accept zero write privilege/routes. Local/PG.
20. **Dashboard pages/API.** Implement all GET routes, SSE, pages, accessibility, and supplied fixture.
    Accept p95 budgets, browser suite, and no holdout action. Rollback stops service only. Local.
21. **Private access.** Tailscale Serve/SSH tunnel, loopback publication, firewall, CSP, redaction.
    Pen-test ports and path/query boundaries. Accept no public listener/DB and no secret in output.
22. **Container/operations.** Resolve Compose caveat, pin images/actions, scripts, systemd fallback,
    backups and restore drill. Accept clean Ubuntu bootstrap plus recovery. Server.
23. **Equal weight/ridge.** Nested forward common evaluator. Accept reproducible gross/net comparison
    against best alpha. Server.
24. **Gradient boosting.** Fold-local HGB/LightGBM challenger, constrained grid, stable importance.
    Accept only material predeclared net lift. Otherwise retain result as rejected experiment. Server.
25. **Bayesian tuning.** Small fixed search space, deterministic trial ledger, inner folds only. Accept
    better cost/quality than grid/random tuner across seeds. Server.
26. **RL/MCTS challengers.** Reproduce AlphaGen/RiskMiner-style ideas within common grammar/evaluator,
    label preprint-derived claims. Accept only fixed-budget Pareto-front performance. Server/GPU only
    if benchmark proves need.
27. **LLM proposals.** Offline proposal interface, no holdout context, parse/type/causal checks, every
    output charged. Accept novelty/yield per dollar over random; otherwise reject. Network/model access
    is a blocked prerequisite. Server.
28. **Multi-seed bake-off.** Ten seeds × 100k unique candidates per method, identical resources and
    full reporting. Accept complete uncertainty/cost table; expand only frontier methods. Server.
29. **Recalibrate gates.** Use winning frozen evaluator/snapshot/selection process and nulls. Accept
    exact provenance and confidence intervals. No holdout. Server.
30. **Build alpha pool.** Run official seeds, validate, prune after validation, freeze accepted pool.
    Accept full funnel, data-quality pass, diversity and provenance. Server.
31. **Tier 2 strategy comparison.** Common nested forward evaluation from equal weight through approved
    challengers; costs/capacity/PBO/CPCV/DSR/attribution. Accept preregistered reusable-validation rule.
    Server.
32. **Claim one new reserve once.** Transactionally claim an unexposed reserve, run the already frozen
    strategy once, store report, and forbid reuse. Accept ledger proves one claim and all conclusions
    report uncertainty. No rollback can make exposed data secret again.

## 20. Parameter calibration dictionary

| Parameter | Definition/unit | Current | Start | Valid experimental range | Runtime/memory/pressure/overfit effect | Calibration |
|---|---|---:|---:|---|---|---|
| population | individuals/generation | 400 loop | 800 | 400–2,000 | near-linear evaluation/RAM; more breadth, less drift; more trials | grid ×10 seeds |
| generations/cycle | maximum updates | 25 | 40 | 20–60 | linear worst-case; little RAM; more adaptation and reuse risk | budget-matched |
| cycles | restart units | 8 | 8 | 4–12 | linear potential cost; independent basins | survival/cost curve |
| independent seeds | full campaigns | ad hoc | 10 | ≥10 serious | linear; independent memory if parallel; exposes variance | CI width |
| max depth | AST edges/levels per grammar convention | 4 | 4 | 3–5 | superlinear space/cost; raises bloat/overfit | complexity frontier |
| tournament k | competitors/parent | 3 | 3 | 2,3,5 | negligible; larger raises pressure/convergence | diversity/yield |
| elite fraction | exact survivors/share | keep 30 | .02 | .01,.02,.05 | small; raises exploitation and stagnation | fixed-budget grid |
| crossover | exclusive offspring share | .60 branch | .50 | 0–.70 | operator dependent; recombination pressure/bloat | sum-one factorial |
| mutation | exclusive offspring share | nominal .45 | .30 | .15–.50 | operator dependent; local/global exploration | factorial |
| random immigrants | fresh typed share | sometimes 0 | .15 | .10,.15,.20 | full eval; restores diversity | coverage/survival |
| archive mutation | mutate QD/library member share | implicit | .05 | 0–.15 | full eval; exploitation/novel combination | ablation |
| patience | unimproved generations | 4 | 8 | 4–12 | higher worst-case runtime; reduces premature stop | seeded curves |
| horizon | forward trading days | 5 | 5 | registered 1,5,10 | longer purge/fewer independent labels; economic target change | separate experiments |
| blind-cycle fraction | fresh-cycle share | .75 | .75 | .5–1.0 | similar compute; higher exploration | concentration/survival |
| crowding reference | library neighbors | 50 | 50 | 0–200 | may be O(NK)/memory; reduces rediscovery | throughput/novelty |

Probabilities are unconditional, mutually exclusive, and sum exactly to one. Parameters without a
scientific optimum are starting points, never “best.” Population 3,000 remains blocked by scaling and
yield evidence.

---

# Part VII — Evidence review

## 21. What the peer-reviewed and primary research supports.

Strongly typed GP can enforce closure and domain constraints, which directly supports a productive
DSL grammar. NSGA-II supports explicit nondominated selection rather than an opaque weighted sum.
MAP-Elites supports preserving quality across behavioral niches; it does not guarantee financial
generalization. Lexicase selection can preserve specialists and diversity but needs case definitions
that do not leak validation. Random search is a mandatory baseline because it is competitive when
only a subset of hyperparameters matters and provides an honest measure of GP value.

The financial literature supports severe multiple-testing discipline: large factor searches produce
false discoveries; backtest selection inflates Sharpe; Reality Check/SPA-like tests, DSR, and PBO
address distinct aspects of selection. Post-publication factor decay argues for economic attribution,
realistic costs, and skepticism, not automatic rejection of known exposures. Machine-learning asset-
pricing evidence justifies a controlled nonlinear challenger, not skipping simple baselines.

## 22. What recent ArXiv systems claim.

**Preprint evidence.** AlphaGen reports RL-based formulaic alpha mining; RiskMiner reports risk-seeking
MCTS; deep symbolic regression reports neural-guided symbolic search; Alpha Jungle reports LLM-guided
MCTS. These are relevant designs for challenger engines. They do not establish transportability to
this panel, DSL, universe, costs, or validation regime. Implementation should reproduce concepts under
one evaluator and compute budget, label deviations, and publish negative results.

## 23. What Reddit and X practitioners repeatedly report.

**Anecdotal evidence only.** Practitioner discussions repeatedly warn that GP can generate impressive
in-sample curves, converge to correlated families, and consume large compute; walk-forward tests,
simple baselines, realistic costs, and many independent trials are common recommendations. Others
report that parameter sweeps and GA tools are easy to misuse by repeatedly looking at out-of-sample
results. X evidence located for this review was especially noisy and promotional; it changes no
recommendation. These reports help identify failure modes and experiments, not thresholds or expected
profit.

## 24. Why community reports and backtest screenshots are not proof.

A screenshot omits the trial denominator, discarded variants, data revisions, costs, code, execution
timing, and reserve history. Anonymous reports cannot establish independence or reproduce results.
Selection bias makes successful posts more visible. Therefore Reddit/X material cannot establish
statistical validity, profitability, or “best” parameters; only a registered, reproducible,
point-in-time, cost-aware comparison with untouched data can support a project decision.

## 25. Annotated bibliography

Accessed 2026-08-16 unless noted. “Changes recommendation” means the source materially determines a
design choice rather than merely providing context.

| Source | Authors / venue / type / date | Principal claim and limitation | DSL Alpha relevance / change? |
|---|---|---|---|
| [Strongly Typed Genetic Programming](https://doi.org/10.1162/evco.1995.3.2.199) | David J. Montana; *Evolutionary Computation*; peer-reviewed journal; 1995 | Types constrain GP construction; does not address finance or leakage. | Typed grammar and variation. **Yes.** |
| [NSGA-II](https://doi.org/10.1109/4235.996017) | Deb, Pratap, Agarwal, Meyarivan; *IEEE TEC*; peer-reviewed; 2002 | Fast elitist nondominated sorting and crowding; objectives still require sound definitions. | Pareto Fitness V3. **Yes.** |
| [MAP-Elites](https://arxiv.org/abs/1504.04909) | Mouret, Clune; arXiv preprint; 2015 | Illuminates high-performing behavioral niches; no financial evidence. | QD archive experiment. **Yes, experimental.** |
| [Lexicase selection](https://doi.org/10.1109/TEVC.2014.2362729) | Helmuth et al.; IEEE evolutionary computation; peer-reviewed; 2015 | Selection by shuffled cases can retain specialists; case design matters. | Fold/regime specialist experiment. **No immediate default.** |
| [Random Search](https://www.jmlr.org/papers/v13/bergstra12a.html) | Bergstra, Bengio; JMLR; peer-reviewed; 2012 | Random search is efficient when few dimensions matter; hyperparameter domain differs from expressions. | Mandatory compute baseline. **Yes.** |
| [Practical Bayesian Optimization](https://proceedings.neurips.cc/paper_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html) | Snoek, Larochelle, Adams; NeurIPS; peer-reviewed conference; 2012 | BO can allocate expensive hyperparameter trials; assumes a tractable search representation. | Small model-tuning space only. **Yes, scoped.** |
| [AlphaGen](https://doi.org/10.1145/3580305.3599831) / [code](https://github.com/RL-MLDM/alphagen/) | Yu et al.; KDD; peer-reviewed conference/artifact; 2023 | RL formula generation and alpha pool; replication/data transfer limits. | RL challenger. **Experimental.** |
| [RiskMiner](https://arxiv.org/abs/2402.07080) | Li et al.; arXiv preprint; 2024 | Risk-seeking MCTS for formula mining; preprint and domain-specific evaluation. | MCTS challenger. **Experimental.** |
| [Deep Symbolic Regression](https://arxiv.org/abs/1912.04871) | Petersen et al.; arXiv/ICLR work; 2019/2021 | Neural policy with risk-seeking objective generates symbolic equations; benchmark transfer uncertain. | Challenger architecture. **Experimental.** |
| [Alpha Jungle](https://arxiv.org/abs/2505.11122) | recent authors; arXiv preprint; 2025 | LLM-guided MCTS for alpha formulas; recent, possible benchmark and cost limitations. | Later proposal experiment. **No default.** |
| [Machine Learning in Asset Pricing](https://www.nber.org/papers/w25398) | Gu, Kelly, Xiu; NBER working paper / later journal; 2018 | Nonlinear ML can improve return prediction on broad characteristics; not this small evolved library. | Model ladder challenger. **Yes, guarded.** |
| [Backtest Overfitting/PBO](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253) | Bailey et al.; research paper; 2013 | CSCV estimates selection overfit probability; assumptions and finite samples matter. | Tier 2 diagnostics. **Yes.** |
| [Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) | Bailey & López de Prado; peer-reviewed derivation/paper; 2014 | Adjusts Sharpe for non-normality and selection; needs honest number of trials. | Preserve all attempts. **Yes.** |
| [Reality Check](https://doi.org/10.1111/1468-0262.00152) | Halbert White; *Econometrica*; peer-reviewed; 2000 | Tests superior predictive ability after data snooping; power/specification limitations. | Multiple-testing suite. **Yes.** |
| [Factor Zoo](https://www.nber.org/papers/w20592) | Harvey, Liu, Zhu; NBER / RFS; paper; 2014/2016 | Conventional t thresholds are too low under extensive factor search. | Stronger discovery accounting. **Yes.** |
| [FastAPI SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/) | FastAPI project; official docs; accessed 2026-08-16 | Native SSE patterns and reconnect support; not an architecture security proof. | One-way telemetry transport. **Yes.** |
| [HTMX SSE](https://htmx.org/extensions/sse/) | HTMX project; official docs; accessed 2026-08-16 | HTML can consume SSE with small client layer; browser operational limits apply. | No-SPA dashboard. **Yes.** |
| [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve) | Tailscale; official docs; accessed 2026-08-16 | Private tailnet service publishing/HTTPS; depends on Tailscale account and ACLs. | Preferred private access. **Yes.** |
| [Docker on Ubuntu](https://docs.docker.com/engine/install/ubuntu/) | Docker; official docs; accessed 2026-08-16 | Supported repository installation; commands evolve and need pinned review. | Bootstrap source. **Yes.** |
| [GA practitioner discussion](https://www.reddit.com/r/algotrading/comments/1p5iwkl/any_experience_with_genetic_algorithms/) | Reddit users; anecdotal discussion; accessed 2026-08-16 | Reports overfit/compute/convergence concerns; unverifiable and selection-biased. | Failure-mode checklist only. **No.** |
| [Walk-forward practitioner discussion](https://www.reddit.com/r/algotrading/comments/1g4sf2o/at_what_point_is_my_strategy_considered_to_be/) | Reddit users; anecdotal; accessed 2026-08-16 | Emphasizes OOS/walk-forward skepticism; no statistical authority. | Communication and test ideas. **No.** |
| [X walk-forward post](https://x.com/viviennaBTC/status/2037854988442235187) | X user; anecdotal social post; accessed 2026-08-16 | Practitioner opinion about walk-forward testing; identity/method/result unverified. | No recommendation change. **No.** |

---

# Part VIII — Verification and decision summary

## 26. Future full-project verification suite

These commands describe the intended future repository after implementing this blueprint. This
document-only task does **not** add mypy, coverage dependencies, dashboard code, migration commands,
deployment files, or PostgreSQL availability.

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy dsl data backtesting search validation ensemble library research dashboard
.venv/bin/python -m compileall -q dsl data backtesting search validation ensemble library research dashboard
.venv/bin/pip check
.venv/bin/pip-audit -r requirements-runtime.txt
.venv/bin/pytest -m "not slow and not postgres" --cov=dsl --cov=data --cov=backtesting \
  --cov=search --cov=validation --cov=ensemble --cov=library --cov=research \
  --cov=dashboard --cov-branch --cov-fail-under=90
DSL_ALPHA_TEST_DSN=postgresql:///dsl_alpha_test \
  .venv/bin/pytest -m postgres --no-skip-postgres
.venv/bin/pytest -m slow tests/test_reference_alphas.py
.venv/bin/pytest tests/test_integration.py tests/test_reachability.py
.venv/bin/pytest tests/dashboard --browser chromium
.venv/bin/python -m research doctor
docker compose config --quiet
bash -n deploy/*.sh
```

## 27. Document acceptance checklist

- The supplied case reconciles two cycles, 14 generations, 4,539 distinct trials, 124 persisted
  alphas, 123 weak-IC failures, one stability failure, and zero accepted.
- `None` monotonicity is consistently described as not reached, never failed.
- Current behavior, observations, verified defects, recommendations, experiments, rejected ideas, and
  blocked prerequisites are labeled.
- Dashboard v1 has GET routes only, no control action, and no holdout trigger.
- The existing historically exposed reserve remains compromised.
- Embedded secrets are placeholders; DSNs, Tiingo tokens, passwords, and hosts are absent.
- Application code, tests, configuration, data, database, and the existing `ensemble/model.py` change
  are outside this document-only task.

## 28. Final recommendation

Do not respond to zero accepted alphas by weakening validation or immediately increasing population
to 3,000. First repair the reproduction distribution, enforce threshold identity, represent gate
states honestly, and run the three-way objective-alignment experiment against a compute-matched random
baseline. Then build quality-diversity/Pareto challengers and let fixed-budget, multi-seed evidence
choose the generator. Build the read-only dashboard from structured database telemetry so it explains
the funnel without influencing it. Benchmark the official server before a large rental. Complexity—
GP, RL, MCTS, boosting, neural models, or LLM proposals—must earn its place by improving untouched,
cost-adjusted results with uncertainty and complete trial accounting.
