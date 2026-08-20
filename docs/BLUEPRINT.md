# DSL Alpha — Blueprint

**Authority.** This is the single design and execution document for the project. It
replaces `ALPHA_DISCOVERY_SERVER_AND_DASHBOARD_MASTER_BLUEPRINT.md`,
`AUDIT_REVIEW_AND_RENOVATION_PLAN.md`, `BLUEPRINT_REVIEW_AND_BUILD_PLAN.md`,
`CODE_REVIEW.md`, `COMPREHENSIVE_ENGINEERING_AND_QUANTITATIVE_CRITIQUE_2026-08-15.md`,
`FINAL_MASTER_BLUEPRINT_CANDIDATE.md` and `PRE_SERVER_REPOSITORY_REMEDIATION_AND_EXECUTION_PLAN.md`,
all of which were consolidated here on 2026-08-16 and deleted. Their reasoning is in Git
history; nothing in them was live that is not carried forward below.

Precedence is unchanged in shape:

```
docs/CONFORMANCE.md          the invariants and the §11 checklist — highest authority
approved code + measurements what the tree actually does, with evidence
docs/BLUEPRINT.md            this document: design decisions and the execution plan
docs/STATE.md                what has happened so far
```

`CONFORMANCE.md` stays separate and supreme deliberately. It is a stable contract that
changes rarely and gates every commit; this document is a plan that changes constantly.
Merging them would let a plan edit quietly relax an invariant, which is the failure the
precedence rule exists to prevent. Where code and conformance disagree, **the code is
wrong** unless conformance is changed first, deliberately, with evidence.

**Evidence labels**, used throughout and load-bearing:

| Label | Meaning |
|---|---|
| `CURRENT` | verified in the present tree |
| `OBSERVED` | a measurement, with the number attached |
| `DEFECT` | a demonstrated incorrect or misleading behaviour |
| `RECOMMENDED` | the preferred next design |
| `EXPERIMENT` | must win a controlled comparison before adoption |
| `REJECTED` | considered and declined, with the reason |
| `BLOCKED` | lacks a prerequisite, named |

A claim without a label is an opinion. `FIXED_AND_TESTED` requires both a production
caller and an adversarial test; `CONTROLLED_INVARIANT` requires an ongoing CI check.
Bias controls that currently pass stay in the threat model — passing is not a reason to
stop testing.

**Census.** 89 Python files, ~17,000 lines across `dsl`, `data`, `backtesting`, `search`,
`validation`, `ensemble`, `library`, `research`, `dashboard`, `deploy` and `benchmarks`.
`deploy` and `benchmarks` are release surfaces and get the same tests, typing and security
treatment as library code. Any coverage denominator that omits them is wrong.

**This document is a decision record, not a claim that everything in it is built.**
Section 23 is the execution plan and carries the current status of every work package;
section 24 preserves the operator specification and vendor audits from the original
blueprint.

## 1. Product, architecture, and caller graph

DSL Alpha is a single-user, point-in-time quantitative research system. It is not a brokerage,
public SaaS product, or live execution engine. Its useful output is evidence about whether a
formula or combined strategy survives a governed sequence of out-of-sample tests—not a large
table of attractive in-sample scores.

```text
dated reference membership/identity/sector data + vendor OHLCV/corporate actions
  -> immutable, hashed panel snapshot and factor identity
  -> causal derived features and strongly typed DSL
  -> productive random grammar / corrected GP proposal engines
  -> one common versioned evaluator and immutable candidate ledger
  -> PostgreSQL evidence library
  -> validation gate ledger -> redundancy pruning
  -> fold-local ensemble and Tier 2 strategy validation
  -> one transactional, previously unexposed reserve claim
  -> backtest/report

all stages -> structured telemetry -> private read-only dashboard
operations -> doctor, migrations, checkpoints, benchmark, backup/restore
```

`dsl` owns language semantics. `data` owns point-in-time inputs and snapshot identity.
`backtesting` owns returns, costs, risk and simulation. `search` proposes and scores candidates
on training data. `validation` owns statistical gates. `ensemble` owns fold-local combination.
`library` persists evidence. `research` composes the stages. `dashboard` reads bounded evidence
and telemetry. `deploy` and `benchmarks` are release surfaces and therefore require the same
tests, typing and security treatment as library code.

### Actual current reachability

`CURRENT`: search, validation, pruning, Tier 2 orchestration, migrations, doctor, telemetry,
and a small read-only FastAPI dashboard exist. Consequently, inherited statements that there
is no frontend, HTTP API, deployment kit, type checker, coverage gate, or migrations are
obsolete. The dashboard currently exposes only health, summary, alpha list/detail, validation
funnel, pace, an event stream, and `/`; the fuller dashboard remains proposed.

`PARTIALLY_FIXED`: dashboard code exists but is excluded from setuptools package discovery,
mypy, CI byte-compilation, coverage, and Bandit. Its dependencies are not installed by the
runtime Docker image and Compose has no dashboard service. Thus it is source-reachable locally
but not deployable from the claimed image.

`DEFECT`: the Dockerfile says its Python base is pinned by digest but uses the moving
`python:3.12-slim` tag. It tries `--require-hashes` against a file without hashes and then
silently retries without hash checking. Reproducible builds must use the reviewed lock and fail
closed.

`DEFECT`: Compose gives PostgreSQL a password through `POSTGRES_PASSWORD_FILE`, while the
research DSN contains neither password nor a documented password-file adapter. Host TCP auth is
therefore likely to reject the research container even though PostgreSQL is healthy. This must
be proved with a clean Compose integration test, not inferred from `pg_isready`.

## 2. Reconciliation of inherited findings

| Finding | Status | Current evidence and disposition |
|---|---|---|
| Label-horizon purge was fixed at five | `FIXED_AND_TESTED` | horizon is propagated through splits; retain seam property tests. |
| Snapshots mutable/non-atomic | `FIXED_AND_TESTED` | manifests, hashes, publish semantics and load verification exist; retain corruption/overwrite tests. |
| Holdout governed only by discipline | `CONTROLLED_INVARIANT` | migration and ledger claim exist; retain concurrent double-claim test and compromised-reserve rule. |
| No ordered migrations or provenance | `FIXED_AND_TESTED` | migrations 001–007 add run, holdout, verdict, failure, mandatory fitness version, monotonicity and timing evidence. |
| Candidate LIMIT before global order | `FIXED_AND_TESTED` | winner selection was corrected; keep exact-run orientation regression test. |
| Persistence failures silently continue | `PARTIALLY_FIXED` | failed/interrupted states exist, but broad orchestration fallbacks still permit offline behavior; official mode must fail closed. |
| Checkpoint does not restore cache | `FIXED_AND_TESTED` | generation checkpoint/cache compatibility exists; deterministic interruption remains a hard gate. |
| Factor fallback invisible | `FIXED_AND_TESTED` | factor mode defaults strict; benchmark currently fails to exercise that production contract. |
| Fitness/cycle seed provenance inaccurate | `FIXED_AND_TESTED` | version/seed/generation persistence exists. |
| Direct lookahead and warm-up leakage | `CONTROLLED_INVARIANT` | tests exist; never remove from threat model. |
| Forward-label overlap | `CONTROLLED_INVARIANT` | horizon purge exists; adversarial seam tests remain mandatory. |
| Ensemble preprocessing leakage | `CONTROLLED_INVARIANT` | fold-local fitting is the contract; keep fitted-state isolation tests. |
| Constraint handling absent | `CONTROLLED_INVARIANT` | current engine has constraint behavior; keep self-financing and infeasibility tests. |
| `validation_monotonicity=None` means failure | `OBSOLETE` | null meant the gate was not reached in the supplied run, not failure. Explicit gate states remain preferable. |
| Search/validation correlation is −0.288 | `UNVERIFIED` | source candidates were deleted and estimate was descriptive. It is now a preregistered hypothesis, never a premise for changing fitness. |
| No dashboard/API/deployment | `OBSOLETE` | source exists, but packaging/deployment are partial. |
| MAP-Elites should be primary | `OBSOLETE` | it is a two-descriptor, evidence-gated challenger after random versus corrected GP. |
| DSR is a proposal engine | `OBSOLETE` | DSR is a multiple-testing diagnostic, not a generator. |
| Random branch can disappear because probabilities sum above one | `FIXED_AND_TESTED` | corrected mutually exclusive reproduction is present; retain sum-to-one and reachability tests. |
| Benchmark runs at all | `FIXED_AND_TESTED` | it had never executed once: it constructed `ParallelEvaluator(context, fwd, …)` when the constructor takes a snapshot *path*, and passed a non-callable dict-returning evaluator where a list-returning callable was required. Now a module with `tests/test_benchmark_script.py` executing it. |
| Benchmark start-up is excluded from throughput | `FIXED_AND_TESTED` | each worker loads its own panel copy, so without a warm-up 64 workers pay it 64 times and wide pools looked worse the wider they got — inverting the comparison. Measured at `W=1`: efficiency 0.55 → 1.00. |
| Benchmark measures comparable server scaling | `PARTIALLY_FIXED` | budget now scales per worker so every row costs equal wall time, but rows score nested rather than identical corpora. A fixed-corpus mode is required alongside it (W1). Factor mode and aggregate RSS remain unmeasured. |
| Dashboard sort and pagination are bounded and correct | `NEW_FINDING` | allowlist includes columns from wrong aliases/not selected; float cursor cannot represent hashes/timestamps and lacks tie-break key. |
| Deployment tests reflect runtime paths | `FIXED_AND_TESTED` | the test asserted `data/snapshots` — a path **no code reads** — and passed for months while the container could not find a snapshot at all. It now derives its expectation from `data.paths.PANEL_DIR`, and was verified to fail against the old config. |
| Dashboard is read-only by database grant | `UNVERIFIED` | fake-connection SQL scanning is not a PostgreSQL privilege test. |
| Production module census is 82 | `OBSOLETE` | current inclusive census is 88. |

## 3. Data and reference system

`data.adjust` reconstructs adjustments; `ingest` and `tiingo` acquire raw history;
`symbols`, `universe`, and `sic_gics` reconstruct identity, membership and sectors; `derived`,
`indicators`, and `market` create reusable causal primitives; `panels`, `panels_io`, `paths`,
and `release` create and publish snapshots; `factors`, `thresholds`, and `crosscheck` bind
external evidence and quality policy.

`CURRENT`: immutable hash-verified snapshots and source provenance are foundational strengths.
`RECOMMENDED`: every official run pins a single manifest identifier, factor-file hash, dated
identity mapping, sector-history version, corporate-action reconstruction policy, threshold
record, code commit and dirty-tree state. “Latest” is permitted for exploration but resolved
and persisted before evaluation begins.

### Market-data correctness contract

- Membership is an interval, not a present-day boolean. A predecessor and successor symbol may
  not occupy the same issuer interval accidentally. Ticker reuse maps to security identity.
- Sectors are time varying. Unknown classifications remain explicit; thin-sector exclusion and
  annual coverage are reported. An unverified class cannot silently become “validated.”
- Prices derive from raw OHLCV, cash dividends and split factors. Vendor adjusted close is a
  cross-check, not primary truth. Raw and adjusted volume semantics are separately named.
- Delisting returns need explicit policy and provenance. Primary results may report “unknown” or
  exclude under a preregistered rule; assumed terminal losses belong in sensitivity analysis,
  never silently in the canonical result.
- Each panel date reports universe size, missingness, stale-price frequency, corporate-action
  discontinuities, sector coverage, extreme returns and cross-source discrepancies. Release
  thresholds are versioned and fail closed.
- All external responses have size, content-type and schema limits before parsing. Symbol/path
  components are allowlisted. DSNs and tokens are redacted in nested exceptions.

The `data-quality` discipline changes the recommendation materially: exceptions are records with
owner, severity, source, first/last observation, resolution and waiver expiry—not log lines.
Snapshot publication is blocked by systematic price discrepancies or unresolved identity
collisions. A repeatable cross-source report is preferable to ad hoc manual inspection.

## 4. DSL and productive grammar

The DSL’s reason to exist is to make the hypothesis space finite, causal, typed, canonical and
auditable. `dsl.types`, `expr`, `parser`, `registry`, `context`, `evaluate`, and `operators` own
syntax and semantics. `search.grammar` owns what is productive to propose; it must not redefine
operator mathematics.

Every operator specification must record mathematical definition, signature, causality,
lookback/warm-up, missingness, zero-division policy, numerical bounds, computational complexity,
economic interpretation, redundancy class, permitted window domain and generation prior.
Property tests perturb all future rows and assert bit-identical historical outputs. Constant,
all-missing, infinite and tiny-denominator inputs are adversarial fixtures.

### Operator policy

| Family | Recommendation | Reason and parameter domain |
|---|---|---|
| arithmetic, min/max | keep with protected division | expressive basis; reject identity and constant collapse. |
| sign, abs, log, sqrt, signed power, tanh | keep selectively | nonlinear shapes; protected domain, exponents small, avoid stacks with identical rank. |
| rolling mean/sum/std/min/max/delta/rank/slope | keep | primary temporal vocabulary; windows from a sparse economic grid such as 2, 3, 5, 10, 20, 45, 60, 120, 252 subject to warm-up. |
| product, argmin/argmax, covariance/residual | lower prior or seed-only where costly | numerically fragile/high variance; prove incremental yield. |
| cross-sectional rank/winsorize/z-score | keep, usually root-normalized once | useful robustness; reject redundant normalization stacks. |
| sector/group neutralization | controlled root contract | structural neutrality is safer than hoping a penalty induces it. |
| conditions/stateful branches | quarantine then measure | combinatorial growth and discontinuity; require coverage and regime tests. |
| duplicate technical indicators | reduce prior | RSI, stochastic, Williams, Bollinger and Donchian encode overlapping price location; behavioral archive should expose duplication. |
| unavailable microstructure/options/estimates/borrow data | `BLOCKED` | do not add operators until point-in-time licensed data and lag policy exist. |

Economic additions worth experiments are overnight versus intraday return, one-week reversal,
residual momentum, idiosyncratic/downside volatility, Amihud-like illiquidity, volume surprise,
price-volume divergence, gaps/ranges, beta/residual beta and regime conditioning. Fundamentals are
blocked until publication timestamps and revision/as-reported policy exist. None is promoted by
intuition alone: it needs generator reachability, occurrence measurement, validation yield and
incremental ensemble contribution.

Productive typed generation works top-down from a required root type and remaining node/lookback
budgets. It samples only productions that can terminate, reserves children’s minimum cost,
canonicalizes, rejects structural duplicates, and records every attempted hash including
rejections. Priors are training-time configuration, not silent global constants.

```text
generate(required_type, budget, rng):
    legal = productions_that_terminate(required_type, budget)
    production = weighted_sample(legal, versioned_priors, rng)
    reserve each child's minimum nodes/lookback
    children = generate(each required child type, allocated budget, rng)
    candidate = canonicalize(production(children))
    return candidate if static constraints pass else a recorded rejection
```

## 5. Proposal engines and algorithm decision

No algorithm is “best” before a fixed-budget, multi-seed comparison. The first mandatory bake-off
has only two engines: typed random search and corrected typed GP. They share snapshot, frozen
candidate grammar, evaluator, target, horizon, purge, budget accounting and persistence.

Corrected GP uses mutually exclusive probabilities: crossover 0.50, mutation 0.30, random
immigrant 0.15, archive/seed mutation 0.05. Elites are preservation, not a hidden fifth
offspring probability. Tournament selection controls exploitation; random immigrants provide an
unconditional exploration floor. Patience is a compute stop, never evidence that the global
search converged.

```text
for seed in preregistered_seeds:
    population = productive_random_population(N)
    for generation in range(G):
        scores = common_evaluator(unique_uncached(population))
        persist_attempts_metrics_parents_and_generation_atomically()
        update_elites_and_diversity()
        if stopping_contract_met: break
        next = retain_elites()
        while len(next) < N:
            u = rng.uniform()
            if u < .50: next += typed_crossover(tournament(), tournament())
            elif u < .80: next += typed_mutation(tournament())
            elif u < .95: next += productive_random()
            else: next += mutate(training_only_archive_sample())
        checkpoint_full_state_atomically()
```

`EXPERIMENT`: MAP-Elites remains a challenger with exactly two preregistered, training-only
descriptors, such as turnover bin and effective lookback/behavior bin. It must demonstrate archive
occupancy rather than many empty cells and beat equal-budget random/corrected GP on validated,
nonredundant yield and incremental ensemble contribution. Recent execution work reports localized
niche gains alongside degraded cells and heavy compute; that supports experimentation, not default
promotion. Islands can run on one machine, but migration adds degrees of freedom and is deferred
until ordinary corrected GP beats random search. NSGA-II is a later selection/objective variant.
RL/MCTS, deep symbolic regression and LLM-guided MCTS are challengers only after the common ledger
and baseline are trustworthy. LLM proposals are parsed, typed, causality-checked, deduplicated,
charged as trials and kept blind to reusable validation outcomes.

### Equal-budget protocol

Each method receives ten preregistered seeds and 100,000 unique candidate attempts per seed in
stage one. CPU-hours and memory are also capped, because “same candidate count” is unfair when an
engine spends arbitrarily more computation proposing. Report viable candidates per 10,000 unique
trials, CPU-hour, wall-hour and dollar; validation survival; bootstrap lower bound; family and
behavioral coverage; effective rank; library correlation; equal-weight/ridge lift; peak aggregate
RSS; and seed-to-seed dispersion. Only Pareto-front methods receive a larger campaign.

Seeds are deterministic initial states, not data samples. Ten seeds measure sensitivity to the
algorithm’s random trajectory. Choosing the best seed after seeing validation is another model
selection trial; aggregate results across all preregistered seeds.

## 6. Fitness Function V3 and objective alignment

Hard validity constraints are not score components: parse/type/causality failure, incompatible
horizon/purge, insufficient dates/coverage, constant output, non-finite contamination, excessive
nodes/lookback/resource cost, strict factor failure, structural duplicate and version mismatch are
explicit rejection states.

Candidate objectives should remain interpretable rather than be multiplied into an unstable
scalar: median block within-sector IC, bootstrap lower confidence bound, raw IC strength,
factor-residual strength, worst-block strength, sign consistency, regime dispersion, coverage,
turnover/cost/capacity, complexity, novelty and marginal ensemble contribution. Objectives that
are calculated later must be `NOT_REACHED`, not zero or a favorable default.

The prior −0.288 search-fitness/validation-ICIR correlation is expired evidence: its 124-row
source was deleted, it was not preregistered and family dependence invalidates an ordinary
independent-row interpretation. Before changing production fitness, freeze two corpora:

1. a typed-random corpus drawn once and evaluated identically under every contract;
2. a separate stratified corrected-GP corpus balanced by seed, family, depth and generation.

Evaluate raw-first, dual raw-plus-residual, and residual-first with matching residual validation.
Freeze snapshot, factor hash, grammar, horizon, splits, budget, metrics and decision rule. Use
family/seed-clustered bootstrap intervals for rank correlation, viable yield and validation decay.
Do not lower a gate to manufacture acceptance. A zero-result is valid evidence.

If scalar compatibility is necessary, normalize every component against a versioned empirical
null, bound influence, persist component values and bump `fitness_version`. Never call residual
Sharpe “ICIR.” Fitness magnitude and stability multipliers measure the same economic object.

## 7. Validation, monotonicity, and multiple testing

Validation is not pruning. Validation asks whether a candidate’s claimed signal survives
out-of-sample statistical and robustness gates. Pruning happens after eligibility and chooses a
less redundant subset. A valid alpha can be pruned because another valid alpha contains the same
information; a failed alpha must not become valid through pruning.

Every gate result uses `PASS`, `FAIL`, `NOT_REACHED`, `NOT_APPLICABLE`, `INSUFFICIENT_DATA`, or
`ERROR`, plus threshold provenance, metric, dates and implementation version. Defaults such as
`sign_agrees=True` never masquerade as measurements. Monotonicity reports Spearman bucket order,
adjacent-direction agreement, top-minus-bottom spread, Newey–West t-statistic, bucket counts,
coverage, bootstrap intervals, year and regime stability. It remains a diagnostic or experimental
Pareto objective, not primary search score; tail-only signals receive a distinct classification.

Threshold records exactly match snapshot, factors, grammar, fitness, horizon, segment, null,
implementation and calibration date. The supplied threshold calibrated on 2026-08-09 may not
silently govern 2026-08-15. Estimate quantile uncertainty with larger samples and repeated seeds.
Use both random-expression and shuffled/blocked-target nulls, explaining which resembles the real
selection process.

Permutation, perturbation, window sensitivity and walk-forward tests occur after cheap gates, but
not-reaching them is visible. Perturbations cover formula constants/windows, sampling dates,
universe composition, data/vendor noise and portfolio/cost assumptions. White’s Reality Check,
SPA-style comparisons, false-discovery controls, DSR and PBO/CPCV answer different questions.
Record every tried candidate and hyperparameter so these diagnostics use the real trial count.

## 8. Factor models, PCA, ensembles and Tier 2

Factor orthogonalization asks whether known systematic premia explain the signal. It should not
be confused with sector neutrality or diversification. Persist factor source, columns, date span,
hash, regression method, residual definition, coefficients, R-squared and failures. The
factor-investing review materially favors an interpretable ladder: oriented equal weight,
risk-normalized equal weight, ridge, elastic net, PCA-plus-ridge, Extra Trees/random forest,
histogram gradient boosting, LightGBM, then a small regularized neural model only if simpler
baselines are beaten repeatedly net of costs.

All imputation, scaling, feature selection, PCA and fitting occur inside each forward-only training
fold. Weight dates equally when the target is a daily cross section. Compare every ensemble with
the best individual alpha and equal weight. Report within-sector IC, gross/net returns, turnover,
capacity, factor attribution, stability, DSR and PBO/CPCV. Bayesian optimization is limited to a
small preregistered hyperparameter space and every query is a trial. Feature importance is not
causal explanation.

PCA is primarily a redundancy/effective-rank diagnostic. Components are fitted on training folds,
sign conventions are stabilized for reporting, missingness is handled fold-locally, and selection
of component count is charged as tuning. A nonlinear learner cannot rescue a weak accepted pool;
it increases overfitting surface.

Tier 2 validates the combined, constrained, net-of-cost strategy. Required invariants include
self-financing weights, timing close t data -> close t+1 entry -> next return, feasible leverage
and sector/position constraints, turnover and cost reconciliation, capacity sensitivity,
delisting policy and explicit infeasibility. The final reserve is claimed once only after strategy,
model and configuration freeze.

## 9. Persistence, failure semantics, checkpoints and telemetry

The durable hierarchy should be `research_campaign -> search_cycle -> search_generation ->
candidate_attempt`, with parent edges, metric rows, gate rows, behavioral clusters, events,
resource samples, algorithm variants and immutable experiment definitions. Preserve rejected,
duplicate, superseded and failed trials. A cycle is not a campaign.

Atomic transaction boundaries are one generation or one validation candidate/gate batch as
defined by the experiment contract. Corrupt data, database failure, factor-contract violation,
invariant violation and incompatible versions stop official work. Candidate-local numerical
failures reject that candidate with structured reason. Broad `except Exception` at process
boundaries must classify, redact, persist and re-raise in official mode. An explicitly named
nonpersistent diagnostic mode may degrade, but provenance records that fact.

Generation checkpoints use temporary write, fsync where relevant, atomic rename and a manifest of
snapshot/config/grammar/fitness/code versions. They restore RNG states, population, elites,
generation/cycle counters, parentage and the full fitness cache. Resume fails on incompatibility.
An interrupted seeded run must avoid rescoring cache hits and produce the same result as an
uninterrupted run.

Structured telemetry records campaign/cycle/generation/batch lifecycle, cache hits, unique trials,
throughput, diversity, restart reason, memory/CPU, checkpoint, validation gate progress and
failure. Per-generation aggregates are authoritative; terminal progress redraws are not data.

## 10. Dashboard current state and target

`CURRENT`: FastAPI, repository queries and JSONL/SSE telemetry exist. Routes are GET-only.
`RECOMMENDED`: version 1 remains private and read-only; it cannot start/stop/resume search, validate,
prune, migrate, edit configuration or claim holdout. FastAPI + Uvicorn + Jinja/HTMX + SSE and a
small chart library remain appropriate; React/Node is unnecessary.

`DEFECT`: sortable fields are interpolated as `s.<name>` although `complexity` and `alpha_hash`
belong to `alpha`, and OOS columns are not in the selected relation. Cursor input is float even for
hash/time columns and omits the alpha-hash tie-break, which can skip equal-valued rows. Replace it
with an explicit map from public sort key to SQL expression and opaque typed cursor containing
`(sort_value, alpha_hash)`.

`DEFECT`: `SET LOCAL` must run in a known transaction. Validate against a real PostgreSQL
read-only role with `default_transaction_read_only=on`, statement timeout and connection limits.
The current fake-connection SQL-string test is insufficient. Database-unavailable health should
be `degraded`, not generic OK; redacted error class should be observable.

Target pages are overview, live run, alpha explorer/detail, gate funnel, search-versus-validation,
campaign/algorithm comparison, diversity/library, ensemble/strategy, system/server and
data/provenance. Queries use server-side pagination, bounded aggregates, indexes, caching and
refresh limits. Correlation matrices are materialized or requested deliberately, never recomputed
on every refresh.

Target read-only API:

```text
GET /api/v1/health
GET /api/v1/summary
GET /api/v1/campaigns
GET /api/v1/campaigns/{id}/cycles
GET /api/v1/campaigns/{id}/generations
GET /api/v1/campaigns/{id}/events
GET /api/v1/campaigns/{id}/resources
GET /api/v1/campaigns/{id}/validation-funnel
GET /api/v1/campaigns/{id}/diagnostics
GET /api/v1/alphas
GET /api/v1/alphas/{hash}
GET /api/v1/thresholds
GET /api/v1/snapshots
GET /api/v1/system
GET /api/v1/events/stream
```

No mutation route or holdout-triggering route exists. Holdout metrics appear only from an already
stored legitimately claimed report and require an explicit report view.

## 11. Security and deployment

Preferred official access is Uvicorn bound to `127.0.0.1`, reached through a private Tailscale
network; SSH local forwarding is fallback. PostgreSQL has no published port. The dashboard has a
dedicated read-only DSN, no Tiingo token, no migration-owner credentials and no Docker socket.
Containers use non-root UID, read-only filesystem where practical, `no-new-privileges`, dropped
capabilities and resource limits. Templates escape expressions/logs; content security policy,
query timeouts, rate limits and credential-redaction tests are mandatory.

Official Hetzner documentation says powered-off cloud servers remain billable until deletion and
Primary IPv4 is separately billed. Therefore an empty idle server should be deleted, along with
the unattached Primary IPv4, rather than powered off. No snapshot is warranted when only
reproducible cloud-init ran. This document does not contact or mutate the server.

Ubuntu 24.04, Python 3.12, Docker Engine/Compose, local NVMe and a dedicated non-root user remain
the target. Use official Docker repositories, pin image digests, lock Python dependencies with
hashes, verify transferred manifests, and keep PostgreSQL/raw data/panels/checkpoints/logs/backups
on explicit volumes. Backups are tested by restoration, not existence.

### Performance model

\[
T_g = T_{selection} + \frac{N_{new}t_c}{\eta(W)W} + T_{crowding}
      + T_{checkpoint} + T_{database}
\]

\[
RAM_{projected}=C + W\,C\,1.8 + RAM_{PG}+RAM_{dashboard}+RAM_{OS}
\]

These are conservative planning equations, not predictions. `C` is measured in-memory context
RSS, not Parquet size; `N_new` excludes cache hits; `eta(W)` is measured. Current benchmark RSS
adds parent peak plus the heaviest single child and therefore is neither aggregate pool peak nor a
clean per-worker number. Fix measurement before sizing.

The current benchmark also scales corpus size with workers while claiming identical work. Create
two modes: fixed frozen corpus for scaling efficiency, and constant-duration capacity for hourly
yield. Measure initialization, panel loading, proposal/dedup, scoring, persistence and teardown
separately; exercise production factor mode; validate positive rate/budget/workers/horizon; and
record aggregate live RSS. Select worker count at the throughput-per-dollar knee with safe memory
headroom. Hetzner defines a dedicated vCPU as one physical CPU thread; SMT does not imply a
mechanical two-for-one speed rule.

`OBSERVED`: the benchmark now runs. On an 11-core laptop at `BUDGET_PER_WORKER=3`, `W=1`
reports efficiency 1.00 at 2.95 s/candidate and `W=2` reports 0.71 — the first output the
script has ever produced. The `W=2` efficiency is depressed by a six-candidate batch, which
is a measurement artefact of the smoke size rather than a scaling result, and is exactly why
the fixed-corpus mode in W1 is required before any row is used for sizing.

## 12. Parameter handbook

| Parameter | Definition/unit | Current | Starting experiment / valid range | Effects and calibration |
|---|---|---:|---|---|
| cycles | restart episodes/campaign | 8 | 8 / 1–20 | roughly linear runtime; more repeated selection risks; compare marginal unique/validated yield. |
| generations/cycle | evolutionary updates | 25 | 40 / 10–100 | runtime linear absent early stop; no direct RAM change; more exploitation; calibrate survival per CPU-hour. |
| population | candidates/generation | 400 | 800 / 200–2,000 initially | raises batch RAM and diversity; improves worker fill; grid 400/800/1,200/2,000. Do not use 3,000 before crowding/scaling proof. |
| horizon | trading days in label | 5 | 5 / strategy-defined 1–20 | changes purge, turnover and sample dependence; never tune against reserve. |
| seed | RNG initial state | 0 | ten fixed seeds / uint range | no expected RAM/runtime; exposes trajectory variance; aggregate all seeds. |
| max depth | expression-tree edges | 4 | 4 / 3–5 | larger increases proposal/eval cost and bloat; compare validated yield per complexity. |
| keep best | hall-of-fame size/cycle | 30 | replace/align with elite fraction | persistence/crowding cost; can amplify monoculture; calibrate nonredundant yield. |
| elite fraction | unchanged survivors | implementation config | .02 / .01–.05 | exploitation and stagnation; test .01/.02/.05. |
| tournament k | competitors/parent | implementation config | 3 / 2–5 | higher pressure/premature convergence; test 2/3/5 across seeds. |
| crossover | offspring probability | corrected contract | .50 / .35–.60 | proposal cost modest; recombines structure; track invalid/duplicate rate. |
| mutation | offspring probability | corrected contract | .30 / .20–.40 | exploration and local disruption; measure viable novelty. |
| immigrants | productive-random probability | corrected contract | .15 / .10–.20 | increases diversity; may reduce short-run best; measure family/behavior coverage. |
| archive mutation | seed/archive probability | corrected contract | .05 / 0–.10 | exploitation/library feedback risk; promote only with nonredundant lift. |
| patience | no-improvement generations | 4 | 8 / 4–15 | runtime increases; too low makes effective search tiny; use survival curves. |
| min diversity | early-stop threshold | .05 | empirical, 0–1 | metric-specific; bad scale invalidates it; calibrate against random corpus and recovery probability. |
| restart on convergence | fresh population | true | true | escapes local family; costs reinitialization; retain hall of fame but track feedback. |
| restart library fraction | seeded share | .10 | .10 / 0–.25 | increases reuse/crowding; compare blind discovery versus refinement. |
| random cycle fraction | fully blind cycles | .75 | .75 / .5–1 | reduces feedback; compare family coverage and validated yield. |
| train/validation fraction | temporal proportions | .60/.20 | contract values | affects effective sample and reserve; purged seams mandatory; freeze before campaigns. |
| factor orthogonal | residual objective flag | true | three-contract experiment | factor data raises load/compute; mismatch risk dominates; never silently fall back. |
| crowding prior | library reference count | 50 | 50 then calibrate / 0–500 | current pairwise work can dominate; optimize/index before large N. |
| processes | worker processes | auto/None | measured knee | RAM nearly linear, speed sublinear; benchmark 1/2/4/8 on 8-vCPU server before campaign. |
| checkpoint interval | generations | generation-level | 1 / 1–5 | I/O versus lost work; test SIGTERM resume and corruption. |
| validation ICIR cutoff | empirical quantile | versioned | exact-snapshot 95% null | acceptance/multiple testing; report quantile CI and null choice, never tune for count. |
| redundancy correlation | absolute correlation | calibrated policy | empirical grid | controls effective rank/alpha count; fit on reusable validation only. |

There are no universally best parameter values. Proposed values are starting points. Every table
row’s decision report includes throughput, aggregate RSS, valid/duplicate rates, diversity,
validation survival, seed variance and trial count.

## 13. Bias and threat model

| Threat | Control and required test |
|---|---|
| direct lookahead | namespace whitelist plus future-row perturbation for operators and derived features. |
| label overlap | horizon-derived purge at every split/CV boundary. |
| warm-up leakage | leading missing region, no backward fill, fold-local transformations. |
| validation reuse | experiment registry; validation is reusable model-selection data, never marketed as final holdout. |
| hyperparameter/algorithm leakage | all variants and seeds in trial ledger; fixed-budget preregistration. |
| LLM feedback leakage | proposals never receive validation/holdout outcomes. |
| survivorship/ticker reuse | dated membership and security identity; adversarial predecessor/successor fixtures. |
| delistings/corporate actions | explicit source/policy, sensitivity and reconstruction checks. |
| point-in-time sector/fundamentals | dated sectors; fundamentals blocked until publication lag/revisions exist. |
| missing-not-at-random | coverage by date/security/regime and sensitivity to exclusions. |
| universe selection | snapshot manifest and membership provenance. |
| omitted costs/borrow/capacity | Tier 2 net/capacity gates; unavailable borrow disclosed, not invented. |
| multiple testing/researcher degrees | complete attempt ledger, DSR/Reality Check/SPA/FDR/PBO diagnostics. |
| best-seed reporting | aggregate all preregistered seeds; no cherry-picked headline. |
| ensemble selection leakage | nested forward-only folds and fold-local preprocessing. |
| compromised holdout | immutable access ledger, transaction claim, new reserve. |
| dashboard leakage | no claim/control route and no unclaimed holdout query. |

## 14. Research evidence and limitations

### What peer-reviewed and primary research supports

- **Strongly Typed Genetic Programming**, David Montana, *Evolutionary Computation* (1995),
  peer-reviewed journal, accessed 2026-08-16: typed constraints reduce invalid program construction;
  it does not identify profitable finance grammars. It supports the typed productive grammar.
  [DOI](https://doi.org/10.1162/evco.1995.3.2.199)
- **NSGA-II**, Deb et al., *IEEE Transactions on Evolutionary Computation* (2002), peer-reviewed,
  accessed 2026-08-16: efficient nondominated sorting and diversity preservation; objectives can
  still overfit. It supports a later selection experiment, not immediate adoption.
  [DOI](https://doi.org/10.1109/4235.996017)
- **Quality Diversity: A New Frontier**, Pugh et al., *Frontiers in Robotics and AI* (2016),
  peer-reviewed, accessed 2026-08-16: QD searches for diverse high-quality solutions; descriptor
  choice is decisive and domain profitability is not established. Supports MAP-Elites challenger.
  [Article](https://doi.org/10.3389/frobt.2016.00040)
- **A Reality Check for Data Snooping**, Halbert White, *Econometrica* (2000), peer-reviewed,
  accessed 2026-08-16: accounts for searching many specifications under assumptions; dependence
  and candidate definition matter. Supports complete trial ledger.
  [DOI](https://doi.org/10.1111/1468-0262.00152)
- **…and the Cross-Section of Expected Returns**, Harvey, Liu and Zhu, NBER/Review of Financial
  Studies research, accessed 2026-08-16: factor discovery faces severe multiple testing; historical
  t-stat thresholds are too lenient. It supports fail-closed, trial-aware evidence.
  [NBER](https://www.nber.org/papers/w20592)
- **Deflated Sharpe Ratio**, Bailey and López de Prado, research paper, accessed 2026-08-16:
  adjusts Sharpe evidence for non-normality and selection; inputs depend on honest trial counts.
  It supports a diagnostic, not a generator or acceptance guarantee.
  [Paper](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- Official [PostgreSQL locking](https://www.postgresql.org/docs/17/explicit-locking.html),
  [transaction isolation](https://www.postgresql.org/docs/17/transaction-iso.html), and
  [application consistency](https://www.postgresql.org/docs/17/applevel-consistency.html)
  documentation (PostgreSQL Global Development Group, official manuals, accessed 2026-08-16)
  supports transactional holdout claims and atomic evidence. It does not replace concurrency tests.

### What recent ArXiv systems claim

- **MAP-Elites for Improving the Performance of…Execution Algorithms**, preprint (2026), accessed
  2026-08-16, reports niche-specific improvements with some degraded cells and high computation;
  task/domain differ from alpha discovery. It changes the recommendation from default to measured
  two-descriptor challenger. [arXiv](https://arxiv.org/abs/2601.22113)
- **RiskMiner**, Li et al., arXiv preprint (2024), claims risk-seeking MCTS for formulaic alpha
  mining; reproduction, data and selection details limit transfer. It justifies a later challenger,
  not replacing baselines. [arXiv](https://arxiv.org/abs/2402.07080)
- **AlphaEval**, arXiv preprint (2025), proposes multidimensional formula-alpha evaluation;
  non-peer-reviewed and benchmarks may not match this data/contract. It adds data/universe
  perturbation robustness to the test matrix. [arXiv](https://arxiv.org/abs/2508.13174)
- **MAP-Elites**, Mouret and Clune, arXiv/preprint lineage (2015), demonstrates an illumination
  algorithm; descriptor bins create their own researcher choices. It supports controlled archive
  experiments only. [arXiv](https://arxiv.org/abs/1504.04909)
- **AlphaGen**, Yu et al., KDD 2023 paper and official code, claims RL-based formula generation;
  data and reward choices may not transfer. It remains a later common-evaluator challenger.
  [Repository](https://github.com/RL-MLDM/alphagen/)

### What Reddit and X practitioners repeatedly report

Reddit discussions report GA premature convergence, sensitivity to fitness construction, high
duplicate rates, overfit backtests and cases where random search is competitive. These are
anecdotal, self-selected reports without verified datasets or trial ledgers; they motivate logging,
random baselines and robustness experiments only. Examples include
[GA versus random search](https://www.reddit.com/r/algotrading/comments/my2td3),
[practitioner GA experiences](https://www.reddit.com/r/algotrading/comments/1p5iwkl/any_experience_with_genetic_algorithms/), and
[overfitting discussion](https://www.reddit.com/r/algotrading/comments/1g4sf2o).
X searches were dominated by promotional, non-reproducible claims and produced no decision-quality
evidence; they change no recommendation.

### Why community reports and backtest screenshots are not proof

They rarely disclose the full trial count, abandoned variants, point-in-time universe, costs,
corporate actions, reserve reuse or executable code. A screenshot conditions on survival and can
be generated after unlimited iteration. It can suggest a failure mode; it cannot establish an
expected return, p-value, speedup or best parameter.

### Operations sources

Hetzner’s official [server FAQ](https://docs.hetzner.com/cloud/servers/faq/) defines dedicated-vCPU
semantics; its [server overview](https://docs.hetzner.com/cloud/servers/overview/) and
[billing FAQ](https://docs.hetzner.com/cloud/billing/faq/) explain separate Primary IPv4 charges
and billing until deletion; its [firewall guide](https://docs.hetzner.com/cloud/firewalls/getting-started/creating-a-firewall/)
and [firewall FAQ](https://docs.hetzner.com/cloud/firewalls/faq/) describe deny/allow behavior.
All are official documentation accessed 2026-08-16; prices and products can change, so record the
checkout quote. Docker’s official [Ubuntu installation](https://docs.docker.com/engine/install/ubuntu/),
[Compose plugin](https://docs.docker.com/compose/install/linux/) and
[rootless mode](https://docs.docker.com/engine/security/rootless/) documents support the deployment
steps, while noting rootless networking/storage limitations must be benchmarked.

## 15. Module-by-module coverage appendix

Every current Python file is explicitly covered below. “Keep” means preserve responsibility and
tests, not freeze implementation.

| Files | Why/callers | Disposition and required proof |
|---|---|---|
| `dsl/__init__.py`, `types.py`, `expr.py`, `parser.py`, `registry.py`, `context.py`, `evaluate.py`, `operators.py` | language/API used by all analytic layers | keep; causal/numerical/type/canonical property tests, registry reachability; split operator file only with characterization tests. |
| `data/__init__.py`, `paths.py` | package/path constants | keep; document empty init, boundary/symlink tests, no caller-built paths. |
| `data/adjust.py`, `ingest.py`, `tiingo.py` | raw acquisition/reconstruction | refactor exception taxonomy; schema/size/redaction, corporate-action and retry tests. |
| `data/symbols.py`, `universe.py`, `sic_gics.py` | point-in-time identity/membership/sectors | keep and strengthen interval/property/coverage reports. |
| `data/derived.py`, `indicators.py`, `market.py` | shared causal features | keep; future perturbation and duplicate-primitive checks. |
| `data/panels.py`, `panels_io.py`, `release.py` | build/publish/load immutable snapshots | keep; corrupt/hash/atomic overwrite/concurrent publication tests. |
| `data/factors.py`, `thresholds.py`, `crosscheck.py` | factor/provenance/quality evidence | refactor fail-closed policy; exact identity and persisted exception tests. |
| `backtesting/__init__.py`, `returns.py`, `costs.py`, `risk.py`, `metrics.py`, `engine.py` | timing, cost, risk, simulation | keep; equation references, self-financing, missing-row, infeasible-constraint and independent benchmark tests. |
| `search/__init__.py`, `identity.py`, `simplify.py`, `operators.py` | public search API/canonical structural policy | keep; avoid DSL semantic duplication; equivalence and reachability tests. |
| `search/grammar.py`, `generate.py`, `seeds.py` | productive proposals/catalogue | keep/refine; termination, prior, catalogue reachability and frequency measurement. |
| `search/random_search.py` | mandatory blind baseline | keep; frozen-corpus and unique-attempt accounting tests. |
| `search/fitness.py`, `calibration.py` | common evaluator/null | refactor after alignment experiment only; component/provenance/reference tests. |
| `search/evolve.py`, `parallel.py` | corrected GP/orchestration/workers | refactor large mixed module gradually; probability, deterministic resume, batch order, memory and process-failure tests. |
| `validation/__init__.py`, `gates.py`, `pipeline.py`, `ledger.py` | validation execution/evidence | keep; explicit statuses, exact threshold, transaction and reachability tests. |
| `validation/monotone.py`, `perturbation.py`, `sensitivity.py`, `resampling.py` | robustness/statistics | keep/refine; reference equations, degeneracy and clustered bootstrap tests. |
| `validation/attribution.py`, `attribution_report.py`, `reference.py` | factors/reference alphas | keep; factor identity, fold/date and expected-control tests. |
| `validation/redundancy.py`, `survivorship.py`, `report.py`, `strategy.py` | pruning, bias, reports, Tier 2 stats | keep; separation of validity/pruning, explicit delisting and complete trial counts. |
| `ensemble/__init__.py`, `features.py`, `cv.py`, `model.py` | fold-local combination/model ladder | keep/refactor with characterization; no preprocessing leakage, date weighting and simple-baseline tests. Preserve current user edits. |
| `library/__init__.py`, `__main__.py`, `migrate.py` | CLI/schema entry | keep; migration ordering/idempotence/clean-upgrade tests. |
| `library/store.py` | PostgreSQL evidence | refactor broad fallbacks and large ownership; transaction, ordering, redaction and failure-state tests. |
| `library/validate.py`, `prune.py`, `show.py`, `progress.py`, `reset.py` | CLI workflows/reporting | keep; gate-state rendering, validation/prune distinction, terminal/no-terminal and destructive confirmation tests. |
| `research/__init__.py`, `__main__.py`, `runner.py` | campaign CLI/composition | refactor runner’s mixed ownership and offline fallback; official fail-closed/reachability/integration tests. |
| `research/doctor.py`, `registry.py`, `strategy.py` | preflight/experiments/Tier 2 orchestration | keep; ready/degraded/unsafe, immutability and end-to-end tests. |
| `research/logging_setup.py`, `telemetry.py`, `timing.py` | observability | keep; redaction, atomic append/event order, sink-failure and timing tests. |
| `dashboard/__init__.py`, `api.py`, `app.py`, `repository.py` | private read-only monitor | partially implemented; package/install/CI, SQL map/cursor, real-role, SSE, degraded-health and browser tests. |
| `deploy/benchmark.py` | paid-hardware measurement | block use until fixed-corpus/factor/aggregate-RSS/input tests; import as production utility. |
| `benchmarks/__init__.py`, `benchmark_pipeline.py` | deterministic local performance checks | keep; separate regression benchmark from server capacity benchmark and enforce numerical equivalence. |

The table contains all 88 files through grouped explicit names. Shell, Compose, Docker, SQL,
workflows and dependency files are reviewed as release artifacts even though they are outside the
Python count.

## 16. Quantitative verification specification

The following is the minimum independent equation/reference audit. Passing current unit tests is
necessary but not sufficient, because a faithful implementation of the wrong statistic remains
wrong.

### Returns, timing, and cross-sectional IC

For close-to-close horizon `h`, the label at signal date `t` must name its trading convention
unambiguously. Under the conformance timing contract, information through close `t` forms a signal,
entry occurs at close `t+1`, and the next tradable return begins there. Tests construct a price
path with a single nonzero jump at each boundary so an off-by-one cannot hide inside random data.
Every split purges enough observations that no label used in the earlier segment contains prices
from the later segment.

For date `t` and sector `g`, compute a rank or Pearson IC only among valid security pairs in that
group. Aggregate sector ICs with the documented weighting rule—normally number of valid pairs—then
form the daily series. Persist count of sectors, securities and excluded groups on each date. The
IC mean, standard deviation and ICIR must state annualization, minimum-date policy and whether
autocorrelation correction is applied. A whole-universe diagnostic may coexist, but no primary
gate reads it.

Adversarial fixtures include two sectors with opposing effects, a sector with one valid name,
ties, all-NaN dates, changing sector membership and an alpha transformed by any within-sector
monotone function. The primary rank-IC result should respect within-group order and never fabricate
zero from an all-missing reduction.

### Residual objective and factor attribution

Define the candidate portfolio return `r_t` from the normalized signal and the timing contract.
On training data only, fit

\[
r_t = \alpha + \beta' f_t + \epsilon_t.
\]

The residual objective must specify whether coefficients are full-training, expanding or rolling;
whether the intercept is included; missing factor-date intersection; and whether residual Sharpe
uses heteroskedastic/autocorrelation adjustment. A full-training regression is acceptable for
training search but the matching validation statistic cannot fit using future validation rows.
Tests use synthetic factors with known beta and idiosyncratic component, exact factor clones,
missing dates, rank-deficient factors and scale/sign transformations.

Raw IC and residual Sharpe are different objects. A dual-objective design does not pretend they
share units; it retains both and selects by Pareto dominance or training-null percentiles. Factor
attribution is not proof of causal independence, and low R-squared is not automatically desirable
if it results from noise.

### Newey–West and inference

Newey–West standard errors require an explicit lag rule. Test against a trusted reference on
constant, IID, AR(1), short and missing series. Reject insufficient samples rather than reporting
infinite t-statistics. Do not choose lag after seeing significance. Bootstrap resampling uses
contiguous blocks long enough to preserve relevant dependence and clusters related expressions by
family/seed where candidates are the observational units.

DSR consumes the observed Sharpe, sample length, skewness, kurtosis and an estimate of effective
independent trials. The raw number of generated expressions and effective count after extreme
correlation bracket uncertainty; neither should be silently substituted. Report sensitivity.
PBO/CPCV partitions time into ordered groups and enumerates admissible train/test combinations.
Purging and embargo apply at every boundary. Selection occurs only on each training combination;
test ranks then estimate overfitting. Boundary fixtures label every row’s role and assert no
candidate or preprocessing decision crosses the seam.

White/SPA-style procedures compare a fixed candidate set against a benchmark under dependence.
They cannot retroactively correct undocumented discarded experiments. False-discovery procedures
require a defined family of hypotheses; changing the family after outcomes defeats the guarantee.

### Monotonicity and quantile portfolios

Quantile assignment happens independently by date and sector after applying the training-fixed
orientation. Ties and small groups can create degenerate buckets; these yield
`DEGENERATE_BUCKETS`/`INSUFFICIENT_DATA`, not pass. Report mean return per bucket, adjacent
direction signs, Spearman correlation of bucket number with return, top-minus-bottom spread,
Newey–West t-stat and bootstrap interval. Equal-name and equal-date weighting are separate choices
and must be stated. Tail alpha—predictive only in extremes—may pass a separately preregistered tail
contract without being labeled monotonic.

### Backtest accounting and constraints

For pre-trade weights `w^-_t`, target `w_t`, prices and costs, turnover is defined once (including
whether half-turnover convention is used). Transaction costs apply to the exact traded notional.
Post-return drift produces the next pre-trade weights; rebalancing from yesterday’s target instead
of drifted holdings is wrong. Cash, leverage and short proceeds are explicit so the accounting
identity reconciles each day.

Tests cover one asset, symmetric long/short, no trade, full reversal, stock disappearance,
corporate-action price jump, infeasible sector cap, NaN price, zero liquidity and a manually
calculated multi-day path. Capacity is a sensitivity curve over participation/impact assumptions,
not one precise dollar. Borrow cost/availability remains disclosed as missing when no point-in-time
source exists.

### Independent controls and reference signals

Reference alphas are not success targets for mining. They are system controls: momentum should
show its expected orientation over a suitable historical regime, a future-return leak should be
caught structurally, random noise should calibrate near its null, sign inversion should invert
training orientation, sector labels should neutralize the constructed sector effect, and a known
factor clone should be removed by factor attribution. Pin the snapshot and expected tolerance;
never edit the expectation merely because a data refresh changes it without investigation.

## 17. Database and schema target

The existing schema remains the migration base. New entities are additive and versioned:

| Entity | Minimum immutable identity and purpose |
|---|---|
| `experiment_definition` | content hash of hypothesis, inputs, algorithms, seeds, budgets, metrics, gates and decision rule. |
| `algorithm_variant` | engine/version/parameters and code artifact; distinguishes random, corrected GP and challengers. |
| `research_campaign` | one user-visible experiment execution and its status/provenance. |
| `search_cycle` | restart episode, actual seed/start/end/stop reason. |
| `search_generation` | generation number, population, unique/cache counts, diversity, time and atomic status. |
| `candidate_attempt` | every proposed canonical/raw expression, outcome, reason and resource cost. |
| `candidate_parent` | ordered parent edges and variation operator. |
| `candidate_metric` | semantic name/version/segment/value/status; avoid ever-widening nullable tables. |
| `candidate_gate_result` | gate order/status/threshold record/error and reached time. |
| `behavioral_cluster` | fingerprint/descriptor version, archive cell or redundancy cluster. |
| `research_event` | monotonic event ID, kind, campaign context, redacted payload. |
| `resource_sample` | host/run/process CPU/RSS/I/O sample and collection semantics. |

Use database constraints for status domains, nonnegative counts, unique generation identity,
parent referential integrity and mandatory provenance. Application validation improves errors but
does not replace constraints. JSON is reserved for versioned, validated sparse payloads—not for
fields needed in joins or gates. Metrics remain immutable; corrections create superseding records
with reason.

The one-use holdout claim locks or atomically updates the relevant reserve row inside the same
transaction that creates its access record. Concurrent callers must yield exactly one success.
Seeding from historically exposed evaluation records marks a reserve compromised. Database roles
are separated into migration owner, research writer and dashboard reader; ownership is not granted
to runtime roles. Backups include migration version and are restored in CI/drills.

Candidate lookup uses a global order over the exact metric/run semantics before limit. Ties have a
stable alpha hash key. Orientation comes from the same winning training evaluation, never a
different row found by a second query. Indexes follow measured queries: campaign/generation,
candidate hash, metric semantic/version/segment, gate/verdict, event ID/time and threshold identity.
`EXPLAIN (ANALYZE, BUFFERS)` on production-shaped fixtures—not speculative indexes—governs changes.

## 18. Error, reliability, and security taxonomy

Define a small typed hierarchy:

- `CandidateRejected`: expected local invalidity with public structured reason;
- `InsufficientEvidence`: a gate cannot evaluate and records an explicit status;
- `DataIntegrityError`: snapshot/hash/schema/identity corruption, always fatal;
- `ConfigurationError`: invalid or incompatible experiment, fatal before work;
- `FactorContractError`: strict-factor absence/alignment failure, fatal in factor mode;
- `PersistenceError`: transaction/permission/schema failure, fatal in official mode;
- `CheckpointError`: corrupt/incompatible resume state, fatal without overwrite;
- `ExternalServiceError`: bounded/redacted vendor/network failure with explicit retry policy;
- `InvariantViolation`: programmer/contract error, fatal and prominent.

Only candidate-local failures are converted to rejection and loop continuation. Process pool
workers return typed envelopes; a crashed worker or lost pool is not a bad candidate. Retries are
bounded, idempotent and jittered only for classified transient operations. An official campaign
cannot switch to offline/nonpersistent behavior. Diagnostic mode is a separate CLI flag and is
watermarked in every report.

Redaction is recursive across exception causes, reprs, URLs, DSNs, environment mappings,
checkpoints and JSON. Tests inject recognizable fake secrets into every boundary and assert absence
from stdout/stderr, logging capture, database error text, event stream and files. Avoid logging
entire HTTP responses or environments. `.dockerignore`/`.gitignore` cover secret, SSH and provider
credential patterns, but ignore files are not security boundaries; build-context and history scans
are required.

## 19. Dashboard contract details

All API timestamps are UTC RFC 3339; identifiers are opaque strings; numeric metrics are JSON
numbers only when finite, otherwise status plus null; pagination default/max are documented;
errors follow a stable `{code, message, request_id, details}` schema with redacted details. Sort and
filter names map to predeclared query objects. Maximum date ranges and page sizes are enforced.

SSE events carry monotonic persisted ID, event name and compact JSON. `Last-Event-ID` resumes after
the last delivered record, bounded retention produces an explicit reset event, and heartbeat
comments keep intermediaries alive. A slow client cannot create unbounded memory or hold a
database transaction. The dashboard polls aggregate tables and tails safe event records; it never
parses arbitrary paths or follows symlinks. Log views accept only a validated campaign identifier
mapped by the server.

The supplied-run regression fixture contains 124 candidates: 123 fail weak OOS IC, one reaches and
fails fold stability, none reaches monotonicity, zero accepted. The funnel displays reached/passed/
failed/not-reached/error at each stage so `None` is not interpreted as failure. Search-versus-
validation plots show sample size, confidence interval and noncausal warning.

Operational tests include million-row pagination performance, equal-sort ties, canceled queries,
database restart, corrupt event line, event rotation, empty library, no active campaign,
interrupted campaign, stale threshold, compromised holdout and corrupt checkpoint. Stopping the
dashboard must leave the writer unaffected. Resource/query budgets are tested under concurrent
refresh, not assumed.

## 20. Decision records for rejected shortcuts

- `REJECTED`: increase population to 3,000 immediately. Without scaling, crowding and objective
  evidence it can multiply correlated trials and RAM without increasing useful discovery.
- `REJECTED`: weaken IC threshold until something passes. This converts validation into a quota.
- `REJECTED`: choose the best random seed. Seeds measure algorithm variability; cherry-picking is
  another trial.
- `REJECTED`: let an LLM inspect validation failures and iteratively rewrite formulas. This leaks
  reusable validation into the proposal policy and creates uncounted researcher degrees.
- `REJECTED`: deploy a public login/dashboard. A localhost private monitor plus Tailscale/SSH has a
  much smaller attack/operations surface for the single-user product.
- `REJECTED`: place Docker socket in dashboard container. Read-only HTTP does not make host-level
  Docker control safe.
- `REJECTED`: treat powered-off cloud instance as cost-free. Provider documentation contradicts it.
- `REJECTED`: use Parquet size as worker RAM. Decompressed pandas arrays, intermediate matrices and
  copy-on-write/spawn behavior determine RSS.
- `REJECTED`: call DSR, PCA or Bayesian optimization an alpha proposal engine. DSR is inference,
  PCA is transformation/diagnostic, and Bayesian optimization tunes a bounded parameter space.
- `REJECTED`: infer profitability from Reddit/X or screenshots. They are hypothesis sources only.

## 21. Review and change-control protocol

Each `FIXED_AND_TESTED` claim must point to a production caller and an adversarial test;
each `CONTROLLED_INVARIANT` to an ongoing CI check; each `DEFECT` to a reproduction; each
`EXPERIMENT` to a preregistered decision rule. Disagreement is resolved by evidence and
conformance — never by silently editing a label.

Any change to measurement semantics increments a version and invalidates the thresholds
and checkpoints whose compatibility key includes it. Counts, routes, schema and
verification commands in this document are regenerated from the code after each work
block; a stale count here is a defect, not a cosmetic issue.

## 22. Full verification

The complete check. Anything short of this is a partial result and must say so — in
particular, a coverage percentage with the PostgreSQL lane skipped is not a release
number.

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy dsl data backtesting search validation ensemble library research dashboard deploy benchmarks
.venv/bin/python -m compileall -q dsl data backtesting search validation ensemble library research dashboard deploy benchmarks
.venv/bin/pip check
.venv/bin/pip-audit -r requirements-lock.txt
.venv/bin/pytest -m "not slow and not postgres" --cov=dsl --cov=data --cov=backtesting \
  --cov=search --cov=validation --cov=ensemble --cov=library --cov=research \
  --cov=dashboard --cov=deploy --cov=benchmarks --cov-branch --cov-fail-under=81
DSL_ALPHA_TEST_DSN=postgresql:///dsl_alpha_test .venv/bin/pytest -m postgres --no-skip-postgres
.venv/bin/pytest -m slow tests/test_reference_alphas.py
.venv/bin/pytest tests/test_integration.py tests/test_reachability.py
.venv/bin/python -m research doctor
docker compose config
```

---

## 23. The execution plan

Everything above is design. This part is the ordered work, its gates, and the current
status of each package. It absorbs the pre-server remediation plan.

**Status of the whole list, 2026-08-16.** Fourteen work packages were selected for
execution. Some cannot be executed yet, and the reason is data rather than effort: W11
(MAP-Elites) is by definition a challenger to a bake-off that has not run, W13 (Tier 2
ladder) needs an accepted pool that does not exist, and W14 (governed reserve) is a
one-way door that must be last. Those carry a `BLOCKED` label naming the exact evidence
they wait on, and a preregistered contract ready to execute the moment it exists. Every
package not so labelled is executable now.

**Three blockers were verified against the tree before planning, and all three are real.**
They are recorded here because each would have stopped a paid campaign on its first
command:

`DEFECT`: **the Compose stack cannot authenticate.** PostgreSQL takes its password from
`POSTGRES_PASSWORD_FILE`, `DSL_ALPHA_DSN` carries none, and `library/store.py` has no
password-file adapter. `pg_isready` reports healthy while the research container is
rejected, so the health check actively conceals the fault.

`DEFECT`: **the Dockerfile contradicts its own comment.** It reads "Pinned by digest
rather than tag" directly above `FROM python:3.12-slim`, a moving tag. The base layer of
a system whose results are supposed to be reproducible is not pinned.

`DEFECT`: **the hash check is decorative.** `pip install --require-hashes -r
requirements-runtime.txt` runs against a file containing **zero** hashes and is followed by
`|| pip install -r requirements-runtime.txt`, which catches the resulting failure. It has
never verified anything and cannot.

## 2. Hard-gate state machine

```text
repository baseline
  -> PRE-BENCHMARK GO
  -> local/server scaling benchmark only
  -> PRE-CAMPAIGN GO
  -> paid training campaigns
  -> PRE-VALIDATION GO
  -> reusable validation
  -> PRE-TIER-2 GO
  -> combined strategy evaluation
  -> PRE-HOLDOUT GO
  -> exactly one governed reserve claim
```

No downstream GO cures an earlier NO-GO. A zero accepted-alpha result is defensible. Changing a
gate, null, seed set or target after viewing results creates a new experiment and cannot reuse the
same final reserve.

## 3. Confirmed blockers before any benchmark

### B1 — Benchmark does not measure fixed comparable work (`MANDATORY`)

`deploy/benchmark.py` says each worker count scores identical work, yet uses
`budget = workers * budget_per_worker`. A common seed makes larger corpora share a prefix, not
identity. The row comparison therefore mixes scaling with additional candidate composition and
different batch fill. Split it into:

1. fixed-corpus scaling: serialize/canonicalize one deterministic typed corpus and score the exact
   same hashes/order at 1/2/4/8 workers;
2. constant-duration capacity: generate enough deterministic work to measure candidates/hour and
   dollars/10k without claiming corpus identity.

Tests first: two widths receive identical hashes in fixed mode; corpus hash is stable; cache is
disabled or predeclared consistently; trial count means unique canonical attempts; result order
matches input; batch boundaries do not change metrics; invalid/duplicate proposals are accounted
separately.

### B2 — Memory number is unsafe for sizing (`MANDATORY`)

The current RSS function adds parent peak to the maximum single child. It is not total pool peak
and not per-worker context memory. Use sampled live RSS by PID/process group (for example psutil)
and report parent, each worker distribution, aggregate peak, PostgreSQL, dashboard and OS margin.
Retain `ru_maxrss` only as a labeled diagnostic. Kill/sampling races and macOS/Linux units need
tests. Server choice requires projected peak below a conservative fraction (initially 70–75%) of
RAM with no swap activity in the chosen configuration.

### B3 — Benchmark semantics differ from official search (`MANDATORY`)

Official search defaults to factor-orthogonal scoring; the benchmark does not bind factor data or
record objective/fitness/factor versions. Add a benchmark configuration matching production
exactly and a raw diagnostic mode named explicitly. Persist snapshot/factor/corpus/code hashes,
horizon, split, processes, BLAS variables and dirty-tree state. Test strict factor absence fails.

### B4 — Compose authentication is not proved (`MANDATORY`)

PostgreSQL consumes `POSTGRES_PASSWORD_FILE`, but `DSL_ALPHA_DSN` has no password and application
code has no documented secret-file adapter. A healthy `pg_isready` from the DB container does not
prove the research container can authenticate. Choose one safe interface: generate an escaped DSN
at entrypoint from the mounted secret, or add application support for `DSL_ALPHA_PASSWORD_FILE`.
Never expose it through `docker inspect`, command arguments, logs or dashboard environment.

Clean-stack integration: initialize volume, apply migrations, run doctor from research container,
perform a transaction, prove wrong/no password fails, and scan logs/config output for secret.

### B5 — Container build is not reproducible (`MANDATORY`)

Pin the Python base image by reviewed digest. Replace the `--require-hashes || unverified install`
fallback with one hash-locked runtime input and a failing build on mismatch. Generate locks on
supported Python/architecture, document review/update, and run `pip check`, SBOM and vulnerability
scan in the built image.

### B6 — Dashboard is not in the delivered package (`MANDATORY` only if dashboard is deployed)

Add dashboard to setuptools discovery, mypy, compileall, coverage, Bandit and dependency lock; add
a dedicated image target/service with only read-only DSN and event access. Current runtime image
does not install FastAPI/Uvicorn and Compose has no dashboard service. Until fixed, do not claim a
deployed dashboard. A research-only benchmark can proceed without it if documentation says so.

### B7 — Dashboard query correctness/security (`MANDATORY` before dashboard use)

Replace dynamic `s.{column}` with explicit SQL-expression mapping. Some allowed keys currently
belong to `alpha` or are absent. Use an opaque typed keyset cursor `(sort value, alpha_hash)` so
ties neither skip nor duplicate rows; support numeric/text/timestamp types. Execute timeout in an
explicit transaction. Integration-test a real role with SELECT-only grants and default read-only
transactions; attempt INSERT/UPDATE/DELETE/DDL and expect denial. Health is ready/degraded/unsafe,
and database failure has a redacted classified reason.

### B8 — Input preparation lacks integrity/path proof (`MANDATORY`)

`prepare.sh` should validate inputs before mutating even a local secret directory; use `umask 077`,
regular-file/directory checks, symlink resolution constrained to the repository/data roots,
manifest and every file hash, factor identity, minimum permissions and disk capacity. Missing or
wrong inputs fail without partial output. ShellCheck and Bats/pytest subprocess tests cover paths
with spaces, symlink escape, existing secret, missing factor file and read-only destination.

## 4. PRE-BENCHMARK gate

### GO checklist

- [ ] Fixed-corpus and constant-duration benchmark modes are separately named and tested.
- [ ] Four-candidate local smoke produces a structured row with four unique hashes and correct
      ordered scores.
- [ ] Factor-matched mode is the default for official sizing; raw mode is explicit.
- [ ] Parent/per-worker/aggregate RSS and sampling limitations are reported truthfully.
- [ ] Positive validation exists for workers, budget, rate, horizon, depth, fractions and paths.
- [ ] Doctor reports ready on exact snapshot, manifest, factors, schema and permissions.
- [ ] All immutable inputs and transferred files verify by manifest/hash.
- [ ] No `.env`, password, API token, private/public SSH material, DSN secret or server IP enters
      image context, Git, logs, Compose render, checkpoint or report.
- [ ] Dockerfile uses a digest and fail-closed hash lock; image scan has no unresolved high/critical.
- [ ] `docker compose config` renders and PostgreSQL clean initialization/migration succeeds.
- [ ] Research container authenticates without exposing secret; DB is not published.
- [ ] Deployment module tests are importable; `bash -n`, ShellCheck and Compose tests pass.
- [ ] Current regression suite and required PostgreSQL lane pass; skips are classified.
- [ ] Dashboard, if included, is actually installed, read-only by grant and has no mutation route.

Any unchecked mandatory row is **PRE-BENCHMARK NO-GO**. The only server action permitted before
GO is deletion/cost control or creation of a short-lived isolated machine solely after local
Compose smoke succeeds.

## 5. Ordered work packages

Each package states intent, evidence, interface, tests, implementation, failure, acceptance,
rollback, dependency and compute.

### W0 — Freeze evidence and clean ownership

**Intent:** create an immutable baseline without absorbing user changes accidentally. **Evidence:**
four deployment files are dirty. **Interface:** baseline report containing commit, status, hashes,
environment and test outcomes. **Tests first:** none; this is read-only measurement.
**Implementation:** hash dirty files, export test/JUnit/coverage reports outside tracked source,
record Python/OS/CPU. **Failure:** missing results remain explicit. **Acceptance:** another person
can identify exact inputs. **Rollback:** delete generated untracked reports. **Dependency:** none.
**Compute:** local.

### W1 — Deployment and benchmark reachability

**Intent:** resolve B1–B5/B8. **Evidence:** variable corpus, unsafe RSS, raw objective, DSN mismatch,
moving image/fallback. **Interfaces:** typed `BenchmarkConfig`, `CorpusManifest`, `ResourceSample`,
explicit secret-file adapter. **Tests first:** fixed hash corpus, four-candidate smoke, input
validation, clean Compose DB auth, SIGTERM exit. **Implementation:** refactor benchmark core into
importable library; make CLI thin; sample resources; correct lock/image; make prepare transactional.
**Compatibility:** preserve old CLI aliases with deprecation where safe, but incorrect metric names
fail loudly. **Failure:** nonzero exit and structured redacted reason. **Acceptance:** all PRE-
BENCHMARK rows. **Rollback:** retain prior scripts on a feature branch; no data migration.
**Dependency:** W0. **Compute:** local; clean containers.

### W2 — Regression, PostgreSQL, coverage and security truth

**Intent:** make every release surface test-visible. **Evidence:** dashboard/deploy excluded from
package/type/coverage/security scopes; deployment test stale. **Interfaces:** CI lanes `fast`,
`postgres`, `slow-reference`, `deployment`, `security`. **Tests first:** installed-wheel import of
every package, dashboard API, migrations from empty and previous schema. **Implementation:** update
package discovery, locks, mypy scopes and CI. Raise coverage based on actual baseline toward 90%
line/85% branch; do not exclude hard modules to obtain the number. **Failure:** required PG skips
are failures. **Acceptance:** clean Python 3.12 environment installs solely from tracked lock and
all lanes report. **Rollback:** individual CI lane changes. **Dependency:** W1 interfaces.
**Compute:** local/CI PostgreSQL.

### W3 — Frozen objective/alignment experiment

**Intent:** regenerate, not assume, objective/gate relationship. **Evidence:** former −0.288 sample
was deleted/descriptive. **Interfaces:** immutable experiment definition, typed-random corpus,
stratified-GP corpus and evaluator-contract enum (`raw_first`, `dual`, `residual_matched`).
**Tests first:** all contracts receive exact same corpus/splits; no validation outcome enters
proposal; clustered bootstrap deterministic by seed. **Implementation:** preregister snapshot,
factor hash, target, horizon, dates, nulls, metrics, family clusters and decision rule; evaluate;
persist every attempt. **Failure:** version mismatch aborts. **Acceptance:** correlations/yields
with family/seed-clustered intervals and complete ledger. **Rollback:** no production fitness
change. **Dependency:** W2. **Compute:** local fixtures; later paid CPU after PRE-CAMPAIGN GO.

### W4 — Random versus corrected-GP harness

**Intent:** establish mandatory proposal baseline. **Evidence:** algorithm superiority unproved.
**Interface:** `AlgorithmVariant` with common budgets and evaluator. **Tests first:** probabilities
exclusive/sum one; immigrants reachable; seeds reproduce; unique trial budget equal; best-seed
cannot be silently selected. **Implementation:** run ten seeds/100k unique attempts per method in
stage one only after sizing. **Failure:** any corpus/evaluator drift invalidates comparison.
**Acceptance:** yield per 10k/CPU-hour/dollar, validation survival, diversity, effective rank,
ensemble lift, RSS and variance. **Rollback:** neither engine promoted. **Dependency:** W3 contract,
PRE-CAMPAIGN. **Compute:** server.

### W5 — Exact threshold calibration

**Intent:** prevent stale nulls. **Evidence:** prior 2026-08-09 threshold governed 2026-08-15 data
and 283 draws yield uncertain 95th percentile. **Interfaces:** unique threshold key over snapshot,
factors, grammar, fitness, horizon, segment, null and implementation. **Tests first:** mismatch
fails; quantile CI/repeated seeds; random-expression and blocked-shuffled-target nulls.
**Implementation:** preregister sample size from desired quantile precision; calibrate; persist
distribution/CI. **Failure:** no fallback to nearest threshold. **Acceptance:** PRE-VALIDATION
provenance. **Rollback:** old record retained but ineligible. **Dependency:** W3 chosen evaluator.
**Compute:** server likely.

### W6 — Explicit gate ledger and monotonicity

**Intent:** eliminate false default-looking results. **Evidence:** `None` and default booleans can
be misread. **Interface:** status enum plus metric/threshold/error/provenance. **Tests first:** 124-
candidate supplied-run fixture: 123 weak IC, one fold failure, zero monotonicity reached; reports
must say NOT_REACHED. **Implementation:** migration/backfill with historical uncertainty; update
CLI/dashboard. **Failure:** unknown status cannot become pass. **Acceptance:** funnel counts
reconcile exactly. **Rollback:** additive schema/read compatibility. **Dependency:** W2.
**Compute:** local.

### W7 — Candidate/campaign terminology and telemetry

**Intent:** make run state auditable. **Evidence:** cycles stored as search runs confuse campaign
counts. **Interfaces:** campaign/cycle/generation/attempt/parent/metric/event/resource tables.
**Tests first:** atomic generation, interrupted state, idempotent event IDs, cache restore.
**Implementation:** additive migrations, compatibility views, structured emission. **Failure:**
persistence failure stops official mode. **Acceptance:** dashboard and CLI reconcile attempts,
unique candidates, cache hits and generations. **Rollback:** views/dual-read until migration
verified. **Dependency:** W2. **Compute:** local PG.

### W8 — Dashboard completion

**Intent:** private reliable monitoring. **Evidence:** packaging and SQL/cursor defects. **Interface:**
GET-only v1 API, opaque cursor, repository query map and readiness model. **Tests first:** real
read-only role, filters/ties, SSE reconnect/order, redaction, no POST/PUT/PATCH/DELETE, path
boundaries, database-down page, Playwright/accessibility. **Implementation:** package/service,
Jinja/HTMX pages, cached bounded aggregates. **Failure:** dashboard degrades without affecting
search. **Acceptance:** stop dashboard while search continues; mutation attempts denied at HTTP and
DB. **Rollback:** omit profile/service. **Dependency:** W2/W7. **Compute:** local.

### W9 — Productive grammar measurement

**Intent:** improve valid novelty without uncontrolled hypothesis expansion. **Evidence:** large
operator/window space and correlated technical indicators. **Interface:** versioned productions,
priors and operator metadata. **Tests first:** termination, type/causality, max nodes/lookback,
operator reachability/frequency. **Implementation:** keep/change/quarantine policy and sparse
windows; measure 100k typed draws. **Failure:** zero-reach or pathological operator quarantined.
**Acceptance:** validity/duplicate/family coverage improve without slower cost-adjusted yield.
**Rollback:** grammar version. **Dependency:** W3 frozen corpora. **Compute:** local/server.

### W10 — Crowding performance and deterministic checkpoints

**Intent:** make 800–2,000 populations feasible. **Evidence:** pairwise crowding can approach
quadratic work. **Interfaces:** fingerprint index and checkpoint compatibility manifest. **Tests
first:** exact/approx policy agreement on fixtures, stable ties, SIGTERM resume equals continuous
run and no rescoring. **Implementation:** profile before optimizing; vectorize/block/index, record
approximation if used. **Failure:** stale checkpoint aborts. **Acceptance:** numerical equivalence
and >10% speed/RSS win without diversity regression. **Rollback:** exact path. **Dependency:** W4.
**Compute:** local profiling then server.

### W11 — MAP-Elites challenger

**Intent:** test quality-diversity only after baseline. **Evidence:** literature is domain-specific.
**Interface:** two frozen training-only descriptors and archive policy. **Tests first:** descriptor
cannot see validation; cell insertion/tie; occupancy; exact budget. **Implementation:** compare to
random/corrected GP with same trials/CPU cap. **Failure:** sparse archive or no validated
nonredundant/ensemble lift means rejection. **Acceptance:** Pareto improvement across multiple
seeds. **Rollback:** remove variant, retain ledger. **Dependency:** corrected GP beats or usefully
complements random. **Compute:** server.

### W12 — Accepted-pool construction

**Intent:** build evidence-backed alphas without quota. **Tests first:** validation segment only,
orientation fixed in train, exact thresholds, gate status. **Implementation:** validate preregistered
campaign outputs and prune only after validity. **Failure:** zero accepted is reported unchanged.
**Acceptance:** reproducible pool and rejection funnel. **Rollback:** immutable verdict revisions.
**Dependency:** PRE-VALIDATION. **Compute:** server/local PG.

### W13 — Tier 2 model ladder

**Intent:** learn whether combination adds net value. **Interfaces:** common fold/result schema for
equal weight through boosting. **Tests first:** fold-local impute/scale/PCA/selection, equal-date
weighting, cost/timing/constraints, complete hyperparameter trial count. **Implementation:** equal
weight, risk-normalized, ridge, elastic net, PCA-ridge, trees, HGB/LightGBM; defer neural net.
**Failure:** nonlinear model cannot be promoted on gross-only or best-fold output. **Acceptance:**
PRE-TIER-2 and reproducible net improvement with uncertainty. **Rollback:** simple baseline.
**Dependency:** accepted pool. **Compute:** local/server.

### W14 — Governed final reserve

**Intent:** one honest final claim. **Tests first:** concurrent transaction claims exactly once;
dashboard/CLI cannot bypass; historically exposed reserve rejected. **Implementation:** freeze code,
data, strategy/model/config and sign release record before claim. **Failure:** any prior exposure or
post-claim tuning invalidates final interpretation. **Acceptance:** PRE-HOLDOUT GO and one stored
report. **Rollback:** none; exposure is irreversible, so create a new future reserve.
**Dependency:** all prior gates. **Compute:** server once.

## 6. PRE-CAMPAIGN gate

GO requires benchmark rows at workers 1/2/4/8 on the exact server class, using identical corpus
for scaling; throughput, efficiency, aggregate RSS, load/startup and cost are recorded. Choose
workers at measured throughput-per-dollar knee, not maximum core count. Memory projection leaves
safe headroom, BLAS threads are one per process, no swap/throttling occurs, and database/dashboard
limits protect the writer. Objective contract, corpus grammar, snapshot, factors, horizon, seeds,
budgets, metrics and stop rules are immutable. Checkpoint resume is deterministic. Cost cap and
termination alarm are recorded. Failure of any item is **PRE-CAMPAIGN NO-GO**.

Time estimate:

\[
T_g\approx T_s+N_{new}t_c/(\eta(W)W)+T_{crowding}+T_{checkpoint}+T_{db}.
\]

At an inherited 1.3 seconds/candidate, 100,000 candidates require 36.1 serial hours; at eight
workers and 75% measured efficiency the ideal scoring term would be about 6.0 hours, before fixed
costs. This is an estimate, not a promise. Three methods x ten seeds x 100k is 3 million trials;
at the same idealized rate, about 180 scoring wall-hours on one eight-worker machine—not 45 hours.
Use actual server rows and method budgets before rental. Never infer half time merely because core
count doubles; memory bandwidth, serialization, batch fill and serial work limit scaling.

## 7. PRE-VALIDATION gate

GO requires an exact threshold record for snapshot, factor identity, grammar, fitness, horizon,
segment, null and implementation; quantile confidence interval and repeated-seed stability;
preregistered candidates with no validation feedback; training-fixed orientation; explicit gate
states; and complete attempt ledger. Failure is **PRE-VALIDATION NO-GO**. No threshold is lowered
because acceptance is zero.

## 8. PRE-TIER-2 gate

GO requires a reproducible accepted pool, redundancy/pruning record, fold-local preprocessing,
common temporal folds, simple baselines, gross/net cost reconciliation, capacity and delisting
policy, feasible self-financing constraints, PBO/CPCV and DSR with honest trial counts, factor
attribution and deterministic artifacts. Failure is **PRE-TIER-2 NO-GO**.

## 9. PRE-HOLDOUT gate

GO requires code commit/clean tree, snapshot/factors/threshold/model/config frozen, a previously
unexposed reserve, transaction-safe one-claim ledger, concurrency test, signed experiment/release
record and proof that dashboard/API/CLI convenience paths cannot claim or preview it. Every
post-result adjustment is forbidden. Failure is **PRE-HOLDOUT NO-GO**. The historically exposed
reserve remains compromised.

## 10. Future command runbook

Commands below are templates; replace placeholders from an untracked, mode-0600 environment.
Do not paste secrets into shell history. Commands marked by a gate must not run before it passes.

### Local verification before PRE-BENCHMARK

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy dsl data backtesting search validation ensemble library research dashboard deploy benchmarks
.venv/bin/python -m compileall -q dsl data backtesting search validation ensemble library research dashboard deploy benchmarks
.venv/bin/pip check
.venv/bin/pytest -m "not slow and not postgres"
DSL_ALPHA_TEST_DSN=postgresql:///dsl_alpha_test .venv/bin/pytest -m postgres --no-skip-postgres
.venv/bin/python -m research doctor
bash -n deploy/benchmark.sh deploy/prepare.sh
docker compose config
```

### Provider recreation only after local GO

Use the provider console/API with MFA and least privilege; create Ubuntu 24.04 in the recorded
region/server class, attach only needed storage, configure firewall before public services, and
install Docker using the official
[Ubuntu procedure](https://docs.docker.com/engine/install/ubuntu/). Hetzner firewall semantics are
documented in the official [guide](https://docs.hetzner.com/cloud/firewalls/getting-started/creating-a-firewall/)
and [FAQ](https://docs.hetzner.com/cloud/firewalls/faq/). Permit SSH only from the intended private
path; do not publish PostgreSQL or dashboard ports.

Illustrative private dashboard access:

```bash
ssh -L 8080:127.0.0.1:8080 research-user@SERVER_HOST_ALIAS
```

Use an SSH config alias; documentation, reports and Git must not contain the address. Bind Uvicorn
to `127.0.0.1:8080`. Tailscale private HTTPS is preferred after its identity/access setup is
reviewed.

### Transfer and verify (after PRE-BENCHMARK GO)

```bash
rsync -a --checksum --partial --info=progress2 PROJECT_DIR/ research-user@SERVER_HOST_ALIAS:PROJECT_DIR/
ssh research-user@SERVER_HOST_ALIAS 'cd PROJECT_DIR && sha256sum -c TRANSFER_MANIFEST.sha256'
```

The real manifest excludes `.env`, secrets, SSH material, `.git` credentials and mutable caches;
snapshot/raw/reference/factor inputs use their own immutable manifests. Do not invent the manifest
after transfer.

### Build, initialize and smoke (after PRE-BENCHMARK GO)

```bash
docker compose build --pull
docker compose up -d postgres
docker compose --profile research run --rm research library migrate
docker compose --profile research run --rm research research doctor
docker compose --profile research run --rm research deploy.benchmark --workers 1 --budget-per-worker 4
```

The final benchmark CLI may differ after W1; use its help and immutable experiment file. Capture
image digests and Compose render. Never use a production database for destructive smoke.

### Benchmark and campaign (only after their GO gates)

```bash
# PRE-BENCHMARK GO required
for workers in 1 2 4 8; do
  docker compose --profile research run --rm research deploy.benchmark \
    --workers "$workers" --corpus-manifest benchmark-corpus.json
done

# PRE-CAMPAIGN GO required
docker compose --profile research run --rm research research run \
  --experiment EXPERIMENT_DEFINITION.json
```

Exact CLI flags must be generated by implementation W1/W7; do not copy a speculative command into
an official run. Graceful interruption sends SIGTERM and waits for the verified checkpoint:

```bash
docker compose stop --timeout 120 research
```

Resume only after checkpoint compatibility verification. Tail structured logs with bounded tools;
never expose environment dumps.

### Validation, Tier 2 and reserve

```bash
# PRE-VALIDATION GO required
.venv/bin/python -m library validate --segment validation
.venv/bin/python -m library prune

# PRE-TIER-2 GO required
.venv/bin/python -m research strategy --segment validation

# PRE-HOLDOUT GO required; exact final command is emitted by the frozen release record once.
```

The final reserve command is intentionally not provided as a convenient copy/paste action.

## 11. Gate evidence packets

A checkbox is not evidence. Each GO decision is a signed or content-hashed packet committed to the
experiment registry. The packet names its reviewer and contains machine-readable results.

### PRE-BENCHMARK packet

- repository commit, dirty-state disposition and source/dependency/image digests;
- Python/OS/kernel/CPU model, architecture, logical-thread topology and BLAS variables;
- snapshot/factor/reference/benchmark-corpus manifests and verified hashes;
- Ruff, format, mypy, compile, package-build/import, unit, PostgreSQL, deployment and security
  outputs with skip reasons;
- clean-volume Compose render, image inspection, PostgreSQL initialization/migration/auth result;
- four-candidate expressions/hashes/ordered metrics and raw/factor-mode semantics;
- resource-sampler validation and known measurement limits;
- secret/build-context/history scan and proof no public database/dashboard port exists;
- doctor JSON with schema, permissions, factors, memory and readiness.

### PRE-CAMPAIGN packet

- fixed-corpus rows for 1/2/4/8 workers with three repetitions and uncertainty;
- constant-duration capacity row, initialization/load/scoring/persistence/teardown breakdown;
- aggregate peak RSS, worker distribution, swap, disk I/O, thermal/throttle indicators;
- chosen worker count and why the next width is worse on throughput per dollar or unsafe memory;
- cost estimate with provider quoted rate/time, storage/IPv4/tax caveats and hard budget alarm;
- immutable experiment definition including all engines, seeds, unique-attempt budget, stopping
  behavior and decision rule;
- deterministic SIGTERM/checkpoint/resume comparison and recovery drill;
- failure injection for worker crash, PostgreSQL restart, disk-full warning and dashboard stop.

### PRE-VALIDATION packet

- exact evaluator/threshold compatibility key and null corpus manifests;
- quantile estimate, confidence interval, repeated-seed variation and effective sample discussion;
- immutable candidate cohort/attempt ledger and confirmation it was selected without validation;
- gate order/status schema, orientation provenance, date counts and purge/embargo proof;
- blocked-shuffle and random-expression null rationale;
- supplied-run funnel fixture result proving not-reached semantics.

### PRE-TIER-2 packet

- accepted-pool and pruning manifests, alpha hashes/orientations and correlations;
- temporal fold assignments and fold-local preprocessing audit;
- every ensemble variant/hyperparameter query and simple baseline result;
- daily weight/accounting reconciliation, cost model, capacity curve and delisting sensitivity;
- PBO/CPCV, DSR and multiple-testing inputs including effective/raw trial-count sensitivity;
- factor attribution, gross/net performance, drawdowns and seed/fold uncertainty;
- reproducible command plus output artifact hashes.

### PRE-HOLDOUT packet

- final clean commit/image/input/model/config/report-template hashes;
- new reserve identity, date boundary and proof of no historical access;
- transaction concurrency result showing exactly one successful claim;
- route/CLI review proving no preview or bypass path;
- authorization record stating that any subsequent change forfeits final interpretation;
- backup and disaster-recovery readiness before the irreversible claim.

## 12. Test-first matrix

| Surface | Mandatory tests before implementation acceptance |
|---|---|
| Benchmark corpus | stable hash across processes/runs; same ordered hashes at all widths; valid/duplicate/attempt counts; fixed versus duration mode labels. |
| Parallel evaluator | serial equivalence; order preservation; factor identity; worker exception classification; teardown; BLAS oversubscription; cache consistency. |
| Resource sampler | synthetic process tree; aggregate peak; child churn; units on Linux/macOS; sampler overhead; no PID-reuse misattribution. |
| CLI validation | zero/negative workers/budget/rate/horizon; invalid fractions/depth; unsafe path; missing manifest; incompatible modes. |
| Docker build | digest pin; hash mismatch fails; installed package import; non-root UID; no secret/build artifact; supported x86_64/ARM policy. |
| Compose | clean volume; health then authenticated application query; migration; private ports; RO mounts; SIGTERM grace; profiles; missing secret fails. |
| Prepare script | missing/wrong type; symlink escape; spaces; mode/ownership; pre-existing secret; partial failure; manifest mismatch; disk capacity. |
| Migrations | empty-to-latest; every supported prior-to-latest; transaction rollback; concurrent invocation; required constraints/indexes/roles. |
| Snapshots | immutable overwrite refusal; temp interruption; every hash; schema/dtype/date/field/source mismatch; symlink/path boundary. |
| Search config | one authoritative parse/serialize/fingerprint; probabilities sum exactly one; invalid CV/horizon/resource combinations fail. |
| Random search | exact unique budget; deterministic seed; cache accounting; typed grammar reachability; complete rejected-attempt ledger. |
| Corrected GP | selection/elites/tournament; each reproduction branch reachable; parentage; patience/restart; diversity; deterministic resume. |
| Fitness | synthetic raw/factor residual; all-NaN; constant; small sample; exact component/version; hard rejection taxonomy. |
| Thresholds | exact compatibility; CI/repeated seeds; stale/missing fail; no nearest fallback; transaction integrity. |
| Validation | orientation fixed; fold purge; explicit status; permutation/window/perturbation/walk-forward; supplied 124-row funnel. |
| Pruning | only eligible inputs; symmetric correlation; stable tie; retained representative provenance; validity unchanged. |
| Ensemble | forward-only nested folds; fold-local preprocessing/PCA/model; equal date weight; hyperparameter count; best-alpha/equal-weight comparison. |
| Backtest | entry/return timing; drift; self-financing; constraints; turnover/cost arithmetic; delisting/missing price; capacity sensitivity. |
| Holdout | simultaneous callers; exactly once; compromised reserve; rollback; no dashboard/CLI bypass. |
| Dashboard query | public-key SQL map; typed tie cursor; filters/limits; query timeout transaction; million-row plan; injection/path escaping. |
| Dashboard security | real reader cannot mutate/DDL; no secret env; GET-only routes; CSP/escaping; SSE reconnect; shutdown independence. |
| Telemetry | monotonic IDs/order; atomic/partial line; redaction; sink failure policy; bounded volume; campaign/generation reconciliation. |
| Backup/restore | encrypted off-host archive; clean restore; row/hash/schema verification; checkpoint/input compatibility; expired-secret separation. |

Property tests use generated panels/expressions but bounded deterministic seeds. Integration tests
use a real PostgreSQL service. Slow reference tests use one pinned panel and publish timing. The
PostgreSQL lane treats skip as failure; the hermetic lane does not require network or proprietary
credentials. Coverage gates cannot substitute for invariant tests.

## 13. Benchmark interpretation and server selection

For each width report median and range across at least three fixed-corpus repeats. Parallel
efficiency is

\[
\eta(W)=T_1/(W T_W)
\]

only when `T_1` and `T_W` score identical work and include the same timed phases. Worker-seconds
utilization is useful but is a different metric and should have a different name. Speedup is
`T_1/T_W`; throughput is unique scored candidates per scoring second; end-to-end throughput also
includes proposal, cache lookup and persistence. Dollars per 10,000 use the full billable hourly
rate and end-to-end time.

Choose the smallest width near the cost/performance knee. An eight-vCPU box may peak below eight
workers if each candidate uses memory bandwidth or NumPy releases threads. A wider server is not
assumed faster at equal clock; Amdahl’s law, process spawn/load, serialization, database contention
and memory bandwidth impose a ceiling. Hetzner’s official
[FAQ](https://docs.hetzner.com/cloud/servers/faq/) says one dedicated vCPU corresponds to a physical
CPU thread and CCX resources are exclusive; it does not promise linear speedup.

Population size is chosen jointly with worker fill. A population of 800 is a reasonable starting
experiment, not a conclusion. Compare 400/800/1,200/2,000 after fixed benchmark correctness.
Reject 3,000 until crowding is profiled/optimized, aggregate memory is safe and validated yield per
dollar has not plateaued. Larger population cannot cure an objective mismatch, correlated grammar,
weak signal or early-stop policy.

For preemptible/spot capacity, checkpoint interval must bound lost work and SIGTERM delivery must
be documented. Provider interruption is never allowed during an unrepeatable holdout claim. Use
independent seeds across multiple servers instead of a shared distributed population: it reduces
coordination, improves failure isolation and produces the variance estimate already required.

## 14. Deployment security and operational acceptance

The host has a dedicated non-root research user. SSH password login and direct root login are
disabled only after key/Tailscale recovery is proven. Host/provider firewalls permit the minimum
inbound path; PostgreSQL and Uvicorn bind privately. Docker group membership is root-equivalent and
is limited accordingly. Automatic unattended security updates must not reboot mid-campaign without
a reviewed maintenance/checkpoint policy.

Volumes are explicit for PostgreSQL, raw vendor cache, panel snapshots, reference/factors,
checkpoints, telemetry/logs, benchmark results and backups. Immutable inputs mount read-only;
mutable cache does not mask a deeper input path accidentally. The dashboard receives read-only
database credentials and redacted event data, never research writer, migration owner, vendor token
or Docker socket. Container filesystem is read-only where practical, temporary directories use
bounded tmpfs, capabilities are dropped and `no-new-privileges` is enabled.

Disk alarms account for PostgreSQL WAL, logs, checkpoints and backup duplication. Log rotation
retains structured evidence without filling disk; rotation and SSE tail behavior are tested.
Clock synchronization and UTC timestamps are verified. Provider hourly cost, attached volume,
Primary IPv4 and backup/snapshot charges are recorded from the live checkout rather than copied
from a stale document.

Release rollback means redeploy a prior reviewed image/config against a schema explicitly
compatible with it. Database migrations prefer expand/migrate/contract and document downgrade or
restore path. Never downgrade by manually deleting columns. A campaign already evaluated under a
changed fitness/data version is not “rolled back” into comparability; it is a separate campaign.

## 15. Experiment definitions and stop rules

An experiment definition includes:

```text
hypothesis and economic rationale
snapshot/reference/factor/threshold identities
grammar/operator-prior/fitness versions
target, timing, horizon, purge, embargo and temporal dates
engines and exact configurations
all seeds, unique-attempt and CPU/memory/cost budgets
hard invalidity rules and objectives
candidate-family/behavior definitions
metrics and clustered uncertainty method
validation cohort/gate order
promotion/rejection decision rule
early-stop and infrastructure-failure policy
owner, creation time and content hash
```

Stagnation patience may end one GP cycle, but it does not shrink the promised unique-attempt budget
without the experiment definition saying how unused budget is reallocated. A cycle stopped after
five generations and another after nine means only fourteen actual generations were executed;
“population 400, eight cycles, 25 generations” is configuration, not observed work. Reports state
both configured and actual counts.

Infrastructure interruption pauses/resumes from verified checkpoint; corrupt state fails the
campaign. Statistical futility stopping must be preregistered and calibrated, otherwise it changes
the sampling distribution. A cost alarm terminates safely at its cap and records an interrupted
campaign; it cannot silently reduce only poorly performing engines and bias comparison.

## 16. Acceptance rules for zero and ambiguous results

Zero accepted alphas is not an operational failure if all gates and evidence passed. It can mean
the grammar/data/horizon contains no detectable edge at the available sample size, the search
budget was insufficient, or the objective targets another object. These explanations are tested in
new registered experiments; validation is not weakened post hoc.

An interval spanning no difference between random and GP means “not resolved at this budget,” not
that the more complex engine wins. MAP-Elites is promoted only if its multi-seed interval and
cost-adjusted evidence show more validated nonredundant yield or ensemble contribution, with useful
archive occupancy. A single niche winner, best seed or screenshot is insufficient.

If raw-first and residual-matched contracts disagree, report both economic objects. Production
choice is made using reusable validation and a preregistered decision rule before final reserve.
If threshold quantile uncertainty is too wide, increase null calibration rather than choose the
favorable endpoint.

## 17. Backup, restore, teardown and disaster recovery

A campaign backup unit contains PostgreSQL dump plus schema version, snapshot/raw/reference/factor
manifests, experiment definition, code commit/dirty patch if explicitly approved, checkpoints,
telemetry and benchmark reports. Secrets are backed up separately through an encrypted secret
manager, never inside the research archive.

```bash
pg_dump --format=custom --file=dsl_alpha.dump dsl_alpha
pg_restore --clean --if-exists --no-owner --dbname=dsl_alpha_restore dsl_alpha.dump
```

Run restore into a separate database, migrate/verify, compare row counts and sampled hashes, run
doctor, then test checkpoint compatibility. A backup without a successful restore drill is
unverified. Encrypt off-host copies, document retention and test disk-full behavior.

Graceful teardown sequence: stop accepting new work, send SIGTERM, wait for checkpoint and failed/
interrupted state, verify checkpoint, dump PostgreSQL, sync manifests/telemetry, verify remote
copy, delete cloud server, delete unattached Primary IPv4 and confirm provider console shows no
billable volume/snapshot/load balancer. Never delete a server until backups are independently
verified. In the current empty-server case there is no project backup prerequisite.

Disaster recovery chooses the last compatible checkpoint and transactionally persisted generation;
never merge partially written generation evidence by hand. Restore immutable input identities,
image digest and experiment file before resuming. If data identity cannot be recovered, terminate
the campaign as failed rather than silently starting a different experiment.

## 18. Verification commands and acceptance record

The implementation completion record must capture exact output of:

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy dsl data backtesting search validation ensemble library research dashboard deploy benchmarks
.venv/bin/python -m compileall -q dsl data backtesting search validation ensemble library research dashboard deploy benchmarks
.venv/bin/pip check
.venv/bin/pip-audit -r requirements-lock.txt
.venv/bin/pytest -m "not slow and not postgres" --cov=dsl --cov=data --cov=backtesting \
  --cov=search --cov=validation --cov=ensemble --cov=library --cov=research \
  --cov=dashboard --cov=deploy --cov=benchmarks --cov-branch --cov-fail-under=81
DSL_ALPHA_TEST_DSN=postgresql:///dsl_alpha_test .venv/bin/pytest -m postgres --no-skip-postgres
.venv/bin/pytest -m slow tests/test_reference_alphas.py
.venv/bin/pytest tests/test_integration.py tests/test_reachability.py
.venv/bin/python -m research doctor
bash -n deploy/benchmark.sh deploy/prepare.sh
docker compose config
```

Add image build/scan, clean Compose auth/migration, four-candidate benchmark, dashboard real-role,
SIGTERM/resume, backup/restore and transfer-manifest results. Record “not available” as NO-GO for a
mandatory check, not as pass.

## 19. Document-only boundary

This plan implements none of the work above. It neither approves the master blueprint candidate
nor authorizes provider actions. Existing code, tests, configuration, docs, data, database,
checkpoints and deployment changes remain untouched. Independent review is required before the
candidate supersedes anything.

Document-task verification on 2026-08-16 found all embedded `bash` blocks syntactically valid,
production/deployment byte-compilation successful, `pip check` clean, Ruff clean after the
concurrent benchmark edit settled, and Ruff formatting clean for 149 current Python files. The
full test result was 1,179 passed/1 failed as documented above. Docker was not installed or not on
`PATH`, so `docker compose config` was deliberately not run and remains a PRE-BENCHMARK
implementation-time check. There are no complete embedded Python programs to extract; displayed
algorithm blocks are explicitly pseudocode. Credential-pattern scanning found no secret, private
key, credential-bearing DSN or public server address. The only numeric address is the intentional
localhost loopback. API examples contain GET routes only and no holdout claim route.

---

## 24. Preserved reference detail

The sections below are carried forward verbatim from the original `BLUEPRINT.md`. They
are settled decisions and recorded audits — the operator specification the policy table in
Part III summarises, and the vendor evidence behind the data contract in Part II. They
change only with the same deliberation as any other settled decision.

## Evaluation conventions

- **Timing contract.** Signal is computed from data through the close of day *t*. The
  position is entered at the close of *t+1*. Return is measured close *t+1* → close *t+2*.
  The one-day gap is the defence against trading on a close that was not yet observable.
  Close-to-close rather than open-to-close because daily cross-sectional equity alphas
  are conventionally evaluated that way and vendor opens are the noisier print.
- **Forward-return horizons.** 5-day forward return is the primary fitness objective;
  1-, 10- and 20-day are computed as the decay curve. 1-day alone is dominated by
  bid-ask bounce and short-horizon reversal. A genuine alpha decays smoothly across
  horizons — a spike at a single horizon is an overfitting tell, so the decay shape is
  itself a validation signal, not just a diagnostic.
- **History starts 2004-01-01.** Captures the GFC, which is the regime diversity that
  matters most, while staying safely post-decimalization (2001) so microstructure is
  modern throughout.
- **Forward returns live outside the DSL's feature namespace.** `Feature` resolves
  against a whitelist that structurally excludes them, so no expression can reference its
  own target. The evaluation harness owns forward returns; the DSL never sees them.

## DSL operator spec

57 operators over 30 panel features and 1 market series. The set follows Kakushadze,
"101 Formulaic Alphas" (arXiv:1601.00991) for the time-series and elementwise
primitives, and the group-operator conventions of WorldQuant BRAIN and Microsoft Qlib
for the cross-sectional ones. The authoritative signatures live in `dsl/registry.py`;
this table is the summary.

**Naming.** `ts_` marks the time axis (along dates, per asset), `cs_` the cross-section
(within `(date, sector)`), and no prefix means elementwise. The prefix makes the axis an
operator works on visible at a glance, which matters when reading GA output. Operators
are written in function form — `add`, `sub`, `mul`, `div`, `gt`, `lt` rather than
`+ - * / > <` — so the canonical text is unambiguous to parse.

`dsl/registry.py` is authoritative for the operator set and their signatures. It is not
reproduced here: a table in a document has no way to stay in step with a registry in
code, and this one had drifted to 47 operators while the registry held 57.

To read the current set:

```bash
.venv/bin/python -c "
from dsl import OPERATORS
for name, sig in sorted(OPERATORS.items()):
    print(f'{name:18} arity {sig.arity}  params {sig.params or \"()\"}')"
```

`T` is `Panel` or `MarketSeries`; shape is preserved, and a panel combined with a market
series broadcasts to a panel.

### Features

The DSL began with five price panels plus VIX. Twenty-five more are derived from adjusted
OHLCV at load time, so existing pinned snapshots gain them without a re-ingest.

| Group | Features | Computed in |
|---|---|---|
| Raw | `open` `high` `low` `close` `volume` | vendor |
| Price and turnover | `typical_price` `dollar_volume` `overnight_ret` `intraday_ret` `amihud_illiq` | `data/derived.py` |
| Daily variance | `pk_var` `gk_var` `rs_var` `yz_var` | `data/derived.py` |
| Technical indicators | `rsi` `macd_norm` `bollinger_pct_b` `bollinger_width` `atr_norm` `stochastic_k` `cci` `williams_r` `adx` `mfi` `cmf` `ultimate_osc` `aroon_osc` `donchian_pos` `obv_norm` `trix` | `data/indicators.py` |
| Market | `vix` | CBOE |

**Daily estimators are features; smoothing is the search's job.** Nothing derived takes a
window — the search supplies one with the window mutation it already has. That keeps the
operator set orthogonal, which is what makes the redundancy rules provable rather than
approximate. Recursive indicators (Wilder-smoothed RSI, ATR, ADX) are precomputed because
re-running their recursion inside a mutating tree is both slow and pointless.

Unbounded indicators are normalised before they reach the DSL — OBV by turnover, MACD and
ATR by price — because a `cs_rank` over a raw running total would rank market
capitalisation rather than accumulation.

### Admission rules
1. **Causal only.** Every time-series operator reads `[t-w+1, t]` and nothing later.
2. **Non-redundant.** No operator that is a short composition of others. The paper's
   `adv{d}` is `ts_mean(mul(close, volume), d)`; its `min(x,d)`/`max(x,d)` are `ts_min`/
   `ts_max`. An alias would give one computation two canonical forms and two hashes,
   defeating the population dedup the hash exists for.
3. **Meaningful in a sector-neutral cross-section.**

`ts_delay` is kept although derivable, because it is the cheapest possible test of the
causality invariant.

### Deliberately excluded
- **`indneutralize(x, g)`** — used by 18 of the 101. Sector-neutrality here is a property
  of the *language*, not an operator: an explicit neutraliser would let an expression opt
  into a different grouping, or none, breaking the guarantee the design exists to make
  unbreakable.
- **`scale(x, a)` at the root** — rescaling to a fixed L1 norm is portfolio construction,
  and root normalisation makes it a no-op. `cs_scale` is kept for use *inside* an
  expression, where it is not.
- **`==` on floats**, and **`exp`** (overflows on price input).

### Note for the GA
Monotone unary transforms — `log`, `sqrt`, `tanh`, `inverse` on positive input — are
invisible directly beneath `cs_rank`, since rank is invariant under them. They earn their
place deeper in a tree, so the search should avoid generating `cs_rank(log(x))` rather
than avoid the operators.

### Operator semantics — binding rules
- `min_periods == window`, strictly. No partial windows: they make early-history signals
  quietly different in distribution from the rest.
- Warm-up yields NaN. Never forward-fill across the start of history; never `fillna(0)`.
- Division by zero yields NaN, not infinity. `cs_rank` drops it downstream.
- Rolling windows count **rows, not calendar days** — sound only because the panel is
  aligned to a single shared exchange calendar, which is validated once at load.
- Every time-series operator is strictly causal over `[t-w+1, t]`. Enforced by a property
  test over random trees: perturbing data at `t+1..T` must leave the output at `t`
  bit-identical. That test is the leakage guarantee for the whole DSL.

## Conditional expressions: two budgets, not one

Deep boolean nesting is the main overfitting vector in formulaic genetic programming —
each branch carves history into cases, and enough of them memorise which episodes to
trade. The first attempt at containing it counted branching operators and comparisons
against a single cap.

That conflated two different risks. **A comparison feeding one consumer carves history
once; a comparison feeding a nested boolean tree carves it many times.** And because a
boolean value has no leaf — nothing in `FEATURES` produces one — every conditional
expression must spend a comparison before it begins. The cheapest legal
`trade_when(gt(a,b), x, lt(c,d))` therefore cost three against a budget of two, and five
operators became unreachable: `trade_when`, `xor`, `and`, `or`, `not`.

The budgets are now separate: at most two branching nodes, at most one connective, and
comparisons uncapped because their consumers already bound them. That admits
`where(and(gt, lt), x, y)` — the tightest genuinely-conditional form worth having — while
deeply nested boolean trees still die.

The same "booleans have no leaf" fact broke generation independently. Drawing children
blind and relying on the type check to reject mismatches works when most draws are the
right shape; for a boolean slot it essentially never succeeds. Boolean arguments are now
filled from the set of operators that can produce a boolean, which is the standard
strongly-typed-GP treatment (Montana 1995).

## Data source

### Settled
- **Price data provider: Tiingo** (via their REST API / tiingo Python package).
  Replaces yfinance (decided 2026-08-09). Chosen because it returns raw *and* adjusted
  OHLCV in the same payload, plus per-row `divCash` and `splitFactor` — which is what
  makes point-in-time price adjustment reconstructible (see "PIT adjustment policy"
  below). yfinance exposes only back-adjusted prices, which cannot be un-adjusted.
- **Universe: point-in-time S&P 500 membership, reconstructed from the Wikipedia
  S&P 500 component-change history** (resolves open question Q1, option (a)).
  Current-membership snapshots are not acceptable: backtesting a 2012 cross-section
  against the 2026 member list is look-ahead by construction and inflates results.
  The reconstructed membership populates the `in_universe` (date × asset) panel.

- **VIX: CBOE's published daily history CSV.** Tiingo's EOD coverage is US equities and
  mutual fund NAVs and carries no index data, so VIX is sourced independently.

## Sector reference data

**Sectors are time-varying.** The September 2018 GICS restructure created Communication
Services and moved twenty-three names into it from Information Technology and Consumer
Discretionary, alongside the whole of Telecommunication Services — Alphabet, Facebook,
Disney, Comcast and Netflix among them. A static map labels those names Communication
Services back to 2004, which ranks them against a peer group that did not exist and
leaves their real sectors short of members. The movers are recorded in
`data/reference/gics_2018_restructure.csv` and applied by `data/panels.py:sector_frame`.

Implemented in `data/universe.py` (+ `data/sic_gics.py`), producing committed reference
tables under `data/reference/`. Sectors resolve through three tiers, and **every row
carries a `source` tag**:

| Source | Confidence | Coverage |
|---|---|---|
| `manual` | authoritative — hand-curated, wins over everything | as filled |
| `wikipedia_gics` | authoritative — exact GICS sector | 503 current members |
| `edgar_sic_suggested` | **suggestion only**, never auto-applied | 91 historical names |

**Only the first two tiers enter the sector table.** SEC SIC codes are emitted as
suggestions into `sector_gaps.csv` for human confirmation, deliberately not written
straight through, for two reasons found empirically:

1. **Two-digit SIC groups are too coarse.** They placed Bio-Rad Laboratories in
   Information Technology and Acuity Brands (lighting) in Information Technology. A
   handful of four-digit overrides fix the observed cases, but the taxonomy does not
   align with GICS in general.
2. **Ticker reuse maps to the wrong company entirely.** EDGAR's ticker→CIK file resolves
   to the *current* registrant, so a delisted-then-reissued ticker silently returns a
   different issuer: `BEAM` (Beam Inc., spirits → Beam Therapeutics, biotech), `ADCT`
   (ADC Telecommunications → ADC Therapeutics), `APC` (Anadarko Petroleum → ARKO
   Petroleum). Every lookup is therefore name-checked against the issuer Wikipedia
   recorded, scored against the longer name so that neither a single shared token nor a
   one-word name subset counts as a match.

A wrong sector is worse than a missing one: it silently breaks the sector-neutrality
invariant for that name by ranking it against the wrong peer group. Missing sectors are
visible and block; wrong sectors are not.

## Tiingo coverage — audit results

Audited all 857 universe tickers against the live EOD API (2026-08-09). **Delisted
coverage is good and Q1(a) is viable**, but three defects must be handled in the Phase 2
ingest layer, and each is a leakage risk rather than an inconvenience.

### 1. Stale-price zombies — the serious one
When a name stops trading, Tiingo **carries the last close forward indefinitely with
`volume = 0`**. SVB Financial last really traded 2023-03-09 at 106.04; the API returns
that same close, unchanged, every day through 2026-07-31. 86 of 857 tickers show a
trailing run of zero-volume bars; 16 exceed 20 days and 3 exceed a year (XTO 659 days,
BJS 260, MHS 256).

A zombie is poison for this system: it never leaves the universe, and it shows exactly
zero return and zero volatility every day. A low-volatility or mean-reversion alpha would
load on it heavily, and a backtest would report the resulting "profit" as real.

**Decision: liquidity/staleness filtering is a universe-construction requirement, not a
refinement.** A name is out of the tradeable universe on date *t* unless it has non-zero
volume; a run of unchanged closes on zero volume terminates membership. This belongs in
the data layer, alongside point-in-time membership, not in any individual alpha.

### 2. Symbol identity, again
The universe is keyed on point-in-time tickers; Tiingo is keyed on the **current** symbol.
48 tickers returned no data, but most of their history exists under the successor symbol:
ACE→CB, KFT→MDLZ, GPS→GAP, TYC→JCI, ESV→VAL, COG→CTRA, TSO→ANDV, JOYG→JOY, and FNM→FNMA
(Fannie Mae still trades OTC). Phase 2 needs a **ticker → Tiingo-symbol map with date
validity**, which is the same underlying problem as the 11 unlogged renames.

Only NCR and Lehman (LEH/LEHMQ) appear genuinely absent.

Separately, Wikipedia writes class shares as `BRK.B`/`BF.B` while Tiingo expects
`BRK-B`/`BF-B`; normalising the separator recovers full history for both.

### 3. Metadata is not a delisting signal
The metadata endpoint 404s for some symbols that still return full price history (SIVB),
so it cannot be used to detect delisting. Membership end dates come from the reconstructed
index history and the volume filter, not from vendor metadata.

### Known gaps
- **354 historical sectors are filled but `suggested_unverified`.** All 857 names now
  resolve, but 354 came from a model-supplied fill in `sectors_manual.csv` awaiting human
  review, not from an authoritative source. The rule applied was *the company's GICS
  sector as of its last day in the index* — one consistent rule rather than an ad-hoc mix.
  Clear the `source` column on a row once it has been checked, which re-tags it `manual`.
- **Sector is time-varying in schema but static in data.** Rows carry
  `valid_from`/`valid_to`, but every automatically-resolved row spans all of history.
  The significant discontinuity this misses is the **September 2018 GICS restructure**
  that created Communication Services and moved large names out of Information
  Technology and Consumer Discretionary. Any backtest spanning 2018 has those names in
  the wrong sector beforehand until the reclassification is entered manually. Not
  auto-populated — reference data is never guessed at.
- **11 tickers are index renames, not removals** (`FB`→Meta, `PCLN`→Booking,
  `KORS`→Capri, `DLPH`, `HRS`, `LUK`, `TSO`, `COG`, `JEC`, `JOYG`, `SATS`). Wikipedia's
  changes table does not log renames, so reconstruction leaves them open forever and the
  old and new tickers both appear as members. Emitted to
  `data/reference/ticker_renames.csv` for completion.

### Membership reconstruction — validation
Reverse-applying the changes table from the current member list holds the universe at
**501–512 names across 2004+**, which is the sanity check that the table has no large
holes in that window. It is titled "selected changes" and *is* materially incomplete
before 2004 (408 rows back to 1976, against real turnover of ~20–25 names/year), which is
a second reason the history starts in 2004.

## Data ingestion plan (Tiingo)

### Endpoint and fields
Per-ticker EOD requests returning, per row: `date`, `open`, `high`, `low`, `close`,
`volume`, `adjOpen`, `adjHigh`, `adjLow`, `adjClose`, `adjVolume`, `divCash`,
`splitFactor` (where `splitFactor = splitTo / splitFrom`).

Ticker discovery uses Tiingo's daily-updated `supported_tickers.zip`.

### PIT adjustment policy — the central correctness decision
Vendor `adjClose` is **retroactively restated**: when a split or dividend occurs, the
entire prior history is re-adjusted. Tiingo explicitly advises re-downloading a ticker's
full history whenever `splitFactor != 1` or `divCash > 0`. Three consequences, all
correctness issues rather than conveniences:

1. **Store raw OHLCV + `divCash` + `splitFactor` as the source of truth.** Do not store
   `adjClose` as a primitive. Adjustment factors are *derived*, by accumulating only
   those corporate actions dated on or before *t*. A back-adjusted price level at date
   *t* embeds actions that had not yet happened at *t*; any operator over price levels
   (`ts_rank(close, 20)`, `sma(close, 20)`) built on vendor `adjClose` is therefore not
   point-in-time. Returns are largely immune (the factor cancels in the ratio),
   price-level operators are not.
2. **Cache invalidation cannot be naive incremental append.** The ingest layer must
   detect a nonzero `divCash` or non-unit `splitFactor` in newly fetched rows and
   refetch that ticker's full history.
3. **Panels must be snapshotted with an as-of stamp.** The same alpha evaluated in
   January and in June will otherwise see different adjusted series, which breaks the
   reproducibility guarantee the Postgres alpha library (Phase 6) is meant to provide.
   Stored metrics are only meaningful alongside the data-snapshot version they were
   computed on.

### Ingest mechanics
- Per-ticker REST calls (no multi-symbol batch endpoint), so ingest is N calls plus a
  local cache under `data/cache/` — gitignored, treated as reproducible-from-source.
- Requires `TIINGO_API_KEY` from the environment. Never committed. CI must not depend on
  it: Phase 1 operator tests run against synthetic fixtures and stay network-free.

## Downstream impact of the yfinance → Tiingo change

Flagged from the Phase 1/2 design. Items 1, 2 and 6 are blocking.

1. **`sector` has lost its assumed source (blocking).** The Phase 1 schema assumed
   yfinance's `.info['sector']` (Yahoo's ~11-sector taxonomy). Tiingo EOD has no
   equivalent. Open question Q2 escalates from "is Yahoo's taxonomy good enough?" to
   "where does sector data come from at all?" This affects the DSL's core semantics, not
   just the data layer: `cs_rank` groups by sector by construction.
2. **`vix` has lost its assumed source (blocking).** The `MarketSeries` feature assumed
   `^VIX` via yfinance. Needs CBOE (or equivalent) instead.
3. **`adj_factor` schema field is superseded.** The single `adj_factor` column in the
   Phase 1 schema is replaced by raw `divCash` + `splitFactor` per row, with factors
   derived at load time per the PIT policy above. This is a strict improvement and the
   main reason the source change is worth making.
4. **Ingest is no longer batched.** `yf.download([...])` fetched many tickers per call;
   Tiingo is one call per ticker. Phase 2 gains a rate-limited, incremental, cached fetch
   loop, and a longer cold-start runtime.
5. **Secrets management is newly required.** yfinance needed no credentials.
6. **Delisted-ticker coverage is unverified (blocking).** Tiingo's public EOD
   documentation does not state whether delisted tickers are retained. The entire value
   of decision Q1(a) depends on it — without delisted history there is no point-in-time
   universe and survivorship bias returns. Verify against the live API using known
   delistings before committing to Phase 2.
7. **Free-tier quota may be insufficient.** Reported free-tier limits (~500 unique
   symbols/month, plus daily request caps that appear to have changed recently) are below
   what a 20-year point-in-time S&P 500 universe needs — historical membership plus
   delistings is on the order of 1,000+ distinct tickers. Likely a paid-tier decision.
   Confirm current limits directly with Tiingo; published third-party figures are
