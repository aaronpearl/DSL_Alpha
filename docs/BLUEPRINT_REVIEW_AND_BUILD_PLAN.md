# Review of the Discovery/Dashboard/Server Blueprint, and the Build Plan

**Reviewed:** `docs/ALPHA_DISCOVERY_SERVER_AND_DASHBOARD_MASTER_BLUEPRINT.md` (1,876 lines, 32 work
packages, 10 proposed search algorithms)
**Review date:** 2026-08-16
**Revision:** 2 — corrections applied after external review of revision 1. See §8.
**Progress:** the local track (W2–W8, W11, W12, W14, W16–W18, W23) is built and committed.
W15 and W1 are next and need rented compute. W23 instrumented the run, which is what makes
W15 checkable rather than a one-off: the campaign now reports its own cost per candidate in
the same unit the benchmark predicts.
**Status:** active build list for the next phase. Supersedes the blueprint where they differ.

Precedence, unchanged in shape:

```
docs/CONFORMANCE.md  >  THIS DOCUMENT  >  docs/AUDIT_REVIEW_AND_RENOVATION_PLAN.md
                     >  docs/ALPHA_DISCOVERY_..._BLUEPRINT.md  >  docs/BLUEPRINT.md
```

The renovation plan stays authoritative for Stages B–E of the correctness work; this governs the
discovery engine, the dashboard and server execution.

## 0. The verdict in one paragraph

**The blueprint is good and mostly survives.** It is more careful than the system it describes: it
refuses to lower a gate to manufacture acceptances, it treats the search process itself as the thing
being multiple-tested, and it insists no proposal engine may validate its own output. Those are the
right instincts and they are adopted wholesale. What changes is **scope** — ten algorithms become
three — and several specific technical positions. One of its findings has also expired and must be
re-earned before anything is built on it.

## 1. Decisions this plan is built on

| | |
|---|---|
| Order | **Engine → server → GUI** |
| Engines built | **Random + corrected GP + MAP-Elites challenger.** LLM proposals as a later fourth |
| Existing code | **Evolve behind version flags**, not rewrite |
| Pace | **Steady and verified** — failing test first, measurement after |
| Objective | Scalar now; Pareto as a versioned variant |
| Alignment finding | **Regenerate the corpus and test it properly** |
| Holdout | **One claim, ever**, at the end |
| Compute | Hourly cloud, $1–3/hr, **£100–150/month** |
| Dashboard | Read-only v1; FastAPI + Jinja2 + HTMX + SSE |
| Grammar | Fix generation first; add operators sparingly afterwards |
| Success | **A defensible answer either way** — a measured zero counts |

## 2. Adopted without change

The blueprint's load-bearing ideas, which I have nothing better to offer than:

- **One evaluator, many proposal engines** (§4.1). The generator proposes and never validates itself.
- **Random search as a first-class algorithm** (§4.2), not the GP's else-branch. The system has never
  had this baseline. See §3.7 — there is now direct evidence it is needed.
- **Productive typed grammar** (§4.3), recording *realised* against *configured* frequency.
- **Gate ledger with explicit states** (§2.2): `PASS / FAIL / NOT_REACHED / NOT_APPLICABLE /
  INSUFFICIENT_DATA / ERROR`. "Null is not a gate state" is exactly right.
- **Fail-closed threshold provenance** (§2.4). Thresholds stamped `2026-08-09` against candidates
  validated on `2026-08-15` is a live defect, and "the dates are close" is not a policy.
- **Immutable experiment registry** (§11.1) with a definition hash stored on the run.
- **The threat-model table** (§11) as the release checklist — see §3.5 on how rows are labelled.
- **Model ladder** (§10) with dates as the sampling unit and fold-local preprocessing.
- **Read-only dashboard** (§13–15). Killing it cannot disturb a search.
- **The refusal** (§4.8) to let an LLM see validation outcomes and iterate.

## 3. Where this plan differs

### 3.1 Ten algorithms become three — **CHANGED**

§9.1 lists ten competitors. Three are built: **typed random search**, **corrected GP**, and
**MAP-Elites as the single challenger**. LLM proposals join as a fourth once the harness can judge
them fairly.

The reason is **engineering scope, compute, and meta-selection** — not a claim that engines and
individual candidates carry equivalent statistical weight. The dominant multiple-testing burden is
the millions of evaluated expressions and the researcher decisions around them; comparing ten engines
adds a **model-selection layer** on top of that, which is a real but distinct cost. Ten engines also
mean ten partially-implemented engines, unequal candidate budgets, and no way to attribute a win.

Concretely, three engines minimise engineering and meta-selection complexity while establishing the
essential baselines. Every candidate attempt still enters the discovery ledger, and the choice of
algorithm is itself preregistered and made on reusable validation — **never on the final reserve**.

### 3.2 MAP-Elites is a challenger that must win — **CHANGED**

§4.5 recommends MAP-Elites on conceptual grounds, and the conceptual argument is strong: a library of
near-duplicates is this repository's existing failure mode, and §3.7 shows it happening right now.

The supporting evidence is thinner than a default position needs, and must be cited precisely:

> [*Diverse Approaches to Optimal Execution Schedule Generation*](https://arxiv.org/pdf/2601.22113)
> (2026) reports that MAP-Elites achieved superior in-sample performance and *"failed to generalize
> to out-of-sample scenarios"*, while noting that **larger configurations performed better** when
> extrapolating to different market conditions.

Two caveats that revision 1 of this document omitted and which materially weaken the transfer:

1. **The domain is optimal execution scheduling, not formulaic alpha discovery.** Different search
   space, different objective, different generalisation question.
2. **The failure was scale-dependent.** Small configurations generalised poorly; larger ones improved.

Alongside that, the general QD critique is structural rather than empirical: behaviour descriptors
mean a large share of the evaluation budget is spent away from the best-performing solutions.

So the honest status is **"promising, justified challenger; not the default"** — not "MAP-Elites
probably does not work." It is promoted if and only if it improves the frontier of *validated,
non-redundant, implementable* alpha per unique evaluation and per CPU-hour. **Filling more archive
cells is not winning.**

**Confound control.** The comparison runs three arms so the archive is isolated from everything else:

```
corrected GP
corrected GP + the same random-immigrant rate as MAP-Elites
MAP-Elites using the identical GP variation operators
```

Without the middle arm, MAP-Elites could win on better seeding or diversity handling rather than on
the archive.

**Descriptors.** Two, not seven, preregistered and computed on **training data only**: turnover (or
signal persistence) and effective lookback/holding behaviour. Before the expensive bake-off, run an
**archive-occupancy simulation**: if most cells are empty, or nearly every candidate lands in a few,
the descriptors or bin boundaries are wrong and the bake-off would measure nothing.

### 3.3 The cost model needs a formula, not a number — **CHANGED**

§17 assumes $1–3/hour and never compares against a dedicated machine. Measured:

| | Spec | Price |
|---|---|---|
| Hetzner AX102 (dedicated) | 16c/32t Ryzen 9 7950X3D, 128 GB DDR5, 2×1.92 TB NVMe | ~€104–124/month |
| Hetzner CCX53 (cloud) | 32 vCPU, 128 GB | €192.49/month, €0.3085/hour |

On a CPU-bound parallel benchmark the dedicated box was ~2.5× better cost-per-performance, and
Hetzner raised cloud prices three times during 2026.

**The break-even is not one number.** Revision 1 said "40–50 hours/month", which is only true at the
expensive end of the hourly range:

```
H_breakeven = monthly_dedicated_price / hourly_price
```

| Monthly | Hourly | Break-even |
|---:|---:|---:|
| $125 | $1 | 125 h |
| $125 | $2 | 62.5 h |
| $125 | $3 | 41.7 h |
| $150 | $2 | 75 h |
| $100 | $3 | 33.3 h |

And hours are not comparable across machines — a $3/hour box may finish in fewer hours than a $1/hour
one. The decision metric is **cost per 10,000 unique candidates**, and ultimately **cost per viable
validated candidate**. Every campaign records both.

Hourly remains right for bursty use and allows renting a larger box for a bake-off.

### 3.4 The bake-off estimate is an estimate, not a quote — **CHANGED**

Costed with the blueprint's own `t_c ≈ 1.3 s`:

```
100,000 × 1.3 s              = 36.1 CPU-hours per seed per method
× 10 seeds × 3 methods       = 1,083 CPU-hours
at 32 workers, η = 0.75      = ~45.1 wall-hours
at $2/hour                   = ~$90        (ten methods: ~150 h, ~$301)
```

The arithmetic is correct; the **inputs are not yet measured**. It assumes every candidate costs 1.3 s
on rented hardware, all 100,000 are full evaluations, cache hits are converted to equivalents, 32
workers fit in memory, η really is 0.75, crowding and selection stay subdominant, database and
checkpoint time stay small, validation is excluded, nothing fails or restarts, the instance really is
$2/hour, 32 threads yield ~32 useful workers, and thermal or memory-bandwidth limits do not bite.

**Therefore this plan does not claim "the bake-off costs $90."** It claims: *under the current local
candidate-time assumption the central estimate is ~45 server-hours and ~$90 at $2/hour, and W15 must
replace every input with measured server throughput, RSS and effective parallelism before W1 is
authorised at scale.* That is why W15 precedes W1 — see §4.

**Two of those inputs are now measured, and one of them is wrong (2026-08-16).** On the
`2026-08-15` panel a candidate costs **2.32 s** single core at raw IC, not 1.3 s — the old figure was
taken on the six-feature panel and the feature set is now thirty. The factor-orthogonal default costs
more again. A loaded context is **0.54 GiB**, so at `TRANSIENT_FACTOR = 1.8` a worker needs about
1 GiB and "32 workers fit in memory" requires ~31 GiB rather than being free.

Taken alone, the corrected `t_c` moves the central estimate from ~$90 to **~$160 at $2/hour**, before
anything else on that list is measured. The remaining inputs — η, restarts, database time, thermal
limits — are now instrumented rather than assumed: every campaign records seconds, scoring share and
pool efficiency per generation, and `python -m research timing --rate <$/hour>` reports the same
`$/10k candidates` unit the benchmark does, so the prediction and the outcome are directly
comparable. W15 still runs first; it now has something to be checked against.

### 3.5 Stage A threats are controlled, not closed — **CHANGED**

Revision 1 said Stage A "discharged" five rows of the §11 threat table. That wording is wrong and
dangerous. A threat model is a list of **invariants future changes must preserve**, not a to-do list
that shrinks.

Rows are labelled with one of:

```
OPEN REMEDIATION       still needs implementation
CONTROLLED INVARIANT   implemented, regression test present, currently conformant
BLOCKED VERIFICATION   cannot yet be fully verified
ACCEPTED RESIDUAL RISK deliberately not eliminated, with a reason
```

Five rows are now **CONTROLLED INVARIANT**, with the test that holds them:

| Threat | Control | Test |
|---|---|---|
| direct lookahead | causal outlier mask, same-day evidence only | `tests/test_causality_panels.py` |
| warm-up leakage | full-history warm-up prefix, masked | `tests/test_warmstart.py` |
| label overlap | purge by configured horizon, splits and folds | `tests/test_search.py`, `test_ensemble_nested.py` |
| ensemble leakage | nested forward folds, disjoint selection/reporting | `tests/test_ensemble_nested.py` |
| omitted costs / constraint breakage | projection after every transform, NAV identity | `tests/test_constraints.py`, `test_self_financing.py` |

A new operator, splitter, panel builder or backtest path can reintroduce any of them. The tests are
what make the label true, and they stay.

### 3.6 Deferred **proposal engines** and retained **statistical methods** are different lists — **CORRECTED**

Revision 1 listed "DSR" among deferred engines meaning *Deep Symbolic Regression*. In a document
where **DSR also means Deflated Sharpe Ratio** — which this repository implements in
`backtesting/metrics.py` and uses in Tier 2 — that abbreviation collision could get a live statistical
control deleted. The two lists are now separate and the abbreviation is banned in this document.

**Deferred proposal engines:** AlphaGen-style reinforcement learning, RiskMiner-style MCTS, Deep
Symbolic Regression, LLM-guided MCTS, lexicase GP, island GP.

**Retained statistical methods, unaffected by engine scope:** Deflated Sharpe Ratio, PBO/CPCV,
White's Reality Check, Hansen SPA, false-discovery procedures. These stay in Tier 2 regardless of how
many engines exist. Complete trial accounting is precisely what makes a defensible Deflated Sharpe
calculation possible.

### 3.7 The search may not be searching — **NEW FINDING**

A corrected-code campaign stored 49 candidates; all 49 were rejected at the out-of-sample IC gate.
Reading the hall of fame:

| Observation | Value |
|---|---|
| Top-20 expressions that are a **bare feature or a single operator on one** | 15 of 20 |
| Single-node expressions in the top 20 | `stochastic_k` (+0.0590), `cmf` (+0.0476) |
| Training ICIR sign | **negative for all 20** while fitness is positive for all 20 |
| Feature concentration in the top 20 | `cmf` ×5, `williams_r` ×3, `stochastic_k` ×3, `donchian_pos` ×2 |
| `validation_monotonicity` | `None` for all — correct, none reached that gate |

Three things follow.

**The GA is largely ranking the feature set, not composing.** If bare `stochastic_k` and `cmf` reach
the top of the hall of fame, the crossover and mutation machinery is adding little over "sort the ~30
derived features by fitness." That is a direct argument for W8/W9: the random-versus-GP comparison is
not a formality, and there is now reason to expect GP may not win.

**The library is a technical-indicator monoculture**, which is exactly the failure MAP-Elites targets
— strengthening the case for keeping it as the challenger.

**Fitness is positive while every training ICIR is negative**, because fitness takes an absolute
magnitude and orientation is handled separately. That is by design, but it means the headline table
shows a sign-homogeneous population without saying so, and it is the same objective/gate divergence
§2.3 of the blueprint flagged — now visible on corrected code. It is a **hypothesis for W1**, not a
result: n=49, one seed, one campaign, selected into the hall of fame.

## 4. Work packages and execution order

Numbering is stable for reference; **execution follows the dependency graph below, not the numbers.**

```
LOCAL TRACK (no rented compute)
  W2 productive grammar → W6 corrected GP → W7 fingerprints → W8 random search
  W3 gate ledger → W4 threshold provenance → W5 experiment registry
  W11 perturbation diagnostic · W12 monotonicity redesign · W16 telemetry

COMPUTE PREPARATION
  W14 minimal server kit  →  W23 run timing  →  W15 one-hour benchmark
                             ↑ so the campaign      ← replaces every cost input
                               can be priced too

SCIENTIFIC EXPERIMENT (needs W15's measurements, and frozen corpora from W2/W6/W8)
  W1 objective/gate alignment

THEN
  W9 random vs corrected GP  →  W10 MAP-Elites challenger  →  W13 recalibrate gates

GUI (after the engine settles, so it is not built against a moving schema)
  W17 data layer → W18 pages/API → W19 private access

FINALLY
  W20 pool → W21 Tier 2 → W22 one holdout claim
```

### Engine

| # | Package | Accept when |
|---|---|---|
| **W1** | **Objective/gate alignment.** **Freeze the corpora first** — one large pure-random typed corpus, one stratified sample from corrected-GP runs — then score the *same expressions* under raw-IC-first, dual, and residual-matched contracts. Freezing is what separates scoring behaviour from search behaviour; letting each objective generate its own population confounds the two. Report rank correlation, family-clustered bootstrap intervals, top-1%/5%/10% overlap, train→validation decay, validation survival, relationships conditional on family/complexity/turnover/coverage, whether orientation explains any negative correlation, and whether raw and residual select economically different signal classes. | A written result across ≥10 seeds. **No gate is lowered.** |
| W2 ✅ | Productive typed grammar; typed priors for constants, features, windows. | **Done.** Deviation from uniform 0.345 → 0.150; connectives 0.30% → 2.22%; zero non-panel roots. |
| W3 ✅ | Gate ledger, one row per candidate/gate with the status enum. | **Done.** Seven statuses; an unmeasured status carrying a value raises. Reproduces the 124-candidate funnel. |
| W4 ✅ | Threshold provenance: full version key, fail-closed loader. | **Done.** Eleven context fields; the live 2026-08-09 vs 2026-08-15 mismatch now fails closed. |
| W5 ✅ | Experiment registry; run stores the definition hash. | **Done.** Definition hashed before the run; post-hoc edits refused; unregistered runs labelled exploratory. |
| W6 ✅ | Corrected GP: reproduction rates summing to one, elite *fraction*, the six uncalled `evolve` parameters wired or removed. | **Done.** Random immigrants were unreachable at 0.6+0.45; rates are now a validated distribution and elites a fraction. |
| W7 ✅ | Candidate fingerprints over AST, evaluator semantics, data/factor identity, target, code version. | **Done.** Eight components, none with a default. |
| W8 ✅ | Typed random search + candidate ledger. | **Done.** Budget counts distinct expressions; deterministic per seed. |
| **W9** | **Bake-off: random vs corrected GP**, equal unique-candidate and CPU budgets. | Full uncertainty and cost table across all 10 seeds. **If GP does not beat random, that is the result.** |
| W10 | MAP-Elites challenger with the three-arm confound control of §3.2. | Wins on validated non-redundant alpha per unit compute, or is disabled with a recorded negative result. |
| W11 ✅ | Perturbation-robustness diagnostic — see §5. | **Done.** Zero impossible bars at 3× volatility, Gaussian and heavy-tailed. |
| W12 ✅ | Monotonicity redesign: explicit states, bucket Spearman, adjacent consistency, dependence-aware spread inference. | **Done.** Within-sector buckets, adjacent consistency, block-bootstrap interval, seven states. |
| W13 | Recalibrate gates on the winning engine: random-expression **and** shuffled-target nulls, thousands of samples, bootstrap intervals. | Exact provenance and intervals stored. No holdout. |

### Server

| # | Package | Accept when |
|---|---|---|
| W14 ✅ | Container and deploy kit; backup and restore drill. | **Done.** Dockerfile, Compose, `deploy/benchmark.sh`, `deploy/runbook.md`. Restore drill still needs a real host. |
| **W15** | **Rent one hour and benchmark before committing.** Fixed 10,000-candidate corpus; measure `t_c`, throughput, RSS and η at W = 1,2,4,8,…; verify hashes. | Worker count at the measured efficiency knee. **Every §3.4 input replaced by a measurement.** Cost per 10,000 unique candidates recorded. |
| W16 ✅ | Structured telemetry: events, resource sampling, per-generation aggregates, redaction, bounded writes. | **Done.** Bounded append-only sink; failures cannot raise into the scoring loop. |
| W23 ✅ | **Run timing.** Per-generation seconds and phase split, per-candidate worker cost and pool efficiency, per-cycle duration, per-gate validation cost; `python -m research timing` reports `$/10k candidates`. | **Done.** Measured `t_c` = 2.32 s against the 1.3 s assumed here, and 0.54 GiB per context. Timing cannot change a result (same seed, identical output) and cannot block a run (a sink whose every write fails still completes the campaign). |

### GUI

| # | Package | Accept when |
|---|---|---|
| W17 ✅ | Read-only data layer: dedicated role, typed responses, bounded queries, statement timeout. | **Done.** Keyset pagination, allowlisted sort, statement timeout on every query. |
| W18 ✅ | Pages and API: all GET routes, SSE with replay, overview/live/explorer/funnel. | **Done.** Route table exposes only GET and HEAD; SSE replays from `Last-Event-ID`; expressions reach the DOM as text nodes. Diversity and system pages remain. |
| W19 | Private access: Tailscale Serve or SSH tunnel, loopback binding, CSP, redaction. | No public listener, no exposed database, no secret in any response. |

## 5. Perturbation robustness must produce valid market data — **NEW**

[AlphaEval](https://arxiv.org/html/2508.13174v1) proposes five evaluation dimensions; the blueprint
covers four, omitting robustness to input perturbation. Adding it is cheap and targets the fragility
this system keeps rediscovering — but **naive Gaussian noise on raw OHLCV produces impossible bars**:
`high < low`, negative prices, negative volume, broken adjustment relationships. Heavy-tailed noise
makes this worse, and a "robustness" score computed on impossible data measures nothing.

Requirements:

- perturb **normalised returns**, not raw price levels; **log volume**, not volume;
- preserve `low ≤ min(open, close) ≤ max(open, close) ≤ high` after perturbation;
- correlate perturbations across features that are genuinely correlated;
- scale noise by a **training-only** volatility estimate;
- hold missingness masks fixed in one test and perturb them deliberately in a separate one;
- separate ordinary measurement noise from regime shock;
- repeat over several deterministic seeds and **report a distribution, not one number**.

Outputs: median and 5th-percentile rank fidelity, sign-flip rate, top-decile membership stability,
IC degradation, turnover change, coverage change.

## 6. Seed discipline — **NEW**

"Ten seeds" means **ten complete repetitions of the same algorithm and configuration with only the
random seed changed**. A seed is not an alpha, not a fold, and not a holdout. The reporting rule is
that a campaign yielding `[5,0,1,0,3,0,0,2,0,1]` is reported as *median 0.5, mean 1.2, range 0–5, 5 of
10 seeds non-zero* — never as "the algorithm found five."

Seeding `random.seed()` is not sufficient. The following must all derive deterministically from one
campaign seed, and each must be stored in the experiment record:

```
campaign seed
    ├── generation RNG          (numpy.random.default_rng)
    ├── worker 0..n RNG         (distinct streams — no two workers share one)
    ├── bootstrap / calibration RNG
    ├── model-training seed     (sklearn random_state, LightGBM)
    └── null-sampling RNG
```

Also pinned, because they silently break reproducibility: `PYTHONHASHSEED`, BLAS thread count (set to
one so N processes do not each spawn a pool), and any parallel reduction order that is not
associativity-safe.

**Best-seed reporting is rejected by policy.** A result quoting one seed is incomplete, not optimistic.

## 7. Not building, and why

| Item | Reason |
|---|---|
| NSGA-II as the default objective | A **selection strategy around the common GP machinery**, not a separate generation engine. Becomes a versioned variant after W1 — five objectives risk making almost everything nondominated, leaving selection driven mostly by crowding distance. |
| Island GP | Deferred until corrected GP beats random. **Islands run fine on one host** (four islands × eight workers on a 32-worker box); revision 1 wrongly said they need several machines. The real costs are migration topology/interval/migrant selection, deduplication, extra checkpoint state, and harder attribution. |
| Lexicase selection | Plausible for regime specialists; another variant against a budget that fits three engines. |
| Deep Symbolic Regression, AlphaGen-style RL, RiskMiner-style MCTS | Preprint results on different universes and governance regimes. Not proof of transfer. **See §3.6 — this does not touch the Deflated Sharpe Ratio.** |
| Neural ensemble models | The ladder stops at boosting until a linear baseline is beaten. |
| Population 3,000 | Measure the 800–2,000 plateau first. |
| LLM proposal engine | Fourth, after random-vs-GP has an answer — otherwise there is no baseline to judge novelty or yield against. |

## 8. What changed in revision 2

Applied after external review. Recorded so the disagreements are visible rather than silently merged.

| # | Correction | Accepted |
|---|---|---|
| 1 | Three-engine rationale reworded around engineering/compute/meta-selection rather than treating each engine as one alpha trial | **fully** |
| 2 | Bake-off cost framed as a central estimate pending W15, not a quote | **fully** |
| 3 | Break-even given as a formula with a table, not a universal 40–50 hours | **fully** |
| 4 | W1 freezes its corpora before comparing scoring contracts; two corpora; analyses enumerated | **fully** |
| 5 | MAP-Elites citation corrected | **partly** — the paper *does* state "failed to generalize to out-of-sample scenarios", verified against the source, so that wording is the authors'. What revision 1 omitted, and what is now stated, is that the domain is **optimal execution scheduling rather than alpha discovery** and that **larger configurations performed better**. Both materially weaken the transfer, and the status is now "promising, justified challenger". |
| 6 | Perturbations must be feature-aware and produce valid market data | **fully** |
| 7 | Stage A threats labelled CONTROLLED INVARIANT, not closed | **fully** |
| 8 | Deflated Sharpe Ratio separated from deferred proposal engines; abbreviation collision removed | **fully** |
| 9 | Islands do not require multiple machines | **fully** |
| 10 | NSGA-II is a selection strategy, not a generation engine | **fully** |
| 11 | W15 precedes W1; explicit dependency graph | **fully** |
| 12 | Seed discipline section added (§6) | **fully** — this was absent from revision 1 and from the blueprint |
| 13 | §3.7 added from the 49-candidate campaign | new finding, not from the review |

## 9. Verification

1. Full suite green at every package; **909 passing** is the floor.
2. Reference alphas keep recovering — the canary for every data or evaluator change.
3. `python -m validation.survivorship` re-run after any data change; above a 10% shift, buy the
   governed universe.
4. Every bake-off reports **all** seeds and intervals (§6).
5. Every campaign reports wall time, CPU-hours, dollars, and cost per 10,000 unique candidates.
6. No gate threshold is loosened to produce acceptances.

## 10. Open

| Question | Needed by |
|---|---|
| Which cloud provider and instance shape | before W15 |
| Whether W1's result changes the objective before W9 runs | after W1 |
| Governed universe purchase | after Stage C, per the renovation plan |
