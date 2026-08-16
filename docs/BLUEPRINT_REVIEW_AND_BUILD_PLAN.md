# Review of the Discovery/Dashboard/Server Blueprint, and the Build Plan

**Reviewed:** `docs/ALPHA_DISCOVERY_SERVER_AND_DASHBOARD_MASTER_BLUEPRINT.md` (1,876 lines, 32 work
packages, 10 proposed search algorithms)
**Review date:** 2026-08-16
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
three — and three specific technical positions where recent evidence points elsewhere. One of its
findings has also expired and must be re-earned.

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

These are the blueprint's load-bearing ideas and I have nothing better to offer:

- **One evaluator, many proposal engines** (§4.1). The generator proposes and never validates itself.
  This is the architecture; everything else is a plug-in.
- **Random search as a first-class algorithm** (§4.2), not the GP's else-branch. GP must beat it per
  unique evaluation or its complexity is unearned. The system has never had this baseline.
- **Productive typed grammar** (§4.3) — sample only productions that can terminate within the
  remaining depth, and record *realised* against *configured* frequency.
- **Gate ledger with explicit states** (§2.2): `PASS / FAIL / NOT_REACHED / NOT_APPLICABLE /
  INSUFFICIENT_DATA / ERROR`. "Null is not a gate state" is exactly right, and `sign_agrees`
  defaulting to `True` while orientation is null is a live instance of the bug.
- **Fail-closed threshold provenance** (§2.4). The observed mismatch — thresholds stamped
  `2026-08-09`, candidates validated on `2026-08-15` — is real, and "the dates are close" is not a
  policy.
- **Immutable experiment registry** (§11.1) with a definition hash stored on the run.
- **The threat-model table** (§11) as the release checklist.
- **Model ladder** (§10) with dates as the sampling unit and fold-local preprocessing.
- **Read-only dashboard** (§13–15). No mutation routes, no Docker socket, killing it cannot disturb a
  search.
- **The refusal** (§4.8) to let an LLM see validation outcomes and iterate. That converts validation
  into training through conversation.

**Note:** Stage A already discharged five rows of the §11 threat table — direct lookahead (A.1),
warm-up leakage (A.2), label overlap (A.5), ensemble leakage (A.6) and omitted-cost/constraint
handling (A.7/A.8). The blueprint examined this branch but still lists them as open. They are
controlled and have adversarial tests; the checklist should mark them so effort does not go there
twice.

## 3. Where this plan differs

### 3.1 Ten algorithms become three — **CHANGED**

§9.1 lists ten competitors. Building and calibrating ten engines is not a research programme, it is a
decade. More importantly it is statistically self-defeating: every algorithm variant is a trial in the
same ledger the blueprint correctly insists on, so ten engines inflate the multiple-testing burden
that the whole document exists to control.

Built: **typed random search**, **corrected GP**, **MAP-Elites as the single challenger**. LLM
proposals join as a fourth once the harness can judge them fairly. NSGA-II becomes a versioned variant
of the objective rather than an engine. Islands, lexicase, DSR, RL and MCTS are recorded as not built,
with the reason, so nobody reopens them as oversights.

### 3.2 MAP-Elites is a challenger that must win — **CHANGED**

§4.5 recommends MAP-Elites on conceptual grounds — and the conceptual argument is sound, since a
library of near-duplicates is this repository's existing failure mode. The evidence is weaker than the
recommendation implies:

- A 2026 study applying MAP-Elites to financial execution evaluated **128,000 candidate policies over
  5.5 hours** and reported in-sample improvements that **failed to generalise**.
- The general QD critique is structural: behaviour descriptors mean "a large part of the evaluation
  budget [is] not focused on finding the best performing solution."

So it enters as the one challenger, under the fixed-budget bake-off, and is disabled with a recorded
negative result if it does not produce more validated, diverse, implementable candidates per unique
evaluation. The blueprint's own warning against "an almost-empty combinatorial grid" is doubled: start
with **two** descriptors, not seven.

### 3.3 The cost model is missing its comparison — **CHANGED**

§17 assumes $1–3/hour and never compares hourly cloud against a dedicated machine. Measured:

| | Spec | Price |
|---|---|---|
| Hetzner AX102 (dedicated) | 16c/32t Ryzen 9 7950X3D, 128 GB DDR5, 2×1.92 TB NVMe | **~€104–124/month** |
| Hetzner CCX53 (cloud) | 32 vCPU, 128 GB | €192.49/month, €0.3085/hour |

On a CPU-bound parallel benchmark the dedicated box was **~2.5× better cost-per-performance**, and
Hetzner raised cloud prices three times during 2026.

Hourly is still the right choice **for this usage pattern** — bursts of a few hours, not continuous
occupancy — and it allows renting a larger box for a bake-off. But the break-even must be stated
rather than assumed: at £100–150/month and $1–3/hour, that is **roughly 40–50 hours per month**. A
single ten-seed bake-off can consume 20+. Every campaign reports its cost so the crossover is visible
when it arrives.

### 3.4 The bake-off must be sized to the budget — **CHANGED**

§9.2 specifies 100,000 unique full-fidelity equivalents per seed, ten seeds, ten methods. Costed with
the blueprint's own `t_c ≈ 1.3 s`:

```
100,000 x 1.3 s                   = 36 CPU-hours per seed per method
x 10 seeds x 3 methods            = 1,083 CPU-hours
at 32 threads, eta = 0.75         = ~45 wall-hours
at $2/hour                        = ~$90
```

Three methods fit the budget with room to spare. **Ten methods would not** — about $300 and 150
wall-hours, before any rerun. This is the concrete reason §3.1 cuts the engine list, and it is the
kind of arithmetic the blueprint asks for but does not perform on its own specification.

### 3.5 One evaluation dimension is missing — **ADDED**

[AlphaEval](https://arxiv.org/html/2508.13174v1) proposes five dimensions for judging mined alphas:
predictive power, temporal stability, **robustness to market perturbations**, financial logic, and
diversity entropy. The blueprint's objective set (§6.2) covers four.

Perturbation robustness — inject noise into the inputs, Gaussian and heavy-tailed, and measure how
much the ranking moves — is cheap, needs no new data, and targets exactly the fragility this system
keeps rediscovering (window sensitivity, sign instability, single-regime edges). It is added as a
reported diagnostic, and as a candidate objective only if it proves to carry information the existing
stability terms do not.

### 3.6 The alignment finding has expired — **CORRECTED**

§2.3 is the blueprint's most consequential claim: search fitness correlates **−0.29** with validation
ICIR, so the search may be optimising the wrong proxy for its own first gate.

The 124 candidates that evidence rests on **no longer exist** — the library was reset after Stage A,
correctly, because every row was scored through the defects Stage A fixed. The finding was in any case
descriptive: n=124, selected, one period, shared formula families, as the blueprint itself says.

So this is a **prerequisite, not a result.** W1 below regenerates a larger predeclared corpus on
corrected panels and scores it under all three contracts. Nothing about the objective changes until
that returns. This is the single most important experiment in the plan, because it decides what the
engine spends the next several months optimising.

## 4. Work packages

Engine → server → GUI, as decided. "Local" is fixture work on the Mac; "server" needs rented compute.
Every package starts with a failing test or frozen characterization, and ships behind a version flag
so a losing idea is disabled rather than un-written.

### Engine

| # | Package | Accept when | Where |
|---|---|---|---|
| **W1** | **Objective/gate alignment experiment.** Regenerate a predeclared corpus on corrected panels; score under raw-first, dual, and residual-matched contracts without changing the set. | A written result across ≥10 seeds with bootstrap intervals clustered by family. **No gate is lowered.** | server |
| W2 | Productive typed grammar. Productivity table by return type and remaining depth; typed priors for constants, features, windows. | Zero avoidable type-invalid trees; realised vs configured frequency reported. | local |
| W3 | Gate ledger. One row per candidate/gate with status enum, metric, threshold ID, reason, timings, version. | The default-boolean trap is impossible; no unevaluated value renders as measured. | local |
| W4 | Threshold provenance. Full version key; fail-closed loader. | A snapshot mismatch blocks validation with an actionable error. Override needs a versioned policy, never a CLI flag. | local |
| W5 | Experiment registry. Immutable `experiment_definition`; run stores its hash. | An exploratory analysis cannot silently become confirmatory. | local |
| W6 | Corrected GP. Reproduction rates that sum to one, elite fraction as a fraction, the six uncalled `evolve` parameters wired or removed. | Seeded reproduction rates within tolerance; every parameter has a caller and a CLI flag. | local |
| W7 | Candidate fingerprints. Hash AST, evaluator semantics, data/factor identity, target, code version. | Identical work deduplicates; incompatible work never does. | local |
| W8 | Typed random search + candidate ledger. | Deterministic 100k-candidate runs; reporting per unique trial, CPU-hour and dollar. | local/server |
| **W9** | **Bake-off harness and first bake-off: random vs corrected GP.** | Complete uncertainty and cost table across 10 seeds. If GP does not beat random, that is the result. | server |
| W10 | MAP-Elites challenger, two descriptors. | Wins the same fixed-budget bake-off, or is disabled with a recorded negative result. | server |
| W11 | Perturbation robustness diagnostic (§3.5). | Reported for every candidate; promoted to an objective only on evidence. | local |
| W12 | Monotonicity redesign. Explicit states, bucket Spearman, adjacent consistency, spread with dependence-aware inference. | Historic candidates show `NOT_REACHED`, never `FAIL`. | local |
| W13 | Recalibrate gates on the winning engine. Random-expression **and** shuffled-target nulls, thousands of samples, bootstrap intervals. | Exact provenance and confidence intervals stored. No holdout. | server |

### Server

| # | Package | Accept when | Where |
|---|---|---|---|
| W14 | Container and deploy kit. Dockerfile, Compose, systemd units, bootstrap script, backup and restore drill. | Clean Ubuntu bootstrap plus a proven restore. | server |
| W15 | **Rent one hour and benchmark before committing.** Load snapshot, evaluate a fixed 10,000-candidate corpus, measure throughput/RSS/η at W = 1,2,4,8,…, verify hashes. | Worker count chosen at the measured efficiency knee, not the advertised vCPU count. Cost per viable candidate recorded. | server |
| W16 | Structured telemetry producer. Events, resource sampling, per-generation aggregates, redaction, bounded writes. | Terminal and database reconcile exactly; killing the consumer has no effect on the search. | local |

### GUI

| # | Package | Accept when | Where |
|---|---|---|---|
| W17 | Dashboard data layer. Read-only role, typed responses, bounded queries, cache, statement timeout. | `INSERT/UPDATE/DELETE/DDL` provably fail; million-row pagination inside p95 budget. | local |
| W18 | Pages and API. All GET routes, SSE with replay, overview/live/explorer/detail/funnel/diversity/system. | The funnel renders a real campaign honestly — including "0 reached monotonicity" without implying failures. | local |
| W19 | Private access. Tailscale Serve or SSH tunnel, loopback binding, CSP, redaction. | No public listener, no exposed database, no secret in any response. | server |

### Then, and only then

W20 build the pool, W21 Tier 2 comparison, W22 **claim one new reserve, once**.

## 5. Not building, and why

Recorded so these are decisions rather than omissions.

| Item | Reason |
|---|---|
| NSGA-II as the default objective | Becomes a versioned variant. Five objectives risk making almost everything nondominated, and the scalar was only just corrected and made measurable. |
| Islands | The natural parallelism, but it needs several machines running concurrently — revisit if the budget moves to multiple boxes. |
| Lexicase selection | Plausible for regime specialists; another engine to calibrate against a budget that already only fits three. |
| DSR, AlphaGen-style RL, RiskMiner-style MCTS | Preprint results on different universes and governance regimes. Not proof of transfer, and each is a full engine. |
| Neural ensemble models | The ladder stops at boosting until a linear baseline is beaten. |
| Population 3,000 | The blueprint rejects it and is right: measure the 800–2,000 plateau first. |
| LLM proposal engine | Deferred to fourth, after random-vs-GP has an answer — otherwise there is no baseline to judge novelty or yield against. |

## 6. Verification

1. Full suite green at every package; **909 passing** is the floor.
2. Reference alphas keep recovering — the canary for every data or evaluator change.
3. `python -m validation.survivorship` re-run after any data change; above a 10% shift, buy the
   governed universe.
4. Every bake-off reports **all** seeds and intervals. A best-seed result is rejected by policy.
5. Every campaign reports wall time, CPU-hours and dollars, so §3.3's break-even stays visible.
6. No gate threshold is loosened to produce acceptances. Adopted from the blueprint without
   qualification, and it is the rule most likely to come under pressure.

## 7. Open

| Question | Needed by |
|---|---|
| Which cloud provider and instance shape | before W15 |
| Whether W1's result changes the objective before W9 runs | after W1 |
| Governed universe purchase | after Stage C, per the renovation plan |
