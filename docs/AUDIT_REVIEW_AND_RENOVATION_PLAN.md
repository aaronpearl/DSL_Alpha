# Review of the Comprehensive Engineering Audit, and the Renovation Plan

**Reviewed document:** `docs/COMPREHENSIVE_ENGINEERING_AND_QUANTITATIVE_CRITIQUE_2026-08-15.md`
**Review date:** 2026-08-15
**Status:** active build list. **Stage A complete 2026-08-16** (all 14 steps, see docs/STATE.md); Stages B-E not started. It records which audit findings survived
independent verification, which did not, what the audit missed, and the order to fix things in.

## 0. How to read this

Precedence, updating `CLAUDE.md`:

```
docs/CONFORMANCE.md  >  THIS DOCUMENT  >  docs/CODE_REVIEW.md  >  docs/DSL_Alpha_Master_Review.md  >  docs/BLUEPRINT.md
```

`CONFORMANCE.md` remains the standard every change is checked against. This document replaces
`CODE_REVIEW.md` as the thing being worked through; `CODE_REVIEW.md` is closed and historical.

Every finding carries a verdict:

| Verdict | Meaning |
|---|---|
| **CONFIRMED** | Reproduced with a measurement. The probe is quoted so it can be re-run. |
| **CONFIRMED+** | Reproduced, and the real defect is larger or differently located than stated. |
| **PARTLY** | The mechanism is real, the consequence is overstated or misattributed. |
| **WRONG** | Checked and not present in the current tree. |
| **ACCEPTED (unmeasured)** | Design advice I agree with, where "verify" is not meaningful — no defect to reproduce. |
| **DEFERRED** | Agreed in principle, not scheduled. Reason given. |

Decisions this plan is written against, taken at the start:

- The system is intended to eventually trade **real capital**. P0 correctness is mandatory;
  governance is proportionate, not institutional.
- Every stored result is **void after the P0 fixes** — wipe and recalibrate rather than migrate.
- **Paid data is on the table** where the cost is justified per item.
- **Development on the MacBook (18 GB); production runs on a rented server.** Every step below
  states which side of that line it falls on.

## 1. Verdict summary

| | Count |
|---|---|
| CONFIRMED / CONFIRMED+ | 24 |
| PARTLY | 3 |
| WRONG | 2 |
| ACCEPTED (unmeasured) | 31 |
| DEFERRED | 6 |
| New findings not in the audit | 5 |

**The audit is substantially correct.** Every P0 was reproduced. Two of the ten executive-summary
items understate the defect; one item is not present in the current tree.

The headline conclusion — *do not respond to zero accepted alphas by lowering thresholds* — is
correct and is adopted here without qualification.

## 2. What was actually run

All probes below were executed against the working tree at `12a2c15`, Python 3.12, on the pinned
snapshot `data/cache/panels/2026-08-15` or on `tests/conftest.make_context` where the defect is
data-independent. Nothing here is inferred from reading alone unless the verdict says
`ACCEPTED (unmeasured)`.

Two preliminaries were fixed before any of it, because the system would not start:

- Five `log.info(..., flush=True)` calls raised `TypeError` on every run (`research/runner.py`).
  Fixed at `c077b57`, with an end-to-end loop test and an AST guard. Note the reason 798 tests
  missed it: `Logger.info` checks `isEnabledFor` **before** evaluating keyword arguments, so at
  pytest's default WARNING level the defect is invisible. Any future test of logging behaviour
  must set the level explicitly or it proves nothing.
- The database was at schema 5 against required 6; `python -m library migrate` applied
  `006_validation_monotonicity.sql`.

## 3. P0 findings — every one reproduced

### 3.1 Future-dependent outlier mask — **CONFIRMED**

`data/panels.py:331`, `reverses = (returns * returns.shift(-1)) < -(max_move**2)`.

```python
base = [100, 100, 200, 100, 100, 100]      # spike on day 2
alt  = [100, 100, 200, 200, 200, 200]      # identical through day 2; only the future changes
outlier_mask(base).iloc[2] -> False
outlier_mask(alt ).iloc[2] -> True
```

A change confined to days 3+ flipped day 2's validity. This is textbook lookahead and it sits
upstream of everything.

**Fix:** the audit's option 3 — quarantine prospectively with `known_at` /
`effective_for_research_after` timestamps. Options 1 and 2 (vendor vintages, independent
same-timestamp cross-check) are better but need data work; option 4 (keep the bar, robust
operators) silently changes what the panel means. Ship 3 now, migrate to 1 during Stage B.

### 3.2 Cold-start temporal segments — **CONFIRMED+**

Evaluated on a 155-day validation segment versus continuously over full history:

| Expression | max abs difference | cells differing |
|---|---:|---:|
| `ts_mean(close, 200)` | all NaN | 12,400 of 12,400 |
| `ts_ewma(close, 60)` | 0.008545 | 12,400 |
| `ts_rank(close, 120)` | 0.000000 | 9,520 |

**Larger than stated.** The audit frames this as early-output drift. It is worse: any expression
whose lookback exceeds the segment length is **entirely NaN** on that segment, so it fails the
coverage gate regardless of merit. Long-horizon alphas are not being judged harshly — they are
structurally unable to be judged at all. `ts_rank` shows the third form: values agree where both
are defined, but 9,520 cells are NaN-versus-defined, which is the warm-up prefix.

**Fix:** load a warm-up prefix from the prior segment, evaluate continuously, mask all labels and
scores before the target boundary. The full-history-versus-warm-start equivalence property test
the audit calls mandatory is genuinely mandatory — it is the only thing that can prove the fix.

### 3.3 `trade_when` exit resurrection — **CONFIRMED+**

```
enter day 0, exit day 3, never re-enter
held: [1.0, 1.0, 1.0, NaN, 1.0, 1.0, 1.0, 1.0]
                        ^exit  ^resurrected and held forever
```

**Worse than stated.** The audit says the position "can reappear". It reappears **always**, on the
day after every exit, and persists to the end of the sample. The exit blanks exactly one day. As
written, `exit_cond` is not an exit — it is a one-day mask.

**Fix:** the audit's sequential state machine, exit-first. Do not allow `trade_when` into
generation until the state machine is tested at enter / hold / exit / day-after-exit /
simultaneous / NaN / re-entry / segment boundary.

### 3.4 Permutation null does not match the gate — **CONFIRMED**

`validation/resampling.py:permutation_test` has no `sectors` parameter at all. It ranks across the
whole row and shuffles across the whole row. `validation/gates.py:prepare` scores
`rank_ic_within_sector`. The p-value therefore describes a different statistic from the one being
gated, under a different exchangeability assumption.

**Fix:** as specified in audit §10.1 — rank within sector, permute within `(date, sector)`,
preserve group counts and missingness, aggregate identically to the gate.

### 3.5 Walk-forward: unpurged, wrong horizon — **CONFIRMED**

`train = slice(train_start, test_start)` — training ends exactly where test begins, no purge.
With horizon-5 labels the last five training labels overlap the test block. `grep purge|embargo|
horizon validation/resampling.py` returns nothing. ICIR is computed as `ic_summary(oos_ic, 1)` —
horizon hardcoded to 1 regardless of the configured horizon.

**Fix:** purge `horizon` labels before each boundary; pass the real horizon; report expanding and
rolling separately. Rename to temporal forward stability — the audit is right that "train" is
misleading when nothing is fitted.

### 3.6 Ensemble evaluation — **CONFIRMED, all nine sub-claims**

Fold construction measured directly:

| fold | validation block | train size | of which **after** the block |
|---:|---|---:|---:|
| 0 | 0–19 | 70 | **70** |
| 1 | 20–39 | 65 | 50 |
| 2 | 40–59 | 65 | 30 |
| 3 | 60–79 | 65 | 10 |
| 4 | 80–99 | 75 | 0 |

Fold 0 trains **entirely on the future**. The remaining eight sub-claims all verified in code:
`select_iterations` and `cross_validate` receive identical `design`, `n_splits`, `label_horizon`,
`embargo` and `seed`, so the selection folds are the reporting folds; fold score is a single
`spearman` over flattened rows; baselines and permutation importance are computed on the full
in-sample `design`; `pd.factorize(sector)[0].astype(float)` makes sector ordinal to the trees;
`month` is ordinal 1–12; sample weights are `tail_weights` with no per-date normalisation;
`min_features=1`.

**Fix:** nested forward-only outer/inner folds, mean daily within-sector IC as the score, foldwise
baselines, importance on outer test folds only, native categorical sector, cyclical month,
date-normalised weights, `min_features` raised and justified.

### 3.7 Portfolio constraints — **CONFIRMED+, and misattributed**

Net exposure as a fraction of gross, through the chain:

| Stage | net/gross | worst sector net/gross |
|---|---:|---:|
| `normalize_sector_neutral` (root contract) | 0.0000% | 0.0000% |
| `target_weights` | **3.0511%** | **1.3991%** |
| `+ inverse_vol_scale` | 3.8582% | 1.7961% |
| `+ sector_risk_parity` | 3.8871% | 1.8001% |
| `+ capacity_cap` | 5.5993% | 2.5263% |

**The audit blames the wrong function.** It names inverse-vol scaling, sector parity, capacity
clipping and turnover blending. The largest single break is `target_weights` itself — 0% to 3.05%
before any risk transform runs. Cause isolated:

| `max_weight` | net/gross | names at the cap per day |
|---:|---:|---:|
| 0.02 (**default**) | 3.0511% | 23.5 |
| 0.05 | 0.0410% | 0.1 |
| 0.10 | 0.0000% | 0.0 |

Neutrality is exact precisely when the cap stops binding. The cap-and-redistribute loop redistributes
without re-imposing the neutrality constraint, and it binds hard at the shipped default.

**Fix:** one constraint projection after every transformation, `target_weights` included. The audit's
prescription is right; its diagnosis of where to apply it is incomplete.

### 3.8 Tier 2 / ensemble / backtest unwired — **CONFIRMED**

`assess_strategy`, `run_backtest` and `fit_ensemble` appear only in `tests/`, `__init__.py` exports
and `benchmarks/`. No production caller. The documented search-to-strategy pipeline stops after
per-alpha validation.

## 4. Findings beyond P0

| § | Finding | Verdict | Evidence |
|---|---|---|---|
| 7.4 | Structural simplification is not mathematically valid | **CONFIRMED+** | see §5.1 below |
| 8.2 | Factor residual falls back to raw ICIR silently | **CONFIRMED** | `search/fitness.py:358` — `if residual is not None and std > 0`, else `scored_on` stays `"icir"`. No rejection, no evidence persisted. |
| 8.2 | `block_stability` "neutral value" returns full credit | **CONFIRMED** | Returns `1.0`; the comment three lines above says "The neutral value, not full credit". 1.0 *is* full credit for a multiplier. Docstring and behaviour contradict. |
| 8.2 | Duplicated `values = series.dropna()` | **WRONG** | One occurrence in the function. Not present. |
| 8.2 | Fixed-position fingerprint subsampling can alias | **ACCEPTED (unmeasured)** | Mechanism is real; no aliasing demonstrated on this panel. Worth the stratified-sample fix regardless — it is cheap. |
| 8.4 | Crowding penalty scale mixes units | **CONFIRMED** | Fitness lands ~0.01–0.10; the penalty is `0.25 * correlation`. A 0.4 correlation subtracts 0.10 — the entire useful range of the quantity it is adjusting. |
| 8.5 | Only hall-of-fame candidates persisted | **CONFIRMED** | Trial accounting for DSR/PBO needs every evaluated candidate. Currently rejected trials leave no record, so the charged trial count is structurally too low — the correction runs in the *anti-conservative* direction. |
| 9.1 | Generator is retry-based, not a productive grammar | **CONFIRMED** | `search/generate.py` samples then retries on `TypeError_`. Realised operator frequencies therefore differ from configured ones, unmeasured. |
| 9.2 | Search defaults inconsistent | **CONFIRMED+** | `evolve(population_size=2000, generations=20, elite=40)` vs `LoopConfig(400, 25)`. Found independently before reading the audit. See §5.2 — the elite consequence is not in the audit. |
| 10.5 | PBO purge fixed at 5, ranks include ineligible configs | **CONFIRMED** | `validation/strategy.py:118` `purge: int = 5`, unrelated to the strategy horizon. |
| 12.1 | `shrink_correlation` is not Ledoit-Wolf | **CONFIRMED** | `intensity = min(1.0, n / n_obs)` is a heuristic ratio. Ledoit-Wolf estimates intensity from the dispersion of the sample entries. The docstring names the estimator it is not. |
| 12.2 | Averaged pairwise correlations may not be PSD | **ACCEPTED (unmeasured)** | Mathematically certain in general; not yet demonstrated on a real population. Add the diagnostic before the fix so the adjustment magnitude is known. |
| 14.2 | Self-financing drift omits the NAV denominator | **CONFIRMED** | Weights multiplied by `1 + realized` with no division by portfolio return. Gross drifts away from target with no accounting identity to catch it. |
| 14.3 | Missing ADV becomes infinite capacity | **CONFIRMED** | `backtesting/risk.py:118` `limit.reindex_like(weights).fillna(np.inf)`. Fail-open: the name with no liquidity data gets no cap. |
| 14.6 | "Annual return" is not CAGR | **CONFIRMED** | `backtesting/engine.py:82` `net.mean() * TRADING_DAYS`. Arithmetic, reported under a name that reads as geometric. |
| 16.2 | Global warning suppression | **CONFIRMED** | `warnings.filterwarnings("ignore")` in `library/validate.py:298`, `search/parallel.py:144`, `library/prune.py:164`. |
| 17.4 | Coverage is 77%, not the claimed 90% | **ACCEPTED (unmeasured)** | Not re-measured; no reason to doubt it. |

Sections 5, 6.2–6.8, 11, 13.2–13.4, 15, 17, 18, 19, 20 are design guidance rather than defect
claims. I agree with them as written and they are scheduled in §7 without individual verdicts,
with two exceptions recorded in §6.

## 5. What the audit missed

### 5.1 Nine of the ten "linear" operators do not fold — sharper than §7.4

The audit says structural rejection of nested linear filters is unsound. It is, and the scope is
exact. Ten operators carry `is_linear=True` and have self-nesting rejected at construction:

```
ts_mean, ts_sum, ts_decay_linear, ts_slope, ts_delay, ts_delta, ts_ewma, ts_dema, ts_tema, ts_hull
```

Only **`ts_delay`** has a genuine identity:

| Nesting | Closest single-operator equivalent | max abs difference |
|---|---|---:|
| `ts_delay(ts_delay(x,2),3)` | `ts_delay(x,5)` | 0.0000000000 |
| `ts_delta(ts_delta(x,1),1)` | `ts_delta(x,2)` | 27.249347 |
| `ts_ewma(ts_ewma(x,5),5)` | `ts_ewma(x,5)` | 10.113926 |
| `ts_mean(ts_mean(x,5),5)` | best over windows 2–15 was `ts_mean(x,9)` | 3.180825 |

`sma`-of-`sma` is a triangular filter; no boxcar reproduces it. So the rule removes nine distinct,
reachable, legitimate filter shapes from the search space in the name of a simplification that is
not one. This is the *fifth* instance of the repository's own recurring failure — capability that
looks correct, is unit-tested, and cannot appear in any scored expression.

Also: the involution claim is false at the protected-division boundary.

```
inverse(inverse(0.0)) -> NaN,  not 0.0
```

The parser rejects the pair saying "inverse undoes itself — f(f(x)) equals x". It does not, at
zero. The rejection changes semantics rather than preserving them. Small in practice; the stated
justification is simply untrue and the rule is enforced on that basis.

**Fix:** keep `rejects_self_nesting` only for `ts_delay` (fold to the summed lag) and the
idempotent cross-sectional operators where the mask and group definitions provably match. Drop it
for the other nine. Make the `inverse` rule domain-aware or remove it.

### 5.2 The elite fraction is five times its apparent intent

Extending §9.2, which stops at "defaults are inconsistent". `evolve` pairs
`population_size=2000` with `elite=40` — 2% elitism. `LoopConfig` supplies `population_size=400`
and does not supply `elite`, so 40 survives `n_elite = max(1, min(elite, population_size // 4))`
as **10%**. Every production run has been five times more elitist than the signature's own pairing
implies, which raises convergence speed and suppresses exploration, and interacts directly with
`patience=4` and the restart logic.

Unmeasured — I do not know whether it helps or hurts. It must be measured before the calibrated
searches in Stage C, not silently inherited.

### 5.3 Six `evolve` parameters have no caller

`elite`, `crossover_rate`, `mutation_rate`, `tournament_k`, `memory_floor` and `on_generation` are
never passed by `research/runner.py`. Their signature defaults are live in every production run
while appearing to be tunable. `--help` does not mention them.

### 5.4 `run_loop` had no test at all

The function the CLI invokes had zero coverage — which is how five `TypeError`s reached a release.
Fixed at `c077b57`, recorded here because the *class* of gap matters more than the instance: the
audit's §17.1 test list should be extended with "every production entry point is executed by at
least one test, at the log level the entry point configures".

### 5.5 The audit's own baseline is not reproducible here

§2.2 reports 817 hermetic tests and a fresh snapshot `2026-08-15`. The current tree collects 846
and the pinned snapshot is `2026-08-15`. The counts do not match, so §2.2 was measured against a
tree that no longer exists. Not a defect in the audit — a reason to re-measure the baseline before
using any of its numbers as a comparison point.

## 6. Where I disagree

**§3.2, monotonicity as a gate — PARTLY.** The audit's improvements to the statistic are all
correct. But it proposes calibrating a monotonicity threshold before establishing that
monotonicity has incremental power over within-sector IC on *this* panel. Given §3.7 above shows
the book cannot hold the neutral positions it thinks it holds, quantile diagnostics are measuring
a portfolio that does not exist yet. Sequence it after the portfolio fix, and require it to earn
gate status by rejecting known-bad alphas that IC admits — not by being economically appealing.

**§9.4, "at least 10 independent seeds" — PARTLY.** Right in principle, but on an 18 GB laptop ten
independent full-budget searches is not a weekend, it is weeks. This is the concrete item that
justifies the rented server. Until then, ten *reduced-budget* seeds give the yield distribution's
shape, and the full-budget replication waits for real hardware.

**§19, `src/` layout — DEFERRED.** Agreed in principle, and explicitly not now. It touches every
import in the repository for zero behavioural gain, during a period when the leak-prone masking and
neutrality logic is being rewritten. Revisit after Stage D.

Also deferred, with the same reasoning: `AlphaReport` unification, the `data/panels.py` split,
console entry points, and the MAP-Elites/island search of §9.3. All are real improvements; none
belong in front of a correctness firewall.

## 7. The renovation plan

Each step states its verification and where it runs. **A step is not done until its verification
passes.** Steps within a stage are ordered by dependency; stages are strictly sequential.

### Stage 0 — stop the bleeding (½ day, Mac)

0.1 **Freeze the library.** `python -m library reset --yes`. Every stored alpha was scored through
    the defects below; none of it is evidence. *Verify:* `library show` reports 0 alphas, 0 runs.

0.2 **Pin the baseline.** Record test count, coverage, ruff/mypy state and snapshot hash into
    `docs/STATE.md` so Stage A's changes have a real before-picture. *Verify:* the numbers in
    STATE.md are reproduced by a clean run on the same commit.

### Stage A — scientific correctness firewall (the P0s; Mac)

Order matters: A.1 and A.2 change the panels every later measurement rests on.

A.1 **Causal outlier quarantine.** Replace the `shift(-1)` reversal test with a prospective
    quarantine carrying `known_at` and `effective_for_research_after`.
    *Verify:* property test — perturb every bar after date `t` by arbitrary amounts; every mask
    value at or before `t` is unchanged. Run it over all panels, not just close.

A.2 **Warm-start segment evaluation.** Load a warm-up prefix from the prior segment; evaluate
    continuously; mask labels and scores before the target boundary. The prefix length must come
    from a declared per-operator stabilisation history, not `window - 1` — §7.3 is right that
    recursive filters need more.
    *Verify:* for every operator and a matrix of lookbacks, continuous evaluation restricted to
    segment dates equals warm-started segment evaluation, cell for cell, including NaN placement.
    Specifically assert that `ts_mean(close, 200)` is **not** all-NaN on a 155-day segment.

A.3 **`trade_when` state machine.** Sequential, exit-first, per the audit's five-step spec.
    *Verify:* the eight-case table — enter, hold, exit, day-after-exit, simultaneous enter+exit,
    NaN input, re-entry, segment boundary. Assert the day-after-exit case is NaN, which is exactly
    what fails today.

A.4 **Within-sector permutation null.** Rank within sector, permute within `(date, sector)`,
    preserve counts and missingness, aggregate exactly as `gate_ic` does.
    *Verify:* the observed statistic returned by `permutation_test` equals
    `rank_ic_within_sector(...).mean()` to floating-point tolerance; and a reference alpha's
    p-value moves in the expected direction versus the old whole-universe null.

A.5 **Purged, correct-horizon walk-forward.** Purge `horizon` labels before each boundary; pass the
    configured horizon into `ic_summary`; report expanding and rolling separately; rename to
    temporal forward stability.
    *Verify:* no training label's forward window intersects any test date, asserted directly on
    index arithmetic for every fold and horizon in {1, 5, 10, 21}.

A.6 **Ensemble: nested forward evaluation.** Outer expanding train → future test; inner purged
    folds choose iterations; refit outer train; score untouched outer test. Score mean daily
    within-sector IC. Foldwise baselines. Importance on outer test folds only. Native categorical
    sector, cyclical month, date-normalised weights.
    *Verify:* no outer fold's training indices exceed its test minimum (the table in §3.6 becomes
    all zeros); selection folds and reporting folds are disjoint objects; baseline and model scores
    come from the same fold.

A.7 **Constraint projection after every transform — including `target_weights`.** One projection
    that re-imposes dollar and sector neutrality, gross target, and per-name bounds, applied after
    the cap-and-redistribute loop and after each risk transform.
    *Verify:* the §3.7 table re-run reports net/gross below 1e-10 at every stage, at
    `max_weight=0.02`, for random signals, missing data, binding caps and extreme returns.

A.8 **Exact self-financing accounting.** Dollar holdings, cash and NAV, or a derived weight
    simulation with the NAV denominator.
    *Verify:* accounting identity — ending NAV equals starting NAV plus P&L minus costs, to
    floating-point tolerance, every day of a long backtest.

A.9 **Fail-closed factor mode.** When factor-orthogonal scoring is selected and the residual is
    unavailable or degenerate, reject the candidate with a structured reason. No silent ICIR
    fallback.
    *Verify:* with deliberately degenerate factors, every candidate is rejected with the factor
    reason and none is scored on `icir`; `scored_on` is never `"icir"` in factor mode.

A.10 **Fail-closed capacity and liquidity.** Missing ADV quarantines the name; it must not become
     an infinite limit.
     *Verify:* a name with no ADV history receives zero weight, not an uncapped one.

A.11 **One production command reaching Tier 2.** `search → persist → validate → ensemble →
     backtest → Tier 2`, writing immutable run records.
     *Verify:* a reachability test executes the command end to end on a synthetic snapshot and
     asserts a `tier2_run` row exists with a verdict. This is the audit's §5 orchestration; build
     the state machine, not a god runner.

A.12 **Correct the structural rejection rules.** Keep self-nesting rejection for `ts_delay` and the
     provably-idempotent cross-sectional operators; drop it for the other nine; make the `inverse`
     rule domain-aware.
     *Verify:* generate ~3,000 random alphas and confirm nested `ts_mean`/`ts_ewma`/`ts_delta`
     forms now appear and are scored; assert `inverse(inverse(0.0))` semantics are whatever the
     rule claims, tested directly.

A.13 **Rename what is misnamed.** `shrink_correlation` (not Ledoit-Wolf), `net_annual_return` (not
     CAGR, or compute CAGR), `block_stability`'s neutral-value comment.
     *Verify:* docstring and behaviour agree; a test asserts the arithmetic-versus-geometric
     distinction explicitly.

A.14 **Remove global warning suppression** in the three production modules; scope narrowly around
     the operations that need it.
     *Verify:* CI promotes unexpected warning classes to errors and the suite passes.

**Stage A exit criteria:** every step above verified; full suite green; and — the real test — the
reference alphas in `validation/reference.py` still recover with the expected signs on corrected
panels. If they stop recovering, Stage A introduced a defect and nothing downstream means anything.

### Stage B — governed data (Mac; some items need purchase decisions)

B.1 Full-manifest snapshot identity — panels, sectors, market, DQ report, reference tables,
    transform version, calendar rules. *Verify:* changing any one input changes the snapshot ID.

B.2 Point-in-time security master: immutable internal IDs, dated symbol intervals, dated GICS.
    **Purchase decision.** Wikipedia backward-reconstruction is not adequate for a real-capital
    claim. Cost this before Stage C; it gates a final claim, not the search.

B.3 Delisting returns. **Purchase decision.** Until then, publish the sensitivity panel the audit
    describes and qualify every result. Do not insert an assumed loss into the primary number.

B.4 Cross-source validation on like-for-like series, with owned and expiring exceptions.

B.5 Register a **new** holdout reserve. The existing one has been exposed and is spent.

### Stage C — calibrated discovery (Mac for setup, **server for the runs**)

C.1 Re-run reference alphas, negative controls and randomised nulls through the corrected pipeline.
    *Verify:* the leaking canary still scores ~1.0; random and misaligned still flat.

C.2 Recalibrate every gate threshold against the corrected null. All existing values in
    `thresholds.json` are void — they were calibrated on panels with the §3.1 lookahead in them.
    *Verify:* each threshold records its null, snapshot, segment and date; and false-positive /
    false-negative rates are measured, not assumed.

C.3 Measure the elite fraction (§5.2) and the six unwired parameters (§5.3) before fixing them.
    *Verify:* a documented A/B at 2% versus 10% elitism over multiple seeds.

C.4 Productive typed grammar replacing retry-based generation. *Verify:* requested versus realised
    production frequency by return type, reported.

C.5 Candidate telemetry ledger — every evaluated candidate, not just the hall of fame, so trial
    accounting is honest. *Verify:* trial counts reconcile against the ledger.

C.6 **Ten independent fixed-budget searches — server.** On the Mac, run reduced-budget seeds for
    the distribution's shape only, and mark the result provisional.

### Stage D — strategy evidence (**server**)

Model ladder from equal-weight upward, nested forward evaluation, all configurations fed into
DSR/PBO, cost/capacity/borrow/delisting sensitivities, Tier 2 immutable and reproducible. Claim the
new holdout **once**, at the end, and only if Stage C produced a diverse admitted pool.

### Stage E — hardening

PostgreSQL lane in a clean service environment, risk-weighted coverage to 90/85, mutation and
fault-injection testing, benchmark regression gates, restore/rollback drills, docs generated or
checked in CI.

## 8. Standing rules for this work

1. **No threshold is loosened to create acceptances.** If corrected searches yield zero, that is
   the result. Adopted from the audit's §24 without qualification.
2. **Every fix ships with the failing test first.** The test must be shown failing against the
   unfixed code — §5.4 is what happens otherwise.
3. **Every capability gets a caller, a reachability test and a measurement.** `CLAUDE.md`'s
   existing rule; §5.1 is its fifth violation.
4. **Docstrings are load-bearing.** Three findings here (`block_stability`, `shrink_correlation`,
   `net_annual_return`) are documentation asserting something the code does not do.
5. **Measure before hypothesising.** Two probes in this review were mis-calibrated on the first
   attempt and would have produced a wrong verdict if reasoned about instead of run.

## 9. Procurement decisions — settled 2026-08-16

Researched, priced, decided. Recorded here so no future reader reopens them as oversights.

| | Fixes | Verified cost | Decision |
|---|---|---|---|
| **Point-in-time security master** | Survivorship, ticker-reuse splices, dated GICS | **Norgate Data US Stocks Platinum, $630/yr** (6 mo $346.50; Diamond $787.50/yr for 1950+). Silver/Gold do **not** include delisted securities or historical constituents. Alternative: EODHD ~$29.99/mo, constituents only, no delisted price history. | **Defer.** Review after Stage C, before Stage D. |
| **Delisting returns** | Shumway's omitted negative return on distressed delistings | **No retail source.** CRSP is quote-only, institution-priced (a university reportedly pays ~$100k/yr for a bundle containing it), Morningstar-owned since Feb 2026. | **Out of scope at this budget.** Not a gap to be closed later; a limitation to be stated. |

These are not comparable purchases. One is $630 and fixes most of the problem; the other
has no affordable form. Norgate is explicit that it does not supply delisting returns —
but it continues coverage after a downlisting onto OTC (Enron trades as `ENRNQ` until
November 2004), which is the more *tradeable* approximation anyway: a backtest can sell
into an OTC price, which is not true of a CRSP delisting return.

### The measurement the deferral rests on

`validation/survivorship.py`, run on the `2026-08-15` snapshot:

```
membership intervals      879
  starting at the floor   501 (57.0%)   <- reconstruction artefact, not a join date
  leaving the index       376
  stopping trading with   271           (within 5 sessions of removal)
scored cells from leavers 26.27%

bias bound — mean within-sector IC, leavers' final 21 sessions removed:
  momentum_12_1    +0.01373 -> +0.01348   shift -0.00025 (-1.8%)
  reversal_1m      -0.00842 -> -0.00845   shift -0.00003 (+0.3%)
```

**Worst relative shift: 1.8%.** The reconstruction is contributing a small fraction of the
measured edge, which is what makes deferring defensible rather than merely convenient. The
57% floored-start figure looks alarming and is not the same thing — those are 2004 join
dates the reconstruction cannot recover, and they affect *when* a name enters, not whether
the winners were selected with hindsight.

### The trigger

**Re-run `python -m validation.survivorship` after any data change. If the worst relative
shift exceeds 10%, buy Norgate Platinum immediately rather than at the Stage D review.**

Until then the limitation is stated in every result rather than assumed: `data.panels`
owns `UNIVERSE_PROVENANCE`, `BacktestResult.report()` always prints a `universe:` line,
and an unthreaded caller renders `unspecified` rather than silence.

## 10. Still open

| Decision | Needed by | Note |
|---|---|---|
| Server spec and timing | before C.6 | Ten full-budget searches is the first thing that does not fit the Mac |
| Whether `monotonicity` becomes a gate | Stage C | My §6 position: make it earn the slot, do not assume it |
