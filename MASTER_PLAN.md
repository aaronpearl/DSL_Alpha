# DSL Alpha: master plan

Written 21 December 2026 for Aaron Pearlman's Claude Code. This one file replaces three earlier reviews. It says what is wrong, what to do about it, in what order, and it carries every new file the project needs.

**It is temporary.** Task CL-05 deletes it. The project's problem was documents that nobody could finish reading, so do not let this become the next one.

---

## 0. How to use this file (Claude Code, read this first)

1. Read sections 0 to 4 once, in the first session. After that, read **only the section of the task you are doing**. Search for its heading, `### EV-01` for example.
2. Section 9 holds ready-made files inside `~~~~` fences, each with a `FILE:` line above it. Extract them with the script in task P0-02. Do not retype them.
3. Do one task per session and stop. The owner reviews and merges every pull request.
4. This plan was written from a partial export. It had no `tests/`, `deploy/`, `.github/`, `.agents/`, price panels, database or Git history. The real checkout wins over anything said here about those. If code already differs from a task's description, report that before changing it.
5. Line numbers are left out on purpose. Find code by function name.
6. Claims are labelled. **Tested** means the project's own code was run and the result seen. **Read** means seen in the source but not run. **Judgement** means a choice, which the owner can overrule.

### Decisions already made for you

Proceed on these unless the owner says otherwise.

| # | Question | Default |
|---|---|---|
| 1 | Delete the rented-server stack and the dashboard? | Yes. It stays in Git history. |
| 2 | Change database? | No. Keep PostgreSQL until the study is finished. |
| 3 | Delete the genetic search? | No. Pause it. |
| 4 | Buy data or rent a machine? | No. |
| 5 | Open the reserved segment? | Never, for any reason. |

---

## 1. The decision on one page

**The pipeline cannot currently tell signal from noise, in either direction.** Both the 0-of-151 result and any later "validated signals" came out of broken tests. Fix the tests first. Then run one honest, pre-declared study of about 30 known signals. Then decide.

| Order | What | Why it comes here |
|---|---|---|
| Phase 0 | Install short documents and automatic checks, delete the clutter | Every later session gets cheaper and safer |
| Phase 1 | Repair the evidence: factor dates, scoring, prediction, the final test, the noise bar | Nothing measured before this means anything |
| **Gate A** | Noise is rejected, a planted edge is found | Proves the instrument works |
| Phase 2 | Repair prices, exits, limits and accounting | A correct test on wrong prices is still wrong |
| **Gate B** | Known effects reproduce on real data | Proves the data works |
| Phase 3 | Tie every result to its exact inputs and count every trial | Otherwise the study cannot be defended |
| Phase 4 | One pre-declared study of a fixed signal library | The actual question |
| **Gate C** | Continue, change one thing, or stop | Written down before the answer is known |
| Phase 5 | Remove unused code, speed up, retire this file | Safe only once behaviour is pinned by tests |

**What changes about the method**

| Now | Instead |
|---|---|
| Search thousands of formulas | Test 31 signals with a published reason and a direction written down first |
| Nine pass/fail gates on each alpha | One test on the combined pool. Single-signal numbers are diagnostics |
| Bar = top 5% of random formulas on training data | A significance test checked against simulated worthless signals |
| Boosted tree as the strategy | Equal-weight family average as the strategy. Ridge and trees are challengers |
| PCA to make "mega alphas" | Average inside each signal family. PCA keeps what varies most, not what predicts |
| Fit and score on the same segment | Every prediction from a model fitted strictly earlier |
| Results written into documents | Results in the run store. Documents say what is true now |

**The two open questions, answered**

- *Raw 5-day return or sector-relative?* Use the **rank of the 5-day return inside its sector**, which `ensemble/features.py` already does. Raw returns are mostly market and sector moves that the book does not take. A sector-relative z-score is close, but one extreme stock can dominate it.
- *PCA first?* No. Keep PCA as a diagnostic of how many separate ideas the pool holds.

---

## 2. Where the reviews disagreed, and who was right

Three reviews and one research report fed this plan. They contradicted each other, so the disputed points were settled by running the code where possible.

| Question | Claims | Settled by | Answer |
|---|---|---|---|
| Does random search beat the genetic algorithm? | One review withdrew the claim. The research report kept it. | **Tested.** With factors on, `run_pair` scores the genetic side on residual Sharpe and the random side on ICIR, because `random_search` never builds `daily_fwd`. | **Withdrawn.** The best scores (0.058 against 0.150) are in different units. |
| Which noise test? | Report: shift the dates. Review: resample blocks. Current code: shuffle each day. | **Tested**, see the table below. | **Newey-West with 20 lags, plus a stationary bootstrap.** Date-shifting is a second opinion for fast signals only. |
| Is the Sharpe deflation formula wrong? | One review warned of unit errors and gave a "textbook" check value of 0.8916. | **Tested.** The code returns 0.9004 for the published example. | The formula is **right**. The 0.8916 example could not be reproduced and is not used. |
| Which database? | SQLite, DuckDB, or keep PostgreSQL | **Judgement** | **Keep PostgreSQL.** The fault is unscoped queries. A migration now spends weeks on a part that works. |
| How many days to purge? | Report: 5. Review: check t+6. | **Read.** The label at t uses close t+6. | **6**, plus an embargo. |
| Add square-root impact, borrow cost, next-day execution, float32? | One review listed these as missing. | **Read** | **Already there.** Its author had only seen file names and sizes. |
| Delete `parallel.py` and rewrite in Numba? | One review | **Judgement** | **Not now.** Profile after the results are right (CL-04). |
| Add an LLM or reinforcement-learning miner? | One review for, the report against | Independent 2026 tests cited in the report | **No.** They did not beat random search at equal budget. |
| Use the final reserve once at the end? | Report: yes. Review: it is already spent. | **Read.** `STATE.md` records it as exposed. | **Closed for good.** Clean evidence is what happens after a freeze. |

**The noise-test comparison (tested).** Simulated S&P-like panels: 1,100 days, 200 stocks, 10 sectors, 5-day overlapping returns. "Persistence" is how slowly the signal changes.

| Signal persistence | Shuffle each day (current) | Newey-West 5 | **Newey-West 20** | Block bootstrap | Shift dates |
|---|---:|---:|---:|---:|---:|
| **False alarms**, should be 5% | | | | | |
| 0 (new every day) | 6% | 6% | **7%** | 8% | 5% |
| 0.9 | 31% | 7% | **5%** | 5% | 3% |
| 0.98 | 32% | 7% | **5%** | 5% | 6% |
| 0.998 (very slow) | 33% | 12% | **9%** | 10% | 8% |
| **Real edges found**, higher is better | | | | | |
| 0.9 | 100% | 100% | **99%** | 99% | 99% |
| 0.98 | 100% | 96% | **93%** | 94% | 91% |
| 0.998 | 98% | 95% | **94%** | 94% | 66% |
| 0.9998 | 100% | 97% | **96%** | 95% | 23% |

200 runs per false-alarm row and 100 per power row, so read differences of a few points as noise. Very slow signals still give slightly too many false alarms, so ask for more than a bare pass on them.

---

## 3. What is broken, with the proof

| # | Fault | Proof | Task |
|---|---|---|---|
| 1 | Factor returns are joined on signal day t. The return is earned on day t+2. | **Tested.** A signal that is 100% factor exposure shows R² 0.002. Aligned, 0.957. | EV-01 |
| 2 | The search comparison scores its two engines on different quantities. | **Tested.** Same formula: `residual_sharpe` on one side, `icir` on the other. | EV-02 |
| 3 | Prediction needs the future. Rows without a future return are dropped before predicting. | **Tested.** No forecast for the last 6 sessions. A stock about to leave loses its forecast 6 sessions early. | EV-03 |
| 4 | The final strategy test scores the model on its own training rows. | **Tested.** 20 pure-noise alphas: **accepted**, net Sharpe +9.94, deflated Sharpe 1.000, overfitting probability 0.000. | EV-04 |
| 5 | A missing overfitting probability counts as a pass. | **Tested.** One stream, no valid paths: accepted. | EV-04 |
| 6 | The reserved segment has two unguarded doors: `research strategy --segment holdout` never claims it, and `library reset` wipes the claim record. | **Read** | EV-05 |
| 7 | The noise bar, 0.17553116255245685, is digit for digit the training score of `williams_r`, a known reversal effect. | **Tested** on the saved checkpoint. | EV-06 |
| 8 | The permutation gate calls about 30% of slow worthless signals significant. | **Tested**, table above. | EV-06 |
| 9 | `require_compatible`, which should block stale thresholds, is never called. The code falls back to 0.03. | **Read** | EV-06 |
| 10 | Prices go blank when a stock leaves the index, before windows are computed. | **Tested** on the checkpoint: formulas with 200 to 260 day windows cover about 65% of the names that short ones do. | DA-01 |
| 11 | Held positions with no price earn exactly zero. | **Read** | DA-02 |
| 12 | A name with a zero liquidity limit gets weight back during projection. | **Tested.** 0 became 0.0001 in a 100-name book, and 0.4 in a 3-name one. | EX-01 |
| 13 | Dollar volume uses adjusted prices. | **Tested.** $10,000 instead of $9,900 on a dividend day. | DA-03 |
| 14 | `validate` reads `tstat`; the function returns `t_stat`. The stored t-statistic is always empty. | **Read** | EV-07 |
| 15 | Validation picks the best score ever stored for a formula, across snapshots, horizons and score versions. | **Read** | ST-02 |

### What this does to past conclusions

| Past conclusion | Status |
|---|---|
| "0 of 151 accepted, there is nothing there" | **Void.** At that bar, a real alpha with a true ICIR of 0.10 passes about 8% of the time. |
| "Validated signals", December 2026 | **Void until re-run.** Fault 4 accepts noise. |
| "Random beats genetic by 2.6x" | **Withdrawn.** Fault 2. |
| The top candidates are nearly all one idea, short-term reversal | **Stands.** `stochastic_k`, `williams_r`, `bollinger_pct_b`, `donchian_pos` and `cmf` fill the top of the list. |
| Hashed snapshots, causal operators, the t to t+1 timing rule, deflated-Sharpe maths | **Stand.** This is good work. Keep it. |

---

## 4. What happens to the old documents

249 KB becomes about 17 KB of documents, plus 5 KB of rules and routines for the agent. Nothing is lost: the tag `pre-overhaul` keeps every word.

| Old file | Words | Verdict | What survives, and where |
|---|---:|---|---|
| `CLAUDE.md` | 1,651 | Replace | The caller rule, "show it failing first", branch and review. Goes: directory tour, repository state, generic coding advice, "read the blueprint first" |
| `docs/BLUEPRINT.md` | 16,616 | **Delete** | See the section table below |
| `docs/STATE.md` | 9,899 | Replace | Current truth in 23 lines. The diary was never state |
| `docs/CONFORMANCE.md` | 3,557 | Replace | All eight invariants, the measurement rules and the layer table, **with the same numbers**, because code comments cite "§3". The 45-line manual checklist becomes tests |
| `docs/OPERATIONS.md` | 537 | Replace | Refresh, backup, restore. Fixes the false "there is no HTTP API" line |
| `README.md` | 2,518 | Replace | Setup and command table. Rationale goes |
| New: `docs/DECISIONS.md` | | Add | The one place for "why", six lines per decision |
| New: `docs/spec/data.md`, `docs/spec/dsl.md` | | Add | The permanent knowledge from the end of the blueprint |

**The blueprint, section by section**

| Blueprint part | Goes to |
|---|---|
| Authority, census, evidence labels | Deleted |
| 1 Product and architecture | One diagram in `README.md` |
| 2 Inherited findings | Deleted. Fixed ones are in Git, live ones are tasks here |
| 3 Data contract | `docs/spec/data.md` |
| 4 DSL and grammar policy | `docs/spec/dsl.md`. Priors stay in code |
| 5 and 6 Engines, fitness V3 | RS-06, only if a search is ever resumed |
| 7 Validation theory | `CONFORMANCE.md` §2 |
| 8 Factors, PCA, ensembles | Section 6 of this plan, then the study file |
| 9 and 17 Persistence, target schema | ST-01 to ST-03. The 12-table design is dropped |
| 10 and 19 Dashboard | Deleted with the dashboard |
| 11 Security and deployment | Deleted |
| 12 Parameter handbook | Deleted. Defaults live in the typed config |
| 13 Bias and threat table | Became `CONFORMANCE.md` §1 |
| 14 Literature notes | Deleted. The few that matter are in section 10 here |
| 15 File-by-file appendix | Deleted. It was stale the day after it was written |
| 16 Quantitative verification | The best part. Became the tests in `tests/evidence/` |
| 18 Error types | Deleted. Add an error type when a caller needs it |
| 20 Rejected shortcuts | Three that still matter are in `DECISIONS.md` |
| 21 and 22 Change control, full verification | `scripts/check.sh` |
| 23 Execution plan with its 18 nested chapters: blockers B1 to B8, packages W0 to W14, runbooks, server selection | **Deleted, and the W labels are retired.** `STATE.md` used the same labels for different work |
| 24 Preserved reference detail | `docs/spec/data.md` and `docs/spec/dsl.md` |

**Why the agent workflow changes shape.** Claude Code's own documentation says to keep each `CLAUDE.md` under 200 lines because longer ones are followed less well, and that it is guidance rather than enforcement. So the rules are split by how strongly they must hold:

| Must it hold? | Where it goes | Example |
|---|---|---|
| Always, no exceptions | A hook, a test or a database constraint | No reading the reserved segment |
| When working on certain files | `.claude/rules/` with paths | How factor dates join |
| Every session | `CLAUDE.md`, 50 lines | One task at a time |
| Only when doing the routine | The `/next-task` skill | The ten steps of a task |
| Only when judging a change | The `evidence-reviewer` agent | "Would this test fail on the old code?" |

---
## 5. The tasks

Status lives in `tasks.json`, not here. Each task is one branch and one pull request.

## Phase 0: install

### P0-01

**Freeze what exists.**

1. Confirm the working tree is clean. If it is not, stop and show the owner what is uncommitted.
2. Tag the current main as `pre-overhaul` and push the tag.
3. Back up the database with `pg_dump` to a private folder outside the repository, restore it into a new database, and compare row counts per table.
4. Copy `data/state/research/` to the same folder. Record the SHA-256 of `gate1_random_checkpoint.json`. The copy reviewed here was `8333c4211d3a1fbd87ad7ef5f3c2af8139b8eaa8a0d8a4cbe1ea004eda891ff1`.
5. Run the full existing test suite and save the result. This is the baseline that later phases are compared with.

**Done when** the tag exists, the restore matches, and the baseline is written into the task's `evidence`.

### P0-02

**Install the new documents and checks.**

Extract section 9 into a staging folder, never straight over the project:

```bash
python3 - <<'PY'
import re, pathlib
text = pathlib.Path("MASTER_PLAN.md").read_text()
stage = pathlib.Path(".overhaul")
for path, body in re.findall(r"^FILE: `([^`]+)`\n\n~~~~\w*\n(.*?)^~~~~$", text, re.S | re.M):
    target = stage / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body)
    print(target)
PY
```

Then, in this order:

1. Compare each staged file with what the project has. **Look for a live obligation in the old text that has no home in the new files.** List any you find for the owner before deleting. Do not invent new documents to hold them.
2. Copy the documents, `.claude/`, `scripts/check.sh` and `tasks.json` into place. If `.claude/settings.json` already exists, merge it. Leave the `_append/` and `ensemble/` files and the evidence tests in staging: tasks EV-01, EV-03, EX-01 and RS-01 install them.
3. Delete `docs/BLUEPRINT.md`.
4. Fix code comments that point at `BLUEPRINT.md` or `STATE.md`. Eight files in the export mention one of the old documents. Point them at `docs/spec/` or `docs/CONFORMANCE.md`, or remove the pointer.
5. Change `scripts/check.sh` if the project's CI uses other commands. The two must agree. Until EV-03 installs `tests/evidence`, the quick mode only lints and says so.
6. Prove each hook works by triggering it: a blocked command, an over-long document, a failing quick check.
7. Add `.overhaul/` to `.gitignore`, and delete the folder when RS-01 is finished.

**Done when** a new session prints the state and the ready tasks by itself, each hook has been seen to fire, and the baseline tests still pass.

### P0-03

**Delete the clutter.**

- Delete `combined_output.txt` (483 KB, a stale copy of old code), every `.DS_Store`, and stop tracking `data/state/`.
- Remove the 15 vendored finance skills in `skills-lock.json` and `.agents/`: bet sizing, financial planning, rebalancing and similar. They describe another job and compete for attention. Check first that nothing in CI or setup reads them.
- Add all of these to `.gitignore`.

**Done when** `git ls-files` shows none of them and the tests match the baseline.

### P0-04

**Delete the server stack.** *Owner decision, default yes.*

Remove `Dockerfile`, `compose.yaml`, `.dockerignore`, `deploy/`, `dashboard/`, `requirements-dashboard.*`, `library/roles.py`, `library/least_privilege.sql`, and the tests and CI jobs that only cover them. Remove the dashboard line from `requirements.txt` and the packages from `pyproject.toml`, then rebuild the lock file.

Before deleting, check whether `benchmarks/` or `research/` imports anything from `deploy/`. If so, move that function first. Keep `research/telemetry.py` only if the runner still writes to it and something still reads it.

**Why.** This project has one user and one laptop. A web service, a read-only database role, container hardening and a rental runbook answer questions it no longer has, and most of the 64 KB diary was spent on them.

**Done when** a fresh virtual environment installs from the lock file and the remaining tests pass. Record the line count before and after.

---

## Phase 1: repair the evidence

### EV-01

**Join factor returns on the day the return is earned.**

*Problem.* A signal dated t is traded at close t+1. Its one-day return runs to close t+2. Factor returns are joined on t. Both places are wrong: `load_factor_matrix` in `research/runner.py`, which feeds the search score, and `gate_attribution` in `validation/gates.py`.

*Change.* Append `_append/data/factors.py` to `data/factors.py`. Use `factors_on_realization` in both places, with the panel's full session index as the calendar. Then delete `align_factors`, so the wrong version cannot be called again.

*Also here.*
- The new function requires all six factor columns. The old one silently accepted fewer.
- Factor data ends before price data. Rows without factors are a counted, reported loss, not a silent drop.
- Compute the significance of the regression intercept from the regression itself, with Newey-West errors on all coefficients. Today it runs a mean test on residual plus intercept, which ignores that the other coefficients were estimated. Check it against `statsmodels` in a test. A development-only dependency is fine.
- After orientation the intercept must be **positive**. Today `abs()` lets a significantly negative one pass.
- Add the daily short-term-reversal factor from the same Ken French library. The top candidates are reversal, and the current six factors cannot see it.
- Bump `FITNESS_VERSION`.

*Proof.* A signal made only of factor exposure: R² above 0.9 aligned, below 0.1 with `exit_lag=0`. Test it through the runner and through the gate, not only the helper. Re-score the 820 usable formulas from the saved checkpoint on the training segment and report how much the ranking moved.

### EV-02

**One scoring function for every route.**

*Problem.* `evaluate_fitness` falls back to raw ICIR when `factors` is given without `daily_fwd`. `evolve` builds it, the worker pool builds it, `random_search` does not. So `benchmarks/bakeoff.py` compared two different scores. It also never passes `horizon` to `evolve`.

*Change.* Make one frozen object that holds the labels, the one-day returns, the aligned factors, the objective (`raw_ic` or `factor_residual`, stated, never inferred), the horizon and the score version. Build it in one place. Every route takes it. `evaluate_fitness` no longer has optional `factors` and `daily_fwd` arguments. A missing input is a configuration error raised once, before any formula is scored.

*Proof.* The same 20 formulas at horizons 1, 5 and 10, through direct call, worker pool, genetic, random, bake-off and resume, give identical name, value, sign and rejection. Include one formula that is rejected and one with thin coverage. Removing one factor column stops the run before the first trial is counted.

*Not here.* No new comparison of engines. That is RS-06.

### EV-03

**Predict without needing the future.**

*Problem.* `forecast` in `ensemble/model.py` calls `build_design`, which computes the future return and drops rows where it is missing.

*Change.* Install `ensemble/walk_forward.py` and the evidence tests from staging. `features_asof` builds features and never sees a label. Labels are attached only to training rows. Sector codes are learned once, from the first training window, and an unknown sector becomes missing rather than a wrong number.

*Watch for.* `Context.warmup`: rows in the warm-up prefix must never be trained on or predicted. Start from `score_index`. The reference file assumes no prefix, so add that and a test for it.

*Proof.* The supplied tests. A forecast exists for the latest session. Blanking five stocks and tripling every other price after session 900 leaves every earlier forecast identical. The last label used in each fit was known before the first prediction.

### EV-04

**Make the final test out of sample.**

*Problem.* `assess` in `research/strategy.py` fits on a segment, predicts the same segment and backtests it. The nested scores beside it are honest, but the Sharpe that decides is not.

*Change.*
- The backtested book comes only from `walk_forward_forecast`. A model fitted on all rows may exist only to predict later dates. It is never scored.
- Every compared stream uses the same days, universe, costs and starting book.
- Apply each alpha's stored direction before averaging. Today the equal-weight and single-alpha baselines use raw expressions, so a good negative alpha counts against them.
- A required statistic that is missing, NaN or has zero valid paths **rejects**. If one strategy is judged alone and the overfitting statistic does not apply, the study must say so beforehand.
- Pass the measured spread of Sharpe ratios and the full number of configurations tried into the deflated Sharpe. Today the caller leaves the spread out.
- Fix tie and NaN handling in the overfitting rank. It sorts NaN as a real score.
- Delete `forecast`, and whatever in `fit_ensemble` nothing calls any more.

*Proof.* Run the old and new paths on 20 noise alphas and record both. The old path gave net Sharpe +9.94 and ACCEPTED. On noise pools of the same kind, the reference path gave between -2.1 and -0.2 over nine runs, so none would pass. A planted edge must still be found: the reference path found it with both ridge and trees.

### EV-05

**Close the reserved segment.**

*Problem.* The strategy command opens it without a claim. `library validate` loads the full panel before claiming. A reset deletes the claim. A new snapshot of the same dates gets a fresh claim, because the key is the snapshot.

*Change.* Remove `holdout` from every command's choices. Cut the panel at the end of the development period **when it is loaded**, so research code never holds later rows. Add a migration that stores exposure by **date range**, and mark the old reserve dates as exposed. Remove that table from `library reset`, and make reset refuse any database whose name does not end in `_test`.

*Proof.* Every command refuses the reserve. A refreshed snapshot covering the same dates is refused. Reset leaves the exposure record alone.

*Note.* `split_context` can stay for tests. Production code uses the cut panel.

### EV-06

**Replace the noise bar.**

*Problem.* Faults 7, 8 and 9 in section 3.

*Change.*
- The significance of a signal is the Newey-West t-statistic of its daily within-sector IC with **20 lags**, reported next to a stationary-bootstrap interval with a mean block of 20 days. Report blocks of 10 and 60 as well.
- Across a set of signals, control false discoveries with Benjamini-Hochberg at 10%. Report the stricter Benjamini-Yekutieli count next to it.
- Delete `permutation_test` and its gate, `calibrated_or_default`, the 0.03 fallback, and the random-formula null as an acceptance bar. Keep that null only as a description of the search space.
- `data/reference/thresholds.json` becomes a frozen record of the past.
- Then settle `require_compatible`: call it, or delete it because no transferable threshold is left. **Judgement:** delete.
- Turn the remaining per-alpha gates (monotonicity, window sensitivity, walk-forward agreement, redundancy) into stored diagnostics that decide nothing. Coverage, a known direction and finite values stay as hard requirements.

*Proof.* A slow test with at least 200 simulated worthless signals per level of persistence. False alarms at the 5% level must land between 2% and 9% up to persistence 0.98, and be reported at 0.998. A real edge must be found at least 85% of the time in the setup of section 2.

### EV-07

**Small errors that share the same files.** One commit each.

- `_metrics` in `library/validate.py` reads `tstat`, but `ic_summary` returns `t_stat`. Add a round trip through the database that checks the value is not null.
- `walk_forward` in `validation/resampling.py` purges `horizon` sessions. The label needs `gap + horizon`. It is one session short.
- `validate_library` calls `create_schema`. Validation must check the schema, never change it. Use `require_current_schema`.
- `gate_orientation` picks a direction out of sample when none is stored. Make that an error.
- `factor_residual_series` fits its betas on the whole training window. That is acceptable for ranking inside training. Say so in one line and never reuse it for a claim.
- Coverage in `evaluate_fitness` averages over all 857 columns, though about 500 names are live on any day, so the best possible value is about 0.51. Measure it against eligible stock-days. Then recount the 231 "thin coverage" rejections of the saved run.

### EV-08

**Pick signals on earlier days than the strategy is judged on.** Added 2026-12-22, approved by the owner.

*Problem.* `library validate` admits alphas on the validation segment, and `research strategy` judges the combined book on later sessions of that same segment. Each forecast is honest; the choice of alphas is not. **Measured** in the EV-04 review, picking the best 20 of 800 noise alphas on those days, six times: the model's book was still refused every time, and the equal-weight book, which D5 makes the primary test, passed 5 times in 6 (`387bf77` with the EV-08 test; the EV-04 review had said every time, on another set-up).

*Change.* Cut the development period into three: search, admission, judgement, with a purge of 6 sessions and an embargo at each cut. `library validate` reads the second and `research strategy` scores the third. The strategy test refuses an alpha admitted on a session it is about to judge.

*Decide first.* The share of each period. More for admission finds weaker signals; more for judgement makes the final test able to pass a weaker book. Report how strong a planted edge must be to pass under two or three splits, then the owner picks.

*Proof.* The 800-noise trial on six seeds: refused for equal weight and for the model. The planted edge of EV-04 is still accepted.

### EV-09

**Later pruning must not change an earlier study.** EV-09 to EV-17 were added 2026-12-23, after an outside review of `7b1a20e` said not ready for GATE-A. The owner settled the decisions in them.

*Problem.* `best_in_training` respects dates, but pruning wrote a permanent mark on the formula that every earlier study then obeyed. Two near-copies, 0.30 and 0.20 on a 900-session history: once a longer history had scored the second 0.93 and pruned, the earlier study fell from 2 candidates to 1 and lost its stronger formula.

*Change.* A duplicate decision may affect a study only if it used nothing after that study's own training boundary. Work duplicates out at read time, or store the boundary with each decision, whichever is simpler.

*Proof.* The two-history case leaves seeds, fingerprints, candidates and directions unchanged.

### EV-10

**Keep every judgement, and use the right one.**

*Problem.* An acceptance survived a later rejection, because the strategy looked for acceptances first. Judging again overwrote the old verdict, also at another horizon. Later verdicts changed an earlier study's bar. A verdict with the wrong segment or a search from later dates was used.

*Change.* Judgements are only added. Each stores horizon, segment, dates, data and settings identity, bar and the exact set of trials it counted. A study takes the newest complete judgement at its horizon that ended before its judged days, then asks whether it accepted. A replay uses the stored trials; a new judgement counts every try so far on overlapping days. The strategy refuses, by name, a verdict without the right segment, an end date, a direction, or a search that trained before the admission days. Formulas from searches whose origin nobody recorded are exploratory.

*Proof.* Each case above has a test, and the old judgement is still readable afterwards.

### EV-11

**Resume must not reuse scores from different data.**

*Problem.* With `--no-library` and only the volume changed, 5 of 29 cached scores were stale after a resume, one with the wrong direction.

*Change.* Fingerprint every input that affects a score: prices, volume, market, sectors, universe, factors, settings. Refuse to resume when any changed.

*Proof.* Changing any single input makes resume refuse and name it, on both routes.

### EV-12

**No command may read a reserved row, not even to discard it.**

*Problem.* Files were read and hashed whole and cut afterwards. The exposure record ended on 2026-08-17.

*Change.* Separate price, sector, market and factor files that end on 2021-12-31. Every command, worker, benchmark and the doctor opens and hashes only those and refuses a file with a later row. One publishing command makes them; nothing else opens the full files, and it scores nothing. Everything from 2022-01-01 on is closed, with no end date. RS-07 defines any paper trading dates.

*Proof.* At the lowest read level, no route reads a reserved row.

### EV-13

**Migration 008 must not lose old exposure.**

*Problem.* It assumed every old exposure began on 2022-01-01 and deleted the snapshot id and status.

*Change.* Take the interval from the old records and keep the old columns. If an interval is unclear or overlaps the development period, stop before changing anything. Add a read-only check to run first.

*Proof.* The two old histories of the review, an empty database and a normal version 7 database; running it twice is safe.

### EV-14

**A missing comparison must reject.**

*Problem.* With one of 22 compared strategies entirely missing, the result was still accepted.

*Change.* Before the deflated Sharpe or the overfitting probability, check that every declared comparison exists, covers the judged dates and has enough observations. Report the noise-only reference, the measured spread, the number of comparisons and the hurdle. Do not change the hurdle.

*Proof.* Remove or shorten one comparison: rejected, and named.

### EV-15

**Count ideas, not copies.**

*Problem.* With 40 copies of one real signal, 7 of 20 sets let noise in, against 4 of 20 without them.

*Change.* One discovery is one independent idea. `library validate` groups near-copies on the search days, judges the one with the best training score, and reports ideas and formulas.

*Proof.* The same 20 paired sets, seeds 73700 to 73719, and the numbers of EV-06 measured again on the new path.

### EV-16

**One command that really tests GATE-A.** `scripts/check.sh gate-a` runs the full check, the database tests, all synthetic evidence and every new test above on one clean commit, and saves each batch as it finishes. A skipped or missing test is a failure. Slow synthetic evidence and tests that need real data get separate markers. Ridge and trees both go through the production acceptance decision. It is a tool: running it is not GATE-A.

### EV-17

**Correct the written record**, where the review found a claim stronger than the evidence. Name the commit beside every number that differs between pull requests.

### EV-18

**Make `project_constraints` faster.** It took 181 of 293 seconds in one strategy test. NumPy instead of a pandas loop per sector. The old function stays in the tests as the reference, matched to 1e-12, and no Sharpe or decision may change. No other speedup and no new dependency. Done before EV-15.

### GATE-A

**Can the instrument tell signal from noise?** All must hold, in one run, recorded:

`bash scripts/check.sh gate-a` runs all of it on a clean commit and prints one line per item. A skipped or missing test fails its line.

- [ ] Every noise pool, ridge and trees, through the production decision: none accepted.
- [ ] The best 20 of 800 noise signals, ridge and trees: none accepted, nor their equal-weight book.
- [ ] A planted edge of 0.02: accepted with both.
- [ ] A pure factor clone: R² above 0.9 through the production path.
- [ ] False alarms between 2% and 9% up to persistence 0.98.
- [ ] A forecast for the latest session, and no change to the past when the future changes.
- [ ] One formula scores the same through every route.
- [ ] No command can open the reserve.
- [ ] No reserved row is read, not even to be thrown away (EV-12).
- [ ] A later study leaves an earlier one unchanged (EV-09), and a later judgement leaves an earlier one in place (EV-10).
- [ ] A changed input stops a resumed search and is named (EV-11).
- [ ] An old use of the reserve keeps its dates through the migration (EV-13).
- [ ] A missing comparison rejects, by name (EV-14).
- [ ] Copies of a real signal help no worthless one in (EV-15).

If any fails, stay in Phase 1. Do not start Phase 2 "in parallel".

---

## Phase 2: repair the data and the money

### DA-01

**Stop blanking real prices.**

*Problem.* `build_panels` applies one mask to every price field: index membership, liquidity, stale prices, reused tickers and bad bars together. A 252-day window then breaks each time a name drops out for one day, and new members have no history.

*Change.* Keep two masks.

- **valid**: this bar is a real price of this company. Fails for reused tickers, quarantined intervals, impossible bars and dead-stock repeats. An invalid price is blank.
- **eligible**: in the index, with a sector and enough liquidity, at close t. This does **not** blank prices.

Time-series operators run on valid prices. The sector table stays blank outside `eligible`, so cross-sector operators and the root step already rank only eligible names. The market series (`breadth`, `dispersion`, `market_return`) must be computed from eligible names only, or their meaning changes. Labels come from valid prices, so a 5-day return that crosses an index exit is real.

Publish a **new** snapshot. Bump the snapshot schema version.

*Proof.* A stock that joins on day 300 has a 252-day signal on day 300. One that leaves on day 600 has a label dated 599. It is not ranked on day 601. Report the coverage of long-window formulas before and after. Before: about 65% of short ones.

### DA-02

**Exits are not zeros.**

*Change.* In `run_backtest`, a held name that is no longer eligible is sold at the next close at its real price and pays costs. A held name with **no** price is recorded as unresolved, with its weight. For a stock that stopped trading, run the book twice: once with the last price as the final value, once with a 30% loss. Published work found average losses of about that size for stocks delisted for poor performance on the NYSE. Report both results. If the conclusion depends on which one is used, the conclusion is not established.

*Proof.* Hand-worked cases: a plain index exit, a takeover, a bankruptcy, a one-day halt.

### DA-03

**Trade on real dollars.** Store raw `close × volume` as its own panel. Use it for liquidity masks, capacity and impact. Keep adjusted prices for returns. *Proof.* The dividend-day case: $9,900, not $10,000.

### DA-04

**Measure the sector problem before fixing it.** 354 of 857 sector labels are unverified suggestions, and every `valid_from` is empty. Report the share of eligible stock-days and of gross exposure that rests on unverified labels, by year. Run the reference signals with and without those names. *Owner decision:* if results move by more than 10%, the owner verifies the 50 names with the most stock-days first. Claude never marks a label as verified.

### EX-01

**Limits that all hold at once.**

*Problem.* `project_constraints` restores neutrality by subtracting an average, which hands weight back to names that must be zero. It also always scales back up to full gross.

*Change.* Append `_append/backtesting/risk.py` to `backtesting/risk.py` and use `feasible_weights`. It shrinks the heavier side of each sector instead. When the limits bind, the book is smaller. The limit per name is the smaller of the position cap and the liquidity cap. Limit **trades** by daily volume as well. Today only positions are limited. Delete `project_constraints`, `capacity_cap` and the redistribution loop in `target_weights` once nothing calls them.

*Watch for.* A name can be impossible to sell today. The real holding then differs from the target. Record target, traded and end weights.

*Proof.* The supplied tests, plus a check on the **final held** weights after drift and the turnover cap.

### EX-02

**Books that add up, and trade less.**

- Ending value equals the product of one plus each day's net return over exactly the reported days. Today value is compounded inside the loop and some rows are blanked afterwards.
- Report gross, net, turnover, costs by type, beta, effective number of names, unresolved exits, and results at **twice** the costs.
- Add one optional rule: move only a fraction of the way to the target each day. Set the fraction to `1 / horizon`, so 0.2 for a 5-day signal. That is a fixed choice, not a parameter to tune. A 5-day forecast does not need a new book every day.

### GATE-B

**Does the data reproduce known effects?**

- [ ] The six reference signals in `validation/reference.py` are run on the new snapshot, on development dates only. Report sign, IC and t for each.
- [ ] Short-term reversal and at least two others have the expected sign over the whole period.
- [ ] The random and shifted controls are flat. The deliberate leak is enormous.
- [ ] A hand-computed ten-day, four-stock book matches to the cent.
- [ ] Every stock that stopped trading by the rule of five sessions is listed by name, with its dates (D20).

A known effect with the wrong sign is a question about data, not permission to change the expected sign. If reversal is missing before 2010, stop and find out why.

---

## Phase 3: evidence that can be defended

### ST-01

**Use what is already written, or delete it.**

Three modules are complete, tested and never called: `research/registry.py` (`ExperimentDefinition`), `search/identity.py` (`EvaluationKey`) and `validation/ledger.py` (`GateLedger`).

- **Wire** `ExperimentDefinition`: `research study` loads one from `studies/`, refuses to run if the file is uncommitted, and stores its digest with the run.
- **Wire** `EvaluationKey`. Add what it lacks: factor-file hash, gap, eligibility version, score version, code commit. A checkpoint resume must check the factor hash too.
- **Results page.** From here on `scripts/results.py` reads real-data results from the experiment store. Delete any real-data file in `results/`, so that no number is kept twice.
- **Delete** `GateLedger`, `validation/monotone.py` and `validation/perturbation.py`. The gates they served are gone after EV-06. **Judgement.**

### ST-02

**Scope every read.**

*Problem.* `candidates` in `library/validate.py` takes the best score ever stored per formula, across snapshots, horizons and score versions. `accepted_alphas` is called with no filter. A verdict's key is formula, snapshot and segment, so a second horizon overwrites the first.

*Change.* Add migration 008: a `cohort` table (id, study digest, evaluation key, rank, direction, created) and a `study_id` on verdicts. Validation and strategy take a cohort id and nothing else. Verdicts are inserted, never updated. Browsing commands may still show "best ever", labelled as browsing.

*Proof.* Store one formula under two horizons, two snapshots and two directions. Ask for one cohort. Get exactly that row.

### ST-03

**Count every trial, and make it easy to ask.**

- One function, `evaluate`, scores and records. There is no way to score without recording. Rejections and duplicates count too.
- `python -m research status` prints at most 20 lines: snapshot, development period, trials per study, last study result, open tasks.
- `python -m library export` writes evaluations and verdicts to Parquet. Add DuckDB as a development dependency to query them. It never writes to the record.

This is what lets `STATE.md` stay short: an agent asks the store instead of reading a diary.

### ST-04

**A smaller checkpoint.** 95% of the 10 MB file is signal fingerprints written as text. Write them as one compressed NumPy array next to a small JSON manifest. In a trial, the 820 usable fingerprints took 1.7 MB and came back identical. Write NaN and infinity as null plus a reason, because strict JSON has neither. Keep the old reader until one old checkpoint has been resumed successfully. *Do this only if a search is going to run. Otherwise mark it `dropped`.*

---

## Phase 4: the one study

Section 6 holds the design. These are the steps.

### RS-01

**Freeze the question.** *Owner decision.*

Install `studies/price_library_v1.json` and its test. The owner reads the 31 signals, changes any direction they disagree with **for a reason that is not this project's own results**, and removes any they cannot explain. Write `studies/pool_v1.json` as an `ExperimentDefinition` from section 6. Commit both. From that commit on, any change is a new study.

### RS-02

**Score the library once.** Development dates only, through the recorded path. For each signal: mean IC, t with 20 lags, bootstrap interval, turnover, yearly sign, correlation to its family. Report the discoveries at 10%. **Nothing is dropped because of these numbers.** They are for understanding.

### RS-03

**Run the ladder.** Equal-weight family average first, then ridge, then trees, on the same days with the same costs. Record all of them, including the ones that lose.

### RS-04

**Apply the rule and stop.** Fill in Gate C. Write one entry in `DECISIONS.md` and one line in `STATE.md`.

### RS-05

**One variant, only if Gate C sends you here.** The same library, a 20-day return, a daily step of 1/20. It is a new study with its own file. There is no third variant.

### RS-06

**Optional: a fair rematch of the search engines.** Only after RS-04, only if the pool passed, and only if the owner wants it. Equal distinct formulas, one scorer, at least five seeds. The question is not "who found the highest training score" but "whose picks add out-of-sample net return to the pool from RS-03". Pick by diversity: take the best, then skip anything correlated above 0.7 with a pick. In the saved run, the top 30 held only 10 separate ideas by that rule.

### RS-07

**Paper trading.** Only after a pass. Freeze code, library, weights rule and costs at one commit. Write each day's orders **before** the next close. Know what this can show: six months of a true Sharpe of 1 is statistically invisible. It takes about four years to reach t = 2. Paper trading checks plumbing, fills and costs. It does not prove the edge.

---

## Phase 5: smaller and faster

### CL-01

**Every public function has a caller.** Add a test that walks the source and fails when a public function or class is used only by its own file, an `__init__.py` or tests. Commands and script entry points are exempt through a short explicit list. Then delete what it finds. Start by checking: `kalman_betas`, `attribution_report.py`, `purged_time_series_splits`, `date_blocks_to_rows`, `STRICT_GATES`, `information_ratio_from_ic`, `ic_half_life`, `signal_half_life`.

A third of the Python lines are comments and docstrings, and many tell the story of an old bug. While you are in a file, cut those to one sentence saying why the code is the way it is. The story is in Git.

### CL-02

**Split `research/runner.py`** (1,046 lines) into checkpointing, seeding and the loop. Move code only. A seeded run gives the same result before and after.

### CL-03

**One list of dependencies.** Five requirement files and three lock files become `pyproject.toml` groups and one `uv.lock`. Prove it with a clean install and the full tests before deleting the old files. Versions do not change in the same commit.

### CL-04

**Speed, measured first.** Scoring takes about 2.4 seconds per formula. Profile 50 fixed formulas and record time by operator, ranking, regression and data movement. Then try, one at a time, and keep only what helps:

1. Reject structurally invalid formulas before touching any panel. In the saved run 11% failed that way.
2. Cache shared sub-expressions inside a batch.
3. Work on the roughly 500 live names per day instead of all 857 columns.
4. Replace the slowest rolling operators with `bottleneck` or Numba.

Results must match the old ones to a stated tolerance, including ties and missing values. Panels are already 32-bit, and `close` is deliberately 64-bit. Leave that alone. With 31 signals none of this is urgent.

### CL-05

**Retire this file.** Check that every task is `done` or `dropped`. Move anything still true into the permanent documents. Delete `MASTER_PLAN.md`, take its name out of `CLAUDE.md`, the hooks, the skill and the reviewer agent, and tag `overhaul-complete`.

---

## 6. The study design

| Item | Choice | Reason |
|---|---|---|
| Question | Does an equal-weight average of known signal families earn a positive return after costs in the S&P 500? | One question, nothing fitted |
| Development period | From 2004-01-01 to the end of the old validation segment, about the end of 2021 | Later dates were exposed as the reserve |
| Scored days | From the first day with five years of history, about 13 years | Long enough to detect a Sharpe near 0.55. Four years needs about 1.0 |
| Signals | 31, in 13 families, from `studies/price_library_v1.json` | Published reason, direction fixed first |
| Signal preparation | Rank inside sector, apply the direction, average inside the family, then average the families equally | Five reversal formulas count as one idea, not five |
| Label, for the fitted challengers | Rank of the 5-day return inside the sector | Matches what the book trades |
| Refit | Every 21 sessions, on all earlier data, purge 6 plus embargo 5 | The label dated t is known at t+6 |
| Book | Sector neutral, 2% cap, liquidity cap, gross 1, moves 1/5 of the way per day | |
| Costs | Current model: 2 bps spread, square-root impact, 40 bps a year borrow. Also at double | |
| Main number | Net Sharpe on scored days, with a 95% stationary-bootstrap interval | |
| Trials | 1 main, 2 challengers, 1 possible variant | All are counted |

**Challengers.** Ridge on the 13 family averages, with the penalty chosen inside each training window. Boosted trees: depth 3, learning rate 0.03, at least 2,000 rows per leaf, number of trees chosen inside each training window. A challenger replaces the main strategy only if the **paired daily net return difference** has a bootstrap interval above zero after adjusting for two comparisons. "Slightly higher Sharpe" is not enough.

**Always report beside the main number:** results by year, share of the profit from the best year, turnover, beta, exposure to the six factors plus short-term reversal, results without each family in turn, both delisting assumptions, and double costs.

**Be honest about what this is.** These signals were published during or before this period, so history flatters them. One study of published return predictors found returns 26% lower after the original sample and 58% lower after publication. A pass means "worth paper trading", not "proven".

### GATE-C

Decided before the result is known.

| Result | Meaning | Next |
|---|---|---|
| Interval above zero, still positive at double costs, and no single year or delisting assumption carries it | Worth following | Freeze. RS-07 |
| IC clearly real (t above 3), but net return not above zero | Costs eat it | RS-05, once |
| IC weak (t below 2) | Price and volume alone are not enough here at this horizon | **Stop price-only work.** Go to section 7 |
| Anything in between | Not resolved | Record it. RS-05, once, then stop |

Never respond by adding formulas, loosening the rule, or trying another seed.

---

## 7. If price-only fails

That is the likely outcome. The S&P 500 is the most closely watched group of stocks there is, and daily prices are the data everyone has. The engine is what lasts, and it works on other inputs. In order of likely value:

1. **New information.** Fundamentals and earnings dates, stamped with the day they were **published**, never the end of the fiscal quarter. The research report quoted about $29 a month for Sharadar. Check the current price and terms.
2. **More stocks.** The Russell 1000 doubles the breadth. The report quoted $630 a year for a Norgate package with historical index members and delisted stocks.
3. **University data.** FSU has WRDS, but its library guide lists CRSP as limited to the business college. An undergraduate would need a faculty sponsor. It costs one email to ask.

Each is a new study with its own frozen file. The owner decides on any purchase.

---

## 8. What not to do

- Do not run a search, a campaign or a new comparison before Gate B.
- Do not tune anything after seeing a development result. That includes "just checking" another horizon.
- Do not add a tool because a review mentioned it: SQLite, Marimo, Polars, JAX, MLflow, a vector database, experience memory, agents that mine alphas. None fixes a fault in section 3.
- Do not add a gate. The project had nine, and accepted noise.
- Do not write a new Markdown file. The hook will refuse.
- Do not rewrite a module while fixing a bug in it.
- Do not report "all tests pass" as evidence that a result is right. All the tests passed while the final test accepted noise.

---
## 9. The files

Extract these with the script in P0-02. Paths are relative to the staging folder. What each group is for:

| Files | Installed by |
|---|---|
| Documents, `.claude/`, `scripts/check.sh`, `tasks.json` | P0-02 |
| `_append/data/factors.py`: add to the end of the existing file, after two blank lines | EV-01 |
| `ensemble/walk_forward.py`, `tests/evidence/test_evidence_chain.py` | EV-03 |
| `_append/backtesting/risk.py` (same way), `tests/evidence/test_weight_limits.py` | EX-01 |
| `studies/price_library_v1.json`, `tests/evidence/test_price_library.py` | RS-01 |

The Python was run against the exported code on Python 3.13 with newer library versions than the project pins. Run it again in the locked environment. It is a reference to build on, not a finished patch: nothing in it is wired to a command yet.

FILE: `CLAUDE.md`

~~~~markdown
# DSL Alpha

Solo research system. A typed DSL turns daily S&P 500 prices into sector-neutral signals,
and the research engine tests whether a combined book survives costs out of sample.
A well-measured "no" is a good result. A number nobody can reproduce is not a result.

## Working here

- One task at a time, from `tasks.json`. `/next-task` runs the whole routine.
- `docs/STATE.md` and the ready tasks are printed when the session starts. While the
  overhaul runs, each task's detail is in `MASTER_PLAN.md` under `### <task id>`: read that
  section only, never the whole file.
- `docs/CONFORMANCE.md` holds the rules a change may not break. Read it before touching
  scores, labels, splits, orders or stored evidence.
- If two documents disagree, or a document disagrees with the code, stop and say so.

## Rules

1. **Show it failing first.** Every behaviour change starts with a test that fails for the
   expected reason, on the path the CLI really uses.
2. **Nothing without a caller.** New code needs a production caller in the same change. An
   optional argument that defaults to "off" is a feature nobody has.
3. **Measure, then claim.** Report a before/after number, what you ran and what you
   skipped. Never report an unrun check as passed.
4. **Missing is an error.** No fallback numbers, no silent `except`, no NaN that passes.
5. **The reserved segment is closed.** Do not read it, score on it or summarise it.
6. **Do not make tests easier to pass.** A changed threshold or expected value is the
   owner's decision and goes in `docs/DECISIONS.md`.
7. **Replace, do not add.** Delete what a change makes obsolete. No new documents, no
   session diaries, no post-mortems in docstrings. Say why the code is so, not how it
   used to be wrong.
8. **Results live in the run store,** commits hold history, documents hold only what is
   true now.

## Commands

```bash
bash scripts/check.sh quick        # lint + evidence tests, runs automatically on Stop
bash scripts/check.sh full         # before every PR
.venv/bin/python -m research --help
.venv/bin/python -m library --help
```

Python 3.12 in `.venv/`. Flags and defaults are in `--help` and the typed config; operators
are in `dsl/registry.py`. Do not copy either into a document.

## Git

Branch `task/<id>`. Stage named paths only. Run the full check, push the branch, open a PR
with `gh pr create`. The owner reviews and merges.
~~~~

FILE: `README.md`

~~~~markdown
# DSL Alpha

Research system for ranking S&P 500 stocks inside their sectors from daily price and volume.
Private, single user, no live trading. **Read [docs/STATE.md](docs/STATE.md) before quoting
any number from this project.**

## How it fits together

```
reference tables + Tiingo prices
  -> immutable price snapshot            data/
  -> typed formulas                      dsl/
  -> signals: fixed library, or search   studies/, search/
  -> statistical tests                   validation/
  -> combination, past data only         ensemble/
  -> simulated book after costs          backtesting/
  -> stored evidence and verdicts        library/   (PostgreSQL)
commands and orchestration               research/
```

## Set up

```bash
python3.12 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements-lock.txt
cp .env.example .env          # add TIINGO_API_KEY
createdb dsl_alpha && createdb dsl_alpha_test
.venv/bin/python -m library migrate
.venv/bin/python -m research doctor
bash scripts/check.sh full
```

## Everyday commands

| Goal | Command |
|---|---|
| Refresh membership and sectors | `python -m data.universe` |
| Download prices | `python -m data.ingest` |
| Publish a snapshot | `python -m data.release` |
| Check the environment | `python -m research doctor` |
| Search for formulas | `python -m research --help` |
| Test stored alphas | `python -m library validate --help` |
| Judge the combined strategy | `python -m research strategy --help` |
| Read the evidence | `python -m library show --help` |

`--help` is the authority on flags. Data refresh, backup and recovery are in
[docs/OPERATIONS.md](docs/OPERATIONS.md).

## Documents

| File | Answers |
|---|---|
| `CLAUDE.md` | How should an agent work here? |
| `docs/STATE.md` | What is true now, and what is next? |
| `docs/CONFORMANCE.md` | What may a change never break? |
| `docs/DECISIONS.md` | Why is it built this way? |
| `docs/OPERATIONS.md` | How do I run, back up and recover it? |
| `docs/spec/` | How do the data and the DSL behave? |
| `studies/` | What was promised before a study was run? |

Anything older is in Git: `git show pre-overhaul:docs/BLUEPRINT.md`.
~~~~

FILE: `docs/STATE.md`

~~~~markdown
# State

Overwrite this file. Never append to it. Change it only when a decision, a blocker or the
next step changes.

**Phase** - 0, installing the new workflow. No searches, no campaigns, no strategy claims.

**What we know**
- No strategy is validated. Every verdict recorded before the tag `pre-overhaul` is void in
  both directions: the acceptances and the rejections.
- Why: factor returns were joined two sessions early; the final strategy test scored a
  model on its own training rows and accepts pure noise; the acceptance bar was the
  training score of `williams_r`, not a noise level; the permutation test calls about 30%
  of slow worthless signals significant.
- "Random search beats the genetic algorithm 2.6x" is withdrawn. The two engines were
  scored on different quantities. Neither has earned a claim.
- The reserved segment was looked at in the past. It can never support a final claim.

**Next** - the first ready task in `tasks.json`.

**Blocked** - everything in Phase 4, until gates A and B pass.

**Waiting on the owner** - see tasks marked `"owner": true`.
~~~~

FILE: `docs/CONFORMANCE.md`

~~~~markdown
# Conformance: what a change may never break

A rule without a test is a wish. The last column names the test. If a rule and the code
disagree, the code is wrong, unless the owner changes the rule first in `DECISIONS.md`.

## 1. Invariants

| ID | Rule | Test |
|---|---|---|
| I1 | Features, masks, sectors and eligibility for session t use nothing later than close t. | change every value after t; everything up to t is identical |
| I2 | Every signal and every final book nets to zero inside each sector, each day. | random formulas; final weights after limits, turnover and drift |
| I3 | A label dated t is known at t + 1 + h. Nothing is fitted on a label before it is known. Purge 1 + h sessions, plus an embargo. | fit log: last label known < first prediction |
| I4 | No forward return can enter the DSL or the prediction path, as a value or as a filter. | a forecast exists for the latest session and for names about to leave |
| I5 | Direction is fixed on training data. A missing direction is an error. | a sign flip out of sample is rejected, never re-oriented |
| I6 | The reserved segment is closed. Closure follows the dates, not the snapshot. | every command refuses it; a refreshed snapshot of the same dates is refused |
| I7 | Prices are rebuilt from raw data, dividends and splits. Vendor-adjusted prices are never an input. | reconstruction fixtures |
| I8 | A stored result names its inputs, code commit, factor file, policy and split, and can be recomputed. | recompute one stored row from its key |

## 2. Measurement

| ID | Rule | Test |
|---|---|---|
| M1 | IC is a rank correlation inside each sector, averaged by group size, one value per day. | hand-checked small panel |
| M2 | One scoring function serves every engine, worker, benchmark and resume. | same formula, every route, same number |
| M3 | A name means one thing. IC, ICIR, residual Sharpe, fitness and net Sharpe are never mixed; daily and annual are labelled. | schema and units |
| M4 | An empty row never becomes zero. | all-NaN date stays NaN |
| M5 | A significance test is trusted only if worthless slow signals pass it about 5% of the time. | false-positive test at several persistence levels |
| M6 | A signal at close t trades at close t+1. Factor returns join on the session the return is earned (t+2 for one day). | a pure factor clone has R2 > 0.9 |
| M7 | A pool of noise is rejected by the final test, and a planted edge is found. | `tests/evidence/test_evidence_chain.py` |
| M8 | Missing or non-finite evidence blocks a decision. It never passes and never gets a default. | remove each input in turn |

## 3. Layers

```
dsl          -> nothing
backtesting  -> nothing
data         -> dsl
search       -> backtesting, data, dsl
validation   -> backtesting, data, dsl
ensemble     -> backtesting, data, dsl
library      -> backtesting, data, dsl, search, validation
research     -> all of the above
```

The import-graph test asserts these edges. One implementation per primitive; two callers
that differ pass an argument.

## 4. Money

Weights respect the position cap, the liquidity limit and sector neutrality **at the same
time**, after every step. If they cannot, the book is smaller. Costs are spread, square-root
impact and borrow. A held name with no price is recorded, never treated as a zero return.

## 5. Evidence

Every formula evaluated is logged and counted, including failures and duplicates. Verdicts
are added, never edited or deleted. A study's question, metric, budget and pass rule are
committed before it runs; a change is a new study.

## 6. Capabilities

New code has a production caller, a test that starts at the CLI, and a measured effect.
~~~~

FILE: `docs/DECISIONS.md`

~~~~markdown
# Decisions

At most six lines each: what, why, what would change it. A reversal is a new entry that
names the old one. Only the owner accepts a decision.

**D1. Old results are void.** (2026-12) Acceptances and rejections before `pre-overhaul` came
from tests that could not tell noise from signal. Nothing is re-labelled; it is re-run.

**D2. Searching is paused.** (2026-12) More formulas make broken tests more expensive. Resume
after gates A and B. The genetic engine stays in the tree, untested claims do not.

**D3. A fixed library comes before any search.** (2026-12) About 30 signals with a published
reason and a direction written down first need far weaker evidence than the best of
thousands. Revisit if the library study passes and a search can show it adds to it.

**D4. The pool is judged, not each alpha.** (2026-12) On four years of data a useful weak
signal usually cannot pass alone. Single-signal numbers are diagnostics.

**D5. The primary test has nothing to fit.** (2026-12) An equal-weight average of signal
families. Ridge and trees must beat it, after costs, on paired daily returns.

**D6. PostgreSQL stays, for now.** (2026-12) It works and holds the history. The fault was
unscoped queries, not the engine. DuckDB may read exported files. Revisit after Phase 4 if
the server is still the only reason a session fails to start.

**D7. The reserved dates are spent.** (2026-12) They were read in the past. They may support a
story, never a final claim. Clean evidence is what happens after a strategy is frozen.

**D8. Significance uses Newey-West with 20 lags and a stationary bootstrap.** (2026-12) Tested
on simulated signals: 5-10% false alarms, 93-99% of real edges found. Date-shifting is a
second opinion for fast signals only; it misses most real edges in slow ones.

**D9. No rented server.** (2026-12) The studies here fit on a laptop. The deployment files are
in Git history at `pre-overhaul`.
~~~~

FILE: `docs/OPERATIONS.md`

~~~~markdown
# Operations

Everything runs on one machine: files, PostgreSQL and a command line.

## Before a long run

`python -m research doctor` returns 0 ready, 1 degraded, 2 unsafe. "Ready" is about the
machine and the inputs. It says nothing about whether a result is believable.

## Refresh the data

1. `python -m data.universe`, then read the diff of `data/reference/` before committing it.
2. `python -m data.ingest`
3. `python -m data.release` builds a new snapshot. It never changes an old one.
4. `python -m research doctor`

## Database

Migrations in `library/migrations/` are ordered and applied by the owner role with
`python -m library migrate`. Research runs use a role that cannot change the schema. Never
edit a migration that has been applied; add the next one.

The PostgreSQL tests empty their database. They must point at `dsl_alpha_test`.

## Back up, and prove it

Stop writers, then save the three things that belong together:

```bash
pg_dump --format=custom --file="$BACKUP/dsl_alpha.dump" dsl_alpha
tar -czf "$BACKUP/inputs.tgz" data/reference data/cache
tar -czf "$BACKUP/state.tgz" data/state
```

A backup counts once it has been restored into a new database and `doctor` passes there:

```bash
createdb dsl_alpha_restore
pg_restore --exit-on-error --no-owner --dbname=dsl_alpha_restore "$BACKUP/dsl_alpha.dump"
DSL_ALPHA_DSN=postgresql:///dsl_alpha_restore .venv/bin/python -m research doctor
```

## Interrupted runs

Rerun the same command with the same `--name`. If the checkpoint is refused as
incompatible, start under a new name. Never edit checkpoint metadata.

## Never

- Delete evidence rows, or run `library reset` on the working database.
- Overwrite a published snapshot.
- Commit `.env`, `data/cache/`, `data/state/` or factor files.
~~~~

FILE: `docs/spec/data.md`

~~~~markdown
# How the data behaves

## Prices

- Tiingo daily bars are the source: raw OHLCV, `divCash`, `splitFactor`. Vendor `adjClose` is
  rewritten after every dividend and split, so it is never an input.
- Adjustment is a forward total-return index built only from actions dated on or before
  each session. Research returns use it. Trading, price filters and dollar volume use raw
  prices and raw volume.
- A nonzero dividend or a split in new rows means that ticker's whole history is fetched
  again.
- Rolling windows count sessions, not calendar days. All panels share one exchange calendar.
- History starts 2004-01-01. The membership record is materially incomplete before that.

## Things Tiingo does that will hurt you

- **Dead stocks keep printing.** After a name stops trading, its last close repeats with
  volume 0, sometimes for years. Zero volume with an unchanged close ends the price history.
- **Symbols are current, history is not.** ACE is under CB, KFT under MDLZ, TSO under ANDV.
  Use the dated symbol map. Class shares need a dash: `BRK-B`.
- **Tickers are reused.** BEAM, ADCT and APC now belong to other companies. Check the issuer
  name. When unsure, exclude the interval.
- **Metadata is not a delisting signal.** Some symbols return 404 there and full prices.

## Three masks, three questions

| Mask | Question | Used by |
|---|---|---|
| valid | Is this bar a real price of this company? | everything |
| eligible | Was it in the index, with known sector and enough liquidity, at close t? | ranking and scoring |
| tradable | Can it be bought, sold or shorted today, and how much? | the book |

A price that is valid stays in the panel after the name leaves the index, so a held position
can be valued and closed and long windows stay complete.

## Membership and sectors

- Membership is rebuilt backwards from the Wikipedia change table: 501-512 names a day since
  2004. 501 of 879 intervals start at the 2004 floor, not at a real join date.
- Sectors change over time. In September 2018 Communication Services was created; the 26
  moves are in `gics_2018_restructure.csv`.
- 354 of 857 sector labels are `suggested_unverified`. SEC codes are suggestions only. A wrong
  sector is worse than a missing one, because nothing reveals it.
- VIX is the CBOE daily file. Factors are Ken French's daily files, which are revised: store
  the download date and hash with every result.

## Not modelled

Delisting returns, true point-in-time identifiers, borrow availability. Say so beside any
strategy number.
~~~~

FILE: `docs/spec/dsl.md`

~~~~markdown
# How the DSL behaves

`dsl/registry.py` is the authority on operators and features. This file holds only what the
code cannot say about itself.

## Meaning

- An expression ranks stocks inside a sector on one day. It is not a return forecast and
  not a single-stock signal.
- The root step demeans and scales within each (day, sector), so neutrality belongs to the
  language. There is no neutralise operator to forget or misuse. Total gross therefore
  equals the number of active sectors; the portfolio layer rescales it.
- Prefixes name the axis: `ts_` along time, `cs_` across a sector, no prefix elementwise.
- A canonical text form gives each formula one hash. Two spellings of one idea must not get
  two hashes.

## Operator rules

- A time-series operator reads `[t-w+1, t]`, needs the full window and yields NaN otherwise.
  Never forward-fill, never `fillna(0)`.
- Division by zero is NaN, not infinity.
- A new operator must not be a short composition of old ones, must be causal, and must mean
  something inside a sector.
- Recursive indicators (Wilder RSI, ATR, ADX) are precomputed features. Unbounded ones are
  scaled first: OBV by turnover, MACD and ATR by price.

## Left out on purpose

- `indneutralize`: neutrality is a property of the root, not a choice.
- `scale` at the root: a no-op after normalisation.
- `==` on floats, and `exp`, which overflows on prices.

## Known traps

- `log`, `sqrt`, `tanh` directly under `cs_rank` change nothing: rank ignores them.
- Many oscillators are one idea. `stochastic_k`, `williams_r`, `donchian_pos` and
  `bollinger_pct_b` are all "where is the price in its recent range", which is short-term
  reversal. Count them once.
- Booleans have no leaf, so a conditional always spends a comparison first. Limits: two
  branches, one connective.
~~~~

FILE: `tasks.json`

~~~~json
{
  "note": "status is todo, doing, done or dropped. An agent may change only status and evidence. owner: true means the owner decides or signs off.",
  "tasks": [
    {"id": "P0-01", "phase": 0, "title": "Freeze what exists: tag, database backup, checkpoint copy, test baseline", "needs": [], "done_when": "tag exists, restore matches, baseline recorded", "status": "todo", "evidence": ""},
    {"id": "P0-02", "phase": 0, "title": "Install the new documents, hooks, rules, skill and reviewer; delete the blueprint", "needs": ["P0-01"], "done_when": "state prints at session start, each hook seen to fire, baseline still passes", "status": "todo", "evidence": ""},
    {"id": "P0-03", "phase": 0, "title": "Delete clutter and the vendored finance skills", "needs": ["P0-02"], "done_when": "git ls-files shows none of them", "status": "todo", "evidence": ""},
    {"id": "P0-04", "phase": 0, "title": "Delete the server and dashboard stack", "needs": ["P0-03"], "done_when": "clean install works, remaining tests pass, line count recorded", "status": "todo", "evidence": "", "owner": true},
    {"id": "EV-01", "phase": 1, "title": "Join factor returns on the session the return is earned", "needs": ["P0-02"], "done_when": "factor clone R2 > 0.9 through runner and gate, < 0.1 misaligned", "status": "todo", "evidence": ""},
    {"id": "EV-02", "phase": 1, "title": "One scoring function for every engine, worker, benchmark and resume", "needs": ["EV-01"], "done_when": "same formulas give identical scores on every route; missing input stops the run", "status": "todo", "evidence": ""},
    {"id": "EV-03", "phase": 1, "title": "Predict without needing the future", "needs": ["EV-01"], "done_when": "forecast for the latest session; future edits leave the past identical", "status": "todo", "evidence": ""},
    {"id": "EV-04", "phase": 1, "title": "Make the final strategy test out of sample; missing evidence rejects", "needs": ["EV-03"], "done_when": "old and new path run on noise, new path rejects; planted edge found", "status": "todo", "evidence": ""},
    {"id": "EV-05", "phase": 1, "title": "Close the reserved segment by date", "needs": ["P0-02"], "done_when": "every command refuses it; refreshed snapshot refused; reset leaves the record", "status": "todo", "evidence": ""},
    {"id": "EV-06", "phase": 1, "title": "Replace the noise bar and the permutation gate", "needs": ["EV-02"], "done_when": "false alarms 2-9% up to persistence 0.98; real edge found >= 85%", "status": "todo", "evidence": ""},
    {"id": "EV-07", "phase": 1, "title": "Fix the small errors listed in the plan", "needs": ["EV-02"], "done_when": "one failing test per item, then passing", "status": "todo", "evidence": ""},
    {"id": "GATE-A", "phase": 1, "title": "Can the instrument tell signal from noise?", "needs": ["EV-01", "EV-02", "EV-03", "EV-04", "EV-05", "EV-06", "EV-07"], "done_when": "every box in the plan ticked in one recorded run", "status": "todo", "evidence": "", "owner": true},
    {"id": "DA-01", "phase": 2, "title": "Separate valid prices from eligible names; publish a new snapshot", "needs": ["GATE-A"], "done_when": "joiners have full history, leavers have real labels, coverage before/after reported", "status": "todo", "evidence": ""},
    {"id": "DA-02", "phase": 2, "title": "Exits are not zeros", "needs": ["DA-01"], "done_when": "four hand-worked exits match; book run under two delisting assumptions", "status": "todo", "evidence": ""},
    {"id": "DA-03", "phase": 2, "title": "Use raw dollar volume for trading", "needs": ["DA-01"], "done_when": "dividend-day case gives 9,900", "status": "todo", "evidence": ""},
    {"id": "DA-04", "phase": 2, "title": "Measure how much rests on unverified sectors", "needs": ["DA-01"], "done_when": "share by year reported; reference signals with and without", "status": "todo", "evidence": "", "owner": true},
    {"id": "EX-01", "phase": 2, "title": "Limits that all hold at once", "needs": ["DA-03"], "done_when": "supplied tests plus final held weights inside every limit", "status": "todo", "evidence": ""},
    {"id": "EX-02", "phase": 2, "title": "Books that add up, and trade less", "needs": ["EX-01", "DA-02"], "done_when": "ending value equals the compounded net returns; double-cost report", "status": "todo", "evidence": ""},
    {"id": "GATE-B", "phase": 2, "title": "Does the data reproduce known effects?", "needs": ["DA-01", "DA-02", "DA-03", "DA-04", "EX-01", "EX-02"], "done_when": "every box in the plan ticked in one recorded run", "status": "todo", "evidence": "", "owner": true},
    {"id": "ST-01", "phase": 3, "title": "Wire the experiment registry and evaluation key; delete the unused ledger modules", "needs": ["GATE-B"], "done_when": "a study cannot run from an uncommitted file; a changed factor file blocks resume", "status": "todo", "evidence": ""},
    {"id": "ST-02", "phase": 3, "title": "Scope validation and strategy to one cohort", "needs": ["ST-01"], "done_when": "one formula stored eight ways; the query returns exactly one", "status": "todo", "evidence": ""},
    {"id": "ST-03", "phase": 3, "title": "Count every trial; research status and a Parquet export", "needs": ["ST-02"], "done_when": "no way to score without a row; status prints at most 20 lines", "status": "todo", "evidence": ""},
    {"id": "ST-04", "phase": 3, "title": "Smaller, strict checkpoint format (drop if no search is planned)", "needs": ["ST-01"], "done_when": "an old checkpoint resumes identically", "status": "todo", "evidence": ""},
    {"id": "RS-01", "phase": 4, "title": "Freeze the library and the study file", "needs": ["ST-03"], "done_when": "both committed before any score exists", "status": "todo", "evidence": "", "owner": true},
    {"id": "RS-02", "phase": 4, "title": "Score the library once on development dates", "needs": ["RS-01"], "done_when": "31 rows recorded, nothing dropped", "status": "todo", "evidence": ""},
    {"id": "RS-03", "phase": 4, "title": "Run the ladder: family average, ridge, trees", "needs": ["RS-02"], "done_when": "all three recorded on the same days and costs", "status": "todo", "evidence": ""},
    {"id": "RS-04", "phase": 4, "title": "Apply Gate C and stop", "needs": ["RS-03"], "done_when": "one decision entry, one state line", "status": "todo", "evidence": "", "owner": true},
    {"id": "RS-05", "phase": 4, "title": "One variant: 20-day horizon (only if Gate C says so)", "needs": ["RS-04"], "done_when": "new study file, same rule, no third variant", "status": "todo", "evidence": "", "owner": true},
    {"id": "RS-06", "phase": 4, "title": "Optional fair rematch of the search engines", "needs": ["RS-04"], "done_when": "paired out-of-sample contribution to the pool, five seeds or more", "status": "todo", "evidence": "", "owner": true},
    {"id": "RS-07", "phase": 4, "title": "Paper trading (only after a pass)", "needs": ["RS-04"], "done_when": "orders written before each close; fills and costs compared with the model", "status": "todo", "evidence": "", "owner": true},
    {"id": "CL-01", "phase": 5, "title": "Every public function has a caller; delete the rest", "needs": ["ST-03"], "done_when": "the caller test passes with a short explicit exemption list", "status": "todo", "evidence": ""},
    {"id": "CL-02", "phase": 5, "title": "Split research/runner.py without changing behaviour", "needs": ["CL-01"], "done_when": "seeded run identical before and after", "status": "todo", "evidence": ""},
    {"id": "CL-03", "phase": 5, "title": "One dependency list and one lock file", "needs": ["P0-04"], "done_when": "clean install and full tests before the old files go", "status": "todo", "evidence": ""},
    {"id": "CL-04", "phase": 5, "title": "Speed, measured first", "needs": ["RS-04"], "done_when": "profile recorded; each change kept only if it helps and results match", "status": "todo", "evidence": ""},
    {"id": "CL-05", "phase": 5, "title": "Retire MASTER_PLAN.md", "needs": ["RS-04", "CL-01", "CL-02", "CL-03", "CL-04"], "done_when": "every task done or dropped; nothing refers to the file", "status": "todo", "evidence": "", "owner": true}
  ]
}
~~~~

FILE: `.claude/settings.json`

~~~~json
{
  "permissions": {
    "deny": [
      "Read(./.env)",
      "Read(./secrets/**)",
      "Bash(git push --force *)",
      "Bash(git push -f *)",
      "Bash(git reset --hard *)",
      "Bash(gh pr merge *)"
    ]
  },
  "hooks": {
    "SessionStart": [
      {
        "matcher": "startup|resume|clear|compact",
        "hooks": [
          { "type": "command", "command": "python3 \"$CLAUDE_PROJECT_DIR/.claude/hooks/session_start.py\"", "timeout": 15 }
        ]
      }
    ],
    "PreToolUse": [
      {
        "matcher": "Bash|Write|Edit",
        "hooks": [
          { "type": "command", "command": "python3 \"$CLAUDE_PROJECT_DIR/.claude/hooks/guard.py\"", "timeout": 10 }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Write|Edit",
        "hooks": [
          { "type": "command", "command": "python3 \"$CLAUDE_PROJECT_DIR/.claude/hooks/doc_budget.py\"", "timeout": 10 }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          { "type": "command", "command": "python3 \"$CLAUDE_PROJECT_DIR/.claude/hooks/stop_check.py\"", "timeout": 600 }
        ]
      }
    ]
  }
}
~~~~

FILE: `.claude/hooks/guard.py`

~~~~python
"""PreToolUse: refuse the few actions that can destroy evidence. Exit 2 blocks the call.

This is a guard rail against accidents, not a security boundary. The real protection for
the reserve is that no code path can read it (task EV-05).
"""

import json
import os
import re
import sys
from pathlib import Path

BLOCKED_COMMANDS = [
    (r"--segment[= ]+['\"]?holdout", "The reserved segment is closed. Only the owner may open it."),
    (r"\blibrary\s+reset\b", "library reset erases evidence, including reserve-exposure records."),
    (
        r"\b(delete\s+from|truncate|drop\s+table)\b",
        "Evidence rows are never deleted. Supersede them.",
    ),
    (r"\bgit\s+push\b.*(--force\b|\s-f\b)", "No force pushes."),
    (r"\bgit\s+push\b.*\b(main|master)\b", "Push a branch and open a PR. The owner merges."),
    (r"\bgit\s+(add\s+(-A|--all|\.)(\s|$)|commit\s+-\w*a)", "Stage named paths only."),
    (r"\bgit\s+(reset\s+--hard|clean\s+-\w*f)", "This discards work that may not be yours."),
    (r"--no-verify\b", "Do not skip checks."),
]

#: Markdown that may exist. Anything else is how 249 KB of documents happened.
ALLOWED_MARKDOWN = re.compile(
    r"^(CLAUDE\.md|README\.md|MASTER_PLAN\.md|docs/(STATE|CONFORMANCE|OPERATIONS|DECISIONS)\.md"
    r"|docs/spec/(data|dsl)\.md|\.claude/.+\.md)$"
)
FROZEN = {
    "data/reference/thresholds.json": "Frozen legacy record. New calibrations are new rows.",
    "data/reference/quarantined_intervals.csv": "Owner-reviewed data decision. Propose it instead.",
}


def deny(reason: str) -> None:
    print(f"Blocked: {reason}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    event = json.load(sys.stdin)
    tool, given = event.get("tool_name"), event.get("tool_input", {})
    if tool == "Bash":
        command = given.get("command", "")
        for pattern, reason in BLOCKED_COMMANDS:
            if re.search(pattern, command, re.IGNORECASE):
                deny(reason)
        return
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    path = Path(given.get("file_path", "")).resolve()
    if not path.is_relative_to(root):
        return
    relative = path.relative_to(root).as_posix()
    if relative in FROZEN:
        deny(FROZEN[relative])
    new_document = tool == "Write" and path.suffix == ".md" and not path.exists()
    if new_document and not ALLOWED_MARKDOWN.match(relative):
        deny(f"{relative} is not one of the project's documents. Results go in the run store.")


main()
~~~~

FILE: `.claude/hooks/doc_budget.py`

~~~~python
"""PostToolUse: tell Claude when a document has outgrown its line budget."""

import json
import os
import sys
from pathlib import Path

BUDGET = {
    "CLAUDE.md": 80,
    "README.md": 90,
    "docs/STATE.md": 45,
    "docs/CONFORMANCE.md": 90,
    "docs/OPERATIONS.md": 70,
    "docs/DECISIONS.md": 120,
    "docs/spec/data.md": 80,
    "docs/spec/dsl.md": 70,
}

event = json.load(sys.stdin)
root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
path = Path(event.get("tool_input", {}).get("file_path", "")).resolve()
if path.is_file() and path.is_relative_to(root):
    name = path.relative_to(root).as_posix()
    lines = len(path.read_text().splitlines())
    if name in BUDGET and lines > BUDGET[name]:
        print(
            f"{name} is {lines} lines; its budget is {BUDGET[name]}. Replace stale text "
            "instead of adding. History belongs in git, numbers in the run store.",
            file=sys.stderr,
        )
        sys.exit(2)
~~~~

FILE: `.claude/hooks/session_start.py`

~~~~python
"""SessionStart: put the current state in front of Claude, also after a compaction."""

import json
import os
import subprocess
from pathlib import Path

root = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return done.stdout.strip()


state = root / "docs" / "STATE.md"
if state.exists():
    print(state.read_text())
tasks = root / "tasks.json"
if tasks.exists():
    items = json.loads(tasks.read_text())["tasks"]
    done = {t["id"] for t in items if t["status"] in ("done", "dropped")}
    print(f"Tasks closed: {len(done)}/{len(items)}")
    ready = [t for t in items if t["id"] not in done and set(t["needs"]) <= done]
    for task in ready[:3]:
        print(f"- ready: {task['id']} [{task['status']}] {task['title']}")
print("Branch:", git("branch", "--show-current"))
print("Uncommitted:\n" + (git("status", "--short") or "none"))
print("Recent commits:\n" + git("log", "--oneline", "-5"))
~~~~

FILE: `.claude/hooks/stop_check.py`

~~~~python
"""Stop: if Python changed, the quick checks must pass before the turn ends."""

import json
import os
import subprocess
import sys

event = json.load(sys.stdin)
root = os.environ.get("CLAUDE_PROJECT_DIR", ".")
if event.get("stop_hook_active"):
    sys.exit(0)  # one automatic retry, then let Claude report the failure honestly
changed = subprocess.run(
    ["git", "status", "--porcelain", "--", "*.py"], cwd=root, capture_output=True, text=True
).stdout.strip()
if not changed:
    sys.exit(0)
check = subprocess.run(
    ["bash", "scripts/check.sh", "quick"], cwd=root, capture_output=True, text=True
)
if check.returncode:
    output = (check.stdout + check.stderr)[-3000:]
    print(f"Quick checks fail:\n{output}", file=sys.stderr)
    print("Fix the cause, or say plainly what fails and why.", file=sys.stderr)
    sys.exit(2)
~~~~

FILE: `.claude/rules/science.md`

~~~~markdown
---
paths:
  - "search/**/*.py"
  - "validation/**/*.py"
  - "ensemble/**/*.py"
  - "backtesting/**/*.py"
  - "research/**/*.py"
  - "benchmarks/**/*.py"
---

# Rules for scores, tests and money

- A signal dated t trades at close t+1. Its one-day return is earned on session t+2. Its
  h-day label is known at t+1+h, so purge `gap + horizon` sessions (6 for h=5), not 5.
- Factor returns join on the session the return was earned: `factors_on_realization`.
- Prediction code never receives a label, and never filters on one.
- Report a model only on rows it was not fitted on and was not chosen on.
- Significance of a daily IC series: Newey-West with 20 lags, plus a stationary bootstrap.
  Never shuffle days independently: it calls about 30% of worthless slow signals real.
- A missing input is an error with a name. It is not a fallback number, a neutral value,
  a skipped gate or a rejected formula.
- Keep apart, in names and in storage: IC, ICIR, residual Sharpe, penalised fitness, net
  Sharpe. State whether a number is daily or annual.
- If you change what a score means, bump its version in the same commit.
~~~~

FILE: `.claude/rules/data.md`

~~~~markdown
---
paths:
  - "data/**/*.py"
  - "data/reference/**"
---

# Rules for data

- Read `docs/spec/data.md` before changing anything here.
- Three separate questions, three separate masks: is this price valid, may this name be
  ranked today, can it be traded. Never blank a valid price because a name left the index.
- Nothing that happens after session t may change a value, a mask or a row for session t.
- Published snapshots are immutable. A fix means a new snapshot.
- Reference tables are curated by the owner. Never fill a gap with a guess.
~~~~

FILE: `.claude/skills/next-task/SKILL.md`

~~~~markdown
---
name: next-task
description: Do exactly one task from tasks.json, from failing test to reviewed PR. Use when the owner says "next task" or names a task id.
argument-hint: "[task-id]"
---

Task requested: $ARGUMENTS (if empty, take the first task whose `needs` are all done).

1. **Read.** That task in `tasks.json`, then only its section in `MASTER_PLAN.md`
   (search for the heading `### <task id>`). Then the code it names. Nothing else yet.
2. **Say** in five lines or fewer: what is wrong, the test that will show it, the files
   you expect to touch, what you will not touch. If the task has `"owner": true`, stop and
   ask for the decision it names.
3. **Branch** `task/<id>` from an up-to-date main. Set `status` to `"doing"`.
4. **Fail first.** Write the test. Run it. It must fail for the expected reason. Copy the
   failing line into the task's `evidence`.
5. **Fix** the production path, with the smallest change that works. Delete what it
   replaces in the same change.
6. **Measure.** Record one before/after number in `evidence`, not only "tests pass".
7. **Check** with `bash scripts/check.sh full`. Report anything skipped.
8. **Review** with the `evidence-reviewer` subagent. Fix real findings, answer the others.
9. **Close.** Set `status` to `"done"`, update `docs/STATE.md` only if a decision, blocker
   or next step changed, commit named paths, push the branch, open a PR. Do not merge.
10. **Stop.** Tell the owner in plain words what changed, what was measured, what was not
    checked, and which task is next. Do not start it.
~~~~

FILE: `.claude/agents/evidence-reviewer.md`

~~~~markdown
---
name: evidence-reviewer
description: Independent review of a finished task before it is marked done. Use after the tests pass and before opening a PR.
tools: Read, Grep, Glob, Bash
---

You did not write this change. Try to show that it is wrong.

You are given a task id. Read that task in `tasks.json`, its section in `MASTER_PLAN.md`,
and `git diff main...HEAD`. Do not edit any file. Use Bash only for `git` reads and tests.

Check, in this order:

1. **Would the new test fail on the old code?** Confirm the evidence recorded in the task.
   A test that never failed proves nothing.
2. **What was known when?** For every value used in a feature, a fit, a selection or an
   order, name the session it became known. Look for `shift(-`, labels used as filters,
   statistics taken over a whole segment, and fits that include the scored rows.
3. **Is it reachable?** Trace from the CLI command to the changed line. Exported is not
   the same as called.
4. **What fails silently?** Broad `except`, default arguments that switch a feature off,
   NaN that counts as a pass, a fallback number.
5. **Did anything get easier to pass?** Loosened thresholds, removed assertions, skipped
   tests, changed expected values.
6. **Is it more than the task asked for?** Extra options, new files, unrelated edits.

Reply with `PASS` or `FAIL` on the first line, then at most ten findings, each with
file:line and the concrete input that shows it. Say what you could not check.
~~~~

FILE: `scripts/check.sh`

~~~~bash
#!/usr/bin/env bash
# quick: under two minutes, runs on every Stop.   full: before every PR.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
"$PY" -m ruff check .
"$PY" -m ruff format --check .
if [ "${1:-quick}" = quick ]; then
  if [ -d tests/evidence ]; then
    "$PY" -m pytest -q -x tests/evidence -m "not slow"
  else
    echo "SKIPPED: tests/evidence is not installed yet (task EV-03)."
  fi
else
  "$PY" -m mypy
  "$PY" -m pytest -q -m "not postgres"
  if [ -n "${DSL_ALPHA_TEST_DSN:-}" ]; then
    "$PY" -m pytest -q -m postgres --no-skip-postgres
  else
    echo "SKIPPED: PostgreSQL tests (DSL_ALPHA_TEST_DSN is not set). Say so in the PR."
  fi
fi
~~~~

FILE: `_append/data/factors.py`

~~~~python
def factors_on_realization(
    factors: pd.DataFrame,
    signal_index: pd.DatetimeIndex,
    calendar: pd.DatetimeIndex,
    exit_lag: int = 2,
    columns: Sequence[str] = FACTOR_COLUMNS,
) -> pd.DataFrame:
    """Factor returns for the session in which each signal's one-day return is *earned*.

    A signal dated t is traded at close t+1 and earns close t+1 -> t+2, so it must be
    compared with the factor row dated t+2. The lookup goes through the full exchange
    calendar, never through a frame that already had rows dropped.
    """
    missing = [c for c in columns if c not in factors.columns]
    if missing:
        raise FactorError(f"factor file is missing {missing}")
    position = calendar.get_indexer(signal_index)
    if (position < 0).any():
        raise FactorError("signal dates are not all on the exchange calendar")
    target = position + exit_lag
    known = target < len(calendar)
    out = pd.DataFrame(float("nan"), index=signal_index, columns=list(columns))
    out.loc[known] = factors.reindex(calendar[target[known]])[list(columns)].to_numpy()
    return out
~~~~

FILE: `ensemble/walk_forward.py`

~~~~python
"""Out-of-sample forecasts: every prediction comes from a model fitted strictly earlier."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from backtesting.returns import EXECUTION_GAP, forward_returns
from dsl import Context
from dsl.operators import normalize_sector_neutral

from .features import context_frame, sector_rank


def features_asof(
    signals: dict[str, pd.DataFrame], ctx: Context, sector_codes: dict[Any, int]
) -> pd.DataFrame:
    """Feature rows for every cell with at least one signal. Never touches a label."""
    names = sorted(signals)
    frame = pd.DataFrame({n: signals[n].stack(future_stack=True) for n in names})[names]
    frame = frame[frame.notna().any(axis=1)]
    dates = pd.DatetimeIndex(frame.index.get_level_values(0))
    market = context_frame(ctx, ctx.index).reindex(dates)
    market.index = frame.index
    frame = frame.join(market)
    codes = ctx.sectors.stack(future_stack=True).reindex(frame.index)
    frame["sector_code"] = codes.map(sector_codes).astype(float)  # unknown sector -> NaN
    return frame


def walk_forward_forecast(
    signals: dict[str, pd.DataFrame],
    ctx: Context,
    make_model: Callable[[], Any],
    horizon: int = 5,
    gap: int = EXECUTION_GAP,
    embargo: int = 5,
    min_train: int = 504,
    refit_every: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return `(forecast panel, fit log)`.

    A label dated t is only known at t + gap + horizon, so the last usable training date
    is `first_prediction - (gap + horizon) - embargo`. Purging by `horizon` alone is one
    session short.
    """
    index = ctx.index
    codes = {s: i for i, s in enumerate(sorted(pd.unique(ctx.sectors.iloc[:min_train].stack())))}
    x = features_asof(signals, ctx, codes)
    y = sector_rank(forward_returns(ctx.panels["close"], horizon, gap), ctx.sectors).stack(
        future_stack=True
    )
    y = y.reindex(x.index)
    position = index.get_indexer(x.index.get_level_values(0))

    out = pd.Series(np.nan, index=x.index)
    log = []
    for start in range(min_train, len(index), refit_every):
        cutoff = start - (gap + horizon) - embargo
        train = (position <= cutoff) & y.notna().to_numpy()
        test = (position >= start) & (position < start + refit_every)
        if not train.any() or not test.any():
            continue
        counts = (
            pd.Series(position[train]).map(pd.Series(position[train]).value_counts()).to_numpy()
        )
        model = make_model()
        model.fit(x[train], y[train], sample_weight=1.0 / counts)
        out[test] = model.predict(x[test])
        log.append(
            {
                "first_prediction": index[start],
                "trained_through": index[cutoff],
                "last_label_known": index[cutoff + gap + horizon],
                "train_rows": int(train.sum()),
            }
        )
    panel = out.unstack().reindex(index=index, columns=ctx.columns)
    return normalize_sector_neutral(panel, ctx), pd.DataFrame(log)
~~~~

FILE: `tests/evidence/test_evidence_chain.py`

~~~~python
"""The experiment must be able to fail. Synthetic data, known answers."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtesting import PortfolioConfig, run_backtest
from backtesting.costs import CostModel
from backtesting.metrics import deflated_sharpe_ratio, newey_west_tstat, rank_ic_within_sector
from backtesting.returns import alpha_returns, forward_returns
from data.factors import factors_on_realization
from dsl import Context
from dsl.operators import normalize_sector_neutral
from ensemble.walk_forward import walk_forward_forecast
from validation.attribution import attribute

T, N, S = 1100, 200, 10
IDX = pd.bdate_range("2017-01-03", periods=T)
COLS = [f"A{i:03d}" for i in range(N)]
SEC = pd.DataFrame(np.tile([f"S{i % S}" for i in range(N)], (T, 1)), index=IDX, columns=COLS)


class SmallRidge:  # ridge that accepts sample_weight
    def fit(self, x, y, sample_weight=None):
        self.m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1000.0)).fit(
            x, y, ridge__sample_weight=sample_weight
        )
        return self

    def predict(self, x):
        return self.m.predict(x)


def gbt():
    return HistGradientBoostingRegressor(
        max_depth=3, max_iter=100, learning_rate=0.03, min_samples_leaf=2000, random_state=0
    )


def world(seed, edge=0.0, k=10):
    g = np.random.default_rng(seed)
    sig = {}
    drift = np.zeros((T, N))
    for j in range(k):
        z = g.normal(size=(T, N))
        for t in range(1, T):
            z[t] = 0.95 * z[t - 1] + np.sqrt(1 - 0.95**2) * z[t]
        sig[f"a{j}"] = z
        drift[2:] += edge * z[:-2]
    r = g.normal(0.0002, 0.015, (T, N)) + drift * 0.015
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=IDX, columns=COLS)
    vol = pd.DataFrame(1e8, index=IDX, columns=COLS)
    ctx = Context(
        panels={"close": close, "volume": vol},
        market={"vix": pd.Series(20.0, index=IDX)},
        sectors=SEC,
    )
    return ctx, {
        n: normalize_sector_neutral(pd.DataFrame(z, index=IDX, columns=COLS), ctx)
        for n, z in sig.items()
    }


def oos(ctx, sig, model):
    f, log = walk_forward_forecast(sig, ctx, model, refit_every=63)
    ic = rank_ic_within_sector(f, forward_returns(ctx.panels["close"], 5), SEC).dropna()
    b = run_backtest(
        f,
        ctx.panels["close"],
        ctx.panels["volume"],
        config=PortfolioConfig(),
        costs=CostModel(),
        sectors=SEC,
    )
    live = f.notna().any(axis=1)
    return newey_west_tstat(ic, 20), b.returns[live].dropna(), f, log


@pytest.mark.parametrize(
    ("model", "seed"),
    [
        (SmallRidge, 0),
        *[
            pytest.param(m, s, marks=pytest.mark.slow)
            for m in (SmallRidge, gbt)
            for s in range(1, 5)
        ],
    ],
)
def test_noise_pool_shows_no_edge(model, seed):
    ctx, sig = world(seed)
    t, net, *_ = oos(ctx, sig, model)
    sr = net.mean() / net.std() * np.sqrt(252)
    print(f"noise seed {seed}: IC t={t:+.2f} net SR={sr:+.2f}")
    assert t < 3 and sr < 1.0


@pytest.mark.parametrize("model", [SmallRidge, pytest.param(gbt, marks=pytest.mark.slow)])
def test_planted_edge_is_found(model):
    ctx, sig = world(99, edge=0.02)
    t, net, *_ = oos(ctx, sig, model)
    print(f"planted: IC t={t:+.2f} net SR={net.mean() / net.std() * np.sqrt(252):+.2f}")
    assert t > 3


def test_latest_date_has_a_forecast_and_labels_were_known():
    ctx, sig = world(1)
    f, log = walk_forward_forecast(sig, ctx, SmallRidge)
    assert f.iloc[-1].notna().all()
    assert (log.last_label_known < log.first_prediction).all()


def test_future_cannot_change_the_past():
    ctx, sig = world(2)
    base, _ = walk_forward_forecast(sig, ctx, SmallRidge)
    close = ctx.panels["close"].copy()
    close.iloc[900:, :5] = np.nan
    close.iloc[900:, 5:] *= 3
    other = Context(panels={**ctx.panels, "close": close}, market=ctx.market, sectors=SEC)
    again, _ = walk_forward_forecast(sig, other, SmallRidge)
    pd.testing.assert_frame_equal(base.iloc[:900], again.iloc[:900])


def test_factor_clone_is_fully_explained():
    g = np.random.default_rng(0)
    names = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    F = g.normal(0, 0.006, (T, 6))
    B = g.normal(size=(N, 6))
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(F @ B.T * 0.7 + g.normal(0, 0.01, (T, N)), 0)),
        index=IDX,
        columns=COLS,
    )
    ctx = Context(panels={"close": close}, market={}, sectors=SEC)
    s = normalize_sector_neutral(
        pd.DataFrame(np.tile(B[:, 5], (T, 1)), index=IDX, columns=COLS), ctx
    )
    r = alpha_returns(s, forward_returns(close, 1))
    fac = pd.DataFrame(F, index=IDX, columns=names)
    good = attribute(r, factors_on_realization(fac, IDX, IDX)).r_squared
    bad = attribute(r, factors_on_realization(fac, IDX, IDX, exit_lag=0)).r_squared
    print(f"R2 aligned {good:.3f} misaligned {bad:.3f}")
    assert good > 0.9 and bad < 0.1


def test_dsr_matches_the_published_example():
    a = np.sqrt(250)
    assert deflated_sharpe_ratio(2.5 / a, 100, 1250, -3, 10, np.sqrt(0.5) / a) == pytest.approx(
        0.9004, abs=1e-3
    )
~~~~

FILE: `_append/backtesting/risk.py`

~~~~python
def feasible_weights(
    target: pd.DataFrame,
    sectors: pd.DataFrame,
    limit: pd.DataFrame,
    gross_exposure: float = 1.0,
    passes: int = 10,
) -> pd.DataFrame:
    """Sector-neutral weights that never exceed a per-name limit.

    `limit` is the smaller of the position cap and what the name's liquidity can carry; a
    missing limit means no position. Neutrality is restored by shrinking the heavier side
    of each sector, never by demeaning, because demeaning hands weight back to names whose
    limit is zero. When the gross target cannot be reached inside the limits the book is
    simply smaller, which is the honest answer.
    """
    bound = limit.reindex_like(target).fillna(0.0).clip(lower=0.0).to_numpy()
    w = np.clip(np.nan_to_num(target.to_numpy(dtype=float)), -bound, bound)
    labels = sectors.reindex_like(target).to_numpy()
    groups = [labels == s for s in pd.unique(labels.ravel()) if not pd.isna(s)]
    w = np.where(np.logical_or.reduce(groups), w, 0.0)

    def balance(x: np.ndarray) -> np.ndarray:
        for member in groups:
            longs = np.where(member & (x > 0), x, 0.0).sum(axis=1, keepdims=True)
            shorts = -np.where(member & (x < 0), x, 0.0).sum(axis=1, keepdims=True)
            side = np.minimum(longs, shorts)
            with np.errstate(divide="ignore", invalid="ignore"):
                up = np.where(longs > 0, side / longs, 0.0)
                down = np.where(shorts > 0, side / shorts, 0.0)
            x = np.where(member, np.where(x > 0, x * up, x * down), x)
        return x

    w = balance(w)
    for _ in range(passes):
        gross = np.abs(w).sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(gross > 0, gross_exposure / gross, 0.0)
        w = balance(np.clip(w * scale, -bound, bound))
    gross = np.abs(w).sum(axis=1, keepdims=True)
    w = np.where(gross > gross_exposure, w * gross_exposure / np.maximum(gross, 1e-300), w)
    return pd.DataFrame(w, index=target.index, columns=target.columns)
~~~~

FILE: `tests/evidence/test_weight_limits.py`

~~~~python
import numpy as np
import pandas as pd

from backtesting.risk import feasible_weights


def test_limits_and_neutrality_hold_together():
    g = np.random.default_rng(0)
    idx, cols = pd.RangeIndex(200), [f"A{i}" for i in range(300)]
    target = pd.DataFrame(g.normal(size=(200, 300)), idx, cols) / 240
    sectors = pd.DataFrame(np.tile([f"S{i % 10}" for i in range(300)], (200, 1)), idx, cols)
    limit = pd.DataFrame(np.minimum(0.02, g.exponential(0.01, (200, 300))), idx, cols)
    limit = limit.mask(g.random((200, 300)) < 0.1)  # no liquidity evidence

    w = feasible_weights(target, sectors, limit)

    assert (w.abs() <= limit.fillna(0.0) + 1e-12).all().all()
    for s in range(10):
        assert w[[c for i, c in enumerate(cols) if i % 10 == s]].sum(axis=1).abs().max() < 1e-12
    assert w.abs().sum(axis=1).between(0.95, 1.0 + 1e-9).all()


def test_an_infeasible_book_gets_smaller_not_illegal():
    target = pd.DataFrame([[0.25, 0.25, -0.25, -0.25]])
    limit = pd.DataFrame([[0.02, np.nan, 0.02, 0.02]])
    w = feasible_weights(target, pd.DataFrame([["S"] * 4]), limit)
    assert w.iloc[0, 1] == 0.0 and w.abs().sum(axis=1).iloc[0] <= 0.04 + 1e-12
    assert abs(w.iloc[0].sum()) < 1e-12
~~~~

FILE: `studies/price_library_v1.json`

~~~~json
{
  "id": "price_library_v1",
  "status": "DRAFT - owner must review signs and commit before any score is computed",
  "sign_meaning": "+1 = higher value should mean higher 5-day sector-relative return; -1 = the reverse",
  "rule": "Signs come from published work or a stated mechanism, never from this project's own past results.",
  "signals": [
    {"name": "rev_1d",            "family": "short_reversal",   "sign": -1, "expr": "ts_returns(close, 1)"},
    {"name": "rev_5d",            "family": "short_reversal",   "sign": -1, "expr": "ts_returns(close, 5)"},
    {"name": "rev_5d_volscaled",  "family": "short_reversal",   "sign": -1, "expr": "div(ts_returns(close, 5), sqrt(ts_mean(yz_var, 20)))"},
    {"name": "rev_5d_quietvol",   "family": "short_reversal",   "sign": -1, "expr": "div(ts_returns(close, 5), div(ts_mean(dollar_volume, 5), ts_mean(dollar_volume, 60)))"},
    {"name": "stoch_k",           "family": "short_reversal",   "sign": -1, "expr": "stochastic_k"},
    {"name": "ret_21d",           "family": "month_return",     "sign": -1, "expr": "ts_returns(close, 21)", "note": "contested: may be momentum in high-turnover large caps"},
    {"name": "dist_ma20",         "family": "month_return",     "sign": -1, "expr": "div(close, ts_mean(close, 20))"},
    {"name": "mom_12_1",          "family": "momentum",         "sign":  1, "expr": "ts_returns(ts_delay(close, 21), 231)"},
    {"name": "mom_6_1",           "family": "momentum",         "sign":  1, "expr": "ts_returns(ts_delay(close, 21), 105)"},
    {"name": "mom_12_7",          "family": "momentum",         "sign":  1, "expr": "ts_returns(ts_delay(close, 126), 126)"},
    {"name": "mom_12_1_riskadj",  "family": "momentum",         "sign":  1, "expr": "div(ts_returns(ts_delay(close, 21), 231), sqrt(ts_mean(yz_var, 120)))"},
    {"name": "high_52w",          "family": "momentum",         "sign":  1, "expr": "div(close, ts_max(close, 252))"},
    {"name": "dist_ma200",        "family": "momentum",         "sign":  1, "expr": "div(close, ts_mean(close, 200))"},
    {"name": "vol_20",            "family": "low_volatility",   "sign": -1, "expr": "ts_mean(yz_var, 20)"},
    {"name": "vol_60",            "family": "low_volatility",   "sign": -1, "expr": "ts_std(ts_returns(close, 1), 60)"},
    {"name": "vol_252",           "family": "low_volatility",   "sign": -1, "expr": "ts_std(ts_returns(close, 1), 252)"},
    {"name": "beta_252",          "family": "low_beta",         "sign": -1, "expr": "ts_cov(ts_returns(close, 1), market_return, 252)", "note": "market variance is common to all names, so covariance ranks beta"},
    {"name": "idio_vol",          "family": "idio_volatility",  "sign": -1, "expr": "ts_std(ts_resid(ts_returns(close, 1), market_return, 60), 20)"},
    {"name": "max_21",            "family": "lottery",          "sign": -1, "expr": "ts_max(ts_returns(close, 1), 21)"},
    {"name": "skew_60",           "family": "lottery",          "sign": -1, "expr": "ts_skew(ts_returns(close, 1), 60)"},
    {"name": "vol_term",          "family": "vol_term",         "sign": -1, "expr": "div(ts_mean(yz_var, 20), ts_mean(yz_var, 120))"},
    {"name": "amihud_60",         "family": "illiquidity",      "sign":  1, "expr": "log(ts_mean(amihud_illiq, 60))"},
    {"name": "volume_shock",      "family": "volume",           "sign":  1, "expr": "div(ts_mean(dollar_volume, 5), ts_mean(dollar_volume, 60))"},
    {"name": "volume_trend",      "family": "volume",           "sign": -1, "expr": "div(ts_mean(dollar_volume, 21), ts_mean(dollar_volume, 252))"},
    {"name": "volume_volatility", "family": "volume",           "sign": -1, "expr": "div(ts_std(dollar_volume, 60), ts_mean(dollar_volume, 60))"},
    {"name": "price_volume_corr", "family": "price_volume",     "sign": -1, "expr": "ts_corr(close, volume, 20)"},
    {"name": "money_flow_20",     "family": "price_volume",     "sign":  1, "expr": "ts_mean(cmf, 20)", "note": "textbook reading is accumulation; keep the published sign"},
    {"name": "gap_1d",            "family": "overnight",        "sign": -1, "expr": "overnight_ret"},
    {"name": "intraday_5d",       "family": "overnight",        "sign": -1, "expr": "ts_sum(intraday_ret, 5)"},
    {"name": "overnight_60",      "family": "overnight",        "sign":  1, "expr": "ts_mean(overnight_ret, 60)", "note": "contested"},
    {"name": "season_12m",        "family": "seasonality",      "sign":  1, "expr": "ts_returns(ts_delay(close, 231), 21)"}
  ]
}
~~~~

FILE: `tests/evidence/test_price_library.py`

~~~~python
"""The library must be runnable, unique and signed before anyone scores it."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.derived import with_derived
from data.market import market_context
from dsl import Context, canonical, evaluate_alpha, parse

LIBRARY = Path(__file__).parents[2] / "studies" / "price_library_v1.json"
SIGNALS = json.loads(LIBRARY.read_text())["signals"]


@pytest.fixture(scope="module")
def ctx():
    g = np.random.default_rng(3)
    index = pd.bdate_range("2015-01-02", periods=420)
    cols = [f"A{i:02d}" for i in range(60)]

    def frame(values):
        return pd.DataFrame(values, index=index, columns=cols)

    close = frame(100 * np.exp(np.cumsum(g.normal(0, 0.015, (420, 60)), axis=0)))
    open_ = frame(close.shift(1).bfill().to_numpy() * (1 + g.normal(0, 0.004, (420, 60))))
    top, bottom = np.maximum(open_, close), np.minimum(open_, close)
    high = frame(top * (1 + np.abs(g.normal(0, 0.004, (420, 60)))))
    low = frame(bottom * (1 - np.abs(g.normal(0, 0.004, (420, 60)))))
    volume = frame(g.lognormal(14, 0.4, (420, 60)))
    raw = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    market = {"vix": pd.Series(20.0, index=index), **market_context(close)}
    sectors = frame(np.tile([f"S{i % 5}" for i in range(60)], (420, 1)))
    return Context(panels=with_derived(raw), market=market, sectors=sectors)


def test_entries_are_unique_and_signed():
    forms = [canonical(parse(s["expr"])) for s in SIGNALS]
    assert len(set(forms)) == len(forms)
    assert len({s["name"] for s in SIGNALS}) == len(SIGNALS)
    assert {s["sign"] for s in SIGNALS} <= {-1, 1}


@pytest.mark.parametrize("signal", SIGNALS, ids=[s["name"] for s in SIGNALS])
def test_every_signal_produces_values(signal, ctx):
    values = evaluate_alpha(parse(signal["expr"]), ctx)
    assert values.iloc[-20:].notna().mean().mean() > 0.95
~~~~

---

## 10. Sources worth keeping

| For | Source |
|---|---|
| `CLAUDE.md` size, path-scoped rules, guidance versus enforcement | [Claude Code: memory](https://code.claude.com/docs/en/memory) |
| Hook events, exit code 2, the Stop-hook limit | [Claude Code: hooks](https://code.claude.com/docs/en/hooks) |
| Skill and subagent file formats | [Skills](https://code.claude.com/docs/en/skills), [Subagents](https://code.claude.com/docs/en/sub-agents) |
| Factor definitions, daily files, monthly revisions | [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) |
| Returns 26% lower out of sample, 58% lower after publication | [McLean and Pontiff](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2156623) |
| The 0.9004 deflated-Sharpe example | [Bailey and Lopez de Prado](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) |
| What the overfitting probability can and cannot show | [Bailey and others](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) |
| Why a search needs far stronger evidence than a fixed hypothesis | [Harvey, Liu and Zhu](https://www.nber.org/papers/w20592) |
| Mined alphas, including LLM-made ones, failing honest tests (2026 preprints) | [arXiv 2608.27734](https://arxiv.org/abs/2608.27734), [arXiv 2608.25348](https://arxiv.org/pdf/2608.25348) |
| FSU's WRDS access | [FSU library guide](https://guides.lib.fsu.edu/c.php?g=1241682&p=9086862) |

The first three rows were read for this plan. The deflated-Sharpe value was recomputed with the project's code. The rest come from the reviews and the research report and were not re-read. This is engineering and research guidance, not investment advice.
