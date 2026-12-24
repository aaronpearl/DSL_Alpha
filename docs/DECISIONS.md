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

**D10. Search 76%, admission 12%, judgement 12% of the development period.** (2026-12, chosen
at the owner's request) Judged on the days that picked them, the best 20 of 800 worthless
alphas passed 5 times in 6. At a weak planted edge 12/12 lets in 78% of the signals and
accepts the model's book in 83% of trials; 8/16 gives 49% and 92%, 16/8 gives 88% and 33%.
Equal weight always passes there; at three quarters of that edge it gives 92, 100 and 50%.
The search keeps 76% because stored alphas were fitted there. Revisit once those are gone.

**D11. Later days never steer a search.** (2026-12, approved with the plan for EV-08) Seeds, the
formulas a search is steered away from, and the one that stands for its near-copies are chosen
by training score, from searches that ended before the admission days. Untrue until EV-09: a mark
left by pruning a longer history changed earlier studies. Each study now works out copies from
its own search days; no formula carries a mark, `library prune` is gone. D3 is not affected.

**D12. The 76/12/12 split is for searched alphas.** (2026-12) It limits D10. The main test of the
fixed 31-signal study fits and picks nothing, so that study follows section 6 of MASTER_PLAN.md:
about 13 years of scored days, and a 95% stationary-bootstrap interval on the net Sharpe as the
main test. The deflated Sharpe is reported beside it and decides nothing.

**D13. The factor gate, its minimum, and the overfitting statistic.** (2026-12) The gate keeps
deciding for searched alphas; for the fixed library it is only a diagnostic. It needs 250
sessions, up from 30. The overfitting statistic keeps rejecting when it cannot be computed;
whether a study may declare that it does not apply waits for ST-01.

**D14. Judgements are added, and a study reads the newest it may.** (2026-12) An acceptance used
to outlive a later rejection. A study takes the judgement made last at its horizon, of those that
ended before its judged days, then asks what it said. A replay uses the tries counted then. A new
judgement counts every try so far on overlapping days; repeating a test on a newer download is a
new try. Formulas from searches that did not record what they started from are exploratory.

**D15. The searched-alpha strategy test has a known limit.** (2026-12) Its hurdle grows with the
spread of the compared books. Making ten rivals better turned an unchanged net Sharpe of +3.25
from accepted into rejected. On 538 sessions and 22 books a true 0.55 passes about 0.1% of the
time, and passing half the time takes about 2.6 to 3.6, depending on the rivals. The hurdle stays
as it is for now. This has to be settled before RS-06. It never decides the fixed study (D12).

**D16. One discovery is one idea.** (2026-12, owner approved, for searched alphas only)
`library validate` links formulas at absolute rank correlation ≥ 0.8 on search days, and groups the
best in training with its direct matches. Indirect matches join only if the connected group has at
least four formulas and one matches all others. Repeat. Only each leader is judged; the others are
neither tries nor finds. An earlier find by another formula, run or horizon is a miss. To settle
before RS-06: noisy copies hide real ideas (6 of 20 found, 11 without); 1,000 formulas: 153 min, estimated.

**D17. The 1e-12 rule of EV-18 covers float64.** (2026-12, owner) Every command passes float64
weights to `project_constraints`. Its old rounding of float32, up to 3.6e-9 away, is not copied.

**D18. What cannot be compared fails.** (2026-12, owner) D16 needs 10 shared names on a search day,
as admission does. Without them the formula weaker in training is not judged: a try that failed.
All search days count. 1,000 formulas: about 35 min, in place of the 153 in D16, estimated.

## Tried and rejected

At most three lines each: what was tried, what happened, what would reopen it. TESTED has a
number behind it, from simulated signals. JUDGEMENT has only a reason.

**Shuffling each day for significance.** TESTED (EV-06). It called 24 to 40% of slow worthless
signals real, where 5% is right; Newey-West with 20 lags gives 5.5 to 6%. Again if: a version
stays near 5% on the same slow signals.

**Shifting dates, for slow signals.** TESTED (D8). It found 23 to 66% of the real slow edges,
where Newey-West with 20 lags found 94 to 96%. Again if: the signal is fast, as a second opinion.

**A noise bar made from random formulas.** TESTED (EV-06). The stored bar was the training score
of `williams_r`, a known effect. It let in 56% of real signals; the test that replaced it, 80%.
Again if: only to describe the search space, never to accept.

**Scoring a model on its own training rows.** TESTED (EV-04). Twenty noise alphas were accepted
at a net Sharpe of +3.34. On forecasts made beforehand, 9 of 9 noise pools are refused. Again if: never.

**PCA to combine signals.** JUDGEMENT. Never measured here, so there is no number. It keeps what
varies most, not what predicts. Again if: it runs as a challenger that must beat the
equal-weight average, as in D5. Counting separate ideas with it is fine.

**Checking the factors after the significance test.** TESTED (EV-06). Forty copies of a known
factor let a worthless signal in on 32.5% of 40 sets; judging both together, 5.0%. Again if: a
two-step version stays under 10% on the same sets.

**Normal-distribution p-values on short samples.** TESTED (EV-06). On 262 sessions, 47% of 30
sets of 300 worthless signals let something in; with Student's t, none. Again if: the same
trial passes on longer samples.

**Judging an alpha again without counting earlier tries.** TESTED (EV-06). A p-value of 0.03,
refused among twenty, was accepted when the same alpha was judged alone. Again if: never.

**Judging a book on the days that picked its signals.** TESTED (EV-08). With equal weight, the
best 20 of 800 worthless alphas passed 5 times in 6; on later days, 0 in 6. Again if: never.
