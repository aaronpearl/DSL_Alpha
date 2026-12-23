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
formulas a search is steered away from, and the twin that pruning keeps are chosen by training
score, from searches that ended before the admission days. Pruning used to keep accepted alphas
first; an accepted alpha that is pruned still reaches the strategy test. Formulas stored before
this may descend from such seeds, and nothing stored shows it. The library of D3 is not affected.
