# State

Overwrite this file. Never append to it. Change it only when a decision, a blocker or the
next step changes.

**Phase** - 1, repairing the tests. No searches, no campaigns, no strategy claims.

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

**Next** - gate A, which the owner starts. Until then, the first ready task in `tasks.json`.

**Blocked** - everything in Phase 4, until gates A and B pass.

**Waiting on the owner** - see tasks marked `"owner": true`.
