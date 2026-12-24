# State

Overwrite this file. Never append to it. Change it only when a decision, a blocker or the
next step changes.

**Phase** - 1. EV-01 to EV-14 and EV-18 are done and reviewed. EV-15, EV-16 and EV-17 are written
and pushed, but not reviewed. Nothing is merged. No searches, no campaigns, no strategy claims.

**What we know**
- No strategy is validated. Every verdict recorded before the tag `pre-overhaul` is void in
  both directions: the acceptances and the rejections.
- On made-up prices both planted-edge seeds passed at 0.02 and were refused at 0.01. A separate
  split experiment accepted 10 of 12 trials at 0.01. The numbers and commits are in
  `docs/RESULTS.md`. There is no result on real prices yet.
- `research strategy` rarely accepts a good but realistic strategy on two judged years: 0 of 12
  made-up books near a net Sharpe of 1.2, 6 of 12 near 3.2 (EV-08 in `tasks.json`). Its "no"
  means not proven. The 31-signal study is judged on about 13 years instead (D12).
- "Random search beats the genetic algorithm 2.6x" is withdrawn. Neither has earned a claim.
- The reserved segment was looked at in the past. It can never support a final claim.

**Next**
0. Before #43 leaves draft: settle the open finding in the evidence of EV-15 (noisy copies still
   split into many ideas), review EV-15, EV-16 and EV-17, run `check.sh full`, then run
   `check.sh gate-a` once as a rehearsal. None of the three has been done on the last commit.
1. The owner merges #38, #39, #40, #41, #42, #43, in that order, each with "Create a merge
   commit". Delete the merged branch each time, so that GitHub points the next one at `main`.
   #37 is contained in #38.
2. The owner says "start GATE-A". It has not been run. That session runs
   `bash scripts/check.sh gate-a`, adds its own file to `results/` and runs `scripts/results.py`.
3. Until then an agent may only do CL-03.

**Blocked** - Phase 2 until GATE-A passes. Everything in Phase 4 until gates A and B pass.

**On the laptop with the real data** - before GATE-B only a backup and
`python -m library migrate --check`, which only reads. The migration itself, and
`python -m data.publish`, which cuts the files that research may open, come after GATE-B.

**Waiting on the owner** - the merges and GATE-A. Tasks marked `"owner": true` are the owner's
to start.

**Known problems, not fixed** - noted in the evidence of DA-01, ST-01, ST-02 and CL-01.
