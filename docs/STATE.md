# State

Overwrite this file. Never append to it. Change it only when a decision, a blocker or the
next step changes.

**Phase** - 1. EV-01 to EV-18 are done and reviewed. A rehearsal of the gate command passed on
`3220a2a`, the code of #43, full check included. It does not cover this branch. It is not GATE-A,
which has not been run. The owner controls the merges and GATE-A.

**Phase 2 is a draft** - DA-01, DA-03, DA-02, EX-01 and EX-02, on `task/phase-2-draft` (#44), with
made-up prices only. None is accepted, and #44 waits for GATE-A. Its slow strategy tests pass: 0.02
is accepted, 0.005 is measured and refused (D19), worthless signals are refused.

**What we know**
- No strategy is validated. Every verdict recorded before the tag `pre-overhaul` is void in
  both directions: the acceptances and the rejections.
- Before Phase 2 both planted-edge seeds passed at 0.02 and were refused at 0.01. A separate
  split experiment accepted 10 of 12 trials at 0.01. The numbers and commits are in
  `docs/RESULTS.md`. There is no result on real prices yet.
- `research strategy` rarely accepts a good but realistic strategy on two judged years: 0 of 12
  made-up books near a net Sharpe of 1.2, 6 of 12 near 3.2 (EV-08 in `tasks.json`), all at the
  pace before EX-02. Its "no" means not proven. The 31-signal study is judged on about 13 years instead (D12).
- "Random search beats the genetic algorithm 2.6x" is withdrawn. Neither has earned a claim.
- The reserved segment was looked at in the past. It can never support a final claim.

**Next**
1. Codex reviews #43. Then the owner merges #38, #39, #40, #41, #42, #43, in that order, each
   with "Create a merge commit". Delete the merged branch each time, so that GitHub points the
   next one at `main`.
   #37 is contained in #38.
2. The owner says "start GATE-A". It has not been run. That session runs
   `bash scripts/check.sh gate-a`, adds its own file to `results/` and runs `scripts/results.py`.
3. Until then an agent may only do CL-03. The drafting of Phase 2 has ended.

**Blocked** - accepting Phase 2 until GATE-A passes. Everything in Phase 4 until gates A and B pass.

**On the laptop with the real data** - before GATE-B: a backup, `python -m library migrate --check`,
which only reads, then, with the owner present, a new release (`python -m data.release`) and
`python -m data.publish`, which cuts the files research may open. After GATE-B: the real
`python -m library migrate` and `python -m library validate`.

**Waiting on the owner** - the merges, GATE-A, and the companies missing from the membership table
(DA-01 in `tasks.json`), before the new release. Tasks marked `"owner": true` are the owner's.

**Known problems, not fixed** - noted in the evidence of DA-01, ST-01, ST-02 and CL-01.
