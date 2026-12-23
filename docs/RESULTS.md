# Results

Built from `results/` by `scripts/results.py`. Do not edit it by hand.

Quote a number from here, not from memory. Each run's file also holds the commit, the days
covered and the exact command. "fail" on old code is the fault being shown before it
was repaired. Nothing from before the tag `pre-overhaul` is here: those results are void.

GATE-A has not been run yet.

| Date | Run | What was tested | Trials | Main numbers | Result |
|---|---|---|---|---|---|
| **Real prices** | | no result yet | | | |
| **Made-up (synthetic) prices** | |  | | | |
| 2026-12-23 | [EV-08-5-full-check](../results/EV-08-5-full-check.json) | The full check of the last EV-08 code | 1 run | passed: 1235 and 53 on PostgreSQL; coverage: 82.62% | pass |
| 2026-12-23 | [EV-08-4-after](../results/EV-08-4-after.json) | Signals picked on earlier days than the strategy is judged on | 6 pools of 800 worthless signals, 9 pools of 20, 4 pools with a real edge | best 20 of 800, equal weight: 0 of 6 accepted, -1.49 to -0.53; best 20 of 800, model: 0 of 6, -2.06 to -0.55; twenty worthless: 9 of 9 refused, -2.17 to -0.80; planted edge 0.02: accepted on both seeds, +10.09 and +10.80; half that edge: refused, +3.54 and +3.86, deflated Sharpe 0.923 and 0.914 | pass |
| 2026-12-23 | [EV-08-3-review](../results/EV-08-3-review.json) | Second version, in review: later scores must not pick seeds or decide pruning | 7 tests | new tests failed: 5 of 7 | fail |
| 2026-12-23 | [EV-08-2-before](../results/EV-08-2-before.json) | Old split: the best 20 of 800 worthless signals, judged on the days that picked them | 6 pools of 800 | equal weight: 5 of 6 accepted, net Sharpe +2.88 to +3.59; model: 0 of 6 accepted, +1.01 to +2.53 | fail |
| 2026-12-23 | [EV-08-1-splits](../results/EV-08-1-splits.json) | Choosing the split: admission 12% and judgement 12%, against 8/16 and 16/8 | 20 sets for admission, 12 trials for judgement, edge 0.01 | real signals let in, 8/16, 12/12, 16/8: 49%, 78%, 88%; model's book accepted, 8/16, 12/12, 16/8: 92%, 83%, 33%; equal weight at edge 0.0075, 8/16, 12/12, 16/8: 100%, 92%, 50%; model's book accepted, 60/20/20: 8 of 8 | not recorded |
| 2026-12-22 | [EV-07-3-after](../results/EV-07-3-after.json) | The same items, repaired | 6 items | stored t-statistic of the IC: 1.4325; IC when later prices are edited: does not move at horizons 1, 5 and 10; coverage of a formula defined everywhere: 1.0; stored without a direction in the review's campaign: none; full check: 1229 passed and 40 on PostgreSQL | pass |
| 2026-12-22 | [EV-07-2-review](../results/EV-07-2-review.json) | First version, in review: random search must not store formulas it rejected | 1 campaign of 40 | stored without a direction: 6 | fail |
| 2026-12-22 | [EV-07-1-before](../results/EV-07-1-before.json) | Old code: small errors listed in the plan, one test each | 6 items | stored t-statistic of the IC: None; IC of the earlier part when later prices are edited: 0.0370 to 0.0329; coverage of a formula defined everywhere: 0.33 | fail |
| 2026-12-22 | [EV-06-9-real-copies](../results/EV-06-9-real-copies.json) | Known weakness: 40 copies of one real signal beside 40 worthless ones | 20 sets | sets letting something worthless in: 45%, against 10% without the copies | not recorded |
| 2026-12-22 | [EV-06-8-admission-after](../results/EV-06-8-admission-after.json) | New loop on the same kind of sets | 80 sets | worthless among those let in: 1.2%; real ones found: 80%; noise sets letting something in: 2.5% | pass |
| 2026-12-22 | [EV-06-7-short-period-after](../results/EV-06-7-short-period-after.json) | After the review: 30 other sets of the same kind | 30 sets | sets letting something in: 0 | pass |
| 2026-12-22 | [EV-06-6-false-alarms-after](../results/EV-06-6-false-alarms-after.json) | New significance test (limit 2-9%, and at least 85% of real ones found) | 400 worthless and 100 real signals per persistence | at persistence 0 / 0.5 / 0.9 / 0.98 / 0.998: 6.0 / 6.8 / 5.5 / 6.0 / 5.5%; real edge found: 98-99% | pass |
| 2026-12-22 | [EV-06-5-factor-copies-after](../results/EV-06-5-factor-copies-after.json) | The same sets after the review | 40 sets | sets letting a worthless signal in: 5.0% | pass |
| 2026-12-22 | [EV-06-4-factor-copies-before](../results/EV-06-4-factor-copies-before.json) | First version: 40 copies of a known factor beside 40 worthless signals | 40 sets | sets letting a worthless signal in: 32.5% | fail |
| 2026-12-22 | [EV-06-3-short-period-before](../results/EV-06-3-short-period-before.json) | First version: 300 worthless signals on a short period | 30 sets | sets letting something in: 47% | fail |
| 2026-12-22 | [EV-06-2-admission-before](../results/EV-06-2-admission-before.json) | Old loop: sets of 10 real and 10 worthless signals, and sets with nothing real | 10 sets of each kind, per threshold | threshold file 0.1755: real found 56%, noise sets letting something in 0%; without the file 0.03: real found 88%, noise sets letting something in 30% | fail |
| 2026-12-22 | [EV-06-1-false-alarms-before](../results/EV-06-1-false-alarms-before.json) | Old permutation gate: worthless signals called real at the 5% level | 100 signals per persistence | at persistence 0 / 0.9 / 0.98 / 0.998: 10 / 40 / 24 / 29% | fail |
| 2026-12-22 | [EV-05-3-after](../results/EV-05-3-after.json) | Every file is cut at 2021-12-31 before anything is computed | 18 tests | loaded values changed by rewriting every later row: none; full check: 1233 passed and 29 on PostgreSQL | pass |
| 2026-12-22 | [EV-05-2-review](../results/EV-05-2-review.json) | First version, in review: index removals after the last session must not count | not recorded | later removals counted as delistings: 81 | fail |
| 2026-12-22 | [EV-05-1-before](../results/EV-05-1-before.json) | Old code: no command may read the reserved dates | 18 tests | tests failed: 12 of 18 | fail |
| 2026-12-22 | [EV-04-2-after](../results/EV-04-2-after.json) | The strategy test on forecasts made before the fact | 9 noise pools, 2 seeds with a real edge, 2 with half of it | noise: 9 of 9 rejected, net Sharpe -2.15 to -0.82; planted edge 0.02: accepted on both seeds, net Sharpe +10.06 and +10.64; half that edge: refused, +3.52 and +3.69, deflated Sharpe 0.934 and 0.895; full check: 1235 passed and 29 on PostgreSQL | pass |
| 2026-12-22 | [EV-04-1-before](../results/EV-04-1-before.json) | Old code: the final strategy test on twenty worthless signals | 1 noise pool | verdict: ACCEPTED; net Sharpe: +3.34; deflated Sharpe: 1.000; t: +10.10 | fail |
| 2026-12-22 | [EV-03-2-after](../results/EV-03-2-after.json) | Each forecast from a model fitted strictly earlier | 9 noise pools (5 ridge, 4 trees), 2 planted edges | earlier cells changed: none; noise, IC t: -1.50 to +0.92; planted edge, IC t: +18.95 ridge, +16.35 trees; evidence tests: 19 passed | pass |
| 2026-12-22 | [EV-02-2-after](../results/EV-02-2-after.json) | One scoring function on every route | 20 formulas on 7 routes, horizons 1, 5 and 10 | scored differently: 0 of 20 on all seven; resumed campaign: 0; full check: 1229 passed and 29 on PostgreSQL | pass |
| 2026-12-22 | [EV-01-2-after](../results/EV-01-2-after.json) | The same signal, factors joined on the day the return is earned | 1 signal | R2 through run_loop: 0.997; R2 through the gate: 0.998; shifted to the signal date: 0.013 and 0.007; daily Sharpe after factors: -0.014; full check: 1213 passed and 27 on PostgreSQL | pass |
| 2026-12-22 | [EV-01-1-before](../results/EV-01-1-before.json) | Old code: a signal made only of factor exposure should be explained by the factors | 1 signal | R2 through run_loop: 0.006; R2 through the gate: 0.004; daily Sharpe after factors: 0.300, of a raw 0.281; tests failed: 10 of 10 | fail |
| 2026-12-21 | [EV-03-1-before](../results/EV-03-1-before.json) | Old code: a forecast should not need, or change with, later prices | 1 pool | last sessions without a forecast: 6; earlier forecast cells changed by editing later prices: 48000 of 48000 | fail |
| 2026-12-21 | [EV-02-1-before](../results/EV-02-1-before.json) | Old code: the same formula should get the same score on every route | 20 formulas on 3 routes, horizons 1, 5 and 10 | scored differently, random search: 18 of 20 at every horizon; bake-off, random arm: 18 of 20 at every horizon; bake-off, genetic arm: 18, 0 and 18 of 20 (only the recorded IC) | fail |
