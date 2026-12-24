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
| I6 | Everything from 2022 on is closed, with no end date. No command reads a row of it, not even to discard it. | the full files are made unreadable and every command still runs; one later row in a file is refused before it is read |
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
| M9 | In the search score, every penalty is computed on the same quantity as the main term. | `test_stability_is_computed_on_the_scored_object`; the other penalties have none |
| M10 | A net Sharpe above 2.0 on this data is a bug until proven otherwise. | no test |
| M11 | Every backtest reports its market beta and warns past 0.10. | `test_the_backtest_reports_beta_and_concentration` |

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
are added, never edited or deleted; the database refuses both. A study uses the newest verdict
at its horizon that ended before its judged days. Near-copies are one idea: its best formula in
training is judged, and the idea counts as one find. A study's question, metric, budget and pass
rule are committed before it runs; a change is a new study.

Picking the best random seed is another trial, and nobody, an AI included, rewrites formulas after reading validation failures. (No test.)

## 6. Capabilities

New code has a production caller, a test that starts at the CLI, and a measured effect.

A comment about code that no longer exists is a defect, and changing what a setting means while keeping its name must be stated. (No test.)
