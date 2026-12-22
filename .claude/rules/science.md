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
