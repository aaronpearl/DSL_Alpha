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
