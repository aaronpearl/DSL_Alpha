# Blueprint

## Architecture decisions

- **DSL representation: immutable expression tree, data-only nodes.** Three node kinds
  — `Const(value)`, `Feature(name)`, `Op(name, children, params)` — with evaluation in a
  separate dispatch table rather than methods on the nodes. Rationale: the genetic
  algorithm needs cheap structural surgery (subtree enumeration and replacement), the
  alpha library needs lossless serialization, and a canonical string form gives a stable
  hash for population dedup and as the library's primary key.
- **Window sizes are `params`, not children.** Prevents the GA generating
  `sma(close, close)`, keeps window mutation separate from structural mutation, and makes
  a tree's maximum lookback statically computable (needed for warm-up trimming).
- **Static type system, from Phase 1.** Types: `Panel` (date × asset), `MarketSeries`
  (date-indexed, broadcast), `BoolPanel`, `BoolMarket`, `Scalar`. Type-checked at
  construction. Adopted now rather than retrofitted because it is what makes
  *strongly-typed* genetic programming viable in Phase 4 — untyped GP spends most of its
  population on ill-formed trees. It also makes degenerate expressions such as
  `cs_rank(vix)` unconstructable.
- **Booleans carry shape.** A single `BoolPanel` forces a bad trade: either `vix > 20` is
  inexpressible, which kills the VIX-conditioned regime alphas that `where` exists to
  enable, or `where` cannot determine its own output shape when both branches are
  scalars, so `where(close > 0, 1, 0)` breaks. Splitting the boolean by shape costs one
  enum member and resolves both.
- **`SectorNeutralPanel` is produced by the evaluator, not the type checker.** It is the
  result of the terminal normalisation step, so it exists from Phase 1b onward; in the
  representation layer alone there is nothing that could construct it. An alpha root is
  a `Panel` that the evaluator normalises.
- **Sector-neutrality is a property of the language, not of any alpha.** Three layers:
  1. There is no market-wide `cs_rank`. `cs_rank` ranks within `(date, sector)`, and the
     grouping comes from the evaluation context, never from the expression — so a
     market-wide rank is not expressible.
  2. The evaluator's terminal step demeans and scales the signal within each
     `(date, sector)`. Even a degenerate body emerges sector-neutral. The root type is
     `SectorNeutralPanel`, distinct from `Panel`.
  3. The invariant is a property test over randomly generated trees: for every
     `(date, sector)`, the final signal sums to ≈0.
- **Cross-sectional and time-series axes never mix.** Time-series operators run along
  dates per asset; cross-sectional operators run within `(date, sector)` groups. An asset
  that changes sector mid-history changes its cross-sectional peer group without
  disturbing its own time series — which is why sector is stored as a time-varying
  panel, not a static per-asset map.
- **`min_names_per_sector = 5`.** A `(date, sector)` group with fewer than five members
  yields NaN rather than a rank. Known binding case: Telecommunication Services held only
  a handful of S&P 500 names before the 2018 GICS restructure, so that sector will often
  be excluded pre-2018. That is correct behaviour — ranking three names cross-sectionally
  carries no information.
- **Booleans are consumed by `where(BoolPanel, Panel, Panel) -> Panel`.** No implicit
  bool→float coercion, which would make the type system leaky. Without `where`, the `>`
  and `<` operators would have no consumer and be dead weight; with it they express
  regime conditioning, which is the point of having them.

## Evaluation conventions

- **Timing contract.** Signal is computed from data through the close of day *t*. The
  position is entered at the close of *t+1*. Return is measured close *t+1* → close *t+2*.
  The one-day gap is the defence against trading on a close that was not yet observable.
  Close-to-close rather than open-to-close because daily cross-sectional equity alphas
  are conventionally evaluated that way and vendor opens are the noisier print.
- **Forward-return horizons.** 5-day forward return is the primary fitness objective;
  1-, 10- and 20-day are computed as the decay curve. 1-day alone is dominated by
  bid-ask bounce and short-horizon reversal. A genuine alpha decays smoothly across
  horizons — a spike at a single horizon is an overfitting tell, so the decay shape is
  itself a validation signal, not just a diagnostic.
- **History starts 2004-01-01.** Captures the GFC, which is the regime diversity that
  matters most, while staying safely post-decimalization (2001) so microstructure is
  modern throughout.
- **Forward returns live outside the DSL's feature namespace.** `Feature` resolves
  against a whitelist that structurally excludes them, so no expression can reference its
  own target. The evaluation harness owns forward returns; the DSL never sees them.

## DSL operator spec

57 operators over 30 panel features and 1 market series. The set follows Kakushadze,
"101 Formulaic Alphas" (arXiv:1601.00991) for the time-series and elementwise
primitives, and the group-operator conventions of WorldQuant BRAIN and Microsoft Qlib
for the cross-sectional ones. The authoritative signatures live in `dsl/registry.py`;
this table is the summary.

**Naming.** `ts_` marks the time axis (along dates, per asset), `cs_` the cross-section
(within `(date, sector)`), and no prefix means elementwise. The prefix makes the axis an
operator works on visible at a glance, which matters when reading GA output. Operators
are written in function form — `add`, `sub`, `mul`, `div`, `gt`, `lt` rather than
`+ - * / > <` — so the canonical text is unambiguous to parse.

`dsl/registry.py` is authoritative for the operator set and their signatures. It is not
reproduced here: a table in a document has no way to stay in step with a registry in
code, and this one had drifted to 47 operators while the registry held 57.

To read the current set:

```bash
.venv/bin/python -c "
from dsl import OPERATORS
for name, sig in sorted(OPERATORS.items()):
    print(f'{name:18} arity {sig.arity}  params {sig.params or \"()\"}')"
```

`T` is `Panel` or `MarketSeries`; shape is preserved, and a panel combined with a market
series broadcasts to a panel.

### Features

The DSL began with five price panels plus VIX. Twenty-five more are derived from adjusted
OHLCV at load time, so existing pinned snapshots gain them without a re-ingest.

| Group | Features | Computed in |
|---|---|---|
| Raw | `open` `high` `low` `close` `volume` | vendor |
| Price and turnover | `typical_price` `dollar_volume` `overnight_ret` `intraday_ret` `amihud_illiq` | `data/derived.py` |
| Daily variance | `pk_var` `gk_var` `rs_var` `yz_var` | `data/derived.py` |
| Technical indicators | `rsi` `macd_norm` `bollinger_pct_b` `bollinger_width` `atr_norm` `stochastic_k` `cci` `williams_r` `adx` `mfi` `cmf` `ultimate_osc` `aroon_osc` `donchian_pos` `obv_norm` `trix` | `data/indicators.py` |
| Market | `vix` | CBOE |

**Daily estimators are features; smoothing is the search's job.** Nothing derived takes a
window — the search supplies one with the window mutation it already has. That keeps the
operator set orthogonal, which is what makes the redundancy rules provable rather than
approximate. Recursive indicators (Wilder-smoothed RSI, ATR, ADX) are precomputed because
re-running their recursion inside a mutating tree is both slow and pointless.

Unbounded indicators are normalised before they reach the DSL — OBV by turnover, MACD and
ATR by price — because a `cs_rank` over a raw running total would rank market
capitalisation rather than accumulation.

### Admission rules
1. **Causal only.** Every time-series operator reads `[t-w+1, t]` and nothing later.
2. **Non-redundant.** No operator that is a short composition of others. The paper's
   `adv{d}` is `ts_mean(mul(close, volume), d)`; its `min(x,d)`/`max(x,d)` are `ts_min`/
   `ts_max`. An alias would give one computation two canonical forms and two hashes,
   defeating the population dedup the hash exists for.
3. **Meaningful in a sector-neutral cross-section.**

`ts_delay` is kept although derivable, because it is the cheapest possible test of the
causality invariant.

### Deliberately excluded
- **`indneutralize(x, g)`** — used by 18 of the 101. Sector-neutrality here is a property
  of the *language*, not an operator: an explicit neutraliser would let an expression opt
  into a different grouping, or none, breaking the guarantee the design exists to make
  unbreakable.
- **`scale(x, a)` at the root** — rescaling to a fixed L1 norm is portfolio construction,
  and root normalisation makes it a no-op. `cs_scale` is kept for use *inside* an
  expression, where it is not.
- **`==` on floats**, and **`exp`** (overflows on price input).

### Note for the GA
Monotone unary transforms — `log`, `sqrt`, `tanh`, `inverse` on positive input — are
invisible directly beneath `cs_rank`, since rank is invariant under them. They earn their
place deeper in a tree, so the search should avoid generating `cs_rank(log(x))` rather
than avoid the operators.

### Operator semantics — binding rules
- `min_periods == window`, strictly. No partial windows: they make early-history signals
  quietly different in distribution from the rest.
- Warm-up yields NaN. Never forward-fill across the start of history; never `fillna(0)`.
- Division by zero yields NaN, not infinity. `cs_rank` drops it downstream.
- Rolling windows count **rows, not calendar days** — sound only because the panel is
  aligned to a single shared exchange calendar, which is validated once at load.
- Every time-series operator is strictly causal over `[t-w+1, t]`. Enforced by a property
  test over random trees: perturbing data at `t+1..T` must leave the output at `t`
  bit-identical. That test is the leakage guarantee for the whole DSL.

## Conditional expressions: two budgets, not one

Deep boolean nesting is the main overfitting vector in formulaic genetic programming —
each branch carves history into cases, and enough of them memorise which episodes to
trade. The first attempt at containing it counted branching operators and comparisons
against a single cap.

That conflated two different risks. **A comparison feeding one consumer carves history
once; a comparison feeding a nested boolean tree carves it many times.** And because a
boolean value has no leaf — nothing in `FEATURES` produces one — every conditional
expression must spend a comparison before it begins. The cheapest legal
`trade_when(gt(a,b), x, lt(c,d))` therefore cost three against a budget of two, and five
operators became unreachable: `trade_when`, `xor`, `and`, `or`, `not`.

The budgets are now separate: at most two branching nodes, at most one connective, and
comparisons uncapped because their consumers already bound them. That admits
`where(and(gt, lt), x, y)` — the tightest genuinely-conditional form worth having — while
deeply nested boolean trees still die.

The same "booleans have no leaf" fact broke generation independently. Drawing children
blind and relying on the type check to reject mismatches works when most draws are the
right shape; for a boolean slot it essentially never succeeds. Boolean arguments are now
filled from the set of operators that can produce a boolean, which is the standard
strongly-typed-GP treatment (Montana 1995).

## What the search scores, and what validation scores

The search is paid for **what the known risk premia do not explain**. Factor attribution
used to run only at validation, by which point thousands of trials had been spent
rediscovering momentum — and a 60-day slope of normalised price is momentum. Scoring the
factor residual means the twentieth momentum variant is worth what the first was worth
minus everything the first already claimed.

That has a consequence worth stating plainly: **every term that discounts the magnitude
must be computed on the same object the magnitude is computed on.** A momentum clone is
precisely the case where a raw-signal multiplier and a residual magnitude diverge — the
clone keeps a strong, stable raw IC while the residual it is scored on collapses, so it
collects near-full credit from a term meant to discount it. The error runs in favour of
exactly the alphas the orthogonalisation exists to suppress.

Monotonicity could not follow. Quantile spread is defined against *returns*, so measuring
it on a residual return series would require residualising the forward-return panel as
well. It is therefore a Tier-1 validation gate rather than a search term: estimated on
more data, and a binary reject is a cleaner statement than a continuous discount computed
against the wrong object.

Costs are charged as **fractions of the edge, never subtractions from it**, so the
trade-off means the same thing at any signal scale. As subtractions they were calibrated
against a raw ICIR of 0.1-0.2; when the magnitude term became a residual Sharpe an order
of magnitude smaller, the same constants dwarfed the signal and the search silently began
ranking candidates by cheapness.

## Validation methodology

The rationale; `docs/CONFORMANCE.md` §6 states the thresholds as properties, and
`docs/STATE.md` records what currently holds.

**IC is measured inside the sector.** The root contract demeans and L1-scales within
`(date, sector)`, so a signal arriving at the harness carries no cross-sector variation
at all. Correlating it against whole-universe forward returns puts every bit of
cross-sector return variance into the denominator, where it is noise with respect to this
signal. Measured on the panel, sector effects are f = 0.434 of cross-sectional return
variance, so measured IC was depressed by about sqrt(1-f) = 0.75 — the system was reading
roughly three-quarters of the IC its alphas had. Whole-universe IC is still reported,
because the gap between the two says how much of a signal is cross-sector, which for a
sector-neutral book is exactly the part that is never traded.

**Thresholds are calibrated, not chosen.** A round number encodes a belief about how large
a chance result is, and that belief has to be checked against the data. Two nulls are
used: block-resampled forward returns, which destroys the signal-return alignment while
preserving the serial structure that overlapping labels induce; and expressions drawn from
the generator and scored normally, which is the null a search actually faces since it makes
thousands of draws and keeps the best. The second is stricter and is the one the gates
read. Values live in `data/reference/thresholds.json` with the null, snapshot, segment and
date, because a threshold without its provenance is another round number.

**Orientation is decided in sample.** Which way round an alpha trades is a property fixed
on training data and carried with the alpha. Choosing it from the out-of-sample IC is a
selection made on the test segment — one binary degree of freedom, worth roughly a
doubling of the trial count. An out-of-sample sign that contradicts the in-sample sign is
a failed forecast and a rejection, never a free flip.

**Trials are charged on the segment being judged.** Selection on the training segment
consumes no degrees of freedom on a segment the search never loaded. What inflates results
is the number of candidates scored *there*, discounted by how much they repeat one another.
The search's raw count is kept as a reported cross-check.

**The gates are ordered cheap-first and each records why it fired.** "Rejected" without a
reason teaches nothing about the search, and the distribution of reasons is the fastest
way to see which gate is actually doing the work — the answer, for a long time, was that
the IC gate was doing none of it while the deflated Sharpe did all of it.

## Research notes
- Wikipedia S&P 500 page → current-components table carries GICS Sector, GICS
  Sub-Industry **and CIK**; the changes table carries no sector for added/removed names,
  which is the entire source of the historical sector gap.
- EDGAR `company_tickers.json` resolves only ~37% of departed S&P 500 tickers, because it
  lists current registrants and delisted issuers have dropped out.
- EDGAR submissions API returns *current* SIC only, not historical classifications;
  per-filing SIC would be needed for true point-in-time industry history.
- Ticker is not a stable identifier — confirmed empirically by both the reuse collisions
  and the 11 unlogged renames. Wikipedia's CIK column is the better key for issuers that
  have one; carried in the current-members table.

## Data source

### Settled
- **Price data provider: Tiingo** (via their REST API / tiingo Python package).
  Replaces yfinance (decided 2026-08-09). Chosen because it returns raw *and* adjusted
  OHLCV in the same payload, plus per-row `divCash` and `splitFactor` — which is what
  makes point-in-time price adjustment reconstructible (see "PIT adjustment policy"
  below). yfinance exposes only back-adjusted prices, which cannot be un-adjusted.
- **Universe: point-in-time S&P 500 membership, reconstructed from the Wikipedia
  S&P 500 component-change history** (resolves open question Q1, option (a)).
  Current-membership snapshots are not acceptable: backtesting a 2012 cross-section
  against the 2026 member list is look-ahead by construction and inflates results.
  The reconstructed membership populates the `in_universe` (date × asset) panel.

- **VIX: CBOE's published daily history CSV.** Tiingo's EOD coverage is US equities and
  mutual fund NAVs and carries no index data, so VIX is sourced independently.

## Sector reference data

**Sectors are time-varying.** The September 2018 GICS restructure created Communication
Services and moved twenty-three names into it from Information Technology and Consumer
Discretionary, alongside the whole of Telecommunication Services — Alphabet, Facebook,
Disney, Comcast and Netflix among them. A static map labels those names Communication
Services back to 2004, which ranks them against a peer group that did not exist and
leaves their real sectors short of members. The movers are recorded in
`data/reference/gics_2018_restructure.csv` and applied by `data/panels.py:sector_frame`.

Implemented in `data/universe.py` (+ `data/sic_gics.py`), producing committed reference
tables under `data/reference/`. Sectors resolve through three tiers, and **every row
carries a `source` tag**:

| Source | Confidence | Coverage |
|---|---|---|
| `manual` | authoritative — hand-curated, wins over everything | as filled |
| `wikipedia_gics` | authoritative — exact GICS sector | 503 current members |
| `edgar_sic_suggested` | **suggestion only**, never auto-applied | 91 historical names |

**Only the first two tiers enter the sector table.** SEC SIC codes are emitted as
suggestions into `sector_gaps.csv` for human confirmation, deliberately not written
straight through, for two reasons found empirically:

1. **Two-digit SIC groups are too coarse.** They placed Bio-Rad Laboratories in
   Information Technology and Acuity Brands (lighting) in Information Technology. A
   handful of four-digit overrides fix the observed cases, but the taxonomy does not
   align with GICS in general.
2. **Ticker reuse maps to the wrong company entirely.** EDGAR's ticker→CIK file resolves
   to the *current* registrant, so a delisted-then-reissued ticker silently returns a
   different issuer: `BEAM` (Beam Inc., spirits → Beam Therapeutics, biotech), `ADCT`
   (ADC Telecommunications → ADC Therapeutics), `APC` (Anadarko Petroleum → ARKO
   Petroleum). Every lookup is therefore name-checked against the issuer Wikipedia
   recorded, scored against the longer name so that neither a single shared token nor a
   one-word name subset counts as a match.

A wrong sector is worse than a missing one: it silently breaks the sector-neutrality
invariant for that name by ranking it against the wrong peer group. Missing sectors are
visible and block; wrong sectors are not.

## Tiingo coverage — audit results

Audited all 857 universe tickers against the live EOD API (2026-08-09). **Delisted
coverage is good and Q1(a) is viable**, but three defects must be handled in the Phase 2
ingest layer, and each is a leakage risk rather than an inconvenience.

### 1. Stale-price zombies — the serious one
When a name stops trading, Tiingo **carries the last close forward indefinitely with
`volume = 0`**. SVB Financial last really traded 2023-03-09 at 106.04; the API returns
that same close, unchanged, every day through 2026-07-31. 86 of 857 tickers show a
trailing run of zero-volume bars; 16 exceed 20 days and 3 exceed a year (XTO 659 days,
BJS 260, MHS 256).

A zombie is poison for this system: it never leaves the universe, and it shows exactly
zero return and zero volatility every day. A low-volatility or mean-reversion alpha would
load on it heavily, and a backtest would report the resulting "profit" as real.

**Decision: liquidity/staleness filtering is a universe-construction requirement, not a
refinement.** A name is out of the tradeable universe on date *t* unless it has non-zero
volume; a run of unchanged closes on zero volume terminates membership. This belongs in
the data layer, alongside point-in-time membership, not in any individual alpha.

### 2. Symbol identity, again
The universe is keyed on point-in-time tickers; Tiingo is keyed on the **current** symbol.
48 tickers returned no data, but most of their history exists under the successor symbol:
ACE→CB, KFT→MDLZ, GPS→GAP, TYC→JCI, ESV→VAL, COG→CTRA, TSO→ANDV, JOYG→JOY, and FNM→FNMA
(Fannie Mae still trades OTC). Phase 2 needs a **ticker → Tiingo-symbol map with date
validity**, which is the same underlying problem as the 11 unlogged renames.

Only NCR and Lehman (LEH/LEHMQ) appear genuinely absent.

Separately, Wikipedia writes class shares as `BRK.B`/`BF.B` while Tiingo expects
`BRK-B`/`BF-B`; normalising the separator recovers full history for both.

### 3. Metadata is not a delisting signal
The metadata endpoint 404s for some symbols that still return full price history (SIVB),
so it cannot be used to detect delisting. Membership end dates come from the reconstructed
index history and the volume filter, not from vendor metadata.

### Known gaps
- **354 historical sectors are filled but `suggested_unverified`.** All 857 names now
  resolve, but 354 came from a model-supplied fill in `sectors_manual.csv` awaiting human
  review, not from an authoritative source. The rule applied was *the company's GICS
  sector as of its last day in the index* — one consistent rule rather than an ad-hoc mix.
  Clear the `source` column on a row once it has been checked, which re-tags it `manual`.
- **Sector is time-varying in schema but static in data.** Rows carry
  `valid_from`/`valid_to`, but every automatically-resolved row spans all of history.
  The significant discontinuity this misses is the **September 2018 GICS restructure**
  that created Communication Services and moved large names out of Information
  Technology and Consumer Discretionary. Any backtest spanning 2018 has those names in
  the wrong sector beforehand until the reclassification is entered manually. Not
  auto-populated — reference data is never guessed at.
- **11 tickers are index renames, not removals** (`FB`→Meta, `PCLN`→Booking,
  `KORS`→Capri, `DLPH`, `HRS`, `LUK`, `TSO`, `COG`, `JEC`, `JOYG`, `SATS`). Wikipedia's
  changes table does not log renames, so reconstruction leaves them open forever and the
  old and new tickers both appear as members. Emitted to
  `data/reference/ticker_renames.csv` for completion.

### Membership reconstruction — validation
Reverse-applying the changes table from the current member list holds the universe at
**501–512 names across 2004+**, which is the sanity check that the table has no large
holes in that window. It is titled "selected changes" and *is* materially incomplete
before 2004 (408 rows back to 1976, against real turnover of ~20–25 names/year), which is
a second reason the history starts in 2004.

## Data ingestion plan (Tiingo)

### Endpoint and fields
Per-ticker EOD requests returning, per row: `date`, `open`, `high`, `low`, `close`,
`volume`, `adjOpen`, `adjHigh`, `adjLow`, `adjClose`, `adjVolume`, `divCash`,
`splitFactor` (where `splitFactor = splitTo / splitFrom`).

Ticker discovery uses Tiingo's daily-updated `supported_tickers.zip`.

### PIT adjustment policy — the central correctness decision
Vendor `adjClose` is **retroactively restated**: when a split or dividend occurs, the
entire prior history is re-adjusted. Tiingo explicitly advises re-downloading a ticker's
full history whenever `splitFactor != 1` or `divCash > 0`. Three consequences, all
correctness issues rather than conveniences:

1. **Store raw OHLCV + `divCash` + `splitFactor` as the source of truth.** Do not store
   `adjClose` as a primitive. Adjustment factors are *derived*, by accumulating only
   those corporate actions dated on or before *t*. A back-adjusted price level at date
   *t* embeds actions that had not yet happened at *t*; any operator over price levels
   (`ts_rank(close, 20)`, `sma(close, 20)`) built on vendor `adjClose` is therefore not
   point-in-time. Returns are largely immune (the factor cancels in the ratio),
   price-level operators are not.
2. **Cache invalidation cannot be naive incremental append.** The ingest layer must
   detect a nonzero `divCash` or non-unit `splitFactor` in newly fetched rows and
   refetch that ticker's full history.
3. **Panels must be snapshotted with an as-of stamp.** The same alpha evaluated in
   January and in June will otherwise see different adjusted series, which breaks the
   reproducibility guarantee the Postgres alpha library (Phase 6) is meant to provide.
   Stored metrics are only meaningful alongside the data-snapshot version they were
   computed on.

### Ingest mechanics
- Per-ticker REST calls (no multi-symbol batch endpoint), so ingest is N calls plus a
  local cache under `data/cache/` — gitignored, treated as reproducible-from-source.
- Requires `TIINGO_API_KEY` from the environment. Never committed. CI must not depend on
  it: Phase 1 operator tests run against synthetic fixtures and stay network-free.

## Downstream impact of the yfinance → Tiingo change

Flagged from the Phase 1/2 design. Items 1, 2 and 6 are blocking.

1. **`sector` has lost its assumed source (blocking).** The Phase 1 schema assumed
   yfinance's `.info['sector']` (Yahoo's ~11-sector taxonomy). Tiingo EOD has no
   equivalent. Open question Q2 escalates from "is Yahoo's taxonomy good enough?" to
   "where does sector data come from at all?" This affects the DSL's core semantics, not
   just the data layer: `cs_rank` groups by sector by construction.
2. **`vix` has lost its assumed source (blocking).** The `MarketSeries` feature assumed
   `^VIX` via yfinance. Needs CBOE (or equivalent) instead.
3. **`adj_factor` schema field is superseded.** The single `adj_factor` column in the
   Phase 1 schema is replaced by raw `divCash` + `splitFactor` per row, with factors
   derived at load time per the PIT policy above. This is a strict improvement and the
   main reason the source change is worth making.
4. **Ingest is no longer batched.** `yf.download([...])` fetched many tickers per call;
   Tiingo is one call per ticker. Phase 2 gains a rate-limited, incremental, cached fetch
   loop, and a longer cold-start runtime.
5. **Secrets management is newly required.** yfinance needed no credentials.
6. **Delisted-ticker coverage is unverified (blocking).** Tiingo's public EOD
   documentation does not state whether delisted tickers are retained. The entire value
   of decision Q1(a) depends on it — without delisted history there is no point-in-time
   universe and survivorship bias returns. Verify against the live API using known
   delistings before committing to Phase 2.
7. **Free-tier quota may be insufficient.** Reported free-tier limits (~500 unique
   symbols/month, plus daily request caps that appear to have changed recently) are below
   what a 20-year point-in-time S&P 500 universe needs — historical membership plus
   delistings is on the order of 1,000+ distinct tickers. Likely a paid-tier decision.
   Confirm current limits directly with Tiingo; published third-party figures are
   inconsistent.