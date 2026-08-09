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
  (date-indexed, broadcast), `BoolPanel`, `Scalar`. Type-checked at construction.
  Adopted now rather than retrofitted because it is what makes *strongly-typed* genetic
  programming viable in Phase 4 — untyped GP spends most of its population on
  ill-formed trees. It also makes degenerate expressions such as `cs_rank(vix)`
  unconstructable.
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

Phase 1 set — the minimum that exercises every structural dimension. Nothing is
implemented yet.

| Operator | Signature | Semantics | Status |
|---|---|---|---|
| `returns` | (Panel, window:int) -> Panel | Simple return over `window` rows | planned |
| `delay` | (Panel, window:int) -> Panel | Shift back `window` rows | planned |
| `sma` | (Panel, window:int) -> Panel | Rolling mean | planned |
| `std` | (Panel, window:int) -> Panel | Rolling sample stdev | planned |
| `ts_rank` | (Panel, window:int) -> Panel | Rank of latest value within its own trailing window | planned |
| `cs_rank` | (Panel) -> Panel | Rank within `(date, sector)`; grouping from context | planned |
| `+ - * /` | (Panel, Panel) -> Panel | Elementwise | planned |
| `> <` | (Panel, Panel) -> BoolPanel | Elementwise comparison | planned |
| `where` | (BoolPanel, Panel, Panel) -> Panel | Elementwise select | planned |

`delay` is included even though it is derivable, because it is the cheapest possible
test of the causality invariant.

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

## Validation methodology
- IC/ICIR: [what, why, threshold]
- PCA: [what it's screening for]
- Fama-French: [which factors, how used]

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