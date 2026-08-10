# Current State
_Last updated: 2026-08-09_

## Done
- **All open design questions (Q1–Q9) are decided and recorded in `docs/BLUEPRINT.md`.**
  Price data is Tiingo; universe is point-in-time S&P 500 reconstructed from Wikipedia;
  VIX comes from CBOE; static type system and `where` adopted in Phase 1; timing is
  close *t* → enter close *t+1*; 5-day primary horizon; history starts 2004-01-01;
  `min_names_per_sector = 5`; `delay` included.
- **Phase 0 toolchain:** `.venv`, `requirements.txt` (pandas, lxml, requests, pytest, ruff).
- **Phase 1a — DSL representation** (`dsl/`, 135 tests). **47 operators, 6 features.**
  Operators renamed to consistent axis prefixes (`ts_mean`, `ts_std`, `ts_delay`,
  `ts_returns`); BLUEPRINT updated with the full operator table, the boolean-shape split
  and the `SectorNeutralPanel` sequencing — all four previously-pending decisions signed
  off 2026-08-09. Immutable data-only nodes
  (`Const`, `Feature`, `Op`) with no evaluation behaviour; a static type system checked
  at construction; declarative operator signatures; canonical text form with a parser
  that round-trips it; sha256 identity for dedup and as the alpha library key;
  `max_lookback` for warm-up trimming and `size` for the GA's complexity penalty.
  Ill-typed trees cannot be constructed — `cs_rank(vix)`, `ts_mean(close, close)`,
  `add(gt(close, 0), close)` and `ts_mean(close, 0)` all raise at build time, and
  `Feature("fwd_ret_5d")` is unresolvable because the feature namespace is a whitelist.
  Operator set follows Kakushadze, "101 Formulaic Alphas" (arXiv:1601.00991) plus the
  group-operator conventions of WorldQuant BRAIN and Qlib, filtered by three admission
  rules — causal only, non-redundant (no operator that is a short composition of
  others, since aliases would give one computation two hashes and defeat dedup), and
  meaningful in a sector-neutral cross-section. Validated by translating real Alpha101
  formulas (#1, #3, #4, #6, #12, #54, #101) into the DSL and parsing them.
- **Phase 1b — DSL evaluation** (`dsl/context.py`, `operators.py`, `evaluate.py`).
  All 47 operators implemented; `min_periods == window` throughout, warm-up stays NaN,
  division by zero yields NaN not infinity, and comparing against a missing value yields
  unknown rather than False. `Context` validates index/column alignment once at the
  boundary. `evaluate_alpha` applies the sector-neutral root contract: demean then
  L1-normalise within `(date, sector)`, so every alpha nets to zero per sector per date
  regardless of what the expression does — verified to ~1e-16.
  **The causality property test is in place**: 40 random typed trees plus every operator
  individually, each evaluated before and after rewriting all data past a cut date, with
  the output up to the cut required to be bit-identical. It includes a test that the
  check can actually detect a deliberately leaky expression.
- **Point-in-time universe + sector reference data** — `data/universe.py`,
  `data/sic_gics.py`, 26 passing tests in `tests/test_universe.py` (network-free).
  Generated into `data/reference/`:
  - `sp500_membership.csv` — 857 tickers, 879 intervals since 2004-01-01
  - `sp500_sectors.csv` — 503 authoritative sectors (`wikipedia_gics`)
  - `sector_gaps.csv` — 354 unresolved, 91 carrying an EDGAR suggestion to verify
  - `ticker_renames.csv` — 11 unlogged renames to complete
  - `sectors_manual.csv` — empty override file, wins over all other sources
- `.gitignore` now exempts `data/reference/*.csv` — curated reference data must be
  version-controlled, unlike the `data/cache/` scratch area.

- **Repo setup audit and fixes.**
  - The `PostToolUse` hook had never fired — it used `$CLAUDE_FILE_PATH`, which is not a
    Claude Code variable (paths arrive as stdin JSON). Replaced with a tested script at
    `.claude/hooks/test_on_dsl_edit.sh`.
  - CI referenced `tests/test_dsl_operators.py`, which does not exist — guaranteed exit 4
    on every run. Removed; `pytest tests/` already covers it.
  - `pyproject.toml` adds `pythonpath = ["."]`; bare `pytest` (how CI invokes it) could
    not import the `data` package without it.
  - Added ruff (lint + format) to CI and the toolchain, `.python-version` (3.12, was
    skewed against CI's 3.11), pip caching, and single-run CI triggers.
  - Added `CODEOWNERS`, `.env.example`, a real `README.md`; gitignored `.pytest_cache/`,
    `.ruff_cache/`, `.claude/settings.local.json`.
  - `CLAUDE.md` restructured to a single document; its "Repository State" section was
    stale and claimed the repo was empty with no tooling.
  - `quant-analyst` agent rewritten — the stock template optimized for sub-1ms HFT,
    market making and derivatives, none of which apply here, and carried a hardcoded
    example Sharpe of 2.3.
  - Removed the empty `.claude/skills/backtesting-frameworks/` directory.

## In progress
- Nothing actively in flight.

## Blocked / open questions

### Needs your input (manual data entry)
- **354 sectors are filled but unverified.** All 857 names resolve now, but 354 rows in
  `sectors_manual.csv` are tagged `suggested_unverified` — model-supplied, awaiting your
  check. Rule used: GICS sector as of the company's last day in the index. Clear a row's
  `source` value once checked and it re-tags as `manual`.
- **11 ticker renames need completing** in `data/reference/ticker_renames.csv`
  (FB→Meta, PCLN→Booking, KORS→Capri, DLPH, HRS, LUK, TSO, COG, JEC, JOYG, SATS).
  Until then both old and new tickers appear as simultaneous members.
- **September 2018 GICS restructure is not encoded.** The schema is time-varying
  (`valid_from`/`valid_to`) but all current rows span all history, so names moved into
  Communication Services sit in the wrong sector before 2018. Deliberately not
  auto-populated — reference data is not guessed at.

### Resolved by the Tiingo audit (2026-08-09)
- **Delisted coverage confirmed** — acquisitions retain full history to their delisting
  date (AET, ATVI, XLNX, ALXN, TWTR all end correctly). Q1(a) is viable. Subscription
  handled 857 tickers without hitting limits.

### Data gaps the operator set exposes
- **`vwap` is not available from Tiingo EOD**, and 43 of the 101 reference alphas use it.
  With `cap` (1 alpha) that leaves **56/100 expressible in principle, 44 blocked**.
  `adv{d}` is *not* a gap — it is `ts_mean(mul(close, volume), d)`. Options: source vwap
  elsewhere, or accept the loss. A typical-price proxy `(high+low+close)/3` is
  derivable in-language but is not vwap and should not be named as such.

### New, must be built into Phase 2 ingest
- **Zero-volume zombies.** Tiingo carries the last close forward forever after a name
  stops trading (SIVB frozen at 106.04 from 2023-03-09 through 2026-07-31). 86 of 857
  affected, 3 for over a year. Universe construction must drop names with no volume, or
  a mean-reversion/low-vol alpha will load on a constant series and book fake profit.
- **Ticker -> Tiingo-symbol map with date validity.** 48 tickers return nothing under
  their historical symbol but resolve under the successor (ACE->CB, KFT->MDLZ, GPS->GAP,
  TYC->JCI, ESV->VAL, FNM->FNMA). Same root cause as the 11 unlogged renames.
- **Separator normalisation.** Wikipedia `BRK.B` vs Tiingo `BRK-B`.
- Genuinely absent: NCR, Lehman (LEH/LEHMQ).

## Next up
- Phase 2: Tiingo ingest and local storage. Design agreed: per-ticker parquet raw store
  under `data/cache/tiingo/`, plus built wide panels with an as-of stamp. Full universe
  is only ~0.2 GB in parquet and ~10 minutes to download. The substance is the zombie
  filter and the symbol map, not the download loop.

- **Phase 3 — evaluation harness** (`backtesting/`, 36 tests). Forward returns under the
  timing contract (signal close *t* -> enter close *t+1*), rank IC / ICIR / Newey-West
  t-stat / hit rate, decay profile and IC half-life, quantile returns with monotonicity,
  long-short spread Sharpe and drawdown on non-overlapping samples, rank autocorrelation
  and quantile turnover, signal half-life, Grinold's implied IR, pairwise alpha
  correlation, and the deflated Sharpe ratio. Significance rests on **Monte Carlo**, not
  asymptotics: a cross-sectional permutation test and a block bootstrap, plus
  **walk-forward** IS/OOS folds. Calibrated by a null-alpha test — pure noise must not
  come out significant, or nothing the system reports means anything.

- **Phase 4 — genetic search** (`search/`, 28 tests). Strongly-typed generation: every
  tree is well-typed by construction, so the search never wastes a candidate on one that
  cannot be built. Type-closed crossover and three mutation kinds (subtree, window,
  leaf), weighted towards refinement since most structural changes to a working alpha
  destroy it. Tournament selection, elitism, hash-keyed fitness caching, and a trial
  counter for the deflated Sharpe ratio.
  - **Fitness is not IC.** Phase 3 found 12-1 momentum had the *highest* IC of anything
    tested (+0.0124) with monotonicity -0.10 and a flat spread; optimising IC alone
    selects it and thousands of its relatives. Fitness is |ICIR| discounted by quantile
    monotonicity, charged for turnover and for complexity. A cheap `|ICIR| < 0.02` screen
    skips the expensive quantile terms, scoring screened candidates at worst case so the
    screen can only under-rate, never promote.
  - **The holdout is structurally unreachable.** `split_context` cuts by date and the
    search only ever receives the in-sample half.
  - Two tests carry the weight: recovery of a planted, self-consistent reversal signal,
    and the demonstration that an in-sample winner **fitted to a pure random walk**
    (ICIR ~0.2-0.3 is routine) collapses on the holdout. That is the empirical case for
    Phase 5's multiple-testing correction.

- **Phase 5 — validation pipeline** (`validation/`, 24 tests). Fama-French 5 factors plus
  momentum from Ken French's library; attribution of the alpha's own long-short return,
  with Kalman-filtered time-varying betas alongside OLS; pairwise and PCA redundancy
  screening; and an acceptance pipeline running holdout -> deflated Sharpe -> permutation
  -> attribution -> redundancy, recording which gate stopped each candidate.

- **Phase 6 — PostgreSQL alpha library** (`library/`, 12 tests). Seven tables:
  `alpha` keyed on the canonical hash, `data_snapshot` fingerprinting panel *contents*,
  `search_run`/`search_result` carrying provenance and the trial count, `evaluation`
  scoped to a segment, `verdict` recording the gate that stopped each candidate, and
  `alpha_correlation`. Postgres tests skip cleanly when no server is reachable, so CI
  stays green without one.
  - **Identity is the expression.** The same alpha found by two runs is one row with two
    provenance records.
  - **No metric without its data.** Every evaluation names a snapshot. Tiingo restates
    history on corporate actions, so a number recorded against "the data" rather than a
    specific version cannot be reproduced.
  - **Rejections are kept.** A library of only successes cannot show which gate is doing
    the work.

- **Phase 7 — gradient-boosted ensemble** (`ensemble/`, 20 tests). Learns how to combine
  alphas that already passed validation; it never sees a DSL expression, only signals.
  Target is the forward return's **within-sector rank**, matching what the alphas
  themselves are, so the model does not spend capacity on market and sector moves the
  strategy never takes. Output passes through the same sector-neutral root contract as a
  single alpha, so it is scored by the identical harness.
  - **Purged, embargoed, contiguous folds.** Ordinary k-fold is invalid and quietly so:
    with a 5-day label a sample at *t* shares four days of return with *t+1*, so
    splitting them across a fold inflates the validation score. Purging drops training
    rows whose label window overlaps the block; the embargo drops rows just after it,
    because serial correlation leaks backwards across the boundary.
  - Boosting rather than a forest: successive residual fitting is the right tool for
    combining weak, correlated predictors, which is what a set of alphas is.
  - Deliberately regularised — depth 3, slow learning rate — since the signal-to-noise
    ratio here lets an unconstrained booster memorise the training period.

- **Phase 8 — portfolio backtest** (`backtesting/engine.py`, `costs.py`, 18 tests).
  Turns a forecast into positions, trades and a net return series — the first stage that
  claims anything about money rather than prediction.
  - **Costs**: spread plus square-root impact, so doubling a trade costs ~1.4x per unit
    rather than 2x. That curvature is what makes capacity finite. ADV is trailing only;
    a cost model that peeks is as invalid as an alpha that does.
  - **Sequential rebalancing**, not vectorised. Positions drift with returns and a
    turnover cap makes today's book depend on yesterday's; expressing it as one frame
    operation would assume the portfolio is rebuilt from scratch daily, which is exactly
    the assumption that hides trading costs.
  - Position caps redistribute the clipped excess rather than discarding it, so a tight
    cap does not quietly leave the book under-invested.
  - The timing contract is enforced at this layer too: perturbing prices after a cut
    date cannot change any earlier PnL.
- **Phase 9 — the research loop** (`research/`, `search/parallel.py`, 15 tests). What a
  multi-hour run needs to be worth running.
  - **Parallel scoring.** Fitness is the whole cost and is embarrassingly parallel.
    Expressions cross the process boundary as canonical text; each worker loads the
    pinned snapshot once at start-up so the panel is never pickled per task. Measured
    **4.5x on a two-generation run including pool start-up**, approaching the core count
    once that amortises. Verified to return the *same winner* as sequential — a result
    found overnight has to be reproducible.
  - **Checkpointing.** State and population are written every cycle; a resumed run
    reloads rather than re-scoring. An expression that no longer parses (an operator
    rename, say) is skipped instead of stranding the run.
  - **Seeding from the library.** Each cycle starts from the best expressions already
    stored, so repeated runs compound rather than being repeated samples.
  - `python -m research.runner --cycles 50 --generations 10 --population 120`.
  - Note: a spawned pool means any script constructing one must guard `__main__`, or
    each worker re-imports the caller and the process tree grows without bound.

## Making the search produce survivors (2026-08-09)
The pipeline had never accepted an alpha. Two causes, both addressed at the root rather
than by relaxing a threshold.

- **The multiple-testing gate was unclearable.** At thousands of raw trials a realistic
  daily Sharpe of 0.03-0.08 scores a deflated Sharpe of 0.001-0.35, against a 0.95 bar.
  But the deflated Sharpe assumes *independent* draws and a converging search does not
  produce them — the first run's top seven had PCA effective rank 2.60. `effective_trials`
  now discounts the raw count by the population's measured independence. The discount can
  never exceed the correlation actually observed, and never falls below the number of
  independent directions the population spans.
- **The search converged.** Fitness stopped improving after four generations while the
  population re-derived one idea. Selection now applies a crowding penalty: an individual
  is discounted by its resemblance to anything already ranked above it, measured on a
  cheap rank fingerprint of its signal. Applied to *selection only*, so recorded fitness
  and the hall of fame still rank candidates on their own merit. Similarity is
  sign-agnostic, matching the sign-agnostic fitness — an inverted alpha is the same idea.

## Splitting changed to three ways (2026-08-09)
`split_context` now defaults to 60/20/20 train/validation/holdout. A single holdout is
spent the first time a threshold is tuned in response to what it showed; the middle
segment absorbs that so the last one stays untouched until a decision is being made.

## First end-to-end run (2026-08-09)
The GA searched 2004-2019 in-sample; the 2019-2026 holdout was never touched.

- Fitness climbed +0.0605 -> +0.1222 over 12 generations, 251 distinct candidates,
  221 cache hits. Best in-sample: `ts_rank(ts_decay_linear(ts_rank(low, 5), 60), 45)`,
  ICIR **-0.206**, monotonicity +1.00, turnover 14.7%. Negative IC with positive
  monotonicity — the sign-agnostic fitness correctly found a reversal signal.
- **The search converged hard.** Seven of the top ten share one skeleton with different
  windows and price fields. PCA over the top seven: effective rank **2.60**, redundancy
  **0.73** — one or two ideas wearing seven hats. Exactly what the redundancy screen is for.
- **Nothing survived validation.** Out-of-sample ICIR fell to -0.032, an ~85% collapse
  from in-sample. Four were rejected by the multiple-testing correction (deflated Sharpe
  0.01-0.04 against a 0.95 threshold), one for weak out-of-sample IC.
- That is the pipeline working. A 251-trial search over 16 years finding nothing that
  survives is the expected outcome; the system's value is that it says so.

## Data coverage limits found when the real panels were built
Panels: **5,685 dates x 824 tickers**, 2004-01-02 to 2026-08-07, 2.65M live cells.
Sector-neutrality holds on real data to ~6e-16. An alpha evaluates in 1-5s.

- **Early history is thin, and non-randomly so.** Median names per date rises from 394
  in 2004 to 511 in 2026, against a real index of ~500 throughout. 28 of the 33 tickers
  with no price data at all exited on or before 2013, so the missing names skew towards
  companies that failed or were acquired early — precisely the set whose absence flatters
  results. Treat pre-2010 results as indicative, not evidential.
- **Ticker reuse reaches the price data too.** Tiingo files history under the symbol's
  *current* holder, so `BEAM` returns Beam Therapeutics (2020+) rather than Beam Inc,
  and `IR` returns the company that took the ticker in 2017 rather than the
  Ingersoll-Rand that joined the index in 2010. `recycled_intervals` excludes intervals
  whose history begins more than a year after a *known* join date; intervals starting on
  the 2004 reconstruction floor are exempt, since a late start there is an ordinary IPO
  or spin-off (Mastercard 2006, Philip Morris 2008). 11 intervals excluded, costing 0.15%
  of cells: ADT, ARNC, CDAY, CVC, FOX, INFO, IR, MMI, NFX, Q, UA.
- **The symbol map has no date dimension**, which is why exclusion is the current answer.
  `IR` is the clearest cost: the interval is dropped entirely, losing a legitimate
  current member, because old Ingersoll-Rand's history lives under `TT` (Trane) while
  `IR` now belongs to the former Gardner Denver. A date-ranged mapping would recover it.
- **Membership start dates are floored at 2004-01-01** for anyone already in the index
  then; true join dates are unknowable without pre-2004 index changes.

## Performance
- Cross-sectional operators were 97% of evaluation time: masking a DataFrame per sector
  churned pandas' block manager (56k block calls per expression). Rewritten to run on
  raw arrays, reducing only each sector's own columns rather than the full cross-section
  with the rest blanked out. **2.2x overall** (2.93s -> 1.33s per alpha on the real
  panel), bringing a 5,000-evaluation GA run from ~4.3h to ~2.4h before caching.
- Remaining cost is dominated by `cs_rank`; time-series operators are only ~0.1s of it.

## Performance — resolved
- Cross-sectional operators were 97% of evaluation time (pandas block-manager churn from
  per-sector masking). Rewritten on raw arrays, reducing only each sector's own columns:
  **2.2x overall**, 2.93s -> 1.33s per alpha on the real panel.
- Five operators then dominated what was left, via a per-column Python callback:
  `ts_slope` was ~400x slower than `ts_mean`. `ts_slope` and `ts_decay_linear` now use
  closed forms in rolling sums — position within a sliding window is not a rolling
  quantity but decomposes into two that are. `ts_argmin`/`ts_argmax`/`ts_product` use
  strided views so the reduction runs in C. Measured: **ts_slope 162x, ts_product 38x,
  ts_decay_linear 57x, ts_argmax 8x**; the whole suite dropped 22s -> 12s.


## Notes
- The 16 skills under `.claude/skills/` come from `JoelLewis/finance_skills`, mostly from
  its `wealth-management` plugin. Relevant here: `factor-investing`, `equities`,
  `volatility-modeling`, `performance-metrics`, `historical-risk`, `data-quality`,
  `market-data`. Probably noise: `financial-planning-workflow`,
  `portfolio-management-systems`, `quantitative-valuation`, `bet-sizing`,
  `diversification`, `workflow-automation`. Left in place — `skills-lock.json` is managed
  by external tooling and should be pruned through that, not by deleting symlinks.
- Membership reconstruction holds the universe at 501–512 names across 2004+, which is
  the sanity check that the Wikipedia changes table has no large holes in that window.
  It is materially incomplete before 2004 — a second reason history starts there.
