# Current State
_Last updated: 2026-08-09_

## Done
- **All open design questions (Q1–Q9) are decided and recorded in `docs/BLUEPRINT.md`.**
  Price data is Tiingo; universe is point-in-time S&P 500 reconstructed from Wikipedia;
  VIX comes from CBOE; static type system and `where` adopted in Phase 1; timing is
  close *t* → enter close *t+1*; 5-day primary horizon; history starts 2004-01-01;
  `min_names_per_sector = 5`; `delay` included.
- **Phase 0 toolchain:** `.venv`, `requirements.txt` (pandas, lxml, requests, pytest, ruff).
- **Phase 1a — DSL representation** (`dsl/`, 109 tests). **47 operators, 6 features.** Immutable data-only nodes
  (`Const`, `Feature`, `Op`) with no evaluation behaviour; a static type system checked
  at construction; declarative operator signatures; canonical text form with a parser
  that round-trips it; sha256 identity for dedup and as the alpha library key;
  `max_lookback` for warm-up trimming and `size` for the GA's complexity penalty.
  Ill-typed trees cannot be constructed — `cs_rank(vix)`, `sma(close, close)`,
  `add(gt(close, 0), close)` and `sma(close, 0)` all raise at build time, and
  `Feature("fwd_ret_5d")` is unresolvable because the feature namespace is a whitelist.
  Operator set follows Kakushadze, "101 Formulaic Alphas" (arXiv:1601.00991) plus the
  group-operator conventions of WorldQuant BRAIN and Qlib, filtered by three admission
  rules — causal only, non-redundant (no operator that is a short composition of
  others, since aliases would give one computation two hashes and defeat dedup), and
  meaningful in a sector-neutral cross-section. Validated by translating real Alpha101
  formulas (#1, #3, #4, #6, #12, #54, #101) into the DSL and parsing them.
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
  `adv{d}` is *not* a gap — it is `sma(mul(close, volume), d)`. Options: source vwap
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

## Needs a decision before BLUEPRINT is updated
- **BLUEPRINT's operator table lists 12 operators; the registry now has 47.** The table
  needs replacing with the full set, grouped by family. Not yet edited.
- **Naming is inconsistent.** BLUEPRINT's settled names (`sma`, `std`, `delay`,
  `returns`) sit alongside the new `ts_*` / `cs_*` prefixed ones. Normalising to
  `ts_mean`, `ts_std`, `ts_delay`, `ts_returns` would make the axis an operator works on
  obvious at a glance — worth doing before the GA generates millions of expressions, and
  cheap now, expensive later. Left alone because those four names are settled decisions.
- **Boolean types were split into `BOOL_PANEL` and `BOOL_MARKET`.** BLUEPRINT lists a
  single `BoolPanel`. With one boolean type, either `vix > 20` is inexpressible — which
  kills VIX-conditioned regime alphas, the main reason `where` exists — or `where`
  cannot tell what shape it produces when both branches are scalars. The split costs one
  enum member. **Not yet written into BLUEPRINT; awaiting sign-off.**
- **`SectorNeutralPanel` is deferred to Phase 1b.** BLUEPRINT gives the root type as
  `SectorNeutralPanel`, distinct from `Panel`. Sector-neutrality is produced by the
  evaluator's terminal normalisation step, so in 1a there is nothing to construct it;
  adding the type now would mean a type no expression can have. An alpha root is
  currently just `PANEL`.

## Next up
- Phase 1b: the evaluator — operator semantics against panels, the sector-neutral root
  contract, and the causality property test (perturbing data after *t* must not change
  the output at *t*).
- Phase 2: Tiingo ingest and local storage. Design agreed: per-ticker parquet raw store
  under `data/cache/tiingo/`, plus built wide panels with an as-of stamp. Full universe
  is only ~0.2 GB in parquet and ~10 minutes to download. The substance is the zombie
  filter and the symbol map, not the download loop.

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
