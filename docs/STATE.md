# Current State
_Last updated: 2026-08-09_

## Done
- **All open design questions (Q1–Q9) are decided and recorded in `docs/BLUEPRINT.md`.**
  Price data is Tiingo; universe is point-in-time S&P 500 reconstructed from Wikipedia;
  VIX comes from CBOE; static type system and `where` adopted in Phase 1; timing is
  close *t* → enter close *t+1*; 5-day primary horizon; history starts 2004-01-01;
  `min_names_per_sector = 5`; `delay` included.
- **Phase 0 toolchain:** `.venv`, `requirements.txt` (pandas, lxml, requests, pytest).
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
- **354 historical tickers need a GICS sector**, filled into
  `data/reference/sectors_manual.csv`. 91 have an `edgar_sic_suggested` value in
  `sector_gaps.csv` that needs verifying rather than inventing; the remaining 263 are
  blank. Each row carries the company name and its index date range for context.
- **11 ticker renames need completing** in `data/reference/ticker_renames.csv`
  (FB→Meta, PCLN→Booking, KORS→Capri, DLPH, HRS, LUK, TSO, COG, JEC, JOYG, SATS).
  Until then both old and new tickers appear as simultaneous members.
- **September 2018 GICS restructure is not encoded.** The schema is time-varying
  (`valid_from`/`valid_to`) but all current rows span all history, so names moved into
  Communication Services sit in the wrong sector before 2018. Deliberately not
  auto-populated — reference data is not guessed at.

### Verify before Phase 2 (Tiingo)
- **Does Tiingo retain delisted tickers?** Not stated in public docs, and the
  point-in-time universe is worthless without it. Test against the live API using known
  delistings from `sp500_membership.csv`.
- **Tiingo tier/budget.** Free-tier quotas look too small for an 857-ticker universe.
  Confirm current limits with Tiingo directly.

## Next up
- Phase 1: DSL core — node representation, type system, evaluator, the operator set in
  BLUEPRINT, sector-neutral root contract, canonical serialization + hashing. Built
  against synthetic fixtures, so it is not blocked by any of the above.
- Then Phase 2 (Tiingo ingest), which *is* blocked on the delisted-coverage check.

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
