# Current State

_Last updated: 2026-08-15_

DSL_Alpha is a local Python 3.12 quantitative-research platform. It has a typed DSL,
point-in-time market-data assembly, genetic search, statistical validation, ensemble,
portfolio backtesting, PostgreSQL evidence library, and CLI orchestration. There is no
frontend, HTTP API, multi-user authentication layer, or hosted deployment.

## Verified architecture

The package flow is `data/dsl/backtesting -> search/validation/ensemble -> library ->
research`. PostgreSQL, Tiingo, the point-in-time S&P 500 universe, sector-neutral root
contract, three-way temporal split, and existing CLI workflow remain architectural
commitments. See `BLUEPRINT.md` and `CONFORMANCE.md` for the governing contracts.

## 2026-08-15 correctness and reliability remediation

- Purging now derives from the configured label horizon in search workers, validation,
  orchestration, and strategy PBO/CPCV boundaries.
- Snapshots stage atomically, refuse overwrite, carry a versioned manifest with content
  hashes and provenance, and verify every file at load.
- PostgreSQL has ordered migrations, exact schema checks, scoring/code/data provenance,
  segment-scoped verdicts, explicit failed/running/completed runs, and an atomic one-use
  holdout ledger. Historical evaluation rows seed compromised holdouts.
- Candidate selection ranks globally before `LIMIT`, and orientation comes from the same
  winning run.
- Search checkpoints now include complete fitness cache, population, hall of fame, RNG
  state, within-cycle generation progress, snapshot/configuration identity, and fitness
  version. Interrupted/resumed execution has a seeded-equivalence regression test.
- Factor-orthogonal scoring fails closed without factors. Raw IC and non-persistent modes
  require explicit CLI flags.
- PBO/CPCV purges and embargoes around every test block. Symbol-history collisions fail
  panel construction. Delisting returns are never assumed silently; an explicit series
  requires named provenance and is reported separately.
- External symbols and checkpoint names are path-bounded, Tiingo response size/schema is
  validated, DSN credentials are redacted, and raw vendor writes are atomic.
- Runtime/optional/development dependencies and CI lanes are separated. GitHub actions
  and the PostgreSQL image are immutable revisions. PostgreSQL skips fail in its required
  lane; vulnerability, static-security, and secret scans are tracked.
- `python -m research doctor` provides read-only ready/degraded/unsafe preflight checks.
  Migration, least-privilege, backup, recovery, and rollback procedures are documented in
  `OPERATIONS.md`.

## Current verification status

- Baseline before remediation: 779 passed, 19 PostgreSQL skips; Ruff, formatting,
  byte-compilation, and `pip check` passed.
- The complete hermetic lane passes 817 tests (29 PostgreSQL/slow tests deselected) in
  465 seconds. Combined line coverage is 77%; combined branch coverage is approximately
  86%. The CI line ratchet is 77%, while 90% remains the explicit target.
- Strict mypy passes all 70 production source files without blanket module exclusions.
- Targeted package suites pass: DSL 275, data 172, search 96, validation 67, ensemble
  32, backtesting 36, research orchestration 44, and pure library tests 10.
- The slow reference-alpha lane passes its three selected tests. A deterministic quick
  benchmark now records operator evaluation, candidate scoring, validation resampling,
  and backtesting time, peak memory, and numerical checksums.
- `pip-audit` reports no known vulnerabilities in `requirements-runtime.txt`.
- The PostgreSQL lane still requires a reachable `dsl_alpha_test` service locally; CI now
  supplies it and treats unavailability as failure.
- A fresh immutable `2026-08-15` panel was released after 50 independent Yahoo price
  checks. The release explicitly excludes vendor-reported cash actions and quarantines
  only the dated, cross-source-inconsistent legacy DD history. A one-cycle seeded search
  smoke run completed on it with factor-residual scoring. PostgreSQL unavailability
  prevents a local persisted search -> validation -> ensemble -> backtest evidence run.
- Validation monotonicity is now stored on verdicts and reported from the exact latest
  validation row. Historical verdicts correctly remain unavailable until revalidated.

## Remaining measured work

1. Raise the measured 77% combined hermetic coverage ratchet to the target 90% line/85%
   branch policy with invariant tests, not low-value line execution.
2. Complete independent equation/reference verification for every quantitative primitive
   and persist calibration/cross-source data-quality reports.
3. Complete sector verification and add a governed VIX3M source on a future immutable
   snapshot; the current snapshot cannot be overwritten to retrofit it.
4. Establish reviewed full-size benchmark baselines, including real-panel load and
   ensemble fitting, and enforce the documented 10% regression policy.
5. Run the required PostgreSQL lane and a persisted end-to-end evidence run against a
   newly governed reserve. The historically exposed holdout cannot support a final claim.
