# Operations and Recovery

DSL_Alpha is a single-user local research system. There is no hosted service, HTTP API,
frontend, or application authentication layer. Its production boundaries are the local
filesystem, PostgreSQL, Tiingo and reference-data downloads, and the CLI user.

## Preflight and normal execution

Run `.venv/bin/python -m research doctor` before a long search. `ready` exits 0,
`degraded` exits 1, and `unsafe` exits 2. The check is read-only and verifies the latest
snapshot manifest, factor columns/date overlap, exact schema version, database read
permission, and available memory. `--no-database` is only for an explicit non-persistent
diagnostic run and reports degraded.

Application runs fail if PostgreSQL is unavailable, factors are unavailable in the
default factor-orthogonal mode, a snapshot hash differs, or the schema is stale. Use
`--raw-ic` or `--no-library` only when the changed semantics are intentional; both are
persisted in run configuration when persistence is active.

## Schema migrations and least privilege

Migrations in `library/migrations/` are ordered and recorded in `schema_migration`.
Apply them using a database-owner connection:

```bash
DSL_ALPHA_DSN=postgresql:///dsl_alpha .venv/bin/python -m library migrate
```

The search role does not need DDL. `library/least_privilege.sql` is a starting policy:
the application role can connect, use the schema, read/write rows, and use sequences,
but cannot migrate, drop, truncate, or create objects. Review the role name and database
before applying it. Keep the owner DSN separate from the normal `DSL_ALPHA_DSN`.

## Backup and restore

Back up all three sources of reproducibility together:

```bash
pg_dump --format=custom --file=dsl_alpha.dump dsl_alpha
tar -czf dsl_alpha-data.tgz data/reference data/cache/panels data/cache/tiingo
tar -czf dsl_alpha-checkpoints.tgz data/state/research
```

Restore into a new database first, migrate it, and run the doctor before redirecting a
research run:

```bash
createdb dsl_alpha_restore
pg_restore --dbname=dsl_alpha_restore --clean --if-exists dsl_alpha.dump
DSL_ALPHA_DSN=postgresql:///dsl_alpha_restore .venv/bin/python -m library migrate
DSL_ALPHA_DSN=postgresql:///dsl_alpha_restore .venv/bin/python -m research doctor
```

Never restore the working database into `dsl_alpha_test`; the PostgreSQL test lane
truncates its target repeatedly.

## Snapshot, checkpoint, and data refresh recovery

Snapshots are immutable directories published only after all parquet files and the
manifest are fsynced. A same-name build is refused. If publication fails, remove only the
hidden staging directory after confirming no build is active; do not edit a published
snapshot. Build a new as-of snapshot after refreshing raw data.

Checkpoints use atomic file replacement and are compatible only with the exact snapshot,
configuration, and fitness version that created them. A compatibility error means start
under a new `--name`; do not edit metadata to force a resume. To abandon a checkpoint,
move its matching `<name>_*.json` files to a recovery directory. `library reset` is a
separate destructive workflow and asks for confirmation.

Refresh order is reference membership/sectors, raw Tiingo data, independent Yahoo
cross-source validation,
then a new snapshot. Resolve identity collisions and release-blocking data-quality
findings before publishing. Existing snapshots remain unchanged and are the rollback.

## Holdout governance and rollback

`holdout_access` is a one-row-per-snapshot ledger claimed transactionally before holdout
evaluation. Existing recorded holdout evaluations migrate as `legacy_compromised`.
Never delete a ledger row to obtain another look. A historically exposed reserve cannot
support a final claim; establish a new date reserve and snapshot after remediation.

Code rollback does not imply schema rollback. Prefer forward corrective migrations.
Before any exceptional database rollback, take a fresh `pg_dump`, stop research runs,
restore into a new database, and validate with the doctor and PostgreSQL test lane.
