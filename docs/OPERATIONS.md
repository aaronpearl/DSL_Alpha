# Operations

Everything runs on one machine: files, PostgreSQL and a command line.

## Before a long run

`python -m research doctor` returns 0 ready, 1 degraded, 2 unsafe. "Ready" is about the
machine and the inputs. It says nothing about whether a result is believable.

## Refresh the data

1. Not `python -m data.universe`: it rebuilds the membership table and loses the corrections made by
   hand, such as today's AT&T. Change the table by hand and read the diff before committing it.
2. `python -m data.ingest`. A name without prices is left out of a release without a word.
3. `python -m data.release` builds a new snapshot. It never changes an old one.
4. `python -m data.factors` downloads Ken French's daily factor files again.
5. `python -m data.publish` cuts the new release and the factors at 2021-12-31. Research reads
   only what this writes. A newer factor file needs a new release.
6. `python -m research doctor`

## Database

Migrations in `library/migrations/` are ordered and applied with `python -m library
migrate`. Never edit a migration that has been applied; add the next one.
Before migrating a library that matters, back it up and run `python -m library migrate --check`.
It only reads, and it says what would stop the migration.

The PostgreSQL tests empty their database. They must point at `dsl_alpha_test`.

## Back up, and prove it

Stop writers, then save the three things that belong together:

```bash
pg_dump --format=custom --file="$BACKUP/dsl_alpha.dump" dsl_alpha
tar -czf "$BACKUP/inputs.tgz" data/reference data/cache
tar -czf "$BACKUP/state.tgz" data/state
```

A backup counts once it has been restored into a new database and `doctor` passes there:

```bash
createdb dsl_alpha_restore
pg_restore --exit-on-error --no-owner --dbname=dsl_alpha_restore "$BACKUP/dsl_alpha.dump"
DSL_ALPHA_DSN=postgresql:///dsl_alpha_restore .venv/bin/python -m research doctor
```

## Interrupted runs

Rerun the same command with the same `--name`. If the checkpoint is refused as
incompatible, start under a new name. Never edit checkpoint metadata.

## Never

- Delete evidence rows, or run `library reset` on the working database.
- Overwrite a published snapshot.
- Commit `.env`, `data/cache/`, `data/state/` or factor files.
