#!/usr/bin/env bash
# Create the host paths Compose binds, and refuse to continue without the ones only you
# can supply.
#
# Docker creates a *directory* when a bind source is missing. For `logs/` that is
# harmless; for `secrets/postgres_password` and `ff_factors.parquet` it means the
# container starts and then fails on a file that is silently the wrong kind of thing.
# Failing here, before anything is billed, is the cheaper place to find out.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p logs secrets

if [ ! -f secrets/postgres_password ]; then
    # Generated rather than chosen: a password nobody typed is one nobody reuses, and it
    # never passes through a shell history.
    openssl rand -hex 24 > secrets/postgres_password
    chmod 600 secrets/postgres_password
    echo "created secrets/postgres_password"
fi

missing=0
for path in data/cache/panels data/cache/ff_factors.parquet data/reference; do
    if [ ! -e "$path" ]; then
        echo "missing input: $path" >&2
        missing=1
    fi
done

if [ "$missing" -ne 0 ]; then
    cat >&2 <<'MESSAGE'

These are immutable inputs; they are copied to the host, never built in the container:

  rsync -a data/cache/panels/            user@server:/srv/dsl-alpha/data/cache/panels/
  rsync -a data/cache/ff_factors.parquet user@server:/srv/dsl-alpha/data/cache/
  rsync -a data/reference/               user@server:/srv/dsl-alpha/data/reference/
MESSAGE
    exit 1
fi

echo "ready: logs/, secrets/postgres_password, and every bound input is present"
