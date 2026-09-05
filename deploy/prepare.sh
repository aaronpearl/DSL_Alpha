#!/usr/bin/env bash
# Create the host paths Compose binds, and refuse to continue without the ones only you
# can supply.
#
# Docker creates a *directory* when a bind source is missing. For `logs/` that is harmless;
# for `secrets/postgres_password` and `ff_factors.parquet` it means the container starts
# and then fails on a file that is silently the wrong kind of thing. Failing here, before
# anything is billed, is the cheaper place to find out.
#
# Validation happens before any mutation, including the local secret: a script that
# generates a credential and then discovers the inputs are missing has left state behind
# on a machine whose whole point is being disposable.
set -euo pipefail

# Secrets are created 0600 and directories 0700 from the outset rather than being chmod-ed
# afterwards — the window between creation and correction is a real window.
umask 077

cd "$(dirname "$0")/.."
root="$(pwd -P)"

fail() { echo "prepare: $*" >&2; exit 1; }

# --- validate before mutating -------------------------------------------------

missing=0
for path in data/cache/panels data/reference; do
    if [ ! -d "$path" ]; then
        echo "missing input directory: $path" >&2
        missing=1
        continue
    fi
    # Resolve symlinks and require the target to stay inside the repository. A bind source
    # that points outside it would mount host paths this project does not own.
    resolved="$(cd "$path" && pwd -P)"
    case "$resolved" in
        "$root"/*) ;;
        *) fail "$path resolves outside the repository to $resolved" ;;
    esac
done

if [ ! -f data/cache/ff_factors.parquet ]; then
    echo "missing input file: data/cache/ff_factors.parquet" >&2
    missing=1
fi

if [ "$missing" -ne 0 ]; then
    cat >&2 <<'MESSAGE'

These are immutable inputs; they are copied to the host, never built in the container:

  rsync -a data/cache/panels/            server:/srv/dsl-alpha/data/cache/panels/
  rsync -a data/cache/ff_factors.parquet server:/srv/dsl-alpha/data/cache/
  rsync -a data/reference/               server:/srv/dsl-alpha/data/reference/
MESSAGE
    exit 1
fi

# A snapshot directory with no snapshot in it satisfies the check above and fails at load.
if [ -z "$(find data/cache/panels -mindepth 1 -maxdepth 1 -type d -print -quit)" ]; then
    fail "data/cache/panels contains no snapshot directory"
fi

# The snapshot that will actually be loaded must carry the manifest its loader verifies
# against. Only the newest is checked, because `latest_snapshot` sorts and takes the last —
# and older directories are deliberately still readable so existing research can migrate,
# so demanding a manifest from every one of them would reject a valid tree.
latest="$(find data/cache/panels -mindepth 1 -maxdepth 1 -type d | sort | tail -1)"
[ -f "$latest/manifest.json" ] || fail "$latest has no manifest.json; it cannot be verified at load"

# The container reads these as UID 10001, not as you. `tempfile.mkdtemp` used to leave
# snapshot directories at 0700, and `rsync -a` faithfully carries that to the host — so the
# first command on a rented box died with `PermissionError: .../manifest.json` while the
# directory listing looked perfectly normal to root. macOS bind mounts hide this entirely,
# which is why it survived every local test.
#
# Both read and traverse are needed to open a file inside a directory, which is what
# `-perm -o+rx` tests.
if [ -z "$(find "$latest" -maxdepth 0 -perm -o+rx)" ]; then
    fail "$latest is not readable and traversable by other users; the container runs as
       UID 10001. Fix with: chmod -R a+rX data/cache data/reference"
fi

# Free space, because a campaign that fills the disk mid-generation corrupts the very
# checkpoint that would have let it resume.
available_kb="$(df -Pk . | awk 'NR == 2 {print $4}')"
if [ "${available_kb:-0}" -lt 10485760 ]; then
    fail "less than 10 GiB free on $(pwd -P); checkpoints and the library need room"
fi

# --- only now, create ---------------------------------------------------------

mkdir -p logs secrets data/state

# Every secret `compose.yaml` declares, not just the obvious one.
#
# This created `postgres_password` alone while Compose declared two, so on a fresh host the
# research service died on `invalid mount config for type "bind": bind source path does not
# exist: secrets/dashboard_password` — and the benchmark, which composes from the same
# service, would have died identically. It passed everywhere it was tried because the
# development machine already had the second file from an earlier session: the one place it
# could fail was the rented box, at the first command that mattered.
#
# `tests/test_deployment.py` checks this list against `compose.yaml`, so adding a third
# secret there without adding it here fails the suite rather than the server.
SECRETS="postgres_password dashboard_password"

# The UID the image runs as (`Dockerfile`: useradd --uid 10001 dslalpha). Compose bind-mounts
# these files into /run/secrets/ with their host ownership intact, so a 0600 root-owned
# secret is unreadable by the process that needs it — `doctor` reported exactly that on a
# rented box: `cannot read DSL_ALPHA_PASSWORD_FILE ... Permission denied`, while the same
# stack was healthy on macOS, where bind mounts translate ownership and hide it.
#
# Changing the owner rather than widening the mode: the credential stays readable by one
# account instead of by everyone on the host. `tests/test_deployment.py` checks this constant
# against the Dockerfile so the two cannot drift apart.
CONTAINER_UID=10001

for name in $SECRETS; do
    path="secrets/$name"
    if [ ! -f "$path" ]; then
        # Generated rather than chosen: a password nobody typed is one nobody reuses, and it
        # never passes through a shell history.
        command -v openssl >/dev/null 2>&1 || fail "openssl is required to generate $name"
        openssl rand -hex 24 > "$path"
        chmod 600 "$path"
        echo "created $path"
    fi
    # Every run, not only on creation: a secret copied in by hand or restored from a backup
    # has whatever ownership it arrived with.
    if [ "$(id -u)" = 0 ]; then
        # Only as root. Local development runs as an ordinary user on macOS, where chown to
        # another UID fails and the bind-mount layer makes it unnecessary.
        chown "$CONTAINER_UID:$CONTAINER_UID" "$path"
    fi
    if [ ! -s "$path" ]; then
        fail "$path exists but is empty; delete it and rerun"
    fi
done

echo "ready: logs/, data/state/, ${SECRETS// /, }, and every bound input is present"
