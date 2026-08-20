# syntax=docker/dockerfile:1.7
#
# Two images from one base, so a campaign and the thing watching it cannot disagree about
# library versions — a dashboard reporting numbers computed by a different pandas is not a
# dashboard. They are separate *targets* rather than one image because their blast radii
# differ: research holds the write credential and the vendor token, the dashboard holds a
# read-only DSN and neither of the others. One image would give the dashboard both.
#
# Pinned by digest, not tag. `python:3.12-slim` moves, and a search whose results are
# supposed to be reproducible cannot rest on a moving base layer. This comment used to sit
# above a bare tag — it described a property the file did not have, which is worse than
# claiming nothing, because a reader checking whether the base was pinned would have
# stopped here satisfied.
#
# To update: verify the new digest, replace it below, and rebuild.
#   docker manifest inspect python:3.12-slim --verbose | grep -m1 digest
FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # One BLAS thread per process. With 28 workers each spawning its own pool the box
    # thrashes on context switches and throughput falls below the single-worker rate.
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    # Reproducibility: hash randomisation changes dict and set iteration order, which
    # changes tie-breaks in selection.
    PYTHONHASHSEED=0

WORKDIR /srv/dsl-alpha

# Non-root from the start. Created in the base so both targets share the UID that owns the
# mounted checkpoint and log volumes.
RUN useradd --system --create-home --uid 10001 dslalpha


# --- research ---------------------------------------------------------------------
FROM base AS research

# Dependencies first, so a code change does not reinstall numpy.
#
# `requirements-runtime.lock` is pip-compile output carrying a hash for every artefact.
# This step used to run `--require-hashes` against `requirements-runtime.txt`, which
# contains none, followed by `|| pip install -r requirements-runtime.txt` — so the check
# failed on every build and the fallback installed unverified packages. It had never
# verified anything and could not. There is no fallback now: a hash mismatch must fail the
# build, because a supply-chain substitution that merely logs is not a control.
#
# Regenerate with:
#   pip-compile --generate-hashes --strip-extras --allow-unsafe \
#       --output-file=requirements-runtime.lock requirements-runtime.txt
COPY requirements-runtime.lock ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --require-hashes -r requirements-runtime.lock

# Explicit copies, never `COPY . .`.
#
# The build context is the whole directory recursively, so `COPY . .` shipped a 615 MB
# virtualenv, 476 MB of vendor market data, `.git`, and a real `secrets/postgres_password`
# into the image — where a secret stays readable in `docker history` and in the exported
# layers even if a later step deletes it. `.dockerignore` is the primary defence; naming
# each package is the second, so a new top-level directory cannot be swept in by accident.
COPY pyproject.toml ./
COPY dsl/ dsl/
COPY data/ data/
COPY backtesting/ backtesting/
COPY search/ search/
COPY validation/ validation/
COPY ensemble/ ensemble/
COPY library/ library/
COPY research/ research/
COPY deploy/ deploy/
COPY benchmarks/ benchmarks/

# Writable runtime state lives on mounted volumes, not in image layers. Created here so
# ownership is correct before the volumes are attached.
RUN mkdir -p data/cache data/state logs && chown -R dslalpha:dslalpha /srv/dsl-alpha
USER dslalpha

# No default command. A container that starts a search on `docker run` will eventually
# start one nobody meant to start.
ENTRYPOINT ["python", "-m"]
CMD ["research", "--help"]


# --- dashboard --------------------------------------------------------------------
FROM base AS dashboard

# The dashboard needs the analytic packages to deserialise what it reads, plus its own web
# dependencies — which research deliberately does not carry. FastAPI in the research image
# would be attack surface on the process holding the write credential.
COPY requirements-runtime.lock requirements-dashboard.lock ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --require-hashes -r requirements-runtime.lock \
    && pip install --require-hashes -r requirements-dashboard.lock

COPY pyproject.toml ./
COPY dsl/ dsl/
COPY data/ data/
COPY backtesting/ backtesting/
COPY search/ search/
COPY validation/ validation/
COPY ensemble/ ensemble/
COPY library/ library/
COPY research/ research/
# Templates are package data and must be copied with the package, not assumed present.
COPY dashboard/ dashboard/

RUN chown -R dslalpha:dslalpha /srv/dsl-alpha
USER dslalpha

# Bound to loopback. Reaching it goes through an SSH tunnel or a private network; a
# dashboard listening on 0.0.0.0 is a public read interface to an unpublished research
# result.
EXPOSE 8000
ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["dashboard.app:app", "--host", "127.0.0.1", "--port", "8000"]
