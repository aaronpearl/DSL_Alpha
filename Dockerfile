# syntax=docker/dockerfile:1.7
#
# One image, two roles: the research CLI and (later) the read-only dashboard. They share
# a base so a campaign and the thing watching it cannot disagree about library versions —
# a dashboard reporting numbers computed by a different pandas is not a dashboard.
#
# Pinned by digest, not tag. `python:3.12-slim` moves, and a search whose results are
# supposed to be reproducible cannot rest on a moving base layer.
#
# This comment used to sit directly above `FROM python:3.12-slim` — it described a
# property the file did not have, which is worse than not claiming it, because a reader
# checking whether the base was pinned would have stopped here satisfied.
#
# To update: verify the new digest, replace it below, and rebuild. Resolve it with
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

# Dependencies first, so a code change does not reinstall numpy.
#
# `requirements-runtime.lock` is pip-compile output carrying a hash for every artefact.
# This step used to run `--require-hashes` against `requirements-runtime.txt`, which
# contains none, followed by `|| pip install -r requirements-runtime.txt` — so the check
# failed on every build and the fallback installed unverified packages. It had never
# verified anything and could not. The fallback is gone: a hash mismatch must fail the
# build, because a supply-chain substitution that merely logs is not a control.
#
# Regenerate with:
#   pip-compile --generate-hashes --strip-extras --allow-unsafe \
#       --output-file=requirements-runtime.lock requirements-runtime.txt
COPY requirements-runtime.lock ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --require-hashes -r requirements-runtime.lock

COPY . .

# Non-root, and the writable paths are volumes rather than image layers.
RUN useradd --system --create-home --uid 10001 dslalpha \
    && mkdir -p data/cache data/snapshots \
    && chown -R dslalpha:dslalpha /srv/dsl-alpha
USER dslalpha

# No default command. A container that starts a search on `docker run` will eventually
# start one nobody meant to start.
ENTRYPOINT ["python", "-m"]
CMD ["research", "--help"]
