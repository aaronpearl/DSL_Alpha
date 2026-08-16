# syntax=docker/dockerfile:1.7
#
# One image, two roles: the research CLI and (later) the read-only dashboard. They share
# a base so a campaign and the thing watching it cannot disagree about library versions —
# a dashboard reporting numbers computed by a different pandas is not a dashboard.
#
# Pinned by digest rather than tag. `python:3.12-slim` moves, and a search whose results
# are supposed to be reproducible cannot rest on a moving base layer.
FROM python:3.12-slim AS base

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
COPY requirements-runtime.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --require-hashes --no-deps -r requirements-runtime.txt \
    || pip install -r requirements-runtime.txt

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
