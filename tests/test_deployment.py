"""W14 — the deployment kit, checked as configuration rather than trusted as text.

A Dockerfile nobody validates is a Dockerfile that breaks on the machine you rented for
an hour. These are cheap structural assertions about the properties that actually matter
for reproducibility and for not corrupting a run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE = ROOT / "compose.yaml"
BENCHMARK = ROOT / "deploy" / "benchmark.sh"


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return DOCKERFILE.read_text()


@pytest.fixture(scope="module")
def compose() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(COMPOSE.read_text())


def test_the_kit_exists():
    for path in (DOCKERFILE, COMPOSE, BENCHMARK):
        assert path.exists(), path


@pytest.mark.parametrize(
    "variable",
    ["OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", "PYTHONHASHSEED=0"],
)
def test_determinism_and_thread_pinning(dockerfile, variable):
    """One BLAS thread per process, or 28 workers each spawn a pool and throughput falls
    below the single-worker rate. PYTHONHASHSEED because dict order changes tie-breaks."""
    assert variable in dockerfile


def test_the_container_does_not_run_as_root(dockerfile):
    assert "USER dslalpha" in dockerfile


def test_no_default_command_starts_a_search(dockerfile):
    """A container that starts a campaign on `docker run` eventually starts one nobody
    meant to start."""
    assert 'CMD ["research", "--help"]' in dockerfile


def test_postgres_is_not_published(compose):
    """The database must be reachable on the Compose network and nowhere else."""
    assert "ports" not in compose["services"]["postgres"], "PostgreSQL must not be published"


def test_the_password_is_a_secret_not_an_environment_string(compose):
    postgres = compose["services"]["postgres"]
    assert "POSTGRES_PASSWORD" not in postgres.get("environment", {})
    assert "POSTGRES_PASSWORD_FILE" in postgres["environment"]
    assert "postgres_password" in postgres["secrets"]


def test_the_research_service_gets_time_to_checkpoint(compose):
    """SIGTERM must reach the process and the atomic checkpoint must complete, or a
    stopped campaign cannot be resumed."""
    research = compose["services"]["research"]
    assert research["stop_grace_period"] == "120s"
    assert research["init"] is True


def test_the_container_mounts_the_paths_the_code_actually_reads(compose):
    """The mount target must be what `data/paths.py` resolves to, not a repeated string.

    This test used to assert `data/snapshots` was mounted read-only. It passed for months
    while the container could not find a snapshot at all, because **no code reads that
    path** — `PANEL_DIR` is `data/cache/panels`, and the named `cache:` volume masked the
    real location with an empty directory. A deployment test that hardcodes the path it
    checks cannot notice the code moving away from it, so the expectation is derived here
    rather than written down.
    """
    from data.factors import FACTOR_CACHE
    from data.paths import PANEL_DIR

    mounts = compose["services"]["research"]["volumes"]
    targets = {m.split(":")[1]: m for m in mounts if m.count(":") >= 1 and "/" in m.split(":")[1]}

    for path in (PANEL_DIR, FACTOR_CACHE):
        relative = path.relative_to(ROOT)
        expected = f"/srv/dsl-alpha/{relative}"
        assert expected in targets, (
            f"{relative} is where the code looks and nothing mounts it there; "
            f"mounted targets are {sorted(targets)}"
        )
        assert targets[expected].endswith(":ro"), f"{relative} must be read-only"


def test_reference_data_is_mounted_read_only(compose):
    """An immutable input that a container can rewrite is not immutable."""
    mounts = compose["services"]["research"]["volumes"]
    matching = [m for m in mounts if "data/reference" in m]
    assert matching
    assert all(m.endswith(":ro") for m in matching)


def test_writable_state_has_somewhere_to_go(compose):
    """Checkpoints and the fitness cache must land on a writable volume.

    The read-only binds are nested inside it, so this is the mount that makes an
    interrupted campaign resumable rather than lost.
    """
    mounts = compose["services"]["research"]["volumes"]
    cache = [m for m in mounts if m.startswith("cache:")]
    assert cache, "the writable cache volume is missing"
    assert not cache[0].endswith(":ro")


def test_research_is_behind_a_profile(compose):
    """`docker compose up` should bring up the database, not launch a campaign."""
    assert "research" in compose["services"]["research"]["profiles"]


def test_the_benchmark_reports_cost_per_ten_thousand_candidates():
    """The figure that actually decides instance choice."""
    text = BENCHMARK.read_text()
    assert "10k cand" in text or "10000" in text
    assert "efficiency knee" in text, "the script must say how to read its own output"
