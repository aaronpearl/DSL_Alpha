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


def test_the_base_image_is_pinned_by_digest(dockerfile):
    """A moving tag under a comment claiming a digest is worse than no claim.

    The file read "Pinned by digest rather than tag" directly above
    `FROM python:3.12-slim`, so a reader checking whether the base was pinned would have
    stopped there satisfied. The base layer of a system whose results must be reproducible
    cannot float.
    """
    from_lines = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]
    assert from_lines
    for line in from_lines:
        assert "@sha256:" in line, f"unpinned base image: {line}"


def test_dependencies_install_from_a_hash_locked_file(dockerfile):
    """`--require-hashes` against a file with no hashes, then `||`, verifies nothing.

    The original step failed its hash check on every build and fell through to an
    unverified install. A supply-chain control that logs and continues is not a control,
    so the fallback must not exist.
    """
    assert "requirements-runtime.lock" in dockerfile
    assert "--require-hashes" in dockerfile

    install = [
        line
        for line in dockerfile.splitlines()
        if "pip install" in line and not line.lstrip().startswith("#")
    ]
    assert install, "no dependency install step"
    assert not any("||" in line for line in install), (
        "a fallback install defeats the hash check it follows"
    )


def test_the_locked_requirements_actually_carry_hashes():
    """The other half: the file the Dockerfile trusts must be worth trusting."""
    lock = ROOT / "requirements-runtime.lock"
    assert lock.exists(), "requirements-runtime.lock is missing"
    text = lock.read_text()
    assert text.count("--hash=sha256:") > 50, "lock file has too few hashes to be real"
    # Every pinned distribution must carry at least one hash, not just some of them.
    for line in text.splitlines():
        if "==" in line and not line.strip().startswith("#"):
            assert line.rstrip().endswith("\\"), f"pinned without hashes: {line.strip()}"


# --- prepare.sh must validate before it mutates -------------------------------

PREPARE = ROOT / "deploy" / "prepare.sh"


def _fake_tree(tmp_path, *, panels=True, manifest=True, factors=True, reference=True):
    """A minimal repository shaped like the real one, for subprocess tests."""
    import shutil

    (tmp_path / "deploy").mkdir(parents=True)
    shutil.copy(PREPARE, tmp_path / "deploy" / "prepare.sh")
    (tmp_path / "deploy" / "prepare.sh").chmod(0o755)
    if panels:
        snapshot = tmp_path / "data" / "cache" / "panels" / "2026-01-01"
        snapshot.mkdir(parents=True)
        if manifest:
            (snapshot / "manifest.json").write_text("{}")
    if factors:
        (tmp_path / "data" / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "data" / "cache" / "ff_factors.parquet").write_bytes(b"parquet")
    if reference:
        (tmp_path / "data" / "reference").mkdir(parents=True)
    return tmp_path


def _run_prepare(tree):
    import subprocess

    return subprocess.run(
        ["bash", str(tree / "deploy" / "prepare.sh")],
        capture_output=True,
        text=True,
        cwd=tree,
    )


def test_prepare_is_syntactically_valid():
    import subprocess

    assert subprocess.run(["bash", "-n", str(PREPARE)]).returncode == 0


def test_prepare_creates_what_compose_binds(tmp_path):
    tree = _fake_tree(tmp_path)
    result = _run_prepare(tree)

    assert result.returncode == 0, result.stderr
    assert (tree / "logs").is_dir()
    secret = tree / "secrets" / "postgres_password"
    assert secret.is_file() and secret.stat().st_size > 0
    # 0600: the window between creating a credential and correcting its mode is real.
    assert secret.stat().st_mode & 0o077 == 0, "the secret must not be group or world readable"


def test_prepare_is_idempotent_and_does_not_reroll_the_password(tmp_path):
    """A second run must not invalidate the password the database was initialised with."""
    tree = _fake_tree(tmp_path)
    assert _run_prepare(tree).returncode == 0
    first = (tree / "secrets" / "postgres_password").read_text()
    assert _run_prepare(tree).returncode == 0
    assert (tree / "secrets" / "postgres_password").read_text() == first


@pytest.mark.parametrize("absent", ["panels", "factors", "reference"])
def test_a_missing_input_fails_before_anything_is_created(tmp_path, absent):
    """The ordering matters: a script that generates a secret and *then* discovers the
    inputs are missing has left state on a machine whose point is being disposable."""
    tree = _fake_tree(tmp_path, **{absent: False})
    result = _run_prepare(tree)

    assert result.returncode != 0
    assert not (tree / "secrets").exists(), "validation must precede mutation"


def test_a_snapshot_without_a_manifest_is_refused(tmp_path):
    """The loader verifies against the manifest; without one it cannot be checked."""
    tree = _fake_tree(tmp_path, manifest=False)
    result = _run_prepare(tree)

    assert result.returncode != 0
    assert "manifest" in result.stderr


def test_an_empty_panels_directory_is_refused(tmp_path):
    """A directory satisfies a `-d` test and then fails at load, on the paid machine."""
    tree = _fake_tree(tmp_path, panels=False)
    (tree / "data" / "cache" / "panels").mkdir(parents=True)
    result = _run_prepare(tree)

    assert result.returncode != 0


def test_an_empty_existing_secret_is_refused_rather_than_used(tmp_path):
    """Docker creates an empty file or directory when a bind source is missing."""
    tree = _fake_tree(tmp_path)
    (tree / "secrets").mkdir()
    (tree / "secrets" / "postgres_password").write_text("")
    result = _run_prepare(tree)

    assert result.returncode != 0
    assert "empty" in result.stderr


def test_a_path_containing_spaces_is_handled(tmp_path):
    """Unquoted expansion is the classic shell defect; asserted rather than reviewed."""
    tree = _fake_tree(tmp_path / "a directory with spaces")
    assert _run_prepare(tree).returncode == 0


def test_the_benchmark_reports_cost_per_ten_thousand_candidates():
    """The figure that actually decides instance choice."""
    text = BENCHMARK.read_text()
    assert "$/10k" in text
    assert "efficiency knee" in text, "the script must say how to read its own output"


def test_the_benchmark_offers_both_measurement_modes():
    """One figure cannot answer both questions a sizing decision asks.

    `fixed` scores an identical corpus at every width, which is what a speedup number
    rests on; `capacity` scales with the pool to report candidates per hour. The earlier
    single mode claimed identical work while budgeting per worker, so wider rows scored
    nested corpora.
    """
    text = BENCHMARK.read_text()
    assert "MODE" in text
    assert "fixed" in text and "capacity" in text
    assert "SAME corpus hash" in text, "the script must say how to detect incomparable rows"


def test_the_benchmark_defaults_to_the_production_objective():
    """Raw IC is cheaper to compute than the factor residual the campaign runs."""
    text = BENCHMARK.read_text()
    assert "RAW_IC" in text
    assert "factor residual" in text
