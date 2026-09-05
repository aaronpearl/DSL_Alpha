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
    path** — `PANEL_DIR` is `data/cache/panels`. A deployment test that hardcodes the path
    it checks cannot notice the code moving away from it, so the expectation is derived
    here rather than written down.
    """
    from data.factors import FACTOR_CACHE
    from data.paths import PANEL_DIR

    mounts = compose["services"]["research"]["volumes"]
    read_only = {
        m["target"]: m
        for m in mounts
        if isinstance(m, dict) and m.get("type") == "bind" and m.get("read_only")
    }
    for path in (PANEL_DIR, FACTOR_CACHE):
        relative = path.relative_to(ROOT)
        # Covered either directly or by a read-only ancestor.
        assert any(f"/srv/dsl-alpha/{relative}".startswith(target) for target in read_only), (
            f"{relative} is where the code looks and no read-only mount covers it"
        )


def test_reference_data_is_mounted_read_only(compose):
    """An immutable input that a container can rewrite is not immutable."""
    mounts = compose["services"]["research"]["volumes"]
    matching = [
        m for m in mounts if isinstance(m, dict) and "data/reference" in str(m.get("source", ""))
    ]
    assert matching
    assert all(m.get("read_only") for m in matching)


def test_writable_state_has_somewhere_to_go_that_inputs_do_not_nest_inside(compose):
    """Checkpoints must land on a writable volume with nothing mounted within it.

    Proven the hard way: with the read-only inputs bound *inside* the writable volume,
    Docker created those nested mount points as root, leaving the volume root-owned — so
    the non-root process could not write a single checkpoint. A campaign would have run
    for hours and saved nothing, discovered only when it needed to resume.
    """
    from data.paths import CHECKPOINT_DIR

    mounts = compose["services"]["research"]["volumes"]
    writable = [
        m
        for m in mounts
        if isinstance(m, dict) and m.get("type") == "volume" and not m.get("read_only")
    ]
    assert writable, "no writable volume for run state"

    targets = [m["target"] for m in writable]
    checkpoints = f"/srv/dsl-alpha/{CHECKPOINT_DIR.relative_to(ROOT)}"
    covering = [t for t in targets if checkpoints.startswith(t)]
    assert covering, f"nothing writable covers {checkpoints}; targets are {targets}"

    # And no other mount may sit inside the writable one.
    for mount in mounts:
        if not isinstance(mount, dict) or mount["target"] in covering:
            continue
        for parent in covering:
            assert not mount["target"].startswith(parent + "/"), (
                f"{mount['target']} nests inside writable {parent}; Docker will create it "
                "as root and the non-root process loses write access to the volume"
            )


def test_every_bind_refuses_to_create_a_missing_host_path(compose):
    """Short syntax silently creates a missing directory, turning a forgotten rsync into
    an empty read-only mount and a confusing failure much later."""
    for service in ("research", "dashboard"):
        for mount in compose["services"][service]["volumes"]:
            if isinstance(mount, dict) and mount.get("type") == "bind":
                assert mount.get("bind", {}).get("create_host_path") is False, (
                    f"{service}: {mount['target']} may create its own host path"
                )


def test_research_is_behind_a_profile(compose):
    """`docker compose up` should bring up the database, not launch a campaign."""
    assert "research" in compose["services"]["research"]["profiles"]


# --- the build context must not be able to carry a secret ---------------------

DOCKERIGNORE = ROOT / ".dockerignore"


def _context_excludes(pattern_source: str) -> set[str]:
    return {
        line.strip().lstrip("!")
        for line in pattern_source.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def test_a_dockerignore_exists_and_denies_by_default():
    """Docker sends the whole directory, recursively, to the builder.

    Measured before this file existed: a 1.1 GB context containing a real 49-byte
    `secrets/postgres_password`, a 615 MB virtualenv, 476 MB of vendor market data and
    `.git`. With `COPY . .` all of it entered image layers — and a secret in a layer stays
    readable in `docker history` and in the exported layers even if a later step deletes
    the file.
    """
    assert DOCKERIGNORE.exists(), ".dockerignore is the only thing between a build and a secret"
    lines = [
        line.strip()
        for line in DOCKERIGNORE.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines[0] == "*", "the first rule must exclude everything; allowlists fail closed"


@pytest.mark.parametrize(
    "path",
    [
        "secrets/postgres_password",
        ".venv/bin/python",
        "data/cache/panels/2026-08-15/close.parquet",
        ".git/config",
        "data/cache/ff_factors.parquet",
    ],
)
def test_sensitive_paths_are_excluded_from_the_build_context(path):
    """Each of these was in the 1.1 GB context that `COPY . .` would have shipped."""
    import fnmatch

    patterns = _context_excludes(DOCKERIGNORE.read_text())
    admitted = {p for p in patterns if not p.startswith("*")}

    # Nothing re-admits a parent of these paths without a narrower rule putting it back.
    parents = {path.split("/")[0], path.split("/")[0] + "/"}
    reachable = parents & admitted
    if not reachable:
        return  # excluded by the leading `*` and never re-admitted

    text = DOCKERIGNORE.read_text()
    assert any(
        fnmatch.fnmatch(path, pattern.rstrip("/") + "/*") or pattern.rstrip("/") in path
        for pattern in patterns
        if not pattern.startswith("!")
    ), f"{path} is re-admitted by {reachable} and never excluded again:\n{text}"


def test_the_dockerfile_never_copies_the_whole_context(dockerfile):
    """`COPY . .` makes `.dockerignore` the only defence. Two defences are better.

    Naming each package also means a new top-level directory cannot be swept into the
    image by accident — it has to be added deliberately.
    """
    copies = [
        line.strip()
        for line in dockerfile.splitlines()
        if line.strip().startswith("COPY") and not line.lstrip().startswith("#")
    ]
    assert copies, "no COPY instructions found"
    for line in copies:
        assert not line.startswith("COPY . "), f"whole-context copy: {line}"


def test_every_production_package_reaches_the_research_image(dockerfile):
    """An explicit copy list is only safe if it is complete; a missing package is an
    ImportError on the paid machine rather than at build time."""
    research = dockerfile.split("AS research")[1].split("AS dashboard")[0]
    for package in ("dsl", "data", "backtesting", "search", "validation", "ensemble", "library"):
        assert f"COPY {package}/" in research, f"{package} is missing from the research image"


def test_research_and_dashboard_are_separate_images(dockerfile):
    """Their blast radii differ: research holds the write credential and vendor token.

    FastAPI inside the research image would be attack surface on the process that can
    write to the evidence library.
    """
    assert "AS research" in dockerfile and "AS dashboard" in dockerfile
    research = dockerfile.split("AS research")[1].split("AS dashboard")[0]
    assert "requirements-dashboard.lock" not in research, (
        "research must not carry the dashboard's web dependencies"
    )


def test_the_dashboard_image_carries_its_templates(dockerfile):
    """The template is package data; assuming it is present fails only at request time."""
    dashboard = dockerfile.split("AS dashboard")[1]
    assert "COPY dashboard/" in dashboard


def test_the_dashboard_binds_to_loopback(dockerfile):
    """A dashboard on every interface is a public read interface to an unpublished result.

    Comments are stripped before checking: the Dockerfile explains *why* it avoids the
    wildcard address, and an unstripped scan finds that explanation and fails.
    """
    dashboard = dockerfile.split("AS dashboard")[1]
    instructions = "\n".join(
        line for line in dashboard.splitlines() if not line.lstrip().startswith("#")
    )
    assert "127.0.0.1" in instructions
    assert "0.0.0.0" not in instructions  # noqa: S104 - asserting its absence


def test_the_base_image_is_pinned_by_digest(dockerfile):
    """A moving tag under a comment claiming a digest is worse than no claim.

    The file read "Pinned by digest rather than tag" directly above
    `FROM python:3.12-slim`, so a reader checking whether the base was pinned would have
    stopped there satisfied. The base layer of a system whose results must be reproducible
    cannot float.
    """
    # Only images pulled from a registry can float. `FROM base AS research` refers to a
    # stage built in this file, which inherits whatever the external base was pinned to.
    stages = {
        line.split(" AS ")[-1].strip()
        for line in dockerfile.splitlines()
        if line.startswith("FROM ") and " AS " in line
    }
    external = [
        line
        for line in dockerfile.splitlines()
        if line.startswith("FROM ") and line.split()[1] not in stages
    ]
    assert external, "no external base image found"
    for line in external:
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


@pytest.mark.parametrize(
    "variable",
    ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"],
)
def test_the_benchmark_pins_its_own_blas_threads(variable):
    """The measurement tool must not depend on an environment somebody else set.

    The `Dockerfile` pins these and the test above asserts it, but the runbook documented
    this script running on the *host*, where nothing does. A pip-installed numpy on Linux
    links OpenBLAS, which defaults to one thread per core, so 32 worker processes on a
    64-core box ask for 2,048 threads — and the runbook's own text says bare metal without
    these exports is "slower than a laptop". The cost model would have been measured in the
    one configuration this project calls untrustworthy.
    """
    assert f"export {variable}=1" in BENCHMARK.read_text()


# --- the benchmark must be runnable where the campaign runs -------------------


def test_the_benchmark_service_runs_the_script_in_the_research_image(compose):
    """`docker compose run research ./deploy/benchmark.sh` could never have worked.

    The image ends `ENTRYPOINT ["python", "-m"]`, so a script path is read as a module
    name. Overriding the entrypoint is what makes the sweep reachable at all — and running
    it in the campaign's own image is what makes its numbers describe the campaign.
    """
    benchmark = compose["services"]["benchmark"]

    assert benchmark["entrypoint"] == ["./deploy/benchmark.sh"]
    assert benchmark["build"]["target"] == "research", "must measure the campaign's image"


def test_the_benchmark_is_not_in_the_research_profile(compose):
    """The mistake `campaign` already made once, via `extends` merging list fields."""
    assert compose["services"]["benchmark"]["profiles"] == ["benchmark"]


def test_the_benchmark_does_not_wait_for_a_database_it_never_opens(compose):
    """It reads panels and writes nothing.

    Inherited from a shared definition, `depends_on` would let a PostgreSQL that failed to
    start block a measurement with no use for it. This is why the shared block is an `x-`
    field rather than an anchor on `research`: anchoring a real service means every field
    that service needs is inherited by everything composed from it.
    """
    assert "depends_on" not in compose["services"]["benchmark"]


@pytest.mark.parametrize("service", ["research", "campaign"])
def test_the_services_that_use_the_library_still_wait_for_it(compose, service):
    """The other half of that split, and the half a refactor silently drops.

    Moving the shared definition out of `research` did drop `campaign`'s dependency, and
    the source file looked correct either way — it was caught by diffing the rendered
    Compose config against the previous one.
    """
    assert compose["services"][service]["depends_on"]["postgres"]["condition"] == (
        "service_healthy"
    )


def test_the_memory_limit_is_settable_but_never_unlimited(compose):
    """ "Raise it on a larger machine" was an instruction with nothing to act on.

    Editing a committed file on the rented box is how a tree stops matching the one that
    was tested. The default must stay a real ceiling: a clean cgroup kill of one container
    beats the kernel choosing a victim across the whole machine, so an unset variable
    cannot mean unlimited.
    """
    limit = compose["services"]["research"]["deploy"]["resources"]["limits"]["memory"]
    assert limit.startswith("${DSL_ALPHA_MEMORY_LIMIT:-"), limit
    assert limit.endswith("6G}"), "an unset variable must still give a real ceiling"


# --- the runbook must name things that exist ----------------------------------

RUNBOOK = ROOT / "deploy" / "runbook.md"


def test_every_container_the_runbook_stops_is_one_compose_creates(compose):
    """`docker stop --time 120 dsl-alpha-research` named a container nothing ever created.

    It sat in the runbook for months next to a start command that used `compose run --rm`,
    which generates a random name and deletes the container on exit — so the documented
    stop was a no-op, and the only way to end a campaign was the `kill -9` that section
    exists to forbid. That is not a documentation slip: losing the generation in flight is
    the failure the whole checkpoint design is for.

    Derived from `compose.yaml` rather than written down, so the check cannot go stale the
    way the thing it is checking did.
    """
    import re

    named = {
        service["container_name"]
        for service in compose["services"].values()
        if "container_name" in service
    }
    stopped = set(re.findall(r"docker stop[^\n]*?(dsl-alpha-\S+)", RUNBOOK.read_text()))

    assert stopped, "the runbook must document how to stop a campaign"
    assert stopped <= named, (
        f"the runbook stops {stopped - named}, which `compose.yaml` never creates; "
        f"it creates {named}"
    )


def test_the_runbook_starts_the_campaign_as_a_stoppable_container(compose):
    """The other half: a stable name is only useful if the start command produces one."""
    text = RUNBOOK.read_text()
    assert "--profile campaign up -d campaign" in text
    assert "run --rm research research --seed" not in text, (
        "starting a campaign through `run --rm` leaves nothing to send SIGTERM to"
    )


def test_the_runbook_raises_the_memory_limit_for_the_campaign():
    """A 6 GiB default on a rented box is one worker on sixty-four idle cores.

    The pool is sized from the cgroup, so this variable and not the machine's RAM decides
    how wide the campaign runs — which makes it the difference between the box being worth
    renting and not.
    """
    text = RUNBOOK.read_text()
    campaign = text.split("## Run", 1)[1]
    assert "DSL_ALPHA_MEMORY_LIMIT" in campaign


PREPARE = ROOT / "deploy" / "prepare.sh"


def test_prepare_generates_every_secret_compose_declares(compose):
    """A declared secret nothing creates is a stack that cannot start.

    `prepare.sh` generated `postgres_password` while `compose.yaml` declared two, so a fresh
    host died on `bind source path does not exist: secrets/dashboard_password` — and the
    benchmark, composed from the same service definition, would have died identically. It
    passed every local run because the development machine already had the second file from
    an earlier session. The rented box was the first place it could fail, at the first
    command that mattered.

    Derived from `compose.yaml` rather than written down, so a third secret added there
    fails this test instead of the server.
    """
    import re

    declared = set(compose["secrets"])
    match = re.search(r'^SECRETS="([^"]+)"', PREPARE.read_text(), re.MULTILINE)
    assert match, "prepare.sh must declare the secrets it generates in a SECRETS list"
    generated = set(match.group(1).split())

    assert declared == generated, (
        f"compose declares {sorted(declared)} but prepare.sh generates {sorted(generated)}; "
        f"missing: {sorted(declared - generated)}"
    )


def test_every_declared_secret_points_at_the_directory_prepare_creates(compose):
    """The two halves must agree on the path as well as the name."""
    for name, spec in compose["secrets"].items():
        assert spec["file"] == f"./secrets/{name}", (
            f"{name} points at {spec['file']}, which prepare.sh does not create"
        )


def test_prepare_hands_secrets_to_the_uid_the_image_runs_as():
    """A 0600 root-owned secret is unreadable by the process that must read it.

    Compose bind-mounts these files into `/run/secrets/` with host ownership intact, so on a
    real Linux host `doctor` reported `cannot read DSL_ALPHA_PASSWORD_FILE ... Permission
    denied` while the identical stack was healthy on macOS, where the bind-mount layer
    translates ownership and hides it.

    The UID is derived from the Dockerfile rather than written down twice: a constant that
    silently disagrees with the image is the same defect one layer along.
    """
    import re

    image_uid = re.search(r"useradd[^\n]*--uid (\d+)", DOCKERFILE.read_text())
    script_uid = re.search(r"^CONTAINER_UID=(\d+)", PREPARE.read_text(), re.MULTILINE)

    assert image_uid, "the Dockerfile must pin the UID it runs as"
    assert script_uid, "prepare.sh must declare the UID it hands secrets to"
    assert image_uid.group(1) == script_uid.group(1), (
        f"image runs as {image_uid.group(1)} but prepare.sh chowns to {script_uid.group(1)}"
    )


def test_prepare_only_chowns_when_it_can():
    """Local development runs as an ordinary user, where chown to another UID fails.

    Guarding on `id -u` keeps the script usable on the machine where the bind-mount layer
    makes the chown unnecessary anyway.
    """
    text = PREPARE.read_text()
    assert '[ "$(id -u)" = 0 ]' in text, "the chown must be guarded on running as root"


# --- the results are the product, and must survive ---------------------------


def test_the_benchmark_persists_its_own_results():
    """An hour of paid compute produces one artefact; the script used to print it and stop.

    Persistence was the operator's job — `| tee` — so it survived only until someone pointed
    a `>` at the same path. That happened: a completed sweep on a rented box was truncated by
    a restart command before anyone read it, and the hour was spent twice. `logs/` is a
    mounted volume, so it outlives the `--rm` container that wrote it.
    """
    text = BENCHMARK.read_text()
    assert "RESULTS=" in text, "the script must name a results file itself"
    assert "logs/benchmark-" in text, "results belong on the mounted volume, not in scrollback"
    assert "date -u" in text, "timestamped, so a re-run cannot collide with an earlier one"


def test_the_benchmark_refuses_to_overwrite_results():
    """Snapshots are immutable because they are evidence. So is a benchmark row.

    Every later cost decision cites these numbers, and `save_panels` already refuses to
    overwrite for exactly this reason.
    """
    text = BENCHMARK.read_text()
    assert 'if [ -e "$RESULTS" ]' in text
    assert "immutable" in text


def test_the_benchmark_counts_cores_that_exist():
    """GNU `nproc` honours OMP_NUM_THREADS, which this same file exports as 1.

    A bare `nproc` therefore reported "logical CPUs: 1" on a 128-thread machine, in the
    permanent record of a 64-core scaling curve — and defeated the vCPU-versus-core
    comparison the surrounding lines exist to make. Measured: with OMP_NUM_THREADS=1,
    `nproc` returns 1 while `nproc --all` returns the true count.
    """
    text = BENCHMARK.read_text()
    assert "nproc --all" in text
    assert "export OMP_NUM_THREADS=1" in text, (
        "the assertion above is only meaningful because this file sets the variable "
        "that a bare nproc would obey"
    )
