"""No command reads a row from after the development period, not even to throw it away.

Files used to be read and hashed whole and cut afterwards: with 60 later rows in each of them,
every route read all 60. Here the full files are made unreadable for the operating system, so
a worker process, a hash or a read in another library fails as loudly as pandas would.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from conftest import published, recorded, released
from test_reserve_closed import crossing

import data.panels_io
from data.factors import FACTOR_COLUMNS
from data.panels_io import DEVELOPMENT_END, SnapshotIntegrityError, load_context
from research import runner, strategy
from tests.test_library import _record_run

ALPHAS = ["ts_returns(close, 5)", "ts_slope(close, 20)", "cs_rank(ts_std(close, 20))"]


def counting(monkeypatch):
    """Every parquet file this process reads rows from, and how many of them are too late."""
    read: dict[str, int] = {}
    real = pq.read_table

    def read_table(source, *args, **kwargs):
        table = real(source, *args, **kwargs)
        path = str(getattr(source, "name", source))
        read[path] = int((table.to_pandas().index > DEVELOPMENT_END).sum())
        return table

    monkeypatch.setattr(pq, "read_table", read_table)
    return read


@pytest.fixture
def closed(tmp_path, monkeypatch):
    """The research data of one download, next to full files that nothing can open."""
    snapshot = published(crossing(n_dates=700), tmp_path)
    full = [*(tmp_path / "full").rglob("*.*"), tmp_path / "factors.parquet"]
    kept = {path: path.stat().st_mode for path in full if path.is_file()}
    assert len(kept) == 10, "seven tables, the factors, a manifest and a report"
    for path in kept:
        path.chmod(0)
        with pytest.raises(PermissionError):
            path.read_bytes()
    monkeypatch.setattr("data.paths.DEVELOPMENT_DIR", snapshot.parent)
    for name in ("data.paths.PANEL_DIR", "data.panels.PANEL_DIR", "data.publish.PANEL_DIR"):
        monkeypatch.setattr(name, tmp_path / "full")
    for name in ("data.factors.FACTOR_CACHE", "data.publish.FACTOR_CACHE"):
        monkeypatch.setattr(name, tmp_path / "factors.parquet")
    yield snapshot
    for path, mode in kept.items():
        path.chmod(mode)


def search_it(monkeypatch, tmp_path, conn):
    """With two workers, which load the panel themselves."""
    config = runner.LoopConfig(
        cycles=1, generations_per_cycle=1, population_size=8, processes=2, persist_results=True
    )
    monkeypatch.setattr("library.connect", lambda: conn)
    monkeypatch.setattr(conn, "close", lambda: None)
    assert runner.run_loop(config, checkpoint_dir=tmp_path / "state").cycle == 1


def validate_it(monkeypatch, tmp_path, conn):
    from library import validate

    _record_run(conn, load_context(), [(text, 0.1) for text in ALPHAS], trials=9)
    monkeypatch.setattr(validate, "connect", lambda: conn)
    monkeypatch.setattr("sys.argv", ["validate", "--quiet"])
    validate.main()
    assert conn.execute("SELECT count(*) AS n FROM verdict").fetchone()["n"] == len(ALPHAS)


def judge_it(monkeypatch, tmp_path, conn):
    rows = pd.DataFrame(
        {
            "alpha_hash": ALPHAS,
            "expression": ALPHAS,
            "orientation": 1.0,
            "judged_through": pd.Timestamp("2004-01-01").date(),
        }
    )
    monkeypatch.setattr(strategy, "recorded_verdicts", lambda conn: recorded(rows))
    monkeypatch.setattr(strategy, "connect", lambda: conn)
    monkeypatch.setattr("sys.argv", ["strategy"])
    strategy.main()


def draw_at_random(monkeypatch, tmp_path, conn):
    from research import search_space

    search_space.main(["--iterations", "2"])


def ask_the_doctor(monkeypatch, tmp_path, conn):
    from research.doctor import Readiness, run_checks

    checks = {check.name: check for check in run_checks(require_database=False)}
    for name in ("snapshot", "data-quality", "factors"):
        assert checks[name].status == Readiness.READY, checks[name]


def benchmark_it(monkeypatch, tmp_path, conn):
    from benchmarks import benchmark_pipeline

    snapshot = str(data.panels_io.latest_snapshot())
    monkeypatch.setattr("sys.argv", ["benchmark", "--quick", "--snapshot", snapshot])
    benchmark_pipeline.main()


def compare_engines(monkeypatch, tmp_path, conn):
    from benchmarks import bakeoff

    bakeoff.main(["--budget", "3", "--seeds", "1", "--population", "4"])


def measure_survivorship(monkeypatch, tmp_path, conn):
    from types import SimpleNamespace

    from validation import survivorship

    empty = SimpleNamespace(summary=lambda: "", by_year=pd.DataFrame())
    monkeypatch.setattr(survivorship, "analyse", lambda ctx: empty)
    survivorship.main()


@pytest.mark.parametrize(
    "command",
    [
        search_it,
        validate_it,
        judge_it,
        draw_at_random,
        ask_the_doctor,
        benchmark_it,
        compare_engines,
        measure_survivorship,
    ],
)
def test_no_command_reads_a_closed_row(closed, conn, monkeypatch, tmp_path, command):
    read = counting(monkeypatch)
    command(monkeypatch, tmp_path, conn)
    names = {Path(path.strip("<>'\"").split("'")[-1]).name for path in read}
    print(f"{command.__name__}: {sorted(names)}, closed rows read: {sum(read.values())}")
    assert read, "the command read nothing, so this proves nothing"
    assert sum(read.values()) == 0


# --- a file with a later row in it --------------------------------------------


@pytest.mark.parametrize("name", ["close", "sectors", "market", "factors"])
@pytest.mark.parametrize("manifest", ["kept", "without"])
def test_one_later_row_is_refused_before_anything_is_read(tmp_path, monkeypatch, name, manifest):
    snapshot = published(crossing(), tmp_path)
    folder = tmp_path if name == "factors" else tmp_path / "full" / snapshot.name
    whole = pd.read_parquet(folder / f"{name}.parquet")
    whole.iloc[:241].to_parquet(snapshot / f"{name}.parquet")
    if manifest == "without":
        (snapshot / "manifest.json").unlink()

    def read(*args, **kwargs):
        raise AssertionError("a file with a closed row was read")

    monkeypatch.setattr(data.panels_io, "_sha256", read)
    monkeypatch.setattr(pq, "read_table", read)
    with pytest.raises(SnapshotIntegrityError, match=f"{name}.parquet holds closed dates.*2022-01"):
        load_context(snapshot)
    if name == "factors":
        with pytest.raises(SnapshotIntegrityError, match="holds closed dates"):
            data.panels_io.load_factors(snapshot)


def test_a_full_release_cannot_be_named_as_the_snapshot(tmp_path, monkeypatch):
    from benchmarks import bakeoff, benchmark_pipeline
    from research import search_space

    full = released(crossing(), tmp_path)
    monkeypatch.setattr("sys.argv", ["benchmark", "--quick", "--snapshot", str(full)])
    for command in (
        lambda: search_space.main(["--snapshot", str(full)]),
        lambda: bakeoff.main(["--snapshot", str(full)]),
        benchmark_pipeline.main,
        lambda: runner.run_loop(
            runner.LoopConfig(persist_results=False), snapshot=full, checkpoint_dir=tmp_path
        ),
    ):
        with pytest.raises(SnapshotIntegrityError, match="holds closed dates"):
            command()


def test_a_file_that_does_not_say_its_dates_is_refused(tmp_path):
    snapshot = published(crossing(), tmp_path)
    frame = pd.read_parquet(snapshot / "volume.parquet")
    frame.reset_index(drop=True).to_parquet(snapshot / "volume.parquet")
    with pytest.raises(SnapshotIntegrityError, match="volume.parquet does not say which dates"):
        load_context(snapshot)


# --- the command that makes the files -----------------------------------------


def test_what_is_published_is_the_start_of_the_release_and_nothing_else(
    tmp_path, monkeypatch, capsys
):
    from data import publish

    ctx = crossing()
    factors = pd.DataFrame(0.001, index=ctx.index, columns=FACTOR_COLUMNS)
    factors.to_parquet(tmp_path / "factors.parquet")
    full = released(ctx, tmp_path / "full")
    monkeypatch.setattr(publish, "PANEL_DIR", tmp_path / "full")
    monkeypatch.setattr(publish, "FACTOR_CACHE", tmp_path / "factors.parquet")
    monkeypatch.setattr(publish, "DEVELOPMENT_DIR", tmp_path / "development")
    monkeypatch.setattr("sys.argv", ["publish"])
    publish.main()
    assert "which ends on 2021-12-31" in capsys.readouterr().out

    target = tmp_path / "development" / full.name
    for name in data.panels_io.DEVELOPMENT_FILES:
        source = tmp_path / "factors.parquet" if name == "factors" else full / f"{name}.parquet"
        pd.testing.assert_frame_equal(
            pd.read_parquet(target / f"{name}.parquet"), pd.read_parquet(source).iloc[:240]
        )
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["data_quality"] == {"release_passed": True}, "its counts cover later years"
    dates = re.findall(r"20[2-9]\d-\d\d-\d\d", json.dumps(manifest))
    assert set(dates) <= {"2021-12-31", manifest["as_of"], manifest["start_date"]}


@pytest.mark.parametrize("broken", ["a changed release", "no manifest", "a factor is missing"])
def test_a_release_that_is_not_whole_is_not_published(tmp_path, broken):
    ctx = crossing()
    full = released(ctx, tmp_path / "full")
    columns = FACTOR_COLUMNS[1:] if broken == "a factor is missing" else FACTOR_COLUMNS
    pd.DataFrame(0.0, index=ctx.index, columns=columns).to_parquet(tmp_path / "factors.parquet")
    if broken == "a changed release":
        (ctx.panels["close"] * 2).to_parquet(full / "close.parquet")
    if broken == "no manifest":
        (full / "manifest.json").unlink()
    from data.publish import publish_development

    said = f"mismatch|no manifest|has no {FACTOR_COLUMNS[0]}"
    with pytest.raises(SnapshotIntegrityError, match=said):
        publish_development(full, tmp_path / "factors.parquet", tmp_path / "development")
    assert not (tmp_path / "development").exists()


def test_only_the_code_that_makes_the_data_names_the_full_files():
    """`data.paths` says where they are. Whoever else asks is about to open them."""
    makes_it = {"paths", "panels", "release", "factors", "publish"}
    named = set()
    for package in ("data", "search", "validation", "library", "research", "benchmarks"):
        for path in Path(package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                name = getattr(node, "id", None) or getattr(node, "attr", None)
                if isinstance(node, ast.alias):
                    name = node.name
                if name in {"PANEL_DIR", "FACTOR_CACHE"}:
                    named.add(f"{path.parent.name}.{path.stem}")
    assert named == {f"data.{name}" for name in makes_it - {"release"}}
