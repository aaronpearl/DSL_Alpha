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
    """Every table this process reads rows from, and how many of the rows are too late."""
    read: dict[str, int] = {}
    real = pq.read_table

    def read_table(source, *args, **kwargs):
        table = real(source, *args, **kwargs)
        path = str(getattr(source, "name", source))
        read[path] = int((table.to_pandas().index > DEVELOPMENT_END).sum())
        return table

    csv = pd.read_csv

    def read_csv(source, *args, **kwargs):
        table = csv(source, *args, **kwargs)
        dates = table.select_dtypes("datetime")
        read[str(source)] = int((dates > DEVELOPMENT_END).any(axis=1).sum())
        return table

    monkeypatch.setattr(pq, "read_table", read_table)
    monkeypatch.setattr(pd, "read_csv", read_csv)
    return read


@pytest.fixture
def closed(tmp_path, monkeypatch):
    """The research data of one download, next to full files that nothing can open."""
    snapshot = published(crossing(n_dates=700), tmp_path)
    tables = [tmp_path / "factors.parquet", tmp_path / "membership.csv"]
    full = [*(tmp_path / "full").rglob("*.*"), *tables]
    kept = {path: path.stat().st_mode for path in full if path.is_file()}
    assert len(kept) == 11, "seven tables, the factors, the membership, a manifest, a report"
    for path in kept:
        path.chmod(0)
        with pytest.raises(PermissionError):
            path.read_bytes()
    monkeypatch.setattr("data.paths.DEVELOPMENT_DIR", snapshot.parent)
    for name in ("data.paths.PANEL_DIR", "data.panels.PANEL_DIR", "data.publish.PANEL_DIR"):
        monkeypatch.setattr(name, tmp_path / "full")
    for name in ("data.factors.FACTOR_CACHE", "data.publish.FACTOR_CACHE"):
        monkeypatch.setattr(name, tmp_path / "factors.parquet")
    for name in ("data.panels.MEMBERSHIP_TABLE", "data.publish.MEMBERSHIP_TABLE"):
        monkeypatch.setattr(name, tmp_path / "membership.csv")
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
    from validation import survivorship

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


@pytest.mark.parametrize(
    "disguise",
    [
        lambda late: late.reset_index(names="date"),
        lambda late: late.set_index(late.index.strftime("%m/%d/%Y")),
        lambda late: late.set_index(late.index.date),
        lambda late: late.iloc[:200].assign(seen=late.index[-200:]),
        lambda late: late.set_index(late.index.strftime("%m/%d/%Y")).assign(seen=late.index[0]),
        lambda late: late.set_index(late.index.where(late.index <= DEVELOPMENT_END)),
    ],
    ids=[
        "dates in a column",
        "dates as text",
        "dates without a time",
        "a second date",
        "dates as text beside an early date",
        "later dates left blank",
    ],
)
def test_a_file_that_hides_its_later_dates_is_refused_unread(tmp_path, monkeypatch, disguise):
    """Without a manifest the footer is all there is to go by. As text, 12/31/2021 is the last
    day of any later year too, and a row number is a day in 1970."""
    snapshot = published(crossing(), tmp_path)
    (snapshot / "manifest.json").unlink()
    whole = pd.read_parquet(tmp_path / "full" / snapshot.name / "close.parquet")
    disguise(whole).to_parquet(snapshot / "close.parquet")

    def read(*args, **kwargs):
        raise AssertionError("a file with a closed row was read")

    monkeypatch.setattr(pq, "read_table", read)
    with pytest.raises(SnapshotIntegrityError, match="closed dates|does not say which dates"):
        load_context(snapshot)


def test_a_snapshot_with_a_file_research_does_not_know_is_refused_unread(tmp_path, monkeypatch):
    """Everything the manifest lists is hashed, and a hash reads all of it."""
    snapshot = published(crossing(), tmp_path)
    manifest = json.loads((snapshot / "manifest.json").read_text())
    whole = pd.read_parquet(tmp_path / "full" / snapshot.name / "close.parquet")
    whole.to_csv(snapshot / "close.csv")
    manifest["files"]["close.csv"] = {"sha256": "0", "bytes": 1}
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(data.panels_io, "_sha256", lambda path: pytest.fail(f"hashed {path}"))
    with pytest.raises(SnapshotIntegrityError, match="close.csv"):
        load_context(snapshot)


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


@pytest.mark.parametrize("name", ["open", "market"])
def test_a_file_is_checked_by_the_name_it_is_opened_by(tmp_path, monkeypatch, name):
    """Where capitals make no difference, `open.parquet` opens `open.PARQUET`, and a search for
    *.parquet does not list it. A file system that tells them apart is made to do the same."""
    snapshot = published(crossing(), tmp_path)
    (snapshot / "manifest.json").unlink()
    whole = pd.read_parquet(tmp_path / "full" / snapshot.name / f"{name}.parquet")
    (snapshot / f"{name}.parquet").unlink()
    whole.to_parquet(snapshot / f"{name}.PARQUET")
    if not (snapshot / f"{name}.parquet").exists():
        (snapshot / f"{name}.parquet").symlink_to(snapshot / f"{name}.PARQUET")
        listed = Path.glob
        monkeypatch.setattr(
            Path, "glob", lambda self, what: (p for p in listed(self, what) if not p.is_symlink())
        )

    def read(*args, **kwargs):
        raise AssertionError("a file with a closed row was read")

    monkeypatch.setattr(data.panels_io, "_sha256", read)
    monkeypatch.setattr(pq, "read_table", read)
    with pytest.raises(SnapshotIntegrityError, match=f"{name}.parquet holds closed dates"):
        load_context(snapshot)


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
    # This one gets its first price after the development period, because it joins then.
    joins_later = ctx.columns[3]
    for frame in (*ctx.panels.values(), ctx.sectors):
        frame.loc[:DEVELOPMENT_END, joins_later] = None
    factors = pd.DataFrame(0.001, index=ctx.index, columns=FACTOR_COLUMNS)
    factors.to_parquet(tmp_path / "factors.parquet")
    (tmp_path / "membership.csv").write_text(
        "ticker,start_date,end_date\n"
        "B,2015-03-23,2024-09-23\nA,2004-01-01,2016-11-01\nC,2004-01-01,\nD,2022-01-03,\n"
    )
    full = released(ctx, tmp_path / "full")
    monkeypatch.setattr(publish, "PANEL_DIR", tmp_path / "full")
    monkeypatch.setattr(publish, "FACTOR_CACHE", tmp_path / "factors.parquet")
    monkeypatch.setattr(publish, "MEMBERSHIP_TABLE", tmp_path / "membership.csv")
    monkeypatch.setattr(publish, "DEVELOPMENT_DIR", tmp_path / "development")
    monkeypatch.setattr("sys.argv", ["publish"])
    publish.main()
    assert "which ends on 2021-12-31" in capsys.readouterr().out

    target = tmp_path / "development" / full.name
    members = data.panels_io.load_known_membership(target)
    assert list(members.ticker) == ["A", "C", "B"], "D joined later"
    assert members.end_date.isna().tolist() == [False, True, True], "B left later"
    for name in set(data.panels_io.DEVELOPMENT_FILES) - {"membership"}:
        source = tmp_path / "factors.parquet" if name == "factors" else full / f"{name}.parquet"
        expected = pd.read_parquet(source).iloc[:240].drop(columns=joins_later, errors="ignore")
        pd.testing.assert_frame_equal(pd.read_parquet(target / f"{name}.parquet"), expected)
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
    tables = tmp_path / "factors.parquet", Path("data/reference/sp500_membership.csv")
    with pytest.raises(SnapshotIntegrityError, match=said):
        publish_development(full, *tables, tmp_path / "development")
    assert not (tmp_path / "development").exists()


def test_only_the_code_that_makes_the_data_names_the_full_files():
    """`data.paths` says where they are. Whoever else asks is about to open them."""
    makes_it = {"paths", "panels", "factors", "publish", "universe", "ingest"}
    named = set()
    for package in ("data", "search", "validation", "library", "research", "benchmarks"):
        for path in Path(package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                name = getattr(node, "id", None) or getattr(node, "attr", None)
                if isinstance(node, ast.alias):
                    name = node.name
                if name in {"PANEL_DIR", "FACTOR_CACHE", "MEMBERSHIP_TABLE", "load_membership"}:
                    named.add(f"{path.parent.name}.{path.stem}")
    assert named == {f"data.{name}" for name in makes_it}
