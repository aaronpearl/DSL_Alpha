"""A search that is resumed on other data stops, and says what is different.

Every score is kept so that nothing is measured twice. With only the volume changed, 5 of 29
kept scores were wrong after a resume, one of them with the opposite direction.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_context

from backtesting import forward_returns, rank_ic_within_sector
from data.factors import FACTOR_COLUMNS
from data.panels_io import load_context
from dsl import Context, evaluate_alpha, parse
from research import runner
from tests.test_research_loop import write_snapshot

DATA = make_context(seed=3, n_dates=500)
FACTORS = pd.DataFrame(
    np.random.default_rng(3).normal(0, 0.008, (500, len(FACTOR_COLUMNS))),
    index=DATA.index,
    columns=FACTOR_COLUMNS,
)
#: A session of the search period.
DAY = 200


def nudged(frame):
    frame = frame.copy()
    frame.iloc[DAY, 0] *= 1.01
    return frame


def moved(sectors):
    sectors = sectors.copy()
    sectors.iloc[DAY:, 0] = "Energy"
    return sectors


#: What is changed, how, and what the refusal has to name.
FILES = {
    **{field: (nudged, field) for field in ("open", "high", "low", "close", "volume")},
    "market": (nudged, "market vix"),
    "sectors": (moved, "sectors"),
}


@pytest.fixture(params=["--no-library", pytest.param("library", marks=pytest.mark.postgres)])
def search(request, monkeypatch, tmp_path):
    """One finished cycle, and a way to carry on from it."""
    persist = request.param == "library"
    if persist:
        conn = request.getfixturevalue("conn")
        monkeypatch.setattr("library.connect", lambda: conn)
        monkeypatch.setattr(conn, "close", lambda: None)
        passed = {"data_quality": {"release_passed": True}}
        # A manifest that notices nothing, so that only the contents can refuse.
        monkeypatch.setattr("data.panels_io.snapshot_manifest", lambda path: passed)
        monkeypatch.setattr("data.panels_io.verify_snapshot", lambda path: passed)
    monkeypatch.setattr("data.panels_io.load_factors", lambda path: FACTORS)
    snapshot = write_snapshot(tmp_path / "2026-01-01", DATA)

    def run(cycles, **settings):
        config = runner.LoopConfig(
            **{
                "cycles": cycles,
                "generations_per_cycle": 1,
                "population_size": 10,
                "processes": 1,
                "persist_results": persist,
                "seed": 0,
                **settings,
            }
        )
        return runner.run_loop(config, "run", snapshot, checkpoint_dir=tmp_path, verbose=False)

    run.snapshot = snapshot
    assert run(1).cycle == 1
    return run


def test_any_changed_input_refuses_to_resume(search, monkeypatch):
    for name, (change, said) in FILES.items():
        path = search.snapshot / f"{name}.parquet"
        kept = pd.read_parquet(path)
        change(kept).to_parquet(path)
        with pytest.raises(runner.CheckpointError, match=f"changed since then: .*{said}"):
            search(1)
        kept.to_parquet(path)

    # A name that leaves the universe, and a day that is gone from the history.
    for names, days in ((slice(1, None), slice(None)), (slice(None), slice(1, None))):
        smaller = Context(
            panels={name: panel.iloc[days, names] for name, panel in DATA.panels.items()},
            market={name: series.iloc[days] for name, series in DATA.market.items()},
            sectors=DATA.sectors.iloc[days, names],
        )
        write_snapshot(search.snapshot, smaller)
        with pytest.raises(runner.CheckpointError, match="changed since then: .*close"):
            search(1)
        write_snapshot(search.snapshot, DATA)

    with monkeypatch.context() as patch:
        patch.setattr("data.panels_io.load_factors", lambda path: nudged(FACTORS))
        with pytest.raises(runner.CheckpointError, match="changed since then: .*factors"):
            search(1)
    with pytest.raises(runner.CheckpointError, match="changed since then: .*tournament_k"):
        search(1, tournament_k=4)
    assert search(1).cycle == 1, "nothing is different, so it carries on"


@pytest.mark.postgres
@pytest.mark.parametrize("search", ["library"], indirect=True)
def test_a_search_of_another_universe_is_stored_with_another_snapshot(search, conn):
    """The prices are the same. One name could not be ranked for a while."""
    fewer = DATA.sectors.copy()
    fewer.iloc[:DAY, 0] = None
    fewer.to_parquet(search.snapshot / "sectors.parquet")
    (search.snapshot.parent / "run_checkpoint.json").unlink()
    search(1)
    assert conn.execute("SELECT count(*) AS n FROM data_snapshot").fetchone()["n"] == 2


def test_the_volume_alone_moves_scores_that_were_kept(search):
    """Why the refusal matters: the same formula, on the search days, before and after."""

    def score():
        ctx = load_context(search.snapshot)
        labels = forward_returns(ctx.panels["close"], 5)
        signal = evaluate_alpha(parse("cs_rank(volume)"), ctx)
        return rank_ic_within_sector(signal, labels, ctx.sectors).mean()

    before = score()
    path = search.snapshot / "volume.parquet"
    volume = pd.read_parquet(path)
    volume.iloc[:, ::-1].set_axis(volume.columns, axis=1).to_parquet(path)
    print(f"cs_rank(volume): {before:+.6f} kept, {score():+.6f} fresh")
    assert abs(before - score()) > 1e-3
    with pytest.raises(runner.CheckpointError, match="changed since then: .*volume"):
        search(1)


@pytest.mark.parametrize("part", ["cache", "state"])
def test_scores_left_over_from_an_older_format_are_refused(search, part):
    """Each part was a file of its own, and none says what the scores were measured on."""
    folder = search.snapshot.parent
    bundle = folder / "run_checkpoint.json"
    (folder / f"run_{part}.json").write_text(json.dumps(json.loads(bundle.read_text())[part]))
    bundle.unlink()
    with pytest.raises(runner.CheckpointError, match=f"run_{part}.json: an older version"):
        search(1)


def test_a_checkpoint_from_before_the_inputs_were_kept_is_refused(search):
    """Nothing says what its formulas started from, so they may not be stored as if it did."""
    bundle = search.snapshot.parent / "run_checkpoint.json"
    saved = json.loads(bundle.read_text())
    del saved["metadata"]["inputs"]
    bundle.write_text(json.dumps(saved))
    with pytest.raises(runner.CheckpointError, match="changed since then: inputs"):
        search(1)
