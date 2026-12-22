"""The command that describes the search space prints, and changes nothing."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.panels_io import PRICE_FIELDS
from research.search_space import main, random_scores
from search.fitness import evaluate_fitness
from search.generate import random_alpha
from search.scoring import build_scoring

FROZEN = Path("data/reference/thresholds.json")


def test_a_draw_scores_what_the_search_would_give_it(dsl_context):
    scoring = build_scoring(dsl_context, "raw_ic", 5)
    rng = np.random.default_rng(3)
    formulas = [random_alpha(rng, max_depth=4) for _ in range(15)]
    drawn = [evaluate_fitness(formula, dsl_context, scoring) for formula in formulas]
    expected = [abs(f.icir) for f in drawn if f.viable]
    assert len(expected) > 3
    np.testing.assert_array_equal(random_scores(dsl_context, 5, 15, seed=3), expected)


def test_a_draw_that_cannot_be_evaluated_has_no_score(dsl_context, monkeypatch):
    def broken(*args):
        raise ValueError("nope")

    monkeypatch.setattr("search.fitness.evaluate_alpha", broken)
    assert random_scores(dsl_context, n_iter=5).size == 0


def test_the_command_prints_and_leaves_the_old_thresholds_alone(dsl_context, tmp_path, capsys):
    snapshot = tmp_path / "2026-01-01"
    snapshot.mkdir()
    for name in PRICE_FIELDS:
        dsl_context.panels[name].to_parquet(snapshot / f"{name}.parquet")
    dsl_context.sectors.to_parquet(snapshot / "sectors.parquet")
    pd.DataFrame(dsl_context.market).to_parquet(snapshot / "market.parquet")

    before = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    main(["--snapshot", str(snapshot), "--iterations", "10"])
    assert "of 10 random formulas could be scored" in capsys.readouterr().out
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == before


def test_no_production_code_reads_the_old_thresholds():
    packages = ("data", "dsl", "backtesting", "search", "validation", "ensemble", "library")
    named = [
        str(path)
        for package in (*packages, "research", "benchmarks")
        for path in Path(package).rglob("*.py")
        if FROZEN.name in path.read_text()
    ]
    assert named == []


def test_nonsense_iteration_counts_are_refused():
    with pytest.raises(SystemExit):
        main(["--iterations", "0"])
