"""One pass through the whole pipeline, on synthetic data.

Every other test in this suite is a unit test. That leaves a specific gap: nothing
notices when two modules stop agreeing on an interface. Each side keeps its own tests
green while the seam between them rots — a renamed field, a changed return shape, an
argument that quietly became keyword-only.

This runs search -> validate -> ensemble -> backtest end to end and asserts each stage
hands the next something it can use. It is deliberately small and asserts shapes and
contracts rather than numbers; the numbers are the unit tests' job.
"""

from __future__ import annotations

import ast
import pathlib

import pandas as pd
import pytest

from backtesting import PortfolioConfig, run_backtest
from backtesting.returns import forward_returns
from dsl import evaluate_alpha, parse
from ensemble import fit_ensemble, forecast
from search import evolve
from validation import score

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def panel():
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    return make_context(seed=21, n_dates=900)


def test_the_pipeline_runs_end_to_end(panel):
    """Search, validate, ensemble, backtest — each stage consuming the last."""
    from search.evolve import split_context

    train, validation, _ = split_context(panel)

    # 1. Search produces expressions.
    result = evolve(train, generations=2, population_size=16, seed=3)
    assert result.best, "the search must return candidates"
    alphas = [ind.expr for ind in result.best[:3]]

    # 2. Each one evaluates on a segment it has never seen.
    signals = {}
    for expr in alphas:
        signal = evaluate_alpha(expr, validation)
        assert signal.shape == (len(validation.index), len(validation.columns))
        signals[str(expr)] = signal

    # 3. The evaluation harness scores one, from the expression.
    report = score(alphas[0], validation, permutations=20, bootstrap_iter=20)
    assert isinstance(report.summary(), str)

    # 4. The ensemble combines them into one forecast.
    combined = fit_ensemble(signals, validation, compute_importances=False)
    # A subset, not necessarily all of them: an alpha whose lookback exceeds the
    # segment has no values here and is dropped rather than handed to the booster.
    assert combined.alpha_names, "at least one alpha must survive"
    assert set(combined.alpha_names) <= set(signals)
    predicted = forecast(combined, {n: signals[n] for n in combined.alpha_names}, validation)
    assert predicted.shape == (len(validation.index), len(validation.columns))

    # 5. The forecast is tradeable and the backtest returns a usable result.
    backtest = run_backtest(
        predicted,
        validation.panels["close"],
        validation.panels["volume"],
        config=PortfolioConfig(),
        sectors=validation.sectors,
        variance=validation.panels["yz_var"],
    )
    summary = backtest.summary()
    assert set(summary) >= {"net_sharpe", "gross_sharpe", "beta", "max_drawdown"}
    assert isinstance(backtest.report(), str)


def test_the_ensemble_forecast_obeys_the_root_contract(panel):
    """Whatever the combiner produces must still be a sector-neutral alpha."""
    from search.evolve import split_context

    _, validation, _ = split_context(panel)
    signals = {
        text: evaluate_alpha(parse(text), validation)
        for text in ("cs_rank(ts_returns(close, 5))", "cs_rank(ts_mean(yz_var, 20))")
    }
    combined = fit_ensemble(signals, validation, compute_importances=False)
    predicted = forecast(combined, signals, validation)

    for label in pd.unique(validation.sectors.to_numpy().ravel()):
        if pd.isna(label):
            continue
        within = predicted.where(validation.sectors.eq(label))
        totals = within.sum(axis=1)[within.count(axis=1) >= validation.min_names_per_sector]
        assert totals.abs().max() < 1e-9, f"{label} does not net to zero"


def test_forward_returns_line_up_with_the_signal(panel):
    """The seam most likely to leak: the label must never be knowable on its date."""
    close = panel.panels["close"]
    fwd = forward_returns(close, 5)
    assert fwd.index.equals(close.index)
    # The last five rows have no future left to look at.
    assert fwd.iloc[-5:].isna().all().all()


# --- the layering the modules are supposed to obey ---------------------------

PACKAGES = ("data", "dsl", "backtesting", "search", "validation", "ensemble", "library", "research")


def _import_graph() -> dict[str, set[str]]:
    edges: dict[str, set[str]] = {p: set() for p in PACKAGES}
    for package in PACKAGES:
        for path in pathlib.Path(package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    root = (module or "").split(".")[0]
                    if root in edges and root != package:
                        edges[package].add(root)
    return edges


def test_the_import_graph_has_no_cycles():
    """A cycle means the pipeline diagram and the code disagree about what depends on what.

    Two existed: `search` reached into `research` to load a snapshot while `research`
    imported `search`, and `library` took a path constant from `research` while
    `research` wrote to the library.
    """
    graph = _import_graph()
    visiting, done = set(), set()

    def visit(node: str, trail: list[str]) -> None:
        if node in visiting:
            raise AssertionError(f"import cycle: {' -> '.join([*trail, node])}")
        if node in done:
            return
        visiting.add(node)
        for child in sorted(graph.get(node, ())):
            visit(child, [*trail, node])
        visiting.discard(node)
        done.add(node)

    for package in PACKAGES:
        visit(package, [])


#: The declared graph from CONFORMANCE.md §3. Acyclicity alone is too weak a check: a
#: `validation -> search` edge introduces no cycle and still inverts the pipeline
#: direction, which is exactly what slipped through when the threshold calibration was
#: first written.
ALLOWED = {
    "dsl": set(),
    "backtesting": set(),
    "data": {"dsl"},
    "search": {"backtesting", "data", "dsl"},
    "validation": {"backtesting", "dsl", "data"},
    # `data` added 2026-08-15: the ensemble reads its market context from
    # `data/market.py` rather than computing a second definition of dispersion.
    "ensemble": {"backtesting", "data", "dsl"},
    "library": {"backtesting", "data", "dsl", "search", "validation"},
    # `ensemble`, `backtesting`, `validation` added 2026-08-16: Tier 2 is a statement
    # about the combined net forecast, so composing it touches all three. No package
    # could, which is why the pipeline's final stage sat unwired while every component of
    # it existed. See the 2026-08-16 amendment in CONFORMANCE.md section 3.
    "research": {
        "backtesting",
        "data",
        "dsl",
        "ensemble",
        "library",
        "search",
        "validation",
    },
}


def test_the_import_graph_matches_the_declared_contract():
    """Every edge is one CONFORMANCE.md §3 permits. Undeclared edges are the finding."""
    graph = _import_graph()
    for package, allowed in ALLOWED.items():
        undeclared = graph[package] - allowed
        assert not undeclared, (
            f"{package} imports {sorted(undeclared)}, which CONFORMANCE.md §3 does not permit"
        )


def test_the_language_layer_depends_on_nothing():
    """`dsl` is the bottom of the stack; anything it imports would be a layering error."""
    assert _import_graph()["dsl"] == set()


def test_simulation_does_not_depend_on_validation():
    """`backtesting` simulates trading. Deciding whether an alpha is real is a different
    job, and mixing them is what forced the two packages to import each other."""
    assert _import_graph()["backtesting"] == set()
