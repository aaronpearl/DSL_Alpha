"""Synthetic panels for DSL evaluation tests.

Deterministic and small, so operator semantics can be checked against answers worked
out by hand rather than against whatever the data happens to do.
"""

import datetime
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.returns import forward_returns
from data.derived import with_derived
from data.factors import FACTOR_COLUMNS
from data.panels import PanelSet, save_panels
from data.panels_io import PRICE_FIELDS
from data.publish import publish_development
from dsl import Context
from library import LibraryError
from search.scoring import Scoring

N_DATES = 120
# Sized to resemble a real sector cross-section. With only a handful of names per
# sector, discrete cs_rank values go constant over a rolling window and ts_corr of
# ranks becomes undefined far more often than it would on the real universe, where
# sectors average roughly 45 members.
SECTORS = ["Industrials", "Financials", "Energy", "Health Care", "Information Technology"]
NAMES_PER_SECTOR = 16


def pytest_addoption(parser: pytest.Parser) -> None:
    """Expose a fail-closed switch for the required PostgreSQL verification lane."""
    parser.addoption(
        "--no-skip-postgres",
        action="store_true",
        help="fail instead of skipping when the PostgreSQL test database is unavailable",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--no-skip-postgres"):
        os.environ["REQUIRE_POSTGRES_TESTS"] = "1"


def make_context(seed: int = 0, n_dates: int = N_DATES, min_names: int = 5) -> Context:
    rng = np.random.default_rng(seed)
    tickers = [f"{s[:3].upper()}{i}" for s in SECTORS for i in range(NAMES_PER_SECTOR)]
    # freq is dropped deliberately: panels built from vendor data never carry one,
    # and parquet does not round-trip it.
    dates = pd.DatetimeIndex(list(pd.bdate_range("2004-01-01", periods=n_dates)))

    steps = rng.normal(0.0005, 0.02, size=(n_dates, len(tickers)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=dates, columns=tickers)
    spread = pd.DataFrame(rng.uniform(0.001, 0.02, close.shape), index=dates, columns=tickers)

    panels = {
        "close": close,
        # A real open gaps from the prior close. Setting it equal to that close made
        # every overnight return exactly zero, which normalises to all-NaN and would
        # have quietly made the overnight features untestable.
        "open": (close.shift(1) * (1 + rng.normal(0, 0.004, close.shape))).fillna(close.iloc[0]),
        # Deliberately asymmetric around the close. Making the bar symmetric drives
        # every money-flow multiplier to exactly zero, which silently made CMF — and
        # anything else keyed on where the close sits inside the bar — untestable.
        "high": close * (1 + spread),
        "low": close * (1 - spread * 0.6),
        "volume": pd.DataFrame(
            rng.lognormal(13, 0.5, close.shape).round(), index=dates, columns=tickers
        ),
    }
    panels["dollar_volume"] = close * panels["volume"]
    # Derived exactly as `load_context` does it, so a test context and a real one offer
    # the DSL the same feature set. Without this every test would be blind to half of it.
    panels = with_derived(panels)
    market = {"vix": pd.Series(rng.uniform(10, 35, n_dates), index=dates, name="vix")}
    sectors = pd.DataFrame(
        [[s for s in SECTORS for _ in range(NAMES_PER_SECTOR)]] * n_dates,
        index=dates,
        columns=tickers,
    )
    return Context(panels=panels, market=market, sectors=sectors, min_names_per_sector=min_names)


def scoring_for(ctx: Context, horizon: int = 5, aligned: np.ndarray | None = None) -> Scoring:
    """A run's scoring inputs. `aligned` holds one factor row per date of `ctx`."""
    close = ctx.panels["close"]
    return Scoring(
        objective="raw_ic" if aligned is None else "factor_residual",
        horizon=horizon,
        labels=forward_returns(close, horizon),
        daily=forward_returns(close, 1),
        factors=aligned,
    )


def recorded(rows: pd.DataFrame) -> list[dict]:
    """Rows as `recorded_verdicts` gives them, usable by any study unless they say otherwise."""
    usable = {
        "accepted": True,
        "segment": "validation",
        "judgement_id": 1,
        "horizon": 5,
        "first_session": datetime.date(2000, 1, 4),
        "offered_before": datetime.date(2000, 1, 4),
    }
    found = [{**usable, **row} for row in rows.to_dict("records")]
    return [{"last_session": row["judged_through"], **row} for row in found]


def released(ctx: Context, directory: Path, as_of: str = "2026-01-01") -> Path:
    """A full release of `ctx`, as `data.release` leaves it, with every date it has."""
    return save_panels(
        PanelSet(
            panels={name: ctx.panels[name] for name in PRICE_FIELDS},
            market={"vix": ctx.market["vix"]},
            sectors=ctx.sectors,
            as_of=pd.Timestamp(as_of),
            data_quality_report={"summary": {"release_passed": True, "compared": 50}},
        ),
        directory,
    )


def published(ctx: Context, directory: Path, factors: pd.DataFrame | None = None) -> Path:
    """What `data.publish` makes of that release: the snapshot research reads."""
    if factors is None:
        factors = pd.DataFrame(0.0, index=ctx.index, columns=FACTOR_COLUMNS)
    full = released(ctx, directory / "full")
    factors.to_parquet(directory / "factors.parquet")
    # One name leaves in the panel's time, one after it, and one joins after it.
    names, late = list(ctx.columns), pd.Timestamp("2022-02-01")
    pd.DataFrame(
        {
            "ticker": [*names, "LATER"],
            "start_date": [pd.Timestamp("2004-01-01")] * len(names) + [late],
            "end_date": [ctx.index[len(ctx.index) // 2], late] + [pd.NaT] * (len(names) - 1),
        }
    ).to_csv(directory / "membership.csv", index=False)
    tables = [directory / name for name in ("factors.parquet", "membership.csv")]
    return publish_development(full, *tables, directory / "development")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every download in this repository goes through `requests`, and none belongs in a test."""

    def refuse(self, method, url, **kwargs):
        raise AssertionError(f"a test tried to download {url}")

    monkeypatch.setattr("requests.sessions.Session.request", refuse)


@pytest.fixture
def make_ctx():
    """Factory, for tests that need a differently-shaped panel."""
    return make_context


@pytest.fixture
def ctx() -> Context:
    return make_context()


@pytest.fixture
def tickers(ctx) -> list[str]:
    return list(ctx.columns)


@pytest.fixture
def dsl_context() -> Context:
    """A longer panel, so walk-forward folds and IC series have room."""
    return make_context(seed=7, n_dates=600)


TABLES = (
    "alpha_correlation",
    "verdict",
    "judgement",
    "evaluation",
    "search_result",
    "search_run",
    "alpha",
    "data_snapshot",
)


#: Tests truncate, so they must never touch the working library. Overridable for CI.
TEST_DSN = os.environ.get("DSL_ALPHA_TEST_DSN", "postgresql:///dsl_alpha_test")


@pytest.fixture
def conn(request):
    """A clean library per test, in a database reserved for tests.

    The store commits inside each `record_*` call, so wrapping a test in a transaction
    and rolling back isolates nothing — the rows are already durable. Truncating is what
    actually gives each test an empty database, which is exactly why this must point at
    a separate database: pointed at the working library, running the suite would destroy
    every alpha ever found.
    """
    if request.node.get_closest_marker("postgres") is None:
        # Asked for at run time, so the hook below did not see it. In the fast lane it would
        # be skipped for want of a database, and in the database lane nobody would select it.
        pytest.fail("a test that uses `conn` needs the marker `postgres`")
    pytest.importorskip("psycopg")
    from library import connect, create_schema

    try:
        connection = connect(TEST_DSN)
    except LibraryError as exc:
        if os.environ.get("REQUIRE_POSTGRES_TESTS") == "1":
            pytest.fail(f"required PostgreSQL test database unavailable: {exc}")
        pytest.skip(f"no PostgreSQL test database available: {exc}")
    try:
        create_schema(connection)
        connection.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
        connection.commit()
        yield connection
    finally:
        connection.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
        connection.commit()
        connection.close()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Classify every test using the destructive PostgreSQL fixture into its CI lane."""
    marker = pytest.mark.postgres
    for item in items:
        if "conn" in getattr(item, "fixturenames", ()):
            item.add_marker(marker)
