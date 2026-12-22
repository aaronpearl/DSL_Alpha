"""Synthetic panels for DSL evaluation tests.

Deterministic and small, so operator semantics can be checked against answers worked
out by hand rather than against whatever the data happens to do.
"""

import os

import numpy as np
import pandas as pd
import pytest

from backtesting.returns import forward_returns
from data.derived import with_derived
from dsl import Context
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
    dates = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n_dates)))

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


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Classify every test using the destructive PostgreSQL fixture into its CI lane."""
    marker = pytest.mark.postgres
    for item in items:
        if "conn" in getattr(item, "fixturenames", ()):
            item.add_marker(marker)
