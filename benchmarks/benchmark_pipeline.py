"""Deterministic performance smoke tests for the research pipeline.

Run with ``python -m benchmarks.benchmark_pipeline --output benchmark.json``. Pass a
previous result with ``--baseline`` to fail when any wall-time or peak-memory metric
regresses by more than the configured tolerance. The checksums make a faster result
inadmissible when its numerical output changed.
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtesting import PortfolioConfig, run_backtest
from backtesting.metrics import rank_ic_within_sector
from backtesting.returns import forward_returns
from dsl import Context, evaluate_alpha, parse
from search.fitness import evaluate_fitness
from search.scoring import build_scoring
from validation.significance import significance


@dataclass(frozen=True)
class Measurement:
    seconds: float
    peak_mb: float
    checksum: float


def synthetic_context(seed: int = 7, dates: int = 320, names: int = 40) -> Context:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-01", periods=dates)
    columns = pd.Index([f"S{i:03d}" for i in range(names)])
    returns = rng.normal(0.0002, 0.012, size=(dates, names))
    close = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=index, columns=columns)
    volume = pd.DataFrame(rng.lognormal(14, 0.5, size=(dates, names)), index=index, columns=columns)
    sectors = pd.DataFrame(np.tile(np.arange(names) % 8, (dates, 1)), index=index, columns=columns)
    return Context(
        panels={"close": close, "volume": volume, "dollar_volume": close * volume},
        market={},
        sectors=sectors,
        min_names_per_sector=4,
    )


def measure(operation: Callable[[], float], repeats: int = 1) -> Measurement:
    samples: list[float] = []
    checksum = float("nan")
    peak = 0
    for _ in range(repeats):
        tracemalloc.start()
        started = time.perf_counter()
        checksum = float(operation())
        samples.append(time.perf_counter() - started)
        _, current_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak = max(peak, current_peak)
    return Measurement(
        seconds=float(np.median(samples)), peak_mb=peak / 1_000_000, checksum=checksum
    )


def run(quick: bool = False, snapshot: Path | None = None) -> dict[str, Any]:
    ctx = synthetic_context(dates=220 if quick else 500, names=40 if quick else 80)
    close = ctx.panels["close"]
    dollar_volume = ctx.panels["dollar_volume"]
    fwd = forward_returns(close, 5)
    scoring = build_scoring(ctx, "raw_ic", 5)
    expression = parse("cs_rank(ts_returns(close, 20))")

    def operator_evaluation() -> float:
        signal = evaluate_alpha(expression, ctx)
        return float(np.nansum(signal.to_numpy(dtype=float)))

    signal = evaluate_alpha(expression, ctx)

    def candidate_scoring() -> float:
        candidates = (
            expression,
            parse("cs_rank(ts_mean(volume, 20))"),
            parse("cs_rank(ts_std(close, 10))"),
        )
        scores = [evaluate_fitness(candidate, ctx, scoring) for candidate in candidates]
        return sum(score.value if score.viable else -1.0 for score in scores)

    def validation_resampling() -> float:
        ic = rank_ic_within_sector(signal, fwd, ctx.sectors, min_names=4)
        return sum(high - low for low, high in significance(ic, 5).intervals.values())

    def portfolio_backtest() -> float:
        result = run_backtest(
            signal,
            close,
            dollar_volume,
            sectors=ctx.sectors,
            config=PortfolioConfig(capital=1_000_000, max_weight=0.10),
        )
        return float(result.returns.sum())

    repeats = 1 if quick else 3
    measurements = {
        "operator_evaluation": measure(operator_evaluation, repeats),
        "candidate_throughput": measure(candidate_scoring, repeats),
        "validation_resampling": measure(validation_resampling, repeats),
        "portfolio_backtest": measure(portfolio_backtest, repeats),
    }

    if snapshot is not None:
        from data.panels_io import load_context

        measurements["panel_load"] = measure(
            lambda: float(len(load_context(snapshot).index)), repeats
        )

    return {
        "schema_version": 1,
        "seed": 7,
        "quick": quick,
        "measurements": {name: asdict(value) for name, value in measurements.items()},
    }


def compare(result: dict[str, Any], baseline: dict[str, Any], tolerance: float) -> list[str]:
    failures: list[str] = []
    for name, current in result["measurements"].items():
        previous = baseline.get("measurements", {}).get(name)
        if previous is None:
            continue
        if not np.isclose(current["checksum"], previous["checksum"], equal_nan=True, rtol=1e-10):
            failures.append(f"{name}: numerical checksum changed")
            continue
        for metric in ("seconds", "peak_mb"):
            allowed = previous[metric] * (1.0 + tolerance)
            if current[metric] > allowed:
                failures.append(f"{name}: {metric} {current[metric]:.4g} exceeds {allowed:.4g}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.10)
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")

    result = run(quick=args.quick, snapshot=args.snapshot)
    encoded = json.dumps(result, indent=2, sort_keys=True)
    print(encoded)
    if args.output:
        args.output.write_text(encoded + "\n")
    if args.baseline:
        failures = compare(result, json.loads(args.baseline.read_text()), args.tolerance)
        if failures:
            raise SystemExit("benchmark regression:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    main()
