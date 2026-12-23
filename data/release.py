"""Build and release a snapshot only after independent price validation."""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from .crosscheck import (
    cross_check,
    report_payload,
    require_release_quality,
    sample_tickers,
)
from .panels import build_panels, save_panels
from .symbols import resolve
from .tiingo import read_stored


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m data.release",
        description="Build, cross-check, and atomically publish a panel snapshot.",
    )
    parser.add_argument("--sample", type=int, default=50, help="independent-source sample size")
    parser.add_argument("--seed", type=int, default=0, help="deterministic sample seed")
    args = parser.parse_args()
    if args.sample < 10:
        parser.error("--sample must be at least 10")

    panels = build_panels()
    closes = panels.panels["close"]
    tickers = sample_tickers(closes, n=args.sample, seed=args.seed)
    cash_action_dates: dict[str, pd.DatetimeIndex] = {}
    for ticker in tickers:
        raw = read_stored(resolve(ticker))
        if raw is not None and "divCash" in raw:
            cash = pd.to_numeric(raw["divCash"], errors="coerce").fillna(0.0)
            cash_action_dates[ticker] = pd.DatetimeIndex(raw.index[cash.ne(0.0)])
    results = cross_check(closes, tickers, cash_action_dates=cash_action_dates)
    report = report_payload(
        results,
        snapshot=panels.as_of.date().isoformat(),
        seed=args.seed,
    )
    require_release_quality(report)
    target = save_panels(replace(panels, data_quality_report=report))
    print(f"released {target} after {len(results)} independent price checks")
    print("research reads it after `python -m data.publish`")


if __name__ == "__main__":
    main()
