"""Download the point-in-time universe into the local raw store.

Run as ``python -m data.ingest``. Storing everything locally is not a caching
convenience: Tiingo restates history on every corporate action, so an alpha scored in
January and rescored in June sees different inputs unless the panel is pinned. The
genetic algorithm also cannot have a network call inside its fitness function.
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests

from .panels import load_membership
from .symbols import resolve_all
from .tiingo import CACHE_DIR, load_dotenv, refresh


def ingest_universe(cache_dir: Path = CACHE_DIR, limit: int | None = None) -> dict[str, int]:
    load_dotenv()
    tickers = sorted(load_membership()["ticker"].unique())
    if limit:
        tickers = tickers[:limit]
    symbols = resolve_all(tickers)

    session = requests.Session()
    tally: dict[str, int] = {"ok": 0, "empty": 0, "error": 0}
    missing: list[str] = []

    for i, ticker in enumerate(tickers, 1):
        result = refresh(symbols[ticker], session=session, cache_dir=cache_dir)
        tally[result.status] = tally.get(result.status, 0) + 1
        if result.status != "ok":
            missing.append(f"{ticker}->{symbols[ticker]}")
        if i % 50 == 0 or i == len(tickers):
            print(
                f"{i}/{len(tickers)}  ok={tally['ok']} empty={tally['empty']} err={tally['error']}",
                flush=True,
            )

    if missing:
        print(f"\nno data for {len(missing)} tickers:", flush=True)
        print("  " + ", ".join(missing), flush=True)
    return tally


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    ingest_universe(limit=limit)
