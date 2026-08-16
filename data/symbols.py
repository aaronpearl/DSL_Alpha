"""Resolving a point-in-time ticker to the symbol Tiingo files its history under.

The universe is keyed on the ticker a name traded under at the time; Tiingo is keyed
on the symbol it uses today. Two corrections bridge them:

1. **Separator.** Wikipedia writes class shares as ``BRK.B``; Tiingo expects ``BRK-B``.
2. **Renames.** When a company changes ticker, Tiingo files the whole history under the
   new symbol and the old one returns nothing.

Only *renames* are mapped — cases where the listed entity continued and merely changed
symbol. Acquisitions are deliberately left unmapped even when the acquirer has plenty of
history, because that history belongs to a different company: ``TYC`` -> ``JCI`` would
splice Johnson Controls' returns onto Tyco, and ``NYX`` -> ``ICE`` would do the same with
IntercontinentalExchange. A name with no data is visibly absent; a name carrying another
company's prices is not.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

REFERENCE_DIR = Path(__file__).parent / "reference"
SYMBOL_MAP = REFERENCE_DIR / "symbol_map.csv"


def normalize_separator(ticker: str) -> str:
    """``BRK.B`` -> ``BRK-B``. Tiingo uses a dash for share classes."""
    return ticker.replace(".", "-")


def load_symbol_map() -> dict[str, str]:
    """Committed ticker -> Tiingo symbol overrides."""
    if not SYMBOL_MAP.exists():
        return {}
    df = pd.read_csv(SYMBOL_MAP, dtype=str).fillna("")
    return {
        str(row["ticker"]): str(row["tiingo_symbol"])
        for _, row in df.iterrows()
        if row["ticker"] and row["tiingo_symbol"]
    }


def resolve(ticker: str, overrides: dict[str, str] | None = None) -> str:
    """The symbol to request from Tiingo for a given universe ticker."""
    overrides = load_symbol_map() if overrides is None else overrides
    return overrides.get(ticker) or normalize_separator(ticker)


def resolve_all(tickers: Iterable[str], overrides: dict[str, str] | None = None) -> dict[str, str]:
    overrides = load_symbol_map() if overrides is None else overrides
    return {t: resolve(t, overrides) for t in tickers}
