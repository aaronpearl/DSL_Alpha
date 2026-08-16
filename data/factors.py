"""Fama-French factor returns.

Lives in `data/` because that is what it is: an external reference series fetched and
cached, exactly like the VIX. It sat in `validation/` while only validation used it, and
then the search began scoring factor residuals — which made `research` import
`validation` to load a file, an edge CONFORMANCE.md §3 does not permit and one that
inverts the pipeline direction for no reason.

Attribution answers a question the information coefficient cannot: is this alpha
finding something, or is it re-expressing a risk premium that has been documented for
thirty years? A signal that loads heavily on HML is a value tilt with extra steps, and
paying for it as alpha means paying for beta.

Six series are used — the five-factor model plus momentum. Momentum ships separately
from French's five-factor file but matters most here, because a great deal of what a
price-based DSL can express is some flavour of momentum or reversal.

Returns arrive as daily percentages and are converted to decimals on load.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import requests

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FIVE_FACTOR_URL = f"{BASE}/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOMENTUM_URL = f"{BASE}/F-F_Momentum_Factor_daily_CSV.zip"

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
FACTOR_CACHE = CACHE_DIR / "ff_factors.parquet"

#: Market, size, value, profitability, investment, momentum.
FACTOR_COLUMNS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
USER_AGENT = "DSL_Alpha research (aaronpearlman45@gmail.com)"


class FactorError(Exception):
    """Factor data could not be retrieved or parsed."""


def _download_csv(url: str) -> list[str]:
    response = requests.get(url, timeout=90, headers={"User-Agent": USER_AGENT})
    if response.status_code != 200:
        raise FactorError(f"{url} returned HTTP {response.status_code}")
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    return archive.read(archive.namelist()[0]).decode("latin-1").splitlines()


def _parse(lines: list[str]) -> pd.DataFrame:
    """Extract the daily block from a French CSV.

    The files carry prose headers and sometimes a trailing annual section, so rows are
    selected by shape — an 8-digit date — rather than by counting header lines.
    """
    records = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not (parts[0].isdigit() and len(parts[0]) == 8):
            continue
        try:
            values = [float(p) for p in parts[1:]]
        except ValueError:
            continue
        records.append((parts[0], values))
    if not records:
        raise FactorError("no daily rows found in factor file")

    header = next(
        (
            [p.strip() for p in line.split(",")[1:] if p.strip()]
            for line in lines
            if line.startswith(",") and any(c.isalpha() for c in line)
        ),
        None,
    )
    width = len(records[0][1])
    columns = header[:width] if header and len(header) >= width else [f"f{i}" for i in range(width)]
    frame = pd.DataFrame(
        [r[1] for r in records],
        index=pd.to_datetime([r[0] for r in records], format="%Y%m%d"),
        columns=columns,
    )
    return frame / 100.0  # French publishes percentages


def fetch_factors(cache: Path = FACTOR_CACHE, refresh: bool = False) -> pd.DataFrame:
    """Daily factor returns as decimals, cached locally."""
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    five = _parse(_download_csv(FIVE_FACTOR_URL))
    momentum = _parse(_download_csv(MOMENTUM_URL))
    momentum.columns = ["Mom"] + list(momentum.columns[1:])

    factors = five.join(momentum[["Mom"]], how="left").sort_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    factors.to_parquet(cache, compression="zstd")
    return factors


def align_factors(
    factors: pd.DataFrame,
    index: pd.DatetimeIndex,
    columns: Sequence[str] = FACTOR_COLUMNS,
) -> pd.DataFrame:
    """Restrict factors to the panel's dates, keeping only those actually available."""
    available = [c for c in columns if c in factors.columns]
    if not available:
        raise FactorError(f"none of {columns} present; got {list(factors.columns)}")
    return factors.reindex(index)[available]
