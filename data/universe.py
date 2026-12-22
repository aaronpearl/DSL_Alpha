"""Point-in-time S&P 500 universe and sector reference data.

Membership is reconstructed backwards from the current Wikipedia component list
by reverse-applying the logged index changes. Sectors are resolved through three
tiers of decreasing confidence, every row carrying a `source` tag:

    manual                hand-curated override file, wins over everything
    suggested_unverified  override-file row awaiting human review
    wikipedia_gics        exact GICS sector, current index members only

SEC SIC lookups are never written into the sector table. They are emitted as
`edgar_sic_suggested` rows in the gap report for confirmation, because two-digit
SIC groups do not align with GICS and because EDGAR resolves a ticker to its
current registrant, so a recycled ticker returns a different issuer entirely.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .sic_gics import GICS_SECTORS, sic_to_sector

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# SEC's acceptable-use policy requires a contact address in the User-Agent.
USER_AGENT = "DSL_Alpha research (aaronpearlman45@gmail.com)"

REFERENCE_DIR = Path(__file__).parent / "reference"
CACHE_DIR = Path(__file__).parent / "cache"
MANUAL_SECTORS = REFERENCE_DIR / "sectors_manual.csv"
SECTOR_TABLE = REFERENCE_DIR / "sp500_sectors.csv"
MEMBERSHIP_TABLE = REFERENCE_DIR / "sp500_membership.csv"
SECTOR_GAPS = REFERENCE_DIR / "sector_gaps.csv"
TICKER_RENAMES = REFERENCE_DIR / "ticker_renames.csv"

START_DATE = pd.Timestamp("2004-01-01")

_MANUAL_COLUMNS = ["ticker", "sector", "valid_from", "valid_to", "source", "note"]


def fetch_sp500_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch the current-components and index-changes tables from Wikipedia."""
    html = requests.get(WIKI_URL, headers={"User-Agent": USER_AGENT}, timeout=30).text
    tables = pd.read_html(io.StringIO(html))
    current = tables[0].rename(
        columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector", "CIK": "cik"}
    )[["ticker", "name", "sector", "cik"]]

    changes = tables[1].copy()
    changes.columns = ["date", "add_ticker", "add_name", "rem_ticker", "rem_name", "reason", "_"]
    changes = changes.drop(columns="_")
    changes["date"] = pd.to_datetime(changes["date"], format="mixed", errors="coerce")
    changes = changes.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return current, changes


def reconstruct_membership(
    current: pd.DataFrame, changes: pd.DataFrame, start: pd.Timestamp = START_DATE
) -> pd.DataFrame:
    """Reconstruct point-in-time membership as (ticker, start_date, end_date) intervals.

    `end_date` is NaT for tickers still in the index. Walks backwards from the
    current member list to recover the membership set at `start`, then forwards
    again emitting intervals.
    """
    as_of = pd.Timestamp.today().normalize()
    members = set(current["ticker"])

    # Reverse-apply every change after `start` to recover membership at `start`.
    for _, r in changes[changes["date"] > start].sort_values("date", ascending=False).iterrows():
        if pd.notna(r["add_ticker"]):
            members.discard(r["add_ticker"])
        if pd.notna(r["rem_ticker"]):
            members.add(r["rem_ticker"])

    open_since = {t: start for t in members}
    intervals: list[dict[str, Any]] = []

    for _, r in changes[changes["date"] > start].iterrows():
        d = r["date"]
        if pd.notna(r["rem_ticker"]) and r["rem_ticker"] in open_since:
            intervals.append(
                {
                    "ticker": r["rem_ticker"],
                    "start_date": open_since.pop(r["rem_ticker"]),
                    "end_date": d,
                }
            )
        if pd.notna(r["add_ticker"]) and r["add_ticker"] not in open_since:
            open_since[r["add_ticker"]] = d

    intervals.extend(
        {"ticker": t, "start_date": s, "end_date": pd.NaT} for t, s in open_since.items()
    )
    out = pd.DataFrame(intervals).sort_values(["ticker", "start_date"]).reset_index(drop=True)
    out.attrs["as_of"] = as_of
    return out


_NAME_NOISE = {
    "the",
    "inc",
    "corp",
    "corporation",
    "co",
    "company",
    "companies",
    "ltd",
    "plc",
    "holdings",
    "holding",
    "group",
    "international",
    "class",
    "cl",
    "a",
    "b",
    "usa",
    "us",
    "llc",
    "lp",
    "trust",
    "new",
}


def _name_tokens(name: str) -> set[str]:
    cleaned = "".join(c if c.isalnum() or c.isspace() else " " for c in str(name).lower())
    return {w for w in cleaned.split() if w and w not in _NAME_NOISE}


def _names_match(a: str, b: str, threshold: float = 0.6) -> bool:
    """True if two company names plausibly refer to the same issuer.

    Scored symmetrically against the *longer* name. A single shared token would
    otherwise pair "ADC Telecommunications" with "ADC Therapeutics" and "Anadarko
    Petroleum" with "ARKO Petroleum"; scoring against the shorter name would
    additionally let any one-word name match a longer superset ("Beam" against
    "Beam Therapeutics"). Both are distinct issuers on a recycled ticker.
    """
    ta, tb = _name_tokens(a), _name_tokens(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / max(len(ta), len(tb)) >= threshold


def _edgar_sic_suggestions(names_by_ticker: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Suggest GICS sectors via SEC EDGAR SIC codes. Cached on disk.

    EDGAR's ticker->CIK file maps to the *current* registrant, so a ticker that
    was delisted and later reissued resolves to a different company entirely
    (BEAM: Beam Inc. vs Beam Therapeutics). Every hit is therefore name-checked
    against the issuer Wikipedia recorded, and mismatches are discarded.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "edgar_sic.json"
    known: dict[str, dict[str, Any]] = json.loads(cache.read_text()) if cache.exists() else {}

    headers = {"User-Agent": USER_AGENT}
    lookup = requests.get(EDGAR_TICKERS_URL, headers=headers, timeout=30).json()
    cik_by_ticker = {v["ticker"]: v["cik_str"] for v in lookup.values()}

    for t in names_by_ticker:
        if t in known or t not in cik_by_ticker:
            continue
        try:
            payload = requests.get(
                EDGAR_SUBMISSIONS_URL.format(cik=cik_by_ticker[t]), headers=headers, timeout=30
            ).json()
            known[t] = {"sic": payload.get("sic", ""), "edgar_name": payload.get("name", "")}
        except (requests.RequestException, ValueError):
            known[t] = {"sic": "", "edgar_name": ""}
        time.sleep(0.12)  # SEC allows 10 req/s; stay comfortably under.

    cache.write_text(json.dumps(known, indent=0, sort_keys=True))

    out = {}
    for t, expected in names_by_ticker.items():
        rec = known.get(t)
        if not rec:
            continue
        sector = sic_to_sector(rec.get("sic"))
        if not sector or not _names_match(expected, rec.get("edgar_name", "")):
            continue
        out[t] = {
            "sector": sector,
            "sic": rec.get("sic", ""),
            "edgar_name": rec.get("edgar_name", ""),
        }
    return out


def _load_manual() -> pd.DataFrame:
    if not MANUAL_SECTORS.exists():
        return pd.DataFrame(columns=_MANUAL_COLUMNS)
    df = pd.read_csv(MANUAL_SECTORS, dtype=str).fillna("")
    bad = set(df.loc[df["sector"] != "", "sector"]) - GICS_SECTORS
    if bad:
        raise ValueError(f"{MANUAL_SECTORS} contains non-GICS sectors: {sorted(bad)}")
    return df


def company_names(current: pd.DataFrame, changes: pd.DataFrame) -> dict[str, str]:
    """Best-known issuer name per ticker, for name-checking and manual review."""
    names = dict(zip(current["ticker"], current["name"], strict=True))
    for tcol, ncol in (("add_ticker", "add_name"), ("rem_ticker", "rem_name")):
        pairs = changes[[tcol, ncol]].dropna()
        for t, n in zip(pairs[tcol], pairs[ncol], strict=True):
            names.setdefault(t, n)
    return names


def build_sector_table(
    current: pd.DataFrame,
    changes: pd.DataFrame,
    membership: pd.DataFrame,
    use_edgar: bool = True,
    manual: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the tiered sector table. Returns (resolved, gaps).

    Only `manual` and `wikipedia_gics` rows are authoritative. EDGAR SIC lookups
    are emitted as *suggestions* in the gap file for human confirmation, never
    written straight into the sector table: two-digit SIC groups are too coarse
    to separate Health Care from Information Technology reliably, and a wrong
    sector silently breaks the sector-neutrality invariant for that name.

    Sectors carry `valid_from`/`valid_to` so the schema is time-varying from the
    outset, but automatically-resolved rows span all of history — see `docs/spec/data.md`
    on the 2018 Communication Services discontinuity.
    """
    manual = _load_manual() if manual is None else manual
    manual_filled = manual[manual["sector"] != ""].copy()
    # Rows may declare their own provenance (e.g. suggested_unverified for a model-
    # supplied fill awaiting review); only unlabelled rows count as hand-verified.
    if len(manual_filled):
        manual_filled["source"] = manual_filled["source"].replace("", "manual")
    rows = [manual_filled] if len(manual_filled) else []
    claimed = set(manual_filled["ticker"])

    wiki = current[~current["ticker"].isin(claimed)][["ticker", "sector"]].copy()
    wiki["source"] = "wikipedia_gics"
    rows.append(wiki)
    claimed |= set(wiki["ticker"])

    resolved = pd.concat(rows, ignore_index=True)
    for col in ("valid_from", "valid_to"):
        if col not in resolved:
            resolved[col] = pd.NaT
        resolved[col] = pd.to_datetime(resolved[col].replace("", None), errors="coerce")
    resolved = resolved[["ticker", "sector", "valid_from", "valid_to", "source"]]
    resolved = resolved.sort_values(["ticker", "valid_from"]).reset_index(drop=True)

    names = company_names(current, changes)
    gaps = (
        membership[~membership["ticker"].isin(claimed)][["ticker", "start_date", "end_date"]]
        .drop_duplicates("ticker")
        .reset_index(drop=True)
    )
    gaps["name"] = gaps["ticker"].map(names).fillna("")

    suggestions = (
        _edgar_sic_suggestions({t: names.get(t, "") for t in gaps["ticker"]}) if use_edgar else {}
    )
    gaps["sector"] = gaps["ticker"].map(lambda t: suggestions.get(t, {}).get("sector", ""))
    gaps["sic"] = gaps["ticker"].map(lambda t: suggestions.get(t, {}).get("sic", ""))
    gaps["edgar_name"] = gaps["ticker"].map(lambda t: suggestions.get(t, {}).get("edgar_name", ""))
    gaps["source"] = gaps["sector"].map(lambda s: "edgar_sic_suggested" if s else "")
    gaps["note"] = gaps["sector"].map(
        lambda s: (
            "VERIFY suggested sector, then move row to sectors_manual.csv"
            if s
            else "FILL IN: GICS sector required"
        )
    )
    return resolved, gaps[
        [
            "ticker",
            "name",
            "start_date",
            "end_date",
            "sector",
            "sic",
            "edgar_name",
            "source",
            "note",
        ]
    ]


def check_membership(current: pd.DataFrame, membership: pd.DataFrame) -> list[str]:
    """Return tickers whose membership is still open but absent from today's index.

    A nonempty result means the Wikipedia changes table is missing a removal —
    the reconstruction would keep a delisted name in the universe forever.
    """
    open_now = set(membership.loc[membership["end_date"].isna(), "ticker"])
    return sorted(open_now - set(current["ticker"]))


def build_reference_data(use_edgar: bool = True) -> None:
    """Refresh every reference table on disk and report coverage."""
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    current, changes = fetch_sp500_tables()
    membership = reconstruct_membership(current, changes)
    resolved, gaps = build_sector_table(current, changes, membership, use_edgar=use_edgar)

    membership.to_csv(MEMBERSHIP_TABLE, index=False)
    resolved.to_csv(SECTOR_TABLE, index=False)
    gaps.to_csv(SECTOR_GAPS, index=False)

    total = membership["ticker"].nunique()
    suggested = int((gaps["sector"] != "").sum())
    print(f"membership: {total} tickers, {len(membership)} intervals since {START_DATE.date()}")
    print(f"sectors authoritative: {len(resolved)} / {total}")
    print(resolved["source"].value_counts().to_string())
    print(f"gaps: {len(gaps)} ({suggested} with an EDGAR suggestion to verify) -> {SECTOR_GAPS}")

    orphans = check_membership(current, membership)
    if orphans:
        names = company_names(current, changes)
        pd.DataFrame(
            {
                "old_ticker": orphans,
                "name": [names.get(t, "") for t in orphans],
                "new_ticker": "",
                "effective_date": "",
                "note": "FILL IN: ticker rename, or leave blank if genuinely delisted",
            }
        ).to_csv(TICKER_RENAMES, index=False)
        print(f"\nWARNING: {len(orphans)} tickers open but absent from today's index: {orphans}")
        print(f"Almost certainly renames, which the changes table does not log -> {TICKER_RENAMES}")


if __name__ == "__main__":
    build_reference_data()
