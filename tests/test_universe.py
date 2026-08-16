"""Tests for point-in-time universe and sector reference data.

Network-free: the Wikipedia/EDGAR fixtures are constructed inline so CI never
depends on a live scrape or an API key.
"""

import pandas as pd
import pytest

from data.sic_gics import GICS_SECTORS, sic_to_sector
from data.universe import (
    _MANUAL_COLUMNS,
    _names_match,
    build_sector_table,
    check_membership,
    company_names,
    reconstruct_membership,
)


def test_committed_membership_has_no_vendor_identity_collisions():
    """A renamed issuer may change columns, but cannot exist twice on the same date."""
    from data.panels import load_membership, symbol_identity_collisions
    from data.symbols import resolve_all

    membership = load_membership()
    tickers = sorted(set(membership["ticker"]))
    dates = pd.bdate_range("2004-01-01", "2026-12-31")
    collisions = symbol_identity_collisions(
        membership, dates, pd.Index(tickers), resolve_all(tickers)
    )
    assert collisions == []


START = pd.Timestamp("2004-01-01")

# Explicit empty override, so tests never read the real reference file from disk.
NO_MANUAL = pd.DataFrame(columns=_MANUAL_COLUMNS)


@pytest.fixture
def current():
    return pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "name": ["Alpha Corp", "Beta Inc", "Gamma Co"],
            "sector": ["Industrials", "Financials", "Energy"],
            "cik": [1, 2, 3],
        }
    )


@pytest.fixture
def changes():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-01-01", "2015-01-01"]),
            "add_ticker": ["CCC", None],
            "add_name": ["Gamma Co", None],
            "rem_ticker": ["DDD", "EEE"],
            "rem_name": ["Delta Ltd", "Epsilon Group"],
            "reason": ["acquired", "acquired"],
        }
    )


def test_reconstruct_membership_recovers_departed_names(current, changes):
    m = reconstruct_membership(current, changes, start=START)
    assert set(m["ticker"]) == {"AAA", "BBB", "CCC", "DDD", "EEE"}


def test_departed_members_have_closed_intervals(current, changes):
    m = reconstruct_membership(current, changes, start=START).set_index("ticker")
    assert m.loc["DDD", "end_date"] == pd.Timestamp("2010-01-01")
    assert m.loc["EEE", "end_date"] == pd.Timestamp("2015-01-01")
    assert pd.isna(m.loc["AAA", "end_date"])


def test_added_member_starts_at_addition_not_history_start(current, changes):
    """CCC joined in 2010; it must not appear in the 2004 cross-section."""
    m = reconstruct_membership(current, changes, start=START).set_index("ticker")
    assert m.loc["CCC", "start_date"] == pd.Timestamp("2010-01-01")


def test_check_membership_flags_unremoved_tickers(current, changes):
    m = reconstruct_membership(current, changes, start=START)
    assert check_membership(current, m) == []

    stale = pd.concat(
        [m, pd.DataFrame([{"ticker": "OLD", "start_date": START, "end_date": pd.NaT}])]
    )
    assert check_membership(current, stale) == ["OLD"]


def test_sector_table_is_authoritative_sources_only(current, changes):
    m = reconstruct_membership(current, changes, start=START)
    resolved, gaps = build_sector_table(current, changes, m, use_edgar=False, manual=NO_MANUAL)

    assert set(resolved["source"]) <= {"manual", "wikipedia_gics"}
    assert set(resolved["ticker"]) == {"AAA", "BBB", "CCC"}
    # Departed names carry no sector until a human supplies one.
    assert set(gaps["ticker"]) == {"DDD", "EEE"}
    assert (gaps["sector"] == "").all()


def test_gaps_carry_company_names_for_manual_review(current, changes):
    m = reconstruct_membership(current, changes, start=START)
    _, gaps = build_sector_table(current, changes, m, use_edgar=False, manual=NO_MANUAL)
    assert dict(zip(gaps["ticker"], gaps["name"], strict=True)) == {
        "DDD": "Delta Ltd",
        "EEE": "Epsilon Group",
    }


def test_company_names_prefers_current_listing(current, changes):
    names = company_names(current, changes)
    assert names["AAA"] == "Alpha Corp"
    assert names["DDD"] == "Delta Ltd"


@pytest.mark.parametrize(
    "a,b",
    [
        ("Alcoa", "Alcoa Corp"),
        ("American Airlines Group", "American Airlines Group Inc."),
        ("Bio-Rad Laboratories", "BIO-RAD LABORATORIES INC"),
    ],
)
def test_names_match_accepts_same_issuer(a, b):
    assert _names_match(a, b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("ADC Telecommunications", "ADC Therapeutics SA"),
        ("Anadarko Petroleum", "ARKO Petroleum Corp."),
        ("Acuity Brands", "ACUITY INC. (DE)"),
        ("Beam Inc.", "Beam Therapeutics Inc."),
    ],
)
def test_names_match_rejects_recycled_tickers(a, b):
    """Ticker reuse is the main hazard in EDGAR lookups; these are distinct issuers."""
    assert not _names_match(a, b)


@pytest.mark.parametrize(
    "sic,expected",
    [
        ("2834", "Health Care"),
        ("3826", "Health Care"),
        ("6798", "Real Estate"),
        ("7372", "Information Technology"),
        ("7382", "Industrials"),
        ("1311", "Energy"),
        ("4911", "Utilities"),
    ],
)
def test_sic_to_sector_overrides(sic, expected):
    assert sic_to_sector(sic) == expected


@pytest.mark.parametrize("bad", [None, "", "abc", "9999"])
def test_sic_to_sector_returns_none_when_unmappable(bad):
    assert sic_to_sector(bad) is None


def test_every_mapped_sic_yields_a_real_gics_sector():
    from data.sic_gics import SIC2, SIC4

    assert set(SIC2.values()) <= GICS_SECTORS
    assert set(SIC4.values()) <= GICS_SECTORS


def test_manual_rows_keep_declared_provenance(current, changes):
    """A row tagged suggested_unverified must not be laundered into 'manual'."""
    m = reconstruct_membership(current, changes, start=START)
    manual = pd.DataFrame(
        [
            {
                "ticker": "DDD",
                "sector": "Energy",
                "valid_from": "",
                "valid_to": "",
                "source": "suggested_unverified",
                "note": "",
            },
            {
                "ticker": "EEE",
                "sector": "Utilities",
                "valid_from": "",
                "valid_to": "",
                "source": "",
                "note": "",
            },
        ]
    )
    resolved, gaps = build_sector_table(current, changes, m, use_edgar=False, manual=manual)
    by_ticker = dict(zip(resolved["ticker"], resolved["source"], strict=True))
    assert by_ticker["DDD"] == "suggested_unverified"
    assert by_ticker["EEE"] == "manual"
    assert len(gaps) == 0


def test_manual_rejects_non_gics_sector(tmp_path, monkeypatch):
    import data.universe as u

    bad = tmp_path / "sectors_manual.csv"
    bad.write_text("ticker,sector,valid_from,valid_to,source,note\nZZZ,Techonolgy,,,,\n")
    monkeypatch.setattr(u, "MANUAL_SECTORS", bad)
    with pytest.raises(ValueError, match="non-GICS"):
        u._load_manual()
