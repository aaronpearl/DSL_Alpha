"""Symbol resolution, point-in-time adjustment, staleness, and panel assembly.

Network-free: raw frames are constructed inline so corporate-action handling can be
checked against arithmetic done by hand.
"""

import numpy as np
import pandas as pd
import pytest

from data.adjust import adjust_symbol, stale_mask, total_return_index
from data.panels import PanelError, membership_mask
from data.symbols import normalize_separator, resolve, resolve_all
from data.tiingo import COLUMNS, has_corporate_action, read_stored, refresh, write_stored


def raw_frame(rows, start="2020-01-01"):
    """Build a Tiingo-shaped frame from (close, volume, divCash, splitFactor) tuples."""
    # freq is dropped deliberately: dates parsed from the API never carry one, and
    # parquet does not round-trip it.
    index = pd.DatetimeIndex(list(pd.bdate_range(start, periods=len(rows))))
    data = {c: [] for c in COLUMNS if c != "date"}
    for close, volume, div, split in rows:
        data["open"].append(close)
        data["high"].append(close)
        data["low"].append(close)
        data["close"].append(close)
        data["volume"].append(volume)
        for c in ("adjOpen", "adjHigh", "adjLow", "adjClose"):
            data[c].append(close)
        data["adjVolume"].append(volume)
        data["divCash"].append(div)
        data["splitFactor"].append(split)
    return pd.DataFrame(data, index=pd.DatetimeIndex(index, name="date"))


# --- symbol resolution -------------------------------------------------------


def test_class_share_separator_is_normalised():
    assert normalize_separator("BRK.B") == "BRK-B"
    assert normalize_separator("AAPL") == "AAPL"


def test_renames_resolve_to_the_successor_symbol():
    overrides = {"FB": "META", "PCLN": "BKNG"}
    assert resolve("FB", overrides) == "META"
    assert resolve("PCLN", overrides) == "BKNG"


def test_unmapped_tickers_pass_through():
    assert resolve("AAPL", {}) == "AAPL"


def test_acquisitions_are_not_mapped():
    """TYC->JCI would splice Johnson Controls' returns onto Tyco."""
    from data.symbols import load_symbol_map

    mapped = load_symbol_map()
    for acquired in ("TYC", "NYX", "CCE", "RX", "EK", "ABK", "LEH"):
        assert acquired not in mapped, f"{acquired} was acquired, not renamed"


def test_committed_map_contains_the_verified_renames():
    from data.symbols import load_symbol_map

    mapped = load_symbol_map()
    for old, new in [("FB", "META"), ("ACE", "CB"), ("FNM", "FNMA"), ("GPS", "GAP")]:
        assert mapped[old] == new


def test_resolve_all_covers_every_ticker():
    assert resolve_all(["AAPL", "BRK.B"], {}) == {"AAPL": "AAPL", "BRK.B": "BRK-B"}


# --- point-in-time adjustment ------------------------------------------------


def test_plain_days_reduce_to_close_to_close_returns():
    raw = raw_frame([(100.0, 1e6, 0.0, 1.0), (110.0, 1e6, 0.0, 1.0)])
    tri = total_return_index(raw)
    assert tri.iloc[0] == pytest.approx(100.0)
    assert tri.iloc[1] == pytest.approx(110.0)


def test_a_two_for_one_split_does_not_move_the_index():
    """Close halves and splitFactor is 2, so the day's return is zero."""
    raw = raw_frame([(100.0, 1e6, 0.0, 1.0), (50.0, 2e6, 0.0, 2.0)])
    tri = total_return_index(raw)
    assert tri.iloc[1] == pytest.approx(100.0)


def test_a_dividend_is_added_back():
    raw = raw_frame([(100.0, 1e6, 0.0, 1.0), (99.0, 1e6, 1.0, 1.0)])
    tri = total_return_index(raw)
    assert tri.iloc[1] == pytest.approx(100.0)


def test_adjustment_is_point_in_time_not_back_adjusted():
    """The decisive property: a future split must not alter an earlier value.

    A back-adjusted vendor series fails this, which is why adjClose is never the input.
    """
    history = [(100.0, 1e6, 0.0, 1.0), (102.0, 1e6, 0.0, 1.0), (104.0, 1e6, 0.0, 1.0)]
    before = total_return_index(raw_frame(history))
    after = total_return_index(raw_frame(history + [(53.0, 2e6, 0.0, 2.0)]))
    pd.testing.assert_series_equal(before, after.iloc[: len(before)])


def test_intraday_ratios_survive_adjustment():
    raw = raw_frame([(100.0, 1e6, 0.0, 1.0), (50.0, 2e6, 0.0, 2.0)])
    raw.loc[raw.index[1], ["high", "low", "open"]] = [55.0, 45.0, 48.0]
    out = adjust_symbol(raw)
    row, rawrow = out.iloc[1], raw.iloc[1]
    assert (row["high"] - row["low"]) / (row["close"] - row["open"]) == pytest.approx(
        (rawrow["high"] - rawrow["low"]) / (rawrow["close"] - rawrow["open"])
    )


def test_volume_is_expressed_in_a_single_share_basis():
    raw = raw_frame([(100.0, 1e6, 0.0, 1.0), (50.0, 2e6, 0.0, 2.0)])
    out = adjust_symbol(raw)
    assert out["volume"].iloc[0] == pytest.approx(1e6)
    assert out["volume"].iloc[1] == pytest.approx(1e6)  # 2e6 shares post 2:1 split


def test_empty_history_adjusts_to_an_empty_frame():
    assert adjust_symbol(raw_frame([])).empty


# --- staleness ---------------------------------------------------------------


def test_zero_volume_days_are_stale():
    raw = raw_frame([(100.0, 1e6, 0.0, 1.0), (100.0, 0.0, 0.0, 1.0)])
    assert stale_mask(raw).tolist() == [False, True]


def test_a_frozen_price_is_stale_even_with_trickle_volume():
    """The SVB signature: halted at a fixed close, with odd lots still printing."""
    rows = [(100.0, 1e6, 0.0, 1.0), (106.0, 5e6, 0.0, 1.0)]
    rows += [(106.0, 3.0, 0.0, 1.0)] * 8  # frozen, tiny non-zero volume
    mask = stale_mask(raw_frame(rows), stale_run=5)
    assert not mask.iloc[1]
    assert mask.iloc[-1]
    assert mask.iloc[-4:].all()


def test_a_brief_unchanged_close_is_not_stale():
    rows = [(100.0, 1e6, 0.0, 1.0), (100.0, 1e6, 0.0, 1.0), (101.0, 1e6, 0.0, 1.0)]
    assert not stale_mask(raw_frame(rows), stale_run=5).any()


# --- store refresh -----------------------------------------------------------


def test_corporate_action_detection():
    assert not has_corporate_action(raw_frame([(100.0, 1e6, 0.0, 1.0)]))
    assert has_corporate_action(raw_frame([(100.0, 1e6, 0.5, 1.0)]))
    assert has_corporate_action(raw_frame([(100.0, 1e6, 0.0, 2.0)]))


def test_store_round_trip(tmp_path):
    frame = raw_frame([(100.0, 1e6, 0.0, 1.0)])
    write_stored("TEST", frame, tmp_path)
    pd.testing.assert_frame_equal(read_stored("TEST", tmp_path), frame)


def test_refresh_refetches_everything_after_a_corporate_action(tmp_path, monkeypatch):
    """A split restates the whole series, so appending the tail would corrupt it."""
    import data.tiingo as tiingo

    stored = raw_frame([(100.0, 1e6, 0.0, 1.0), (101.0, 1e6, 0.0, 1.0)])
    write_stored("TEST", stored, tmp_path)

    full = raw_frame([(50.0, 2e6, 0.0, 1.0), (50.5, 2e6, 0.0, 1.0), (51.0, 2e6, 0.0, 2.0)])
    calls = []

    def fake_fetch(symbol, session=None, start=tiingo.START_DATE, end=None):
        calls.append(start)
        if start == tiingo.START_DATE:
            return tiingo.FetchResult(symbol, full, "ok")
        return tiingo.FetchResult(symbol, full.iloc[[-1]], "ok")

    monkeypatch.setattr(tiingo, "fetch", fake_fetch)
    result = refresh("TEST", cache_dir=tmp_path)
    assert "refetched" in result.detail
    assert len(calls) == 2 and calls[-1] == tiingo.START_DATE
    assert len(read_stored("TEST", tmp_path)) == 3


def test_refresh_appends_when_nothing_happened(tmp_path, monkeypatch):
    import data.tiingo as tiingo

    write_stored("TEST", raw_frame([(100.0, 1e6, 0.0, 1.0)]), tmp_path)
    tail = raw_frame([(101.0, 1e6, 0.0, 1.0)], start="2020-01-02")

    monkeypatch.setattr(
        tiingo,
        "fetch",
        lambda s, session=None, start=None, end=None: tiingo.FetchResult(s, tail, "ok"),
    )
    result = refresh("TEST", cache_dir=tmp_path)
    assert "appended" in result.detail
    assert len(read_stored("TEST", tmp_path)) == 2


# --- panel assembly ----------------------------------------------------------


def test_membership_mask_is_point_in_time():
    index = pd.bdate_range("2020-01-01", periods=5)
    membership = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "start_date": pd.to_datetime(["2020-01-02", "2020-01-01"]),
            "end_date": pd.to_datetime(["2020-01-03", pd.NaT]),
        }
    )
    mask = membership_mask(membership, index, pd.Index(["AAA", "BBB"]))
    assert mask["AAA"].tolist() == [False, True, True, False, False]
    assert mask["BBB"].all()


def test_build_panels_masks_non_members_and_zombies(tmp_path, monkeypatch):
    import data.panels as panels_mod

    index = pd.bdate_range("2020-01-01", periods=6)
    live = raw_frame([(100.0 + i, 1e6, 0.0, 1.0) for i in range(6)])
    zombie = raw_frame([(50.0, 1e6, 0.0, 1.0)] + [(50.0, 0.0, 0.0, 1.0)] * 5)
    write_stored("AAA", live, tmp_path)
    write_stored("ZZZ", zombie, tmp_path)

    membership = pd.DataFrame(
        {
            "ticker": ["AAA", "ZZZ"],
            "start_date": [index[0], index[0]],
            "end_date": [pd.NaT, pd.NaT],
        }
    )
    monkeypatch.setattr(panels_mod, "load_membership", lambda *a, **k: membership)
    monkeypatch.setattr(
        panels_mod, "load_sectors", lambda *a, **k: pd.Series({"AAA": "Energy", "ZZZ": "Energy"})
    )
    monkeypatch.setattr(panels_mod, "resolve_all", lambda ts: {t: t for t in ts})

    ps = panels_mod.build_panels(
        tickers=["AAA", "ZZZ"],
        cache_dir=tmp_path,
        vix=pd.Series(20.0, index=index),
    )
    assert ps.panels["close"]["AAA"].notna().all()
    # The zombie is dropped from the second bar onward, where volume stops.
    assert ps.panels["close"]["ZZZ"].iloc[1:].isna().all()
    assert ps.sectors["ZZZ"].iloc[1:].isna().all()


def test_build_panels_requires_a_stored_symbol(tmp_path, monkeypatch):
    import data.panels as panels_mod

    monkeypatch.setattr(
        panels_mod,
        "load_membership",
        lambda *a, **k: pd.DataFrame(
            {"ticker": ["AAA"], "start_date": [pd.Timestamp("2020-01-01")], "end_date": [pd.NaT]}
        ),
    )
    monkeypatch.setattr(panels_mod, "load_sectors", lambda *a, **k: pd.Series(dtype=object))
    monkeypatch.setattr(panels_mod, "resolve_all", lambda ts: {t: t for t in ts})
    with pytest.raises(PanelError, match="no stored symbols"):
        panels_mod.build_panels(tickers=["AAA"], cache_dir=tmp_path, vix=pd.Series(dtype=float))


def test_panels_feed_the_dsl_directly(tmp_path, monkeypatch):
    """The payoff: assembled panels evaluate as a sector-neutral alpha."""
    import data.panels as panels_mod
    from dsl import evaluate_alpha, parse

    index = pd.bdate_range("2020-01-01", periods=40)
    rng = np.random.default_rng(0)
    tickers = [f"T{i}" for i in range(12)]
    for t in tickers:
        closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index))))
        write_stored(t, raw_frame([(c, 1e6, 0.0, 1.0) for c in closes]), tmp_path)

    membership = pd.DataFrame(
        {"ticker": tickers, "start_date": [index[0]] * 12, "end_date": [pd.NaT] * 12}
    )
    sectors = pd.Series({t: ("Energy" if i < 6 else "Utilities") for i, t in enumerate(tickers)})
    monkeypatch.setattr(panels_mod, "load_membership", lambda *a, **k: membership)
    monkeypatch.setattr(panels_mod, "load_sectors", lambda *a, **k: sectors)
    monkeypatch.setattr(panels_mod, "resolve_all", lambda ts: {t: t for t in ts})

    ctx = panels_mod.build_panels(
        tickers=tickers, cache_dir=tmp_path, vix=pd.Series(20.0, index=index)
    ).to_context(min_names_per_sector=5)

    out = evaluate_alpha(parse("cs_rank(ts_returns(close, 5))"), ctx)
    for mask in ctx.sector_masks.values():
        sums = out.where(mask).sum(axis=1, min_count=1).dropna()
        assert len(sums) > 0
        assert sums.abs().max() < 1e-9


def test_recycled_ticker_intervals_are_detected():
    """A history starting long after a known join date belongs to another company."""
    from data.panels import recycled_intervals

    membership = pd.DataFrame(
        {
            "ticker": ["IR", "MA", "GOOD"],
            "start_date": pd.to_datetime(["2010-11-17", "2004-01-01", "2010-01-01"]),
            "end_date": pd.to_datetime([pd.NaT, pd.NaT, pd.NaT]),
        }
    )
    first_bar = {
        "IR": pd.Timestamp("2017-05-12"),  # ticker reassigned after the original left
        "MA": pd.Timestamp("2006-05-25"),  # Mastercard IPO, on the reconstruction floor
        "GOOD": pd.Timestamp("2010-01-04"),
    }
    flagged = set(recycled_intervals(membership, first_bar)["ticker"])
    assert flagged == {"IR"}, "only a late start against a *known* join date is a reuse"


def test_recycled_exclusion_removes_the_foreign_history(tmp_path, monkeypatch):
    import data.panels as panels_mod

    index = pd.bdate_range("2020-01-01", periods=10)
    # Membership begins at the start, but the stored history only appears halfway
    # through — the signature of a ticker reassigned to a different company.
    late = raw_frame([(100.0, 1e6, 0.0, 1.0)] * 5, start="2020-01-08")
    write_stored("RCY", late, tmp_path)
    write_stored("OK", raw_frame([(50.0 + i, 1e6, 0.0, 1.0) for i in range(10)]), tmp_path)

    membership = pd.DataFrame(
        {
            "ticker": ["RCY", "OK"],
            # RCY: joined long before its history starts -> reassigned ticker.
            # OK:  history starts when it joined -> ordinary member.
            "start_date": [pd.Timestamp("2015-01-01"), pd.Timestamp("2020-01-01")],
            "end_date": [pd.NaT, pd.NaT],
        }
    )
    monkeypatch.setattr(panels_mod, "load_membership", lambda *a, **k: membership)
    monkeypatch.setattr(
        panels_mod, "load_sectors", lambda *a, **k: pd.Series({"RCY": "Energy", "OK": "Energy"})
    )
    monkeypatch.setattr(panels_mod, "resolve_all", lambda ts: {t: t for t in ts})

    ps = panels_mod.build_panels(
        tickers=["RCY", "OK"], cache_dir=tmp_path, vix=pd.Series(20.0, index=index)
    )
    assert "RCY" in set(ps.recycled["ticker"])
    assert ps.panels["close"]["RCY"].isna().all()
    assert ps.panels["close"]["OK"].notna().any()
