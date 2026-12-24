"""Symbol resolution, point-in-time adjustment, staleness, and panel assembly.

Network-free: raw frames are constructed inline so corporate-action handling can be
checked against arithmetic done by hand.
"""

import numpy as np
import pandas as pd
import pytest

from data.adjust import adjust_symbol, stale_mask, total_return_index
from data.panels import PanelError, apply_quarantines, membership_mask, symbol_identity_collisions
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


@pytest.mark.parametrize("symbol", ["../secret", "/absolute", "two words", "A/B"])
def test_vendor_symbols_cannot_escape_the_cache(tmp_path, symbol):
    from data.tiingo import TiingoError, store_path

    with pytest.raises(TiingoError, match="invalid symbol"):
        store_path(symbol, tmp_path)


def test_acquisitions_are_not_mapped():
    """TYC->JCI would splice Johnson Controls' returns onto Tyco."""
    from data.symbols import load_symbol_map

    mapped = load_symbol_map()
    for acquired in ("TYC", "NYX", "CCE", "RX", "EK", "ABK", "LEH"):
        assert acquired not in mapped, f"{acquired} was acquired, not renamed"


def test_committed_map_contains_the_verified_renames():
    from data.symbols import load_symbol_map

    mapped = load_symbol_map()
    for old, new in [("FB", "META"), ("FNM", "FNMA"), ("GPS", "GAP")]:
        assert mapped[old] == new
    assert "ACE" not in mapped, "ACE acquired CB; mapping both would splice distinct issuers"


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


def test_quarantine_is_dated_and_preserves_verified_successor_history():
    index = pd.bdate_range("2017-08-30", "2019-06-05")
    tradeable = pd.DataFrame(True, index=index, columns=["DD"])
    quarantines = pd.DataFrame(
        [{"ticker": "DD", "start_date": "2004-01-01", "end_date": "2017-09-01"}]
    )
    out = apply_quarantines(tradeable, quarantines)
    assert not out.loc["2017-09-01", "DD"]
    assert out.loc["2019-06-03", "DD"]


def test_two_tickers_cannot_use_the_same_vendor_history_at_once():
    index = pd.bdate_range("2020-01-01", periods=5)
    membership = pd.DataFrame(
        {
            "ticker": ["OLD", "NEW"],
            "start_date": [index[0], index[2]],
            "end_date": [index[3], pd.NaT],
        }
    )
    collisions = symbol_identity_collisions(
        membership,
        index,
        pd.Index(["OLD", "NEW"]),
        {"OLD": "NEW", "NEW": "NEW"},
    )
    assert [item[0] for item in collisions] == [index[2], index[3]]
    assert all(item[2] == ("OLD", "NEW") for item in collisions)


def test_build_panels_masks_non_members_and_zombies(tmp_path, monkeypatch):
    import data.panels as panels_mod

    # Longer than LIQUIDITY_WINDOW (20): the liquidity screen fails closed on unknown
    # liquidity, so a fixture shorter than its rolling window is masked entirely and the
    # test would be asserting against an empty panel.
    n = 40
    index = pd.bdate_range("2020-01-01", periods=n)
    live = raw_frame([(100.0 + i, 1e6, 0.0, 1.0) for i in range(n)])
    zombie = raw_frame([(50.0, 1e6, 0.0, 1.0)] + [(50.0, 0.0, 0.0, 1.0)] * (n - 1))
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
    # Past the liquidity warm-up. The screen fails closed on unknown liquidity, so the
    # first `LIQUIDITY_WINDOW // 2` bars of every name are masked — you cannot assert a
    # name is tradable before you have enough history to say. Real alphas discard a longer
    # warm-up than that anyway; what this test is about is that the live name survives and
    # the zombie does not.
    warm = panels_mod.LIQUIDITY_WINDOW
    assert ps.panels["close"]["AAA"].iloc[warm:].notna().all()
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

    # 24 names, 12 per sector, against `min_names_per_sector=5`. Six was enough until the
    # liquidity screen started failing closed: it masks the bottom decile by dollar volume,
    # so one masked name took a six-name sector under the minimum and dropped it entirely.
    index = pd.bdate_range("2020-01-01", periods=40)
    rng = np.random.default_rng(0)
    tickers = [f"T{i}" for i in range(24)]
    for t in tickers:
        closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index))))
        write_stored(t, raw_frame([(c, 1e6, 0.0, 1.0) for c in closes]), tmp_path)

    membership = pd.DataFrame(
        {
            "ticker": tickers,
            "start_date": [index[0]] * len(tickers),
            "end_date": [pd.NaT] * len(tickers),
        }
    )
    sectors = pd.Series({t: ("Energy" if i < 12 else "Utilities") for i, t in enumerate(tickers)})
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


# --- sectors change over time -------------------------------------------------


def test_the_2018_gics_restructure_is_honoured():
    """Communication Services did not exist before 2018-09-24.

    Labelling Alphabet or Disney with it back to 2004 ranks them against a peer group
    that did not exist, and leaves the sectors they really belonged to without them.
    Sector-neutrality is only as good as the peer groups.
    """
    from data.panels import sector_frame

    index = pd.DatetimeIndex(list(pd.bdate_range("2015-01-01", "2020-01-01")))
    frame = sector_frame(index, pd.Index(["GOOGL", "DIS", "T", "AAPL"]))

    before, after = pd.Timestamp("2018-09-20"), pd.Timestamp("2018-09-25")
    assert frame.loc[before, "GOOGL"] == "Information Technology"
    assert frame.loc[after, "GOOGL"] == "Communication Services"
    assert frame.loc[before, "DIS"] == "Consumer Discretionary"
    assert frame.loc[after, "DIS"] == "Communication Services"
    assert frame.loc[before, "T"] == "Telecommunication Services"
    assert frame.loc[after, "T"] == "Communication Services"


def test_a_name_that_never_moved_keeps_one_sector():
    from data.panels import sector_frame

    index = pd.DatetimeIndex(list(pd.bdate_range("2015-01-01", "2020-01-01")))
    apple = sector_frame(index, pd.Index(["AAPL"]))["AAPL"]
    assert apple.nunique() == 1


def test_communication_services_appears_only_after_the_restructure():
    from data.panels import load_restructure, sector_frame

    index = pd.DatetimeIndex(list(pd.bdate_range("2010-01-01", "2020-01-01")))
    movers = list(load_restructure()["ticker"])
    frame = sector_frame(index, pd.Index(movers))

    effective = pd.Timestamp("2018-09-24")
    early = frame.loc[frame.index < effective]
    assert not (early == "Communication Services").to_numpy().any()

    # CTL and CBS left the index and carry no sector in the reference tables at all.
    # They stay unknown rather than being guessed at, which is the house rule: a wrong
    # sector silently ranks a name against the wrong peers, a missing one is visible.
    known = frame.columns[frame.notna().any()]
    after = frame.loc[frame.index >= effective, known]
    assert (after == "Communication Services").to_numpy().all()


def test_the_restructure_table_covers_the_names_that_actually_moved():
    """A partial list would be worse than none: it would look correct."""
    from data.panels import load_restructure

    movers = set(load_restructure()["ticker"])
    assert {"GOOGL", "GOOG", "FB", "DIS", "CMCSA", "NFLX", "T", "VZ"} <= movers
    assert len(movers) >= 25


# --- illiquid names and bad prints -------------------------------------------


def _price_frame(n=80, names=8, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=n)))
    cols = [f"T{i}" for i in range(names)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, names)), axis=0)), index=idx, columns=cols
    )
    volume = pd.DataFrame(1e6, index=idx, columns=cols)
    return close, volume


def test_the_thinnest_names_leave_the_tradeable_universe():
    """A cross-sectional alpha holds the tails, so the tails must be holdable."""
    from data.panels import liquidity_mask

    close, volume = _price_frame()
    volume["T0"] = 1.0  # essentially untraded
    mask = liquidity_mask(close * volume)
    assert not mask["T0"].iloc[40:].any()
    assert mask["T5"].iloc[40:].all()


def test_a_reversing_spike_is_recorded_as_evidence_rather_than_silently_dropped():
    """The reversal identifies a typo, but only from the *following* session.

    Masking the bar on that basis is lookahead — see `tests/test_causality_panels.py`.
    The evidence is collected instead, stamped with the date it became knowable, for
    promotion into the quarantine table as an explicit sourced decision.
    """
    from data.panels import outlier_mask, reversal_candidates

    close, _ = _price_frame()
    close.iloc[40, 0] *= 5.0  # a typo: jumps and comes straight back
    ticker = close.columns[0]

    assert outlier_mask(close).iloc[40, 0], "the causal mask cannot know this yet"

    ledger = reversal_candidates(close)
    row = ledger[(ledger.ticker == ticker) & (ledger.date == close.index[40])]
    assert len(row) == 1, "the suspect bar must be recorded"
    assert row.known_at.iloc[0] == close.index[41], "knowable only from the next session"


def test_a_close_outside_its_own_bar_is_dropped_on_the_day():
    """What a same-day check *can* establish, and therefore what the mask may act on."""
    from data.panels import outlier_mask

    close, _ = _price_frame()
    high = close * 1.01
    low = close * 0.99
    close.iloc[40, 0] = high.iloc[40, 0] * 2.0  # impossible without seeing tomorrow

    mask = outlier_mask(close, high, low)
    assert not mask.iloc[40, 0]
    assert mask.iloc[41:, 0].all(), "only the corrupt bar is dropped"


def test_a_genuine_repricing_is_kept():
    """A real crash or takeover must survive: it is a price, not a print error."""
    from data.panels import outlier_mask

    close, _ = _price_frame()
    close.iloc[40:, 0] *= 0.4  # halved and stayed there
    assert outlier_mask(close).iloc[40:, 0].all()


def test_the_vix_is_read_from_cache_by_default(monkeypatch):
    """Pinning a panel should not depend on a live fetch."""
    import data.panels as panels_module

    calls = []
    monkeypatch.setattr(
        panels_module,
        "requests",
        type("R", (), {"get": staticmethod(lambda *a, **k: calls.append(1))})(),
    )
    if panels_module.VIX_CACHE.exists():
        panels_module.fetch_vix()
        assert not calls, "a cached VIX must not be refetched"
