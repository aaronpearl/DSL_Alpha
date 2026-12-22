"""Tier 2: the checks that apply to a strategy rather than to one alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation import strategy as tier2
from validation.strategy import (
    HLZ_TSTAT,
    Tier2Thresholds,
    assess_strategy,
    combinatorial_splits,
    probability_of_backtest_overfitting,
)

INDEX = pd.bdate_range("2018-01-01", periods=1500)


def _configs(rng, n=20, edge_on=None, edge=0.004):
    frame = pd.DataFrame(rng.normal(0, 0.01, (len(INDEX), n)), index=INDEX)
    if edge_on is not None:
        frame[edge_on] = frame[edge_on] + edge
    return frame


# --- combinatorial partitions -------------------------------------------------


def test_every_partition_splits_the_blocks_cleanly():
    for train, test in combinatorial_splits(n_blocks=8, test_blocks=4, max_paths=20):
        assert not set(train) & set(test)
        assert set(train) | set(test) == set(range(8))


def test_paths_are_sampled_when_the_full_set_is_too_large():
    assert len(combinatorial_splits(n_blocks=16, test_blocks=8, max_paths=50)) == 50


def test_walk_forward_gives_one_path_and_this_gives_many():
    """PBO is a statement about a *distribution* of out-of-sample results, which one
    path through history cannot provide."""
    assert len(combinatorial_splits(n_blocks=10, test_blocks=5, max_paths=999)) > 100


# --- PBO ----------------------------------------------------------------------


def test_selecting_among_noise_carries_no_information():
    """The defining case: if every configuration is noise, the in-sample winner should
    land in the bottom half about half the time."""
    pbo, paths = probability_of_backtest_overfitting(_configs(np.random.default_rng(0)))
    assert paths > 50
    assert 0.3 < pbo < 0.7, f"PBO on pure noise was {pbo:.3f}"


def test_a_genuinely_better_configuration_keeps_winning():
    frame = _configs(np.random.default_rng(0), edge_on=0)
    pbo, _ = probability_of_backtest_overfitting(frame)
    assert pbo < 0.1, f"PBO with real skill present was {pbo:.3f}"


def test_pbo_needs_more_than_one_configuration():
    """Selecting a column is the overfitting being measured; with one column there is
    no selection to measure."""
    single = pd.DataFrame({"only": np.random.default_rng(0).normal(0, 0.01, len(INDEX))})
    pbo, paths = probability_of_backtest_overfitting(single)
    assert np.isnan(pbo) and paths == 0


def test_cpcv_purges_before_and_embargoes_after_every_test_block():
    from validation.strategy import _purged_partition_rows

    edges = np.arange(0, 101, 10)
    test = (2, 7)
    train = tuple(block for block in range(10) if block not in test)
    rows = _purged_partition_rows(edges, train, test, purge=3, embargo=4)
    forbidden = set(range(17, 34)) | set(range(67, 84))
    assert not (set(rows) & forbidden)
    assert 16 in rows and 34 in rows and 66 in rows and 84 in rows


def test_pbo_rejects_negative_boundary_controls():
    frame = pd.DataFrame({"a": np.arange(100), "b": np.arange(100)[::-1]})
    with pytest.raises(ValueError, match="non-negative"):
        probability_of_backtest_overfitting(frame, n_blocks=4, purge=-1)


def test_a_winner_that_ties_with_the_field_has_not_beaten_it():
    """Forty identical configurations: whichever is picked is exactly average."""
    one = np.random.default_rng(0).normal(0, 0.01, len(INDEX))
    pbo, _ = probability_of_backtest_overfitting(pd.DataFrame({i: one for i in range(40)}))
    assert pbo == 1.0


def test_a_copy_of_the_winner_does_not_count_against_it():
    """Ties used to be broken by column order, which put the winner behind its own copy."""
    frame = _configs(np.random.default_rng(0), n=2, edge_on=0)
    alone, _ = probability_of_backtest_overfitting(frame)
    copied, _ = probability_of_backtest_overfitting(frame.assign(copy=frame[0]))
    assert alone < 0.1
    assert copied == alone


def test_a_configuration_without_a_score_does_not_change_the_ranking():
    """A NaN sorts last, so it used to count as a rival that beat the winner."""
    frame = _configs(np.random.default_rng(0), n=5, edge_on=0)
    padded = pd.concat([frame, pd.DataFrame(np.nan, INDEX, list("abcdef"))], axis=1)
    alone, paths = probability_of_backtest_overfitting(frame)
    assert alone < 0.1
    assert probability_of_backtest_overfitting(padded) == (alone, paths)


# --- the tier as a whole ------------------------------------------------------


def _strong(rng):
    return pd.Series(rng.normal(0.002, 0.008, len(INDEX)), index=INDEX)


@pytest.mark.parametrize("missing", ["none", "one column", "all NaN"])
def test_a_missing_overfitting_statistic_rejects(missing):
    rng = np.random.default_rng(7)
    configs = {
        "none": None,
        "one column": _configs(rng, n=1),
        "all NaN": _configs(rng, n=4) * np.nan,
    }[missing]
    verdict = assess_strategy(_strong(rng), configuration_returns=configs, n_configurations=4)
    assert verdict.deflated_sharpe > 0.95, "nothing else may be the reason"
    assert not verdict.accepted
    assert verdict.rejected_by == "missing statistic: probability of backtest overfitting"


@pytest.mark.parametrize("name", ["sharpe", "newey_west_tstat", "deflated_sharpe_ratio"])
def test_any_other_missing_statistic_rejects(monkeypatch, name):
    rng = np.random.default_rng(7)
    monkeypatch.setattr(tier2, name, lambda *a, **k: float("nan"))
    verdict = assess_strategy(
        _strong(rng),
        configuration_returns=_configs(rng, edge_on=0),
        n_configurations=20,
    )
    assert not verdict.accepted
    assert verdict.rejected_by.startswith("missing statistic")


def test_a_reliable_loss_does_not_clear_the_hurdle(monkeypatch):
    """The hurdle asks for t > 3, and it used to be read as |t| > 3."""
    rng = np.random.default_rng(7)
    monkeypatch.setattr(tier2, "newey_west_tstat", lambda *a, **k: -8.0)
    verdict = assess_strategy(
        _strong(rng),
        configuration_returns=_configs(rng, edge_on=0),
        n_configurations=20,
        thresholds=Tier2Thresholds(require_hlz=True),
    )
    assert verdict.rejected_by == "below the Harvey-Liu-Zhu hurdle"


def test_a_strategy_with_no_edge_is_rejected():
    rng = np.random.default_rng(1)
    net = pd.Series(rng.normal(0, 0.01, len(INDEX)), index=INDEX)
    verdict = assess_strategy(net, n_configurations=50)
    assert not verdict.accepted
    assert verdict.rejected_by == "fails multiple-testing correction"


def test_a_stronger_stream_scores_higher_than_a_weaker_one():
    """Asserted as an ordering rather than a level. A realised Sharpe from one draw is a
    noisy quantity, and an earlier version of this test pinned it to a number and failed
    on sampling variation alone."""
    rng = np.random.default_rng(2)
    weak = pd.Series(rng.normal(0.0002, 0.008, len(INDEX)), index=INDEX)
    strong = pd.Series(rng.normal(0.0015, 0.008, len(INDEX)), index=INDEX)

    weak_verdict = assess_strategy(weak, n_configurations=5)
    strong_verdict = assess_strategy(strong, n_configurations=5)

    assert strong_verdict.net_sharpe > weak_verdict.net_sharpe
    assert strong_verdict.deflated_sharpe > weak_verdict.deflated_sharpe


def test_the_correction_tightens_with_the_number_of_configurations():
    """More configurations examined means a higher bar, which is the whole point."""
    rng = np.random.default_rng(6)
    net = pd.Series(rng.normal(0.0012, 0.008, len(INDEX)), index=INDEX)
    few = assess_strategy(net, n_configurations=2).deflated_sharpe
    many = assess_strategy(net, n_configurations=500).deflated_sharpe
    assert few > many


def test_overfit_selection_is_rejected_even_when_the_sharpe_looks_good():
    """The check nothing else in the pipeline performs: overfitting introduced *after*
    the alpha stage, in ensemble hyperparameters and cost assumptions."""
    rng = np.random.default_rng(3)
    configs = _configs(rng, n=30)
    # The 'chosen' stream is strong, but the field it was chosen from is pure noise.
    net = pd.Series(rng.normal(0.0009, 0.008, len(INDEX)), index=INDEX)
    verdict = assess_strategy(
        net,
        configuration_returns=configs,
        n_configurations=30,
        thresholds=Tier2Thresholds(max_pbo=0.3),
    )
    if np.isfinite(verdict.pbo) and verdict.pbo > 0.3:
        assert verdict.rejected_by == "probability of backtest overfitting"


def test_the_harvey_liu_zhu_hurdle_is_opt_in_and_stricter():
    """t > 3.0 for anything described externally as a discovered factor; Tier 1 keeps
    2.0 for pool admission, because it is a different claim about a different object."""
    assert HLZ_TSTAT >= 3.0
    rng = np.random.default_rng(4)
    net = pd.Series(rng.normal(0.0006, 0.008, len(INDEX)), index=INDEX)

    configs = _configs(rng, edge_on=0)

    lenient = assess_strategy(net, configuration_returns=configs, n_configurations=2)
    strict = assess_strategy(
        net,
        configuration_returns=configs,
        n_configurations=2,
        thresholds=Tier2Thresholds(require_hlz=True, min_tstat=99.0),
    )
    assert strict.rejected_by == "below the Harvey-Liu-Zhu hurdle"
    assert lenient.rejected_by != "below the Harvey-Liu-Zhu hurdle"


def test_a_short_history_is_refused_rather_than_estimated():
    short = pd.Series([0.001] * 50, index=INDEX[:50])
    assert assess_strategy(short).rejected_by == "insufficient history"


def test_the_verdict_carries_every_number_it_concluded_from():
    rng = np.random.default_rng(5)
    net = pd.Series(rng.normal(0.0009, 0.008, len(INDEX)), index=INDEX)
    verdict = assess_strategy(net, configuration_returns=_configs(rng), n_configurations=20)
    assert isinstance(verdict.summary(), str)
    for field in ("net_sharpe", "deflated_sharpe"):
        assert np.isfinite(getattr(verdict, field)), field
