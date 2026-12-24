"""Tier 2: the checks that apply to a strategy rather than to one alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtesting.metrics import deflated_sharpe_ratio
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


def _strong(rng, mean=0.002):
    return pd.Series(rng.normal(mean, 0.008, len(INDEX)), index=INDEX)


def _assess(net, configs, declared=None, sessions=INDEX, **kwargs):
    """`net` among the `configs` it was compared with, all of them declared."""
    books = configs.assign(book=net)
    declared = books.columns if declared is None else declared
    return assess_strategy(books, "book", declared, sessions, **kwargs)


#: 22 books on 538 paid sessions, as in the review: one is good and one goes missing.
PAID = INDEX[:538]
RIVAL = "rival 7"


@pytest.fixture
def books():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.006, (len(PAID), 22))
    noise = (noise - noise.mean(axis=0)) / noise.std(axis=0, ddof=1)
    daily = np.append(4.0 / np.sqrt(252), rng.normal(0, 0.04, 21))
    names = ["book", *[f"rival {i}" for i in range(21)]]
    return pd.DataFrame((noise + daily) * 0.006, index=PAID, columns=names)


def _judge(books, declared, sessions=PAID):
    return assess_strategy(books, "book", declared, sessions)


def test_the_complete_set_is_accepted(books):
    verdict = _judge(books, books.columns)
    assert verdict.accepted and verdict.net_sharpe == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        (lambda b: b.drop(columns=RIVAL), f"{RIVAL} is missing"),
        (lambda b: b.assign(**{RIVAL: np.nan}), f"{RIVAL} covers 0 of 538"),
        (lambda b: b.assign(**{RIVAL: b[RIVAL].iloc[500:]}), f"{RIVAL} covers 38 of 538"),
        (lambda b: b.assign(**{RIVAL: b[RIVAL].drop(PAID[100])}), f"{RIVAL} covers 537 of 538"),
        (lambda b: b.assign(**{RIVAL: b[RIVAL].replace(b[RIVAL].max(), np.inf)}), "537 of 538"),
        (lambda b: b.assign(**{RIVAL: 0.0}), f"{RIVAL} never changes"),
        (lambda b: b.reindex(INDEX[:600]).assign(**{RIVAL: 0.001}), "and 62 other days"),
        (lambda b: b.assign(extra=b[RIVAL]), "extra was not declared"),
        (lambda b: b.drop(columns=["book", RIVAL]), f"book is missing; {RIVAL} is missing"),
    ],
)
def test_one_damaged_comparison_rejects_by_name(books, monkeypatch, damage, said):
    """The spread that sets the hurdle and the overfitting statistic both skip what is not
    there, so each of these had the same score as the complete set."""

    def not_reached(*args, **kwargs):
        raise AssertionError("computed on an incomplete set")

    monkeypatch.setattr(tier2, "deflated_sharpe_ratio", not_reached)
    monkeypatch.setattr(tier2, "probability_of_backtest_overfitting", not_reached)
    verdict = _judge(damage(books), books.columns)
    assert not verdict.accepted
    assert verdict.rejected_by == "missing comparison" and said in verdict.notes


OTHER = "rival 6"
UP_AND_DOWN = np.where(np.arange(len(PAID)) % 2, 1.0, -1.0)


@pytest.mark.parametrize(
    ("damage", "declared", "said"),
    [
        # One column would answer for both declarations, and hide that a book is not there.
        (
            lambda b: b.drop(columns=RIVAL),
            lambda names: [OTHER if name == RIVAL else name for name in names],
            f"{OTHER} is declared 2 times",
        ),
        (
            lambda b: pd.concat([b, b[[OTHER]]], axis=1),
            lambda names: names,
            f"{OTHER} is there 2 times",
        ),
        # Finite and changing, and still without a Sharpe ratio: the squares are too small or
        # too large for a number.
        (lambda b: b.assign(**{RIVAL: UP_AND_DOWN * 1e-200}), lambda names: names, RIVAL),
        (lambda b: b.assign(**{RIVAL: UP_AND_DOWN * 1e200}), lambda names: names, RIVAL),
        (lambda b: b.assign(**{RIVAL: 1.5e308 + UP_AND_DOWN * 1e300}), lambda names: names, RIVAL),
    ],
    ids=["declared twice", "there twice", "no deviation", "infinite deviation", "infinite mean"],
)
def test_a_comparison_without_a_sharpe_ratio_of_its_own_rejects(books, damage, declared, said):
    verdict = _judge(damage(books), declared(list(books.columns)))
    assert not verdict.accepted
    assert verdict.rejected_by == "missing comparison" and said in verdict.notes


def test_every_judged_day_has_to_be_there_even_if_all_miss_the_same_one(books):
    verdict = _judge(books.drop(PAID[100]), books.columns)
    assert verdict.rejected_by == "missing comparison"
    assert "book covers 537 of 538" in verdict.notes


def test_the_four_numbers_behind_the_hurdle_are_reported_apart(books):
    verdict = _judge(books, books.columns)
    assert verdict.n_configurations == 22
    # What luck alone does to the Sharpe of a worthless book over these days: 0.685 a year.
    assert verdict.noise_spread == pytest.approx(np.sqrt(252 / 537))
    ratios = books.mean() / books.std() * np.sqrt(252)
    assert verdict.measured_spread == pytest.approx(ratios.std())
    for number in ("0.69", f"{ratios.std():.2f}", "22", f"{verdict.hurdle:+.2f}"):
        assert number in verdict.explain_hurdle()


@pytest.mark.parametrize("step", [-1e-3, 1e-3])
def test_the_hurdle_is_the_sharpe_where_the_decision_turns(books, step):
    """It is reported and decides nothing, so it has to agree with what does."""
    book = books["book"]
    probability = deflated_sharpe_ratio(
        (_judge(books, books.columns).hurdle + step) / np.sqrt(252),
        n_trials=22,
        n_obs=len(book),
        skew=book.skew(),
        kurtosis=book.kurtosis() + 3.0,
        trial_sr_std=(books.mean() / books.std()).std(),
    )
    assert (probability >= 0.95) == (step > 0)


def test_a_missing_overfitting_statistic_rejects(monkeypatch):
    rng = np.random.default_rng(7)
    monkeypatch.setattr(
        tier2, "probability_of_backtest_overfitting", lambda *a, **k: (float("nan"), 0)
    )
    verdict = _assess(_strong(rng), _configs(rng, n=4))
    assert verdict.deflated_sharpe > 0.95, "nothing else may be the reason"
    assert not verdict.accepted
    assert verdict.rejected_by == "missing statistic: probability of backtest overfitting"


def test_a_book_compared_with_nothing_is_rejected():
    """With one column there is no selection to measure, and no spread to set a hurdle."""
    net = _strong(np.random.default_rng(7))
    verdict = assess_strategy(net.to_frame("book"), "book", ["book"], INDEX)
    assert not verdict.accepted
    assert verdict.rejected_by.startswith("missing statistic")


@pytest.mark.parametrize("name", ["sharpe", "newey_west_tstat", "deflated_sharpe_ratio"])
def test_any_other_missing_statistic_rejects(monkeypatch, name):
    rng = np.random.default_rng(7)
    monkeypatch.setattr(tier2, name, lambda *a, **k: float("nan"))
    verdict = _assess(_strong(rng), _configs(rng, edge_on=0))
    assert not verdict.accepted
    assert verdict.rejected_by.startswith("missing statistic")


def test_a_reliable_loss_does_not_clear_the_hurdle(monkeypatch):
    """The hurdle asks for t > 3, and it used to be read as |t| > 3."""
    rng = np.random.default_rng(7)
    monkeypatch.setattr(tier2, "newey_west_tstat", lambda *a, **k: -8.0)
    verdict = _assess(_strong(rng), _configs(rng), thresholds=Tier2Thresholds(require_hlz=True))
    assert verdict.rejected_by == "below the Harvey-Liu-Zhu hurdle"


def test_a_strategy_with_no_edge_is_rejected():
    rng = np.random.default_rng(1)
    verdict = _assess(pd.Series(rng.normal(0, 0.01, len(INDEX)), index=INDEX), _configs(rng, n=49))
    assert not verdict.accepted
    assert verdict.rejected_by == "fails multiple-testing correction"


def test_a_stronger_stream_scores_higher_than_a_weaker_one():
    """Asserted as an ordering rather than a level. A realised Sharpe from one draw is a
    noisy quantity, and an earlier version of this test pinned it to a number and failed
    on sampling variation alone."""
    rng = np.random.default_rng(2)
    weak, strong = _strong(rng, 0.0002), _strong(rng, 0.0015)
    rivals = _configs(rng, n=4)
    weak_verdict, strong_verdict = _assess(weak, rivals), _assess(strong, rivals)
    assert strong_verdict.net_sharpe > weak_verdict.net_sharpe
    assert strong_verdict.deflated_sharpe > weak_verdict.deflated_sharpe


def test_the_correction_tightens_with_the_number_of_configurations():
    """More configurations examined means a higher bar, which is the whole point. The same ten
    books fifty times over spread as they did, so only their number changes."""
    rng = np.random.default_rng(6)
    ten = _configs(rng, n=9).assign(book=_strong(rng, 0.0012))
    copies = [ten.add_suffix(f" again {i}") for i in range(49)]
    many = pd.concat([ten.rename(columns=str), *copies], axis=1)
    few, more = _judge(ten, ten.columns, INDEX), _judge(many, many.columns, INDEX)
    assert more.measured_spread <= few.measured_spread
    assert few.deflated_sharpe > more.deflated_sharpe
    assert few.hurdle < more.hurdle


def test_overfit_selection_is_rejected_even_when_the_sharpe_looks_good():
    """The check nothing else in the pipeline performs: overfitting introduced *after*
    the alpha stage, in ensemble hyperparameters and cost assumptions."""
    rng = np.random.default_rng(3)
    # The 'chosen' stream is strong, and the field it was chosen from is pure noise.
    verdict = _assess(_strong(rng), _configs(rng, n=30), thresholds=Tier2Thresholds(max_pbo=-1.0))
    assert verdict.deflated_sharpe > 0.95, "nothing else may be the reason"
    assert verdict.rejected_by == "probability of backtest overfitting"


REALISTIC = Tier2Thresholds(max_pbo=0.3)


def test_a_strong_book_among_noise_passes_a_realistic_overfitting_limit():
    rng = np.random.default_rng(3)
    rivals = _configs(rng, n=30)
    verdict = _assess(_strong(rng, 0.0009), rivals, thresholds=REALISTIC)
    assert verdict.pbo < 0.3 and verdict.accepted


def test_a_field_whose_winners_do_not_last_fails_a_realistic_overfitting_limit():
    """Each rival shines in half of the sixteen blocks and loses it in the other half, so the
    best of them in training is among the worst afterwards. The book itself is strong."""
    rng = np.random.default_rng(3)
    good = np.array([rng.permutation([1.0, -1.0] * 8) for _ in range(30)])
    block = np.arange(len(INDEX)) * 16 // len(INDEX)
    rivals = _configs(rng, n=30) * 0.8 + 0.008 * good[:, block].T
    verdict = _assess(_strong(rng, 0.0015), rivals, thresholds=REALISTIC)
    assert verdict.deflated_sharpe > 0.95, "nothing else may be the reason"
    assert verdict.pbo > 0.3
    assert verdict.rejected_by == "probability of backtest overfitting"


def test_the_harvey_liu_zhu_hurdle_is_opt_in_and_stricter():
    """t > 3.0 for anything described externally as a discovered factor; Tier 1 keeps
    2.0 for pool admission, because it is a different claim about a different object."""
    assert HLZ_TSTAT >= 3.0
    rng = np.random.default_rng(4)
    net, configs = _strong(rng), _configs(rng)
    lenient = _assess(net, configs)
    strict = _assess(net, configs, thresholds=Tier2Thresholds(require_hlz=True, min_tstat=99.0))
    assert strict.rejected_by == "below the Harvey-Liu-Zhu hurdle"
    assert lenient.accepted


def test_a_short_history_is_refused_rather_than_estimated():
    rng = np.random.default_rng(5)
    verdict = _assess(_strong(rng), _configs(rng), sessions=INDEX[:249])
    assert verdict.rejected_by == "insufficient history"


def test_the_verdict_carries_every_number_it_concluded_from():
    rng = np.random.default_rng(5)
    verdict = _assess(_strong(rng, 0.0009), _configs(rng))
    assert isinstance(verdict.summary(), str)
    for field in ("net_sharpe", "deflated_sharpe", "noise_spread", "measured_spread", "hurdle"):
        assert np.isfinite(getattr(verdict, field)), field
