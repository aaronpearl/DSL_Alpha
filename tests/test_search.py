"""Typed generation, genetic operators, fitness, and the evolution loop.

The load-bearing tests are `test_search_recovers_a_planted_signal` — proving the search
can actually find something rather than merely running — and
`test_split_context_gives_the_search_no_access_to_the_holdout`, without which any
out-of-sample claim in Phase 5 would be hollow.
"""

import itertools
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from conftest import make_context, scoring_for

from backtesting.returns import forward_returns
from dsl import Context, EvaluationError, Type, canonical, parse
from search import (
    Fitness,
    FitnessCache,
    crossover,
    evaluate_fitness,
    evolve,
    initial_population,
    mutate,
    mutate_leaf,
    mutate_subtree,
    mutate_window,
    nodes,
    random_alpha,
    replace_at,
    similarity,
    split_context,
    tournament,
)
from search.evolve import ADMISSION_FRACTION, DEFAULT_PURGE, TRAIN_FRACTION, Individual


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# --- typed generation --------------------------------------------------------


def test_generated_alphas_are_always_valid_panels(rng):
    for _ in range(200):
        assert random_alpha(rng, max_depth=4).type is Type.PANEL


def tree_depth(e):
    from dsl import Op

    return 1 + max((tree_depth(c) for c in e.children), default=0) if isinstance(e, Op) else 0


def test_generation_respects_the_depth_budget(rng):
    assert all(tree_depth(random_alpha(rng, max_depth=3)) <= 3 for _ in range(100))


def test_initial_population_is_deduplicated(rng):
    pop = initial_population(rng, 40, max_depth=4)
    assert len(pop) == 40
    assert len({canonical(e) for e in pop}) == 40


def test_generation_is_reproducible_from_a_seed():
    a = [canonical(e) for e in initial_population(np.random.default_rng(7), 20)]
    b = [canonical(e) for e in initial_population(np.random.default_rng(7), 20)]
    assert a == b


# --- genetic operators -------------------------------------------------------


def test_crossover_stays_within_the_type_system(rng):
    pop = initial_population(rng, 30, max_depth=4)
    for _ in range(200):
        a, b = pop[rng.integers(len(pop))], pop[rng.integers(len(pop))]
        assert crossover(a, b, rng).type is Type.PANEL


@pytest.mark.parametrize("op", [mutate_subtree, mutate_window, mutate_leaf, mutate])
def test_mutations_stay_within_the_type_system(op, rng):
    pop = initial_population(rng, 20, max_depth=4)
    for expr in pop:
        assert op(expr, rng).type is Type.PANEL


def test_replace_at_rebuilds_only_the_targeted_node():
    expr = parse("cs_rank(add(ts_mean(close, 20), volume))")
    all_nodes = nodes(expr)
    idx = next(i for i, n in enumerate(all_nodes) if canonical(n) == "volume")
    rebuilt = replace_at(expr, idx, parse("high"))
    assert canonical(rebuilt) == "cs_rank(add(ts_mean(close, 20), high))"


def test_window_mutation_preserves_structure():
    """Tuning a horizon must not destroy a promising shape — the point of params."""
    expr = parse("cs_rank(ts_mean(close, 20))")
    rng = np.random.default_rng(3)
    for _ in range(20):
        out = mutate_window(expr, rng)
        assert out.name == "cs_rank"
        assert out.children[0].name == "ts_mean"


def test_operators_leave_the_parent_untouched(rng):
    """Trees are immutable, so a parent must survive being used in a generation."""
    parent = parse("cs_rank(ts_mean(close, 20))")
    before = canonical(parent)
    mutate(parent, rng)
    crossover(parent, parse("cs_rank(volume)"), rng)
    assert canonical(parent) == before


# --- fitness -----------------------------------------------------------------


def test_fitness_rejects_oversized_trees(dsl_context):
    f = evaluate_fitness(
        parse("cs_rank(close)"), dsl_context, scoring_for(dsl_context), max_complexity=1
    )
    assert not f.viable and f.rejected == "too complex"


def test_fitness_penalises_complexity(dsl_context):
    expr = parse("cs_rank(ts_returns(close, 5))")
    lenient = evaluate_fitness(expr, dsl_context, scoring_for(dsl_context), complexity_discount=0.0)
    strict = evaluate_fitness(expr, dsl_context, scoring_for(dsl_context), complexity_discount=0.5)
    assert strict.value < lenient.value


def test_fitness_penalises_turnover(dsl_context):
    expr = parse("cs_rank(ts_returns(close, 5))")
    free = evaluate_fitness(expr, dsl_context, scoring_for(dsl_context), turnover_discount=0.0)
    charged = evaluate_fitness(expr, dsl_context, scoring_for(dsl_context), turnover_discount=2.0)
    assert charged.value < free.value


def test_fitness_is_sign_agnostic(dsl_context):
    """A reliably inverted alpha is as useful as a direct one; the sign is free."""
    scoring = scoring_for(dsl_context)
    direct = evaluate_fitness(parse("cs_rank(ts_returns(close, 5))"), dsl_context, scoring)
    inverse = evaluate_fitness(parse("cs_rank(neg(ts_returns(close, 5)))"), dsl_context, scoring)
    assert direct.icir == pytest.approx(-inverse.icir, abs=1e-9)
    assert abs(direct.value - inverse.value) < 0.2


def test_fitness_cache_counts_distinct_candidates():
    cache = FitnessCache()
    calls = []

    def compute(e):
        calls.append(e)
        return Fitness(value=1.0)

    expr = parse("cs_rank(close)")
    cache.get(expr, compute)
    cache.get(parse("cs_rank(close)"), compute)
    assert len(calls) == 1
    assert cache.trials == 1 and cache.hits == 1


# --- the holdout guarantee ---------------------------------------------------


def test_split_context_gives_the_search_no_access_to_the_holdout(dsl_context):
    """Without this, every out-of-sample number downstream is meaningless.

    The asymmetry is deliberate. The out-of-sample context *does* now contain
    in-sample dates, as a masked warm-up prefix, because a live process on the first
    holdout day would hold exactly that history. What must never happen is the
    reverse — the search seeing a holdout date — and that is what is asserted here.
    """
    is_ctx, oos_ctx = split_context(dsl_context, 0.7, purge=0)

    assert is_ctx.warmup == 0, "the first segment has nothing to warm up from"
    assert len(is_ctx.score_index) + len(oos_ctx.score_index) == len(dsl_context.index)
    assert is_ctx.index.max() < oos_ctx.score_index.min(), "the search saw a holdout date"
    for name, panel in is_ctx.panels.items():
        assert panel.index.max() < oos_ctx.score_index.min(), name
    assert is_ctx.market["vix"].index.max() < oos_ctx.score_index.min()

    # The prefix is history, and only history.
    assert oos_ctx.index[oos_ctx.warmup - 1] < oos_ctx.score_index.min()


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.5, 1.5])
def test_split_rejects_degenerate_fractions(dsl_context, bad):
    with pytest.raises(ValueError):
        split_context(dsl_context, bad)


def test_the_default_split_is_search_then_admission_then_judgement(dsl_context):
    train, admission, judgement = split_context(dsl_context)
    n = len(dsl_context.index)
    first_cut = int(n * TRAIN_FRACTION)
    second_cut = first_cut + int(n * ADMISSION_FRACTION)
    assert len(train.score_index) == first_cut - DEFAULT_PURGE
    assert admission.score_index[0] == dsl_context.index[first_cut]
    assert len(admission.score_index) == second_cut - first_cut - DEFAULT_PURGE
    assert judgement.score_index[0] == dsl_context.index[second_cut]
    assert judgement.score_index[-1] == dsl_context.index[-1]


@pytest.mark.parametrize("horizon", [5, 20])
def test_both_cuts_leave_out_the_label_and_an_embargo(horizon):
    """A label is paid `1 + horizon` sessions later; `horizon` more are dropped on top."""
    ctx = make_context(n_dates=1000)
    periods = split_context(ctx, purge=horizon)
    for earlier, later in itertools.pairwise(periods):
        labels = forward_returns(earlier.panels["close"], horizon).dropna(how="all")
        last_label = ctx.index.get_loc(labels.index[-1])
        first_scored = ctx.index.get_loc(later.score_index[0])
        assert first_scored - last_label - 1 == (1 + horizon) + horizon


def test_a_three_way_split_is_ordered(dsl_context):
    train, validation, holdout = split_context(dsl_context, 0.6, 0.2)
    # Ordering is a property of the scored dates; `index` overlaps by design because
    # each later segment carries the history before it as a warm-up prefix.
    assert train.score_index.max() < validation.score_index.min()
    assert validation.score_index.max() < holdout.score_index.min()
    total = sum(len(s.score_index) for s in (train, validation, holdout))
    # Two seams, each purged by the label horizon, so the segments no longer tile.
    assert total == len(dsl_context.index) - 2 * DEFAULT_PURGE
    assert len(train.score_index) > len(holdout.score_index), "most history to the search"


# --- selection and the loop --------------------------------------------------


def test_tournament_prefers_higher_fitness(rng):
    pool = [Individual(parse("close"), Fitness(value=float(i))) for i in range(20)]
    wins = [tournament(pool, rng, k=5).value for _ in range(60)]
    assert np.mean(wins) > 12


def test_evolution_improves_and_stays_reproducible(dsl_context):
    kwargs = dict(generations=4, population_size=16, seed=11, keep_best=8)
    first = evolve(dsl_context, scoring_for(dsl_context), **kwargs)
    again = evolve(dsl_context, scoring_for(dsl_context), **kwargs)
    assert [canonical(i.expr) for i in first.best] == [canonical(i.expr) for i in again.best]
    assert first.history["best"].iloc[-1] >= first.history["best"].iloc[0]
    assert first.trials > 0
    assert all(i.expr.type is Type.PANEL for i in first.best)


def test_evolution_reuses_the_cache(dsl_context):
    result = evolve(
        dsl_context, scoring_for(dsl_context), generations=4, population_size=16, seed=2
    )
    assert result.cache_hits > 0, "a GA regenerates identical trees; they must be cached"
    assert result.trials < 4 * 16


def test_result_table_is_reportable(dsl_context):
    table = evolve(
        dsl_context, scoring_for(dsl_context), generations=2, population_size=12, seed=5
    ).table(top=3)
    assert set(table.columns) >= {"expression", "fitness", "icir", "monotonicity", "nodes"}


# --- the recovery test -------------------------------------------------------


@pytest.fixture
def planted_context(make_ctx) -> Context:
    """A panel whose returns really are driven by a discoverable rule.

    Prices are simulated forward so each day's return depends on the name's *own*
    trailing 5-day return. The reversal is therefore self-consistent and expressible
    from the panel itself — a signal built from some other series would not be
    learnable, however strong.
    """
    base = make_ctx(seed=0, n_dates=500)
    index, columns = base.index, base.columns
    n_dates, n_names = len(index), len(columns)
    rng = np.random.default_rng(1)

    prices = np.empty((n_dates, n_names))
    prices[:6] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (6, n_names)), axis=0))
    for t in range(6, n_dates):
        own_past = prices[t - 1] / prices[t - 6] - 1.0
        step = -0.30 * own_past + rng.normal(0, 0.004, n_names)
        prices[t] = prices[t - 1] * (1.0 + step)

    close = pd.DataFrame(prices, index=index, columns=columns)
    panels = dict(base.panels)
    for field in ("open", "high", "low", "close"):
        panels[field] = close
    return Context(
        panels=panels,
        market=base.market,
        sectors=base.sectors,
        min_names_per_sector=base.min_names_per_sector,
    )


def test_search_recovers_a_planted_signal(planted_context):
    """Proof the search finds structure, not just that it runs without error."""
    is_ctx, _ = split_context(planted_context, 0.7)
    result = evolve(
        is_ctx, scoring_for(is_ctx), generations=8, population_size=30, seed=4, keep_best=10
    )

    assert result.best, "no viable alpha survived"
    best = result.best[0]
    assert abs(best.fitness.icir) > 0.15, f"search found nothing: {canonical(best.expr)}"


def test_in_sample_success_on_noise_does_not_survive_the_holdout(make_ctx):
    """The GA *will* fit noise — that is why the holdout and Phase 5 exist.

    Searching hundreds of candidates over a few hundred dates reliably turns up an
    impressive in-sample ICIR on a pure random walk. The point is not that this cannot
    happen; it is that the alpha must not survive being scored on data the search never
    saw. This is the empirical case for the deflated Sharpe ratio.

    Decay is a claim about the *average* draw, so it is measured over several seeds. A
    single draw decides nothing: selection inflates in-sample ICIR in expectation, but on
    any one noise sample the out-of-sample number can land higher by chance. An earlier
    version asserted on one draw and duly failed on CI when an unrelated change shifted
    which alpha the search selected.
    """
    ratios = []
    for seed in (9, 17, 23, 31, 47):
        ratio = _noise_decay_ratio(make_ctx, seed)
        if ratio is not None:
            ratios.append(ratio)

    if len(ratios) < 3:
        pytest.skip("holdout too short to score enough of the selected alphas")

    assert float(np.mean(ratios)) < 1.0, (
        f"noise-fitted alphas held up out of sample: mean OOS/IS = "
        f"{np.mean(ratios):.2f} over {len(ratios)} seeds"
    )


def _noise_decay_ratio(make_ctx, seed: int) -> float | None:
    """|OOS ICIR| / |IS ICIR| for the best alpha the search finds on one noise sample."""
    # Long enough that the holdout can still score an alpha with a year-long lookback.
    base = make_ctx(seed=3, n_dates=1600)
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, base.panels["close"].shape), axis=0)),
        index=base.index,
        columns=base.columns,
    )
    panels = dict(base.panels)
    for field in ("open", "high", "low", "close"):
        panels[field] = close
    ctx = Context(panels=panels, market=base.market, sectors=base.sectors, min_names_per_sector=5)

    is_ctx, oos_ctx = split_context(ctx, 0.6)
    result = evolve(is_ctx, scoring_for(is_ctx), generations=6, population_size=24, seed=seed)
    if not result.best:
        return None

    best = result.best[0]
    oos = evaluate_fitness(best.expr, oos_ctx, scoring_for(oos_ctx))
    if not np.isfinite(oos.icir) or not np.isfinite(best.fitness.icir):
        return None
    if abs(best.fitness.icir) == 0:
        return None
    return abs(oos.icir) / abs(best.fitness.icir)


# --- diversity pressure ------------------------------------------------------


def test_fingerprint_tracks_signal_similarity():
    """A cheap stand-in for comparing full panels pairwise every generation."""
    from search import fingerprint, similarity

    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(list(pd.bdate_range("2020-01-01", periods=100)))
    cols = [f"T{i}" for i in range(20)]
    a = pd.DataFrame(rng.normal(size=(100, 20)), index=idx, columns=cols)
    twin = a + rng.normal(0, 0.05, a.shape)
    other = pd.DataFrame(rng.normal(size=(100, 20)), index=idx, columns=cols)

    assert similarity(fingerprint(a), fingerprint(a)) == pytest.approx(1.0)
    assert similarity(fingerprint(a), fingerprint(twin)) > 0.8
    assert similarity(fingerprint(a), fingerprint(other)) < 0.3


def test_similarity_is_safe_on_degenerate_input():
    from search import similarity

    assert similarity(None, np.ones(10)) == 0.0
    assert similarity(np.ones(10), np.ones(10)) == 0.0


def test_crowding_penalises_a_duplicate_of_something_better():
    from search import shared_fitness
    from search.fitness import Fitness

    rng = np.random.default_rng(0)
    fp = rng.normal(size=256)
    unrelated = rng.normal(size=256)
    population = [
        Individual(parse("close"), Fitness(value=1.0, fingerprint=fp)),
        Individual(parse("volume"), Fitness(value=0.9, fingerprint=fp)),  # a clone
        Individual(parse("high"), Fitness(value=0.8, fingerprint=unrelated)),
    ]
    shared = shared_fitness(population, crowding_penalty=0.5)
    assert shared[0] == 1.0, "the best individual is never penalised"
    assert shared[1] == pytest.approx(0.4), "an exact duplicate takes the full penalty"
    assert shared[2] > shared[1], "a distinct idea outranks a duplicate"


def test_an_inverted_alpha_counts_as_the_same_idea():
    """Similarity is sign-agnostic, matching the sign-agnostic fitness.

    An alpha that predicts reliably backwards is the same idea with the sign flipped, so
    the search must not treat it as a fresh discovery.
    """
    from search import similarity

    rng = np.random.default_rng(0)
    fp = rng.normal(size=256)
    assert similarity(fp, -fp) == pytest.approx(1.0)


def test_crowding_can_be_disabled():
    from search import shared_fitness
    from search.fitness import Fitness

    fp = np.linspace(0, 1, 64)
    pop = [Individual(parse("close"), Fitness(value=v, fingerprint=fp)) for v in (1.0, 0.9)]
    assert shared_fitness(pop, crowding_penalty=0.0) == [1.0, 0.9]


def test_diverse_elites_do_not_all_come_from_one_family():
    """Elites were the top k by raw fitness, which quietly undid the crowding penalty.

    Selection was discouraged from favouring one family while the elites carried that
    family into every following generation anyway. The first long run ended with 49% of
    1,460 candidates rooted in a single operator.

    Asserted on the mechanism rather than on the search's emergent diversity: measured
    over ten seeds, crowding lifts the top-8 effective rank from 1.61 to 1.78 and wins
    6 times in 10, which is a real effect but far too noisy to assert from one run.
    """
    from search import diverse_top
    from search.fitness import Fitness

    rng = np.random.default_rng(0)
    family = rng.normal(size=256)
    outsider = rng.normal(size=256)

    population = [
        Individual(parse("close"), Fitness(value=1.00, fingerprint=family)),
        Individual(parse("high"), Fitness(value=0.99, fingerprint=family + 1e-9)),
        Individual(parse("low"), Fitness(value=0.98, fingerprint=family + 2e-9)),
        Individual(parse("volume"), Fitness(value=0.50, fingerprint=outsider)),
    ]
    chosen = diverse_top(population, k=2)
    prints = [i.fitness.fingerprint for i in chosen]
    assert len(chosen) == 2
    assert similarity(prints[0], prints[1]) < 0.9, "both elites came from one family"


def test_a_population_with_no_variety_yields_fewer_elites_not_more_copies():
    """Five copies of one signal carry nothing the single copy does not.

    This used to backfill to fill every slot, which quietly defeated the screen: near
    identical individuals were skipped and then handed the same slots back. Returning
    fewer elites is the useful response — the generation loop fills the shortfall with
    offspring, so convergence buys exploration instead of buying more of itself.
    """
    from search import diverse_top
    from search.fitness import Fitness

    fp = np.random.default_rng(0).normal(size=256)
    population = [
        Individual(parse("close"), Fitness(value=1.0 - i / 10, fingerprint=fp)) for i in range(5)
    ]
    chosen = diverse_top(population, k=3)
    assert len(chosen) == 1
    assert chosen[0].value == max(i.value for i in population), "and it keeps the best one"


def test_a_short_elite_list_still_produces_a_full_generation():
    """The shortfall has to become offspring, or the population would shrink."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    result = evolve(
        ctx := make_context(seed=4, n_dates=400),
        scoring_for(ctx),
        generations=2,
        population_size=20,
        seed=1,
    )
    assert result.trials > 20


def test_diverse_top_keeps_the_best_first():
    from search import diverse_top
    from search.fitness import Fitness

    rng = np.random.default_rng(0)
    population = [
        Individual(parse("close"), Fitness(value=1.0, fingerprint=rng.normal(size=256))),
        Individual(parse("high"), Fitness(value=0.5, fingerprint=rng.normal(size=256))),
    ]
    assert diverse_top(population, k=2)[0].value == 1.0


# --- the hall of fame holds ideas, not spellings ------------------------------


def test_the_hall_keeps_only_the_better_of_a_duplicate_signal():
    """The hall feeds the top-N, the library and the next cycle's seeds.

    Keyed on canonical text alone, one signal spelled several ways occupied several
    slots — which is what made a top-20 listing read as one idea repeated.
    """
    from search import remember
    from search.fitness import Fitness

    fp = np.random.default_rng(0).normal(size=256)
    hall: dict = {}
    remember(hall, Individual(parse("ts_mean(close, 5)"), Fitness(value=0.5, fingerprint=fp)))
    remember(hall, Individual(parse("ts_mean(high, 5)"), Fitness(value=0.9, fingerprint=fp)))

    assert len(hall) == 1, "two spellings of one signal must not both be kept"
    assert next(iter(hall)) == "ts_mean(high, 5)", "the better one survives"


def test_the_hall_keeps_a_weaker_duplicate_out():
    from search import remember
    from search.fitness import Fitness

    fp = np.random.default_rng(0).normal(size=256)
    hall: dict = {}
    remember(hall, Individual(parse("ts_mean(close, 5)"), Fitness(value=0.9, fingerprint=fp)))
    remember(hall, Individual(parse("ts_mean(high, 5)"), Fitness(value=0.2, fingerprint=fp)))
    assert list(hall) == ["ts_mean(close, 5)"]


def test_the_hall_keeps_genuinely_distinct_signals():
    from search import remember
    from search.fitness import Fitness

    rng = np.random.default_rng(0)
    hall: dict = {}
    remember(hall, Individual(parse("close"), Fitness(value=0.5, fingerprint=rng.normal(size=256))))
    remember(hall, Individual(parse("high"), Fitness(value=0.4, fingerprint=rng.normal(size=256))))
    assert len(hall) == 2


def test_the_hall_upgrades_an_entry_seen_again_with_a_better_score():
    from search import remember
    from search.fitness import Fitness

    fp = np.random.default_rng(0).normal(size=256)
    hall: dict = {}
    remember(hall, Individual(parse("close"), Fitness(value=0.2, fingerprint=fp)))
    remember(hall, Individual(parse("close"), Fitness(value=0.8, fingerprint=fp)))
    assert len(hall) == 1 and hall["close"].value == 0.8


def test_the_search_only_builds_the_canonical_linear_self_nest():
    """Nested linear filters are reachable again, in exactly one spelling each.

    They used to be banned outright, which removed genuine filter shapes — a mean of a
    mean is triangular and no single window reproduces it. What the rule now prevents is
    the *duplicate*: since linear filters commute, the two orderings are one signal, so
    only wider-window-outside is admitted.
    """
    import re

    from dsl import OPERATORS, parse
    from search import random_alpha

    rng = np.random.default_rng(0)
    linear = [n for n, s in OPERATORS.items() if s.is_linear and not s.rejects_self_nesting]
    assert linear, "the point of this test is that some linear operators may self-nest"

    seen_nested = 0
    for _ in range(500):
        text = canonical(random_alpha(rng, max_depth=4))
        for name in linear:
            for match in re.finditer(rf"{name}\((\s*{name}\()", text):
                seen_nested += 1
                # Whatever was generated must itself be constructable — i.e. canonical.
                assert parse(text) is not None, text
                del match
    # Reachability, not just legality: the search must actually produce these now.
    assert seen_nested > 0, "nested linear filters are legal but never generated"


# --- expressions the search should not pay to evaluate ------------------------


def test_a_no_op_root_is_rejected_without_being_evaluated(dsl_context):
    """cs_zscore/cs_demean/cs_scale at the root are subsumed by the root contract.

    Roughly 5% of randomly generated alphas were rooted in one, each costing a full
    panel evaluation and a complexity penalty for provably zero effect.
    """
    from search.fitness import NO_OP_ROOTS, evaluate_fitness

    for name in sorted(NO_OP_ROOTS):
        result = evaluate_fitness(
            parse(f"{name}(ts_returns(close, 5))"), dsl_context, scoring_for(dsl_context)
        )
        assert result.rejected == "redundant root", name
        assert not result.viable


def test_cs_rank_is_not_treated_as_a_no_op(dsl_context):
    """Ranking is non-affine, so it genuinely changes the signal and stays available."""
    from search.fitness import NO_OP_ROOTS, evaluate_fitness

    assert "cs_rank" not in NO_OP_ROOTS
    result = evaluate_fitness(
        parse("cs_rank(ts_returns(close, 5))"), dsl_context, scoring_for(dsl_context)
    )
    assert result.rejected == ""
    assert np.isfinite(result.value)


def test_the_no_op_roots_really_are_no_ops(dsl_context):
    """The measurement the rejection rests on, pinned so it cannot silently regress.

    If the root contract in dsl/evaluate.py ever stops demeaning and L1-normalising,
    these operators would start doing real work and the rejection would be wrong.
    """
    from dsl import evaluate_alpha
    from search.fitness import NO_OP_ROOTS

    bare = evaluate_alpha(parse("ts_returns(close, 5)"), dsl_context)
    for name in sorted(NO_OP_ROOTS):
        wrapped = evaluate_alpha(parse(f"{name}(ts_returns(close, 5))"), dsl_context)
        pd.testing.assert_frame_equal(bare, wrapped, obj=name)


def test_cs_rank_at_the_root_does_change_the_signal(dsl_context):
    """The counterpart: cs_rank is excluded from the no-op set for a measured reason."""
    from dsl import evaluate_alpha

    bare = evaluate_alpha(parse("ts_returns(close, 5)"), dsl_context)
    ranked = evaluate_alpha(parse("cs_rank(ts_returns(close, 5))"), dsl_context)
    assert not bare.equals(ranked)


def test_the_search_never_builds_a_pointless_self_nest():
    import re

    from dsl import OPERATORS
    from search import random_alpha

    names = [n for n, s in OPERATORS.items() if s.rejects_self_nesting]
    # One folding operator (ts_delay), six idempotent, one involution. Down from 18:
    # the ten "linear" entries were rejecting distinct filter shapes on a simplification
    # that does not hold, and `inverse` claimed an involution that fails at zero.
    assert len(names) == 8
    rng = np.random.default_rng(0)
    for _ in range(600):
        text = canonical(random_alpha(rng, max_depth=4))
        for name in names:
            assert not re.search(rf"{name}\(\s*{name}\(", text), text


# --- purging the seams -------------------------------------------------------


def test_the_seam_is_purged_by_the_label_horizon(dsl_context):
    """A forward label on the last training date is built from validation prices.

    Contiguity stops data flowing backwards through the panel, but not through the
    target. Without a purge the search sees, via its own labels, the first `horizon`
    days of the segment it is supposed to be blind to.
    """
    horizon = 5
    train, validation, _ = split_context(dsl_context, 0.6, 0.2, purge=horizon)

    # `score_index`, not `index`: every segment after the first now carries the history
    # before it as a warm-up prefix, so `index` deliberately overlaps the previous
    # segment. The purge is a statement about which dates are *scored*.
    gap = validation.score_index.min() - train.score_index.max()
    assert gap.days >= horizon, "the label window must not straddle the seam"

    unpurged, _, _ = split_context(dsl_context, 0.6, 0.2, purge=0)
    assert len(train.score_index) == len(unpurged.score_index) - horizon


def test_purging_drops_dates_from_every_segment_but_the_last(dsl_context):
    """The final segment runs to the end of the panel, where labels are NaN anyway."""
    purged = split_context(dsl_context, 0.6, 0.2, purge=5)
    unpurged = split_context(dsl_context, 0.6, 0.2, purge=0)
    scored = [len(s.score_index) for s in purged[:-1]]
    assert scored == [len(s.score_index) - 5 for s in unpurged[:-1]]
    assert len(purged[-1].score_index) == len(unpurged[-1].score_index)


def test_the_default_purge_matches_the_default_horizon():
    """A purge shorter than the label horizon leaks a little, which is the worst kind."""
    from search.evolve import DEFAULT_PURGE

    assert DEFAULT_PURGE == 5


def test_an_impossible_purge_is_refused(dsl_context):
    with pytest.raises(ValueError, match="purge"):
        split_context(dsl_context, 0.6, 0.2, purge=10_000)
    with pytest.raises(ValueError, match="purge"):
        split_context(dsl_context, purge=-1)


def test_elites_never_consume_the_whole_population():
    """A default tuned for a large population must not sterilise a small one.

    With `elite` at or above `population_size` every survivor is an elite, no offspring
    are produced, and the generation loop stops evolving while still reporting progress.
    """
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    ctx = make_context(seed=3, n_dates=400)
    result = evolve(ctx, scoring_for(ctx), generations=3, population_size=12, elite=40, seed=1)
    assert result.trials > 12, "offspring must still be generated"
    assert result.cache_hits >= 0


# --- macros: common idioms drawn as one choice, stored as their expansion ------


def test_a_macro_never_survives_as_an_operator_name():
    """Macros expand at generation time, so the canonical form and hash stay unique.

    Registering `ts_volatility` as an operator would give one signal two spellings and
    let the search count each as a discovery — the exact failure the redundancy rules
    exist to prevent.
    """
    from dsl import OPERATORS
    from search.generate import MACROS, random_alpha

    assert not set(MACROS) & set(OPERATORS), "a macro must not also be an operator"
    rng = np.random.default_rng(4)
    for _ in range(500):
        text = canonical(random_alpha(rng, max_depth=4))
        assert not any(name in text for name in MACROS)


def test_the_volatility_idiom_becomes_reachable():
    """Three specific nestings in a row is not something blind search finds often."""
    from search.generate import random_alpha

    rng = np.random.default_rng(3)
    found = sum(
        "ts_std(ts_returns(" in canonical(random_alpha(rng, max_depth=4)) for _ in range(2000)
    )
    assert found > 100, "macros exist so this pattern is drawn, not stumbled upon"


def test_a_macro_is_charged_its_full_expanded_depth():
    """Costing one level while expanding three would break the depth budget silently."""
    from search.generate import random_expr

    rng = np.random.default_rng(9)
    for _ in range(800):
        assert tree_depth(random_expr(rng, max_depth=3)) <= 3


# --- conditional nesting is the main overfitting vector -----------------------


def test_a_tree_that_branches_too_often_is_rejected(dsl_context):
    """Branching is what carves history into cases; enough of it memorises them."""
    from search.fitness import MAX_BRANCHING, branching_nodes, evaluate_fitness

    over = parse(
        "where(gt(close, open), where(gt(high, low), "
        "where(lt(volume, close), close, open), open), 0.0)"
    )
    assert branching_nodes(over) > MAX_BRANCHING
    assert (
        evaluate_fitness(over, dsl_context, scoring_for(dsl_context)).rejected
        == "too many branches"
    )


def test_a_condition_built_from_too_many_connectives_is_rejected(dsl_context):
    """One connective is a usable regime filter; two is a boolean tree carving episodes."""
    from search.fitness import MAX_CONNECTIVES, connective_nodes, evaluate_fitness

    over = parse(
        "where(and(gt(close, open), or(lt(high, low), gt(volume, close))), "
        "ts_returns(close, 5), 0.0)"
    )
    assert connective_nodes(over) > MAX_CONNECTIVES
    assert (
        evaluate_fitness(over, dsl_context, scoring_for(dsl_context)).rejected
        == "condition too complex"
    )


def test_comparisons_are_not_charged_against_the_branching_budget(dsl_context):
    """Counting them together is what made five operators unreachable: a boolean can
    only come from a comparison, so `trade_when(gt(..), x, lt(..))` cost three of two."""
    from search.fitness import MAX_BRANCHING, branching_nodes, evaluate_fitness

    expr = parse("trade_when(gt(vix, 20.0), ts_returns(close, 5), lt(vix, 12.0))")
    assert branching_nodes(expr) == 1 <= MAX_BRANCHING
    assert evaluate_fitness(expr, dsl_context, scoring_for(dsl_context)).rejected == ""


def test_a_single_regime_condition_is_still_allowed(dsl_context):
    """The cap exists to stop carving, not to ban conditioning."""
    from search.fitness import evaluate_fitness

    modest = parse("where(gt(vix, 20.0), ts_returns(close, 5), ts_returns(close, 20))")
    assert evaluate_fitness(modest, dsl_context, scoring_for(dsl_context)).rejected == ""


def test_arithmetic_depth_is_not_charged_as_conditional(dsl_context):
    from search.fitness import branching_nodes, connective_nodes

    deep = parse("ts_slope(ts_rank(ts_mean(close, 5), 20), 60)")
    assert branching_nodes(deep) == 0
    assert connective_nodes(deep) == 0


# --- the monoculture controls -------------------------------------------------


def test_skeleton_erases_leaves_and_windows():
    """Cosmetic substitution is what twenty near-identical alphas are made of."""
    from search import skeleton

    assert skeleton(parse("ts_slope(ts_rank(close, 5), 60)")) == skeleton(
        parse("ts_slope(ts_rank(open, 20), 15)")
    )
    assert skeleton(parse("ts_slope(ts_rank(close, 5), 60)")) != skeleton(
        parse("ts_slope(ts_mean(close, 5), 60)")
    )


def test_one_shape_cannot_hold_every_elite_slot():
    """Similarity is a threshold and these variants sit just under it; this is exact."""
    from search.evolve import MAX_PER_SKELETON, diverse_top

    family = [
        Individual(parse(f"ts_slope(ts_rank({f}, {w}), 60)"), Fitness(value=1.0 - i * 0.01))
        for i, (f, w) in enumerate(
            [(f, w) for f in ("close", "high", "low", "open") for w in (5, 10, 20)]
        )
    ]
    other = Individual(parse("cs_rank(ts_mean(volume, 20))"), Fitness(value=0.5))
    chosen = diverse_top([*family, other], k=5)

    from search import skeleton

    shapes = Counter(skeleton(i.expr) for i in chosen)
    assert max(shapes.values()) <= MAX_PER_SKELETON
    assert other in chosen, "a different shape must reach the elites"


def test_skeleton_diversity_reports_a_monoculture():
    from search.evolve import skeleton_diversity

    monoculture = [
        Individual(parse(f"ts_slope({f}, 60)"), Fitness(value=1.0))
        for f in ("close", "high", "low", "open")
    ]
    varied = [
        Individual(parse(e), Fitness(value=1.0))
        for e in ("ts_slope(close, 60)", "cs_rank(volume)", "ts_mean(high, 20)", "abs(low)")
    ]
    assert skeleton_diversity(monoculture) == 0.25
    assert skeleton_diversity(varied) == 1.0


def test_an_alpha_that_is_a_known_factor_scores_nothing_once_orthogonalised(dsl_context):
    """The point of the whole exercise: pay only for what the premia do not explain.

    Attribution ran at validation time, by which point the search had already spent
    thousands of trials rediscovering momentum.
    """
    from dsl import evaluate_alpha
    from search.fitness import factor_residual_series

    daily = forward_returns(dsl_context.panels["close"], 1)
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), dsl_context)
    own = np.nansum(signal.to_numpy() * daily.to_numpy(), axis=1).reshape(-1, 1)

    residual = factor_residual_series(signal, daily, own)
    mean, std = (residual.mean(), residual.std(ddof=1)) if residual is not None else (0.0, 0.0)
    # Regressed on its own return stream the fit is exact, so the leftover variance can
    # collapse to precisely zero rather than merely to something small — which platform
    # arithmetic decides, and which the caller must therefore not divide by.
    assert std == 0.0 or abs(mean / std) < 0.05


def test_a_perfectly_explained_alpha_does_not_produce_an_infinite_score(dsl_context):
    """Zero residual variance must leave the score finite rather than dividing by it."""
    from dsl import evaluate_alpha
    from search.fitness import evaluate_fitness

    daily = forward_returns(dsl_context.panels["close"], 1)
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), dsl_context)
    own = np.nansum(signal.to_numpy() * daily.to_numpy(), axis=1).reshape(-1, 1)

    result = evaluate_fitness(
        parse("ts_returns(close, 5)"), dsl_context, scoring_for(dsl_context, aligned=own)
    )
    assert np.isfinite(result.value)


def test_the_residual_is_not_forced_to_zero(dsl_context):
    """Removing the intercept as well as the exposures makes every score identically 0."""
    from dsl import evaluate_alpha
    from search.fitness import factor_residual_series

    rng = np.random.default_rng(0)
    daily = forward_returns(dsl_context.panels["close"], 1)
    signal = evaluate_alpha(parse("ts_returns(close, 5)"), dsl_context)
    unrelated = rng.normal(0, 0.01, (len(dsl_context.index), 3))

    residual = factor_residual_series(signal, daily, unrelated)
    assert residual is not None
    mean, std = residual.mean(), residual.std(ddof=1)
    assert np.isfinite(mean) and std > 0
    assert mean != 0.0


def test_stability_punishes_an_edge_confined_to_one_regime():
    """A signal that works in one third of the window has an average and no future."""
    from search.fitness import block_stability

    index = pd.bdate_range("2020-01-01", periods=600)
    steady = pd.Series(np.full(600, 0.02), index=index)
    one_regime = pd.Series(np.concatenate([np.full(200, 0.06), np.zeros(400)]), index=index)

    assert block_stability(steady)[0] > 0.95
    assert block_stability(one_regime)[0] < 0.1


def test_hoisting_extracts_a_buried_subtree():
    """Nothing else could: mutation replaces or tweaks, crossover moves between trees."""
    from dsl import size
    from search import mutate_hoist

    rng = np.random.default_rng(0)
    deep = parse("cs_rank(ts_slope(ts_mean(ts_returns(close, 5), 20), 60))")
    hoisted = {canonical(mutate_hoist(deep, rng)) for _ in range(40)}

    assert len(hoisted) > 1
    assert all(size(parse(h)) <= size(deep) for h in hoisted), "a hoist can only shrink"


def test_normalisation_stacks_never_reach_the_search():
    import re

    from search import random_alpha

    rng = np.random.default_rng(2)
    for _ in range(1500):
        text = canonical(random_alpha(rng, max_depth=4))
        for outer in ("ts_rank", "ts_zscore"):
            for inner in ("ts_rank", "ts_zscore"):
                assert not re.search(rf"{outer}\(\s*{inner}\(", text), text


def test_the_cost_penalties_do_not_swamp_a_small_edge():
    """Flat penalties made every candidate score negative once fitness measured the
    factor residual, which is an order of magnitude smaller than the raw ICIR. The
    search then ranked by cheapness: its best result was a bare three-node feature."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    from search.fitness import evaluate_fitness

    ctx = make_context(seed=6, n_dates=700)
    rng = np.random.default_rng(0)
    factors = rng.normal(0, 0.008, (len(ctx.index), 3))

    real = evaluate_fitness(
        parse("cs_rank(ts_slope(close, 20))"), ctx, scoring_for(ctx, aligned=factors)
    )
    trivial = evaluate_fitness(parse("cmf"), ctx, scoring_for(ctx, aligned=factors))

    assert real.value >= 0.0, "an alpha with an edge must not score negative"
    assert trivial.value >= 0.0
    # Cheapness alone must not beat predictive power.
    if abs(real.residual_sharpe) > abs(trivial.residual_sharpe):
        assert real.value > trivial.value


def test_cost_is_charged_as_a_share_of_the_edge():
    """Scale-invariant, so the trade-off means the same thing at any signal size."""
    import sys

    from search.fitness import evaluate_fitness

    sys.path.insert(0, "tests")
    from conftest import make_context

    ctx = make_context(seed=7, n_dates=600)
    expr = parse("cs_rank(ts_returns(close, 5))")

    cheap = evaluate_fitness(
        expr, ctx, scoring_for(ctx), turnover_discount=0.0, complexity_discount=0.0
    )
    charged = evaluate_fitness(
        expr, ctx, scoring_for(ctx), turnover_discount=0.3, complexity_discount=0.01
    )

    assert cheap.value >= charged.value >= 0.0


def test_a_run_stops_rather_than_swapping_the_machine():
    """Sizing the pool at start-up is not enough on a machine somebody is using: they
    open a browser, free memory halves, and a comfortable run becomes a fatal one."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    from search import evolve as evolve_fn

    ctx = make_context(seed=2, n_dates=400)
    # A floor nothing can satisfy, so the guard must fire on the first check.
    result = evolve_fn(
        ctx, scoring_for(ctx), generations=5, population_size=12, memory_floor=10**15
    )
    assert result.stopped_because == "memory"
    # Not convergence: the search was still learning and was interrupted, so restarting
    # from scratch on this basis would throw away a working population.
    assert not result.converged


def test_a_normal_run_is_not_stopped_by_the_guard():
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    from search import evolve as evolve_fn

    result = evolve_fn(
        ctx := make_context(seed=2, n_dates=400),
        scoring_for(ctx),
        generations=2,
        population_size=12,
    )
    assert result.stopped_because != "memory"


def test_the_floor_leaves_the_machine_usable():
    from search.parallel import MEMORY_FLOOR

    assert MEMORY_FLOOR >= 1_000_000_000


def test_the_elite_similarity_screen_engages_at_a_useful_threshold():
    """At 0.9 it passed a population whose median pairwise correlation was 0.64 — the
    alphas looked different and behaved identically. Structural diversity is not
    behavioural diversity, and only the second one matters to an ensemble."""
    from search.evolve import MAX_ELITE_SIMILARITY

    assert MAX_ELITE_SIMILARITY <= 0.7


def test_similar_behaviour_is_crowded_out_even_with_different_shapes():
    """The skeleton cap catches twenty spellings of one tree; this catches two different
    trees that happen to produce the same signal."""
    from search.evolve import diverse_top

    rng = np.random.default_rng(0)
    shared = rng.normal(size=256)
    twins = [
        Individual(
            parse(text),
            Fitness(value=1.0 - i * 0.01, fingerprint=shared + rng.normal(0, 1e-6, 256)),
        )
        for i, text in enumerate(
            ["cs_rank(ts_mean(close, 5))", "ts_slope(volume, 20)", "abs(ts_delta(high, 10))"]
        )
    ]
    distinct = Individual(
        parse("cs_rank(ts_std(low, 30))"),
        Fitness(value=0.5, fingerprint=rng.normal(size=256)),
    )

    chosen = diverse_top([*twins, distinct], k=3)
    assert distinct in chosen, "a genuinely different signal must reach the elites"
    assert sum(1 for c in chosen if c in twins) == 1, "near-identical signals must crowd"


def test_the_scored_quantity_is_recorded_on_the_result():
    """`Fitness.icir` meant one thing with factors and another without, with nothing
    marking which — so stored rows from either side were silently incomparable."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    from search.fitness import evaluate_fitness

    ctx = make_context(seed=8, n_dates=700)
    rng = np.random.default_rng(0)
    factors = rng.normal(0, 0.008, (len(ctx.index), 3))
    expr = parse("cs_rank(ts_returns(close, 5))")

    plain = evaluate_fitness(expr, ctx, scoring_for(ctx))
    residual = evaluate_fitness(expr, ctx, scoring_for(ctx, aligned=factors))

    assert plain.scored_on == "icir"
    assert np.isnan(plain.residual_sharpe)
    assert residual.scored_on == "residual_sharpe"
    assert np.isfinite(residual.residual_sharpe)
    # icir keeps its meaning in both cases: an information ratio of an IC series.
    assert np.isfinite(plain.icir) and np.isfinite(residual.icir)


def test_uncovered_dates_do_not_enter_as_real_zero_returns():
    """np.nansum over an all-NaN row returns 0.0, which np.isfinite accepts. On a
    252-window alpha that fabricated 42% of the series, pulling the mean toward zero and
    deflating the standard deviation — a systematic bias against long windows."""
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    from dsl import evaluate_alpha
    from search.fitness import factor_residual_series

    ctx = make_context(seed=3, n_dates=700)
    daily = forward_returns(ctx.panels["close"], 1)
    signal = evaluate_alpha(parse("cs_rank(ts_mean(close, 252))"), ctx)
    rng = np.random.default_rng(0)
    factors = rng.normal(0, 0.008, (len(ctx.index), 3))

    honest = factor_residual_series(signal, daily, factors)
    assert honest is not None
    honest_mean, honest_std = honest.mean(), honest.std(ddof=1)

    # What the old implementation produced, reconstructed here so the difference is a
    # measured quantity rather than an assertion about intent.
    weights = signal.to_numpy(dtype=float)
    fabricated = np.nansum(weights * daily.to_numpy(dtype=float), axis=1)
    usable = np.isfinite(fabricated) & np.isfinite(factors).all(axis=1)
    y = fabricated[usable]
    design = np.column_stack([np.ones(usable.sum()), factors[usable]])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    old = y - factors[usable] @ coefficients[1:]

    assert abs(old.std(ddof=1)) < abs(honest_std), "fabricated zeros deflate the spread"
    assert abs(old.mean() / old.std(ddof=1)) != pytest.approx(
        abs(honest_mean / honest_std), rel=0.01
    ), "and the ratio is the fitness term"


# --- Block 2: every term measures the object being scored --------------------


def _factor_setup(seed=12, n_dates=900):
    import sys

    sys.path.insert(0, "tests")
    from conftest import make_context

    ctx = make_context(seed=seed, n_dates=n_dates)
    rng = np.random.default_rng(seed)
    return (
        ctx,
        forward_returns(ctx.panels["close"], 5),
        forward_returns(ctx.panels["close"], 1),
        rng.normal(0, 0.008, (len(ctx.index), 3)),
    )


def test_stability_is_computed_on_the_scored_object():
    """Measured on the raw IC while the magnitude was a factor residual, this term gave a
    momentum clone near-full credit for stability of a quantity it was not scored on."""
    from search.fitness import evaluate_fitness

    ctx, fwd, daily, factors = _factor_setup()
    expr = parse("cs_rank(ts_returns(close, 5))")

    plain = evaluate_fitness(expr, ctx, scoring_for(ctx))
    residual = evaluate_fitness(expr, ctx, scoring_for(ctx, aligned=factors))

    assert plain.scored_on == "icir"
    assert residual.scored_on == "residual_sharpe"
    # Different objects, so the stability of each should differ; identical values would
    # mean one of them is still reading the other's series.
    assert plain.stability != pytest.approx(residual.stability, abs=1e-12)


def test_a_sign_flip_costs_most_of_the_edge_rather_than_all_of_it():
    """Rejecting outright was measured wrong: 61.2% of random expressions flip sign
    across three blocks on the real panel, so a hard cull removes most of the search
    space before anything is known about quality."""
    from search.fitness import STABILITY_WEIGHT, block_stability

    index = pd.bdate_range("2020-01-01", periods=600)
    flipping = pd.Series(np.concatenate([np.full(300, 0.05), np.full(300, -0.04)]), index=index)
    share, stable = block_stability(flipping)

    assert not stable
    assert share == 0.0
    kept = 1.0 - STABILITY_WEIGHT + STABILITY_WEIGHT * share
    assert kept == pytest.approx(0.1), "a tenth of the edge, not none and not half"


def test_thin_data_does_not_earn_full_credit():
    """Returning 1.0 below sixty observations gave the largest multiplier to the alphas
    with the least evidence."""
    from search.fitness import UNMEASURED_STABILITY, block_stability

    thin = pd.Series([0.01] * 20, index=pd.bdate_range("2020-01-01", periods=20))
    share, stable = block_stability(thin)
    assert stable
    # The assertion used to demand 1.0 while the test's own name said otherwise, which
    # is how the contradiction survived: full credit for the least evidence.
    assert share == UNMEASURED_STABILITY < 1.0


def test_the_residual_series_is_returned_not_its_moments():
    """Two moments cannot be split into sub-periods, which is what forced stability to
    read a different object from the magnitude."""
    from dsl import evaluate_alpha
    from search.fitness import factor_residual_series

    ctx, _, daily, factors = _factor_setup()
    signal = evaluate_alpha(parse("cs_rank(ts_returns(close, 5))"), ctx)
    residual = factor_residual_series(signal, daily, factors)

    assert isinstance(residual, pd.Series)
    assert residual.index.is_monotonic_increasing
    assert len(residual) > 100


def test_fitness_records_the_arithmetic_that_produced_it():
    """The discounts became multiplicative under unchanged names and values, so nothing
    marked which scoring function a stored row came from."""
    from search.fitness import FITNESS_VERSION, evaluate_fitness

    ctx, fwd, _, _ = _factor_setup()
    result = evaluate_fitness(parse("cs_rank(ts_returns(close, 5))"), ctx, scoring_for(ctx))
    assert result.fitness_version == FITNESS_VERSION
    assert FITNESS_VERSION >= 3, "scores with the old factor timing are version 2"


def test_monotonicity_is_no_longer_a_search_term():
    """It describes raw returns, so it cannot discount a score built on a residual."""
    import inspect

    from search.fitness import evaluate_fitness

    source = inspect.getsource(evaluate_fitness)
    assert "monotonicity" not in source
    assert "quantile_returns" not in source


# --- Block 4: the search remembers what the library already holds -------------


def test_crowding_can_be_given_a_prior():
    """The reference set started empty every generation, so the search knew what this
    generation contained and nothing about what it had already found."""
    from search.evolve import shared_fitness

    rng = np.random.default_rng(0)
    known = rng.normal(size=256)
    population = [
        Individual(parse("cs_rank(close)"), Fitness(value=1.0, fingerprint=known)),
        Individual(parse("cs_rank(volume)"), Fitness(value=1.0, fingerprint=rng.normal(size=256))),
    ]

    blind = shared_fitness(population, crowding_penalty=0.5)
    informed = shared_fitness(population, crowding_penalty=0.5, prior=[known])

    assert blind[0] == pytest.approx(1.0), "nothing precedes the first individual"
    assert informed[0] < blind[0], "an alpha the library already holds must be discounted"
    assert informed[1] == pytest.approx(blind[1], abs=1e-9), "a novel one is untouched"


def test_the_prior_reaches_evolve():
    """Computing a crowding prior nobody passes is the failure mode this repo has hit."""
    import inspect

    from research.runner import run_loop
    from search.evolve import evolve

    assert "crowding_prior" in inspect.signature(evolve).parameters
    source = inspect.getsource(run_loop)
    assert "library_fingerprints(" in source
    assert "crowding_prior=" in source


def test_the_similarity_threshold_follows_the_population():
    """A fixed threshold has a short useful life: 0.6 was calibrated against a population
    whose median correlation was 0.64, and goes quiet the moment it succeeds."""
    from search.evolve import MAX_ELITE_SIMILARITY, adaptive_similarity

    rng = np.random.default_rng(0)
    shared = rng.normal(size=256)
    alike = [
        Individual(
            parse("cs_rank(close)"),
            Fitness(value=1.0, fingerprint=shared + rng.normal(0, 0.01, 256)),
        )
        for _ in range(12)
    ]
    varied = [
        Individual(parse("cs_rank(close)"), Fitness(value=1.0, fingerprint=rng.normal(size=256)))
        for _ in range(12)
    ]

    assert adaptive_similarity(alike) <= MAX_ELITE_SIMILARITY
    assert adaptive_similarity(varied) < adaptive_similarity(alike)


def test_a_small_population_keeps_the_fixed_floor():
    from search.evolve import MAX_ELITE_SIMILARITY, adaptive_similarity

    assert adaptive_similarity([]) == MAX_ELITE_SIMILARITY


# --- the seed catalogue -------------------------------------------------------


def test_every_seed_builds_and_is_explained():
    """An expression nobody can explain is a liability in a seed set: it gets recombined
    into descendants nobody can explain either."""
    from search.seeds import SEED_EXPRESSIONS, seed_expressions

    assert 15 <= len(SEED_EXPRESSIONS) <= 40
    assert len(seed_expressions()) == len(SEED_EXPRESSIONS)
    for text, why in SEED_EXPRESSIONS:
        assert why and len(why) > 10, text


def test_the_seeds_are_alphas_not_fragments():
    from dsl import Type
    from search.seeds import seed_expressions

    for expr in seed_expressions():
        assert expr.type is Type.PANEL


def test_the_reference_alphas_all_appear_in_the_catalogue():
    """The gate is authoritative for expected signs, the catalogue for where the search
    starts. A test binds them so they cannot drift apart silently."""
    from search.seeds import SEED_EXPRESSIONS
    from validation.reference import REFERENCE_ALPHAS

    seeded = {text for text, _ in SEED_EXPRESSIONS}
    for reference in REFERENCE_ALPHAS:
        assert reference.expression in seeded, reference.name


def test_the_catalogue_reaches_the_runner():
    import inspect

    from research.runner import LoopConfig, run_loop

    assert LoopConfig().use_seed_catalogue is True
    assert "seed_expressions()" in inspect.getsource(run_loop)


def test_the_search_is_sized_for_the_space_it_now_covers():
    """The feature set went 6 -> 30 while the population stayed at 120."""
    from research.runner import LoopConfig

    config = LoopConfig()
    assert config.population_size >= 400
    assert config.generations_per_cycle >= 20


def test_the_adaptive_threshold_tightens_but_never_loosens():
    """A low percentile only looks adaptive: at the 25th it rejects 75% of pairs by
    construction, and on a diverse population that came out at 0.021 — tight enough to
    crowd out anything correlated at all."""
    from search.evolve import MAX_ELITE_SIMILARITY, adaptive_similarity

    rng = np.random.default_rng(0)
    shared = rng.normal(size=256)
    converged = [
        Individual(
            parse("cs_rank(close)"),
            Fitness(value=1.0, fingerprint=shared + rng.normal(0, 0.15, 256)),
        )
        for _ in range(24)
    ]
    diverse = [
        Individual(parse("cs_rank(close)"), Fitness(value=1.0, fingerprint=rng.normal(size=256)))
        for _ in range(24)
    ]

    assert adaptive_similarity(converged) == pytest.approx(MAX_ELITE_SIMILARITY)
    tightened = adaptive_similarity(diverse)
    assert 0.0 < tightened < MAX_ELITE_SIMILARITY


def test_the_adaptive_threshold_does_not_collapse_the_elite_set():
    """Too tight a screen leaves one elite and starves elitism entirely."""
    from search.evolve import adaptive_similarity, diverse_top

    rng = np.random.default_rng(1)
    # Genuinely different shapes, or the skeleton cap of three binds first and the test
    # measures that instead — which is what a first version of it did.
    shapes = [
        "cs_rank(close)",
        "ts_mean(volume, 20)",
        "abs(ts_delta(high, 10))",
        "cs_demean(ts_std(low, 30))",
        "ts_slope(typical_price, 60)",
        "log(dollar_volume)",
        "tanh(ts_rank(rsi, 15))",
        "neg(ts_sum(overnight_ret, 5))",
    ]
    population = [
        Individual(parse(text), Fitness(value=1.0 - i * 0.01, fingerprint=rng.normal(size=256)))
        for i, text in enumerate(shapes * 3)
    ]
    chosen = diverse_top(population, k=8, max_similarity=adaptive_similarity(population))
    assert len(chosen) >= 4, f"only {len(chosen)} elites survived the screen"


# --- semantic deduplication: one idea, one candidate --------------------------


def test_commutative_arguments_reach_the_same_form():
    """`mul(volume, ret)` and `mul(ret, volume)` were two trials for one alpha.

    Nothing in `dsl/` or `search/` had any notion of commutativity, so the pair cost two
    evaluations, two library rows, and — worst — two charges against the multiple-testing
    budget, raising the deflated-Sharpe bar every genuine discovery has to clear.
    """
    from dsl import canonical, parse
    from search.simplify import order_commutative

    for a, b in [
        ("mul(volume, close)", "mul(close, volume)"),
        ("add(rsi, close)", "add(close, rsi)"),
        ("maximum(close, volume)", "maximum(volume, close)"),
    ]:
        assert canonical(order_commutative(parse(a))) == canonical(order_commutative(parse(b))), a


def test_non_commutative_operators_keep_their_argument_order():
    """`a - b` is not `b - a`. A blanket "sort binary children" rule would be wrong."""
    from dsl import canonical, parse
    from search.simplify import order_commutative

    pairs = [
        ("sub(close, volume)", "sub(volume, close)"),
        ("div(close, volume)", "div(volume, close)"),
    ]
    for a, b in pairs:
        assert canonical(order_commutative(parse(a))) != canonical(order_commutative(parse(b))), a


def test_a_score_equivalent_root_is_stripped():
    """`cs_rank` at the root cannot change the score, so it cannot be a second candidate."""
    from dsl import canonical, parse
    from search.simplify import normalise_for_search

    assert canonical(normalise_for_search(parse("cs_rank(bollinger_pct_b)"))) == "bollinger_pct_b"
    assert canonical(normalise_for_search(parse("cs_rank(ts_returns(close, 5))"))) == canonical(
        parse("ts_returns(close, 5)")
    )
    # `cs_rank(cs_rank(x))` is not testable here: the parser already refuses to nest an
    # idempotent operator in itself, which is a different guard doing its own job.


@pytest.mark.parametrize("wrapper", ["tanh({})", "abs({})", "sqrt({})", "log({})", "inverse({})"])
def test_roots_that_carry_information_are_not_stripped(wrapper):
    """Only the exactly-zero case is collapsible, and it was decided by measurement.

    On the `2026-08-17` panel the IC difference against the bare feature was 0.000e+00 for
    `cs_rank` and non-zero for every one of these: `tanh` 1.14e-07 (saturation creates
    ties), `abs` 3.37e-04 (not monotone), and `sqrt`/`log`/`inverse` change coverage or are
    discontinuous. A rule that swept them in would be the unsound simplification this
    module was burned by once already.
    """
    from dsl import canonical, parse
    from search.simplify import normalise_for_search

    text = wrapper.format("bollinger_pct_b")
    assert canonical(normalise_for_search(parse(text))) == canonical(parse(text))


def test_the_generator_only_emits_normalised_forms():
    """The rule has to fire where candidates are made, or it is decoration."""
    import numpy as np

    from dsl import canonical
    from search.grammar import random_alpha
    from search.simplify import normalise_for_search

    rng = np.random.default_rng(0)
    for _ in range(300):
        expr = random_alpha(rng)
        assert canonical(normalise_for_search(expr)) == canonical(expr)


def test_normalising_the_seed_catalogue_does_not_collapse_it():
    """23 of the hand-written seeds are rooted in `cs_rank`.

    An earlier version of this change *rejected* score-equivalent roots at scoring time
    instead of normalising at entry. That would have silently discarded three quarters of
    the catalogue and left every seeded cycle starting from almost nothing — the exact
    class of defect this project keeps shipping. Normalising must leave the seeds distinct.
    """
    from dsl import canonical
    from search.seeds import SEED_EXPRESSIONS, seed_expressions

    seeds = seed_expressions()
    assert len(seeds) == len(SEED_EXPRESSIONS), "every seed must survive normalisation"
    assert len({canonical(e) for e in seeds}) == len(seeds), "and they must stay distinct"


# --- coverage is a share of what could have been covered ----------------------


def turnover_of_names(n_dates=600):
    """Three sets of names, each in the index for a third of the time."""
    rng = np.random.default_rng(2)
    dates = pd.DatetimeIndex(list(pd.bdate_range("2004-01-01", periods=n_dates)))
    names = [f"A{i:03d}" for i in range(180)]
    third = n_dates // 3
    live = pd.DataFrame(False, index=dates, columns=names)
    for i in range(3):
        live.iloc[i * third : (i + 1) * third, i::3] = True
    moves = rng.normal(0, 0.02, live.shape)
    panels = {
        "close": pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)), dates, names).where(live),
        "volume": pd.DataFrame(rng.lognormal(13, 0.5, live.shape), dates, names).where(live),
    }
    sectors = pd.DataFrame([[f"S{i // 3 % 4}" for i in range(180)]] * n_dates, dates, names)
    return Context(panels, {}, sectors.where(live))


def test_a_formula_defined_on_every_live_name_has_full_coverage():
    """Against every column it scored 0.33, because names that had left were counted."""
    ctx = turnover_of_names()
    result = evaluate_fitness(parse("cs_rank(volume)"), ctx, scoring_for(ctx))
    assert result.coverage == pytest.approx(1.0)


def test_names_outside_the_index_do_not_make_a_formula_thin():
    """Live on half of each name's days. That is a sixth of all cells: under the 20% bar."""
    ctx = turnover_of_names()
    result = evaluate_fitness(parse("cs_rank(ts_mean(close, 100))"), ctx, scoring_for(ctx))
    assert result.coverage == pytest.approx(0.5, abs=0.02)
    assert result.rejected == ""


def test_history_before_a_segment_is_not_part_of_its_coverage():
    _, later = split_context(turnover_of_names(), 0.5)
    result = evaluate_fitness(parse("cs_rank(volume)"), later, scoring_for(later))
    assert later.warmup > 0
    assert result.coverage == pytest.approx(1.0)


def test_a_panel_with_no_known_sector_is_an_error_not_a_thin_formula(ctx):
    nowhere = Context(ctx.panels, ctx.market, ctx.sectors.where(ctx.sectors.isna()))
    with pytest.raises(EvaluationError, match="no session has a stock with a price"):
        evaluate_fitness(parse("cs_rank(volume)"), nowhere, scoring_for(nowhere))
