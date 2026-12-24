"""Judging the stored library on the admission days, which the search never loads.

The days after them are not read here. `research strategy` judges the combined book there,
and an alpha chosen on those days would arrive with its luck already counted.

The search is deliberately permissive: it optimises in-sample fitness on the training
segment and writes whatever it finds. Nothing it stores has been tested.

Every alpha ever judged on these days belongs to one set, because how many were tried
decides how surprising the best of them is. A run therefore counts the alphas of every
other run on the same days, also of studies that end later, and judging a few of them again
is no easier. An alpha that a later run leaves out keeps the verdict, and the bar, it had. So
the promise about luck holds for one run, and weakens slowly over many searches judged on the
same days.

Each run adds a judgement with the exact set of tries it counted, and changes no earlier one.
`python -m library show --judgement N` decides an old one again from its own set.

One discovery is one independent idea. Formulas that rank the stocks alike on the search days
are one idea: its best formula in training is judged, and the others get no verdict of their own.
Of two that cannot be compared the weaker one is not judged and counts as a try that failed.

Candidates are offered best-first, so the similarity stored with each accepted alpha is to
the stronger ones before it.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import asdict
from time import perf_counter
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd

from backtesting.metrics import ic_summary, rank_ic, rank_ic_within_sector, sharpe
from backtesting.returns import alpha_returns, forward_returns
from data.panels import code_version
from data.panels_io import fingerprint_inputs
from dsl import Context, Expr, evaluate_alpha, parse
from search.evolve import split_context
from validation.attribution import segment_factors
from validation.pipeline import Thresholds, Verdict, build_library, shared_bar
from validation.redundancy import PCAReport, effective_trials, pca_report
from validation.significance import FALSE_DISCOVERY_RATE

from .ideas import Idea, admission_ideas, in_doubt, place_finds
from .progress import Progress, _duration
from .store import (
    CANNOT_BE_COMPARED,
    CANNOT_BE_READ,
    Connection,
    best_in_training,
    connect,
    one_at_a_time,
    record_copy,
    record_evaluation,
    record_judgement,
    record_snapshot,
    record_verdict,
    require_current_schema,
    require_unexposed,
    tried_on,
)

#: How many alphas the population PCA is estimated from. The correlation matrix is
#: pairwise over full panels, so this is quadratic; a sample of the strongest candidates
#: measures how much the search repeated itself just as well as the whole library would.
PCA_SAMPLE = 80


def candidates(conn: Connection, first_admitted: pd.Timestamp) -> pd.DataFrame:
    """Stored alphas, strongest first by the only evidence available before validation.

    Only searches that knew nothing from `first_admitted` on count (decision D14). An alpha
    that no such search found is left out by name: it was fitted on the days that would admit
    it, or may have been.
    """
    unusable = conn.execute(
        """
        SELECT a.expression, count(s.offered_before) = 0 AS unrecorded
        FROM alpha a JOIN search_result r USING (alpha_hash) JOIN search_run s USING (run_id)
        GROUP BY a.alpha_hash, a.expression
        HAVING NOT coalesce(bool_or(s.offered_before <= %s), false)
        ORDER BY a.expression
        """,
        (first_admitted.date(),),
    ).fetchall()
    for unrecorded, reason in (
        (False, f"searches that read days from {first_admitted:%Y-%m-%d} on, or started from them"),
        (True, "searches whose starting formulas nobody recorded, so they are exploratory"),
    ):
        names = [row["expression"] for row in unusable if row["unrecorded"] is unrecorded]
        if names:
            print(f"leaving out {len(names)} found only by {reason}: " + "; ".join(names))
    return best_in_training(conn, first_admitted)


def pick_ideas(
    rows: pd.DataFrame, searched: Context, limit: int, show: bool
) -> tuple[list[Idea], list[Idea]]:
    """The strongest ideas, which are judged, and all of them.

    Which formulas are copies is asked of the search days, before anything is measured on the
    days that admit.
    """
    bar = Progress(len(rows), label="comparing formulas") if show else None

    def ranked() -> Iterator[Any]:
        for i, row in enumerate(rows.itertuples(), start=1):
            yield row
            if bar:
                bar.update(i)

    all_ideas = list(admission_ideas(ranked(), searched))
    ideas = all_ideas[:limit]
    if bar:
        bar.close()
    n = sum(1 + len(idea.copies) for idea in ideas)
    if n == len(rows):
        print(
            f"the first {n} stored formulas are {len(ideas)} different ideas; one of each is judged"
        )
    else:
        print(f"judging the strongest {len(ideas)} ideas, stated by {n} of {len(rows)} formulas")
    return ideas, all_ideas


def one_find_per_idea(
    conn: Connection,
    others: list[dict[str, Any]],
    ideas: list[Idea],
    n_judged: int,
    searched: Context,
) -> dict[str, str]:
    """Turn every earlier find that states an idea again into a miss, in place.

    One idea is one discovery. A second find of it, by another formula, in an earlier run or at
    another horizon, would loosen the bar for everything judged beside it. It was still tried,
    so it stays in the count. The first `n_judged` of `ideas` get their answer now, so nothing
    earlier counts as a find of them; any other idea keeps one.

    A find that cannot be compared with what counts is a miss too, because it may be the same
    idea. It hides no other wording, and still shows which of the others are one idea.
    Returns each of those that a judged idea answers for.
    """
    fitness = {
        str(row.alpha_hash): float(row.fitness)
        for idea in ideas
        for row in [idea.row, *idea.copies]
    }
    low = [trial for trial in others if trial["p"] <= FALSE_DISCOVERY_RATE]
    text = {
        row["alpha_hash"]: row["expression"]
        for row in conn.execute(
            "SELECT alpha_hash, expression FROM alpha WHERE alpha_hash = ANY(%s)",
            ([trial["alpha"] for trial in low],),
        )
    }
    finds = [
        SimpleNamespace(alpha_hash=trial["alpha"], expression=text[trial["alpha"]], trial=trial)
        for trial in low
    ]
    doubted: set[int] = set()
    while True:
        kept, answered = _one_each(finds, doubted, ideas, n_judged, searched)
        # Of a formula that this study may not offer it may not know the score.
        kept.sort(key=lambda find: -fitness.get(str(find[0].alpha_hash), -np.inf))
        doubtful = in_doubt(kept, ideas[:n_judged], searched)
        if doubtful is None:
            break
        doubted.add(id(doubtful))
    for find in finds:
        if not any(find is one for one, _ in kept):
            find.trial["p"] = 1.0
    return answered


def _one_each(
    finds: list[Any], doubted: set[int], ideas: list[Idea], n_judged: int, searched: Context
) -> tuple[list[tuple[Any, list[Idea]]], dict[str, str]]:
    """(one find for each idea that has no answer now, and its leaders; what is answered now).

    A find that this study may not offer is in none of `ideas`, and is placed by what it says.
    One in `doubted` is grouped like the others, and neither counts nor leads.
    """
    idea_of = {
        str(member.alpha_hash): i
        for i, idea in enumerate(ideas)
        for member in [idea.row, *idea.copies]
    }
    counted = set(range(n_judged))
    leaders: dict[int, list[Idea]] = {id(find): [] for find in finds}
    misses = set(doubted)
    rows = []
    for find in finds:
        i = idea_of.get(str(find.alpha_hash))
        if i is None:
            rows.append(find)
        elif i in counted or ideas[i].signal is None:
            misses.add(id(find))
        elif id(find) not in doubted:
            counted.add(i)
            leaders[id(find)].append(ideas[i])
    answered: dict[str, str] = {}
    for i, found in place_finds(rows, ideas, searched):
        able = [find for find in found if id(find) not in doubted]
        misses |= {id(find) for find in (able if i in counted else able[1:])}
        if able:
            leaders[id(able[0])].append(ideas[i])
            counted.add(i)
        if i < n_judged:
            leader = str(ideas[i].row.alpha_hash)
            answered |= {str(find.alpha_hash): leader for find in found}
    # Finds that are one idea among themselves stay one, with and without those answered now:
    # neither an answer nor a stored formula that nobody judged may split a find in two.
    unanswered = [find for find in rows if str(find.alpha_hash) not in answered]
    for group in [*admission_ideas(rows, searched), *admission_ideas(unanswered, searched)]:
        kept = [find for find in [group.row, *group.copies] if id(find) not in misses]
        # Of an unreadable formula nobody can say any more which idea it was.
        misses |= {id(find) for find in (kept if group.signal is None else kept[1:])}
        if kept and id(group.row) not in doubted:
            leaders[id(kept[0])].append(group)
    return [(find, leaders[id(find)]) for find in finds if id(find) not in misses], answered


def total_trials(conn: Connection) -> int:
    """Every distinct candidate every search examined, across all runs.

    Stored with each verdict for reading. No decision uses it.
    """
    row = conn.execute("SELECT coalesce(sum(distinct_trials), 0) AS n FROM search_run").fetchone()
    return int(row["n"]) if row is not None else 0


def charged_trials(n_tested: int, population: PCAReport) -> float:
    """How many independent hypotheses this segment has actually been asked.

    Not the search's trial count. Those trials were spent on the *training* segment, and
    selecting on training data consumes no degrees of freedom on a segment the search
    never loaded. What inflates results here is the number of candidates scored *here* —
    discounted, as always, by how much they repeat one another.

    Charging the search's count instead was costing roughly an order of magnitude: 9,964
    raw trials discounted to 1,625, against 300 tested that span maybe a few dozen
    independent ideas. The bar moved from ~2.0 annualised Sharpe to ~1.5.
    """
    return effective_trials(max(n_tested, 1), population)


def population_sharpe_dispersion(returns: list[pd.Series]) -> float | None:
    """Measured spread of per-period Sharpe ratios across the tested population.

    This is the quantity the deflated Sharpe ratio actually asks for. Left unset it
    falls back to the null sampling error of a single Sharpe estimate, which describes
    a different population — one draw's noise, rather than the observed spread of the
    draws we made.
    """
    scores = []
    for series in returns:
        n = int(series.notna().sum())
        if n < 3:
            continue
        value = sharpe(series) / np.sqrt(252)
        if np.isfinite(value):
            scores.append(value)
    if len(scores) < 3:
        return None
    return float(np.std(scores, ddof=1))


def _metrics(expr: Expr, ctx: Context, horizon: int) -> dict[str, Any]:
    """Per-segment metrics, on the same statistic every gate reads.

    Recording whole-universe IC here while the gates score within-sector would make the
    stored decay numbers incomparable with the decisions taken from them.
    """
    signal = evaluate_alpha(expr, ctx)
    fwd = forward_returns(ctx.panels["close"], horizon)
    summary = ic_summary(rank_ic_within_sector(signal, fwd, ctx.sectors), horizon)
    return {
        "ic_mean": summary["mean"],
        "icir": summary["icir"],
        "ic_tstat": summary["t_stat"],
        "n_dates": summary["n_dates"],
        "ic_universe": float(rank_ic(signal, fwd).mean()),
    }


@one_at_a_time
def validate_library(
    conn: Connection,
    full: Context,
    as_of: pd.Timestamp,
    factors: pd.DataFrame,
    limit: int = 300,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    show_progress: bool = True,
    timing: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Score every stored alpha out of sample and record what stopped it.

    `timing`, when supplied, is filled in with how long the run took and where it went.
    An out-parameter rather than a second return value: every caller of this function
    wants the report, and only the command line wants the clock.
    """
    require_current_schema(conn)
    require_unexposed(conn, full.index)
    train, oos, judgement = split_context(full, purge=horizon)

    stored = candidates(conn, oos.score_index[0])
    if stored.empty:
        return pd.DataFrame()

    snapshot = record_snapshot(conn, {**full.panels, "sectors": full.sectors}, as_of)
    # Before the first candidate, so that a bad file stops the run while it is cheap.
    thresholds = thresholds or Thresholds()
    _, lost, sessions = segment_factors(factors, oos, thresholds.min_oos_dates)
    if lost:
        print(
            f"no factor data for {lost} of {sessions} sessions; "
            "they are left out of the attribution"
        )
    n_trials = total_trials(conn)
    ideas, all_ideas = pick_ideas(stored, train, limit, show_progress)
    frame = pd.DataFrame([idea.row for idea in ideas])
    copies_of = {str(idea.row.alpha_hash): idea.copies for idea in ideas}

    # How much the candidates repeat one another and how widely their Sharpe ratios spread.
    # Only the deflated Sharpe gate reads them, and no run asks for that gate (task CL-01).
    sample: dict[str, pd.DataFrame] = {}
    sample_returns: list[pd.Series] = []
    daily_fwd = forward_returns(oos.panels["close"], 1)
    bar = Progress(min(len(frame), PCA_SAMPLE), label="pca sample") if show_progress else None
    for position, row in enumerate(frame.head(PCA_SAMPLE).itertuples(), start=1):
        if bar:
            bar.update(position)
        try:
            expression = str(row.expression)
            signal = evaluate_alpha(parse(expression), oos)
        except Exception:  # noqa: BLE001 - an unevaluable candidate contributes nothing
            continue
        sample[expression] = signal
        sample_returns.append(alpha_returns(signal, daily_fwd))
    if bar:
        bar.close()
    population = pca_report(sample)
    trial_sr_std = population_sharpe_dispersion(sample_returns)
    charged = charged_trials(len(frame), population)

    # Parse first, so an unparseable row is library damage reported here rather than an
    # exception halfway through the acceptance loop.
    parsed: list[Expr] = []
    signs: list[float | None] = []
    keep: list[Any] = []
    broken: list[Any] = []
    not_judged: list[Verdict] = []

    def fail(row: Any, reason: str, notes: str = "") -> None:
        """Not judged, named below, and counted as a failed try."""
        broken.append(row)
        not_judged.append(
            Verdict(
                expression=str(row.expression),
                alpha_hash=str(row.alpha_hash),
                rejected_by=reason,
                decision_p=1.0,
                notes=notes,
            )
        )

    for row, idea in zip(frame.itertuples(), ideas, strict=True):
        try:
            expr = parse(str(row.expression))
        except Exception:  # noqa: BLE001 - `fail` names it
            fail(row, CANNOT_BE_READ)
            continue
        if idea.not_compared:
            fail(row, CANNOT_BE_COMPARED, idea.not_compared)
            continue
        parsed.append(expr)
        signs.append(cast(float | None, row.in_sample_ic))
        keep.append(row)

    unreadable = [v.expression for v in not_judged if v.rejected_by == CANNOT_BE_READ]
    if unreadable:
        plural = len(unreadable) > 1
        print(
            f"{len(unreadable)} stored formula{'s' if plural else ''} cannot be read and "
            f"count{'' if plural else 's'} as tried: " + "; ".join(unreadable)
        )
    for verdict in not_judged:
        if verdict.rejected_by == CANNOT_BE_COMPARED:
            print(
                f"not judged, counted as a try that failed: {verdict.expression} "
                f"{CANNOT_BE_COMPARED} {verdict.notes}"
            )
    offered = [str(value) for value in frame.alpha_hash]
    # What a verdict reads: nothing after the admission days.
    inputs = fingerprint_inputs(oos, factors=factors.loc[: oos.index[-1]])
    others = tried_on(
        conn, snapshot, inputs, horizon, oos.score_index, offered, judgement.score_index[0]
    )
    answered = one_find_per_idea(conn, others, all_ideas, len(ideas), train)
    if others:
        print(f"{len(others)} other tests were made on these days before and count as tried")

    bar = Progress(len(parsed), label="validating") if show_progress else None

    # One acceptance loop, shared with `build_library`. Reimplementing it here is how the
    # two paths drifted: this one passed the in-sample orientation and the empirical
    # trial dispersion, and the other did not.
    started = perf_counter()
    try:
        result = build_library(
            parsed,
            oos,
            factors,
            # Already discounted for redundancy, so `validate` must not discount again.
            n_trials=max(int(round(charged)), 1),
            horizon=horizon,
            thresholds=thresholds,
            population=None,
            in_sample_ic=signs,
            earlier=[trial["p"] for trial in others] + [v.decision_p for v in not_judged],
            trial_sr_std=trial_sr_std,
            on_measured=bar.update if bar else None,
        )
        verdicts = [*result.verdicts, *not_judged]
        judged = [{"alpha": v.alpha_hash, "horizon": horizon, "p": v.decision_p} for v in verdicts]
        trials = [*judged, *others]
        for verdict in not_judged:
            verdict.p_bar = shared_bar([trial["p"] for trial in trials], FALSE_DISCOVERY_RATE)
            verdict.judged_with = len(trials)
            verdict.judged_through = oos.index[-1].date()
        judgement_id = record_judgement(
            conn,
            snapshot,
            horizon,
            oos.score_index,
            {
                "thresholds": asdict(thresholds),
                "false_discovery_rate": FALSE_DISCOVERY_RATE,
                "limit": limit,
                "code": code_version(),
                "inputs": inputs,
            },
            trials,
        )
        rows: list[dict[str, Any]] = []
        for row, verdict in zip([*keep, *broken], verdicts, strict=True):
            record_verdict(conn, verdict, snapshot, n_trials, judgement_id, int(row.run_id))
            formulas = 1 + len(copies_of[str(row.alpha_hash)])
            rows.append({**verdict.row(), "expression": row.expression, "formulas": formulas})
        copies = {
            str(c.alpha_hash): leader for leader, restated in copies_of.items() for c in restated
        }
        # The same horizon only: at another one the earlier answer stands.
        same = {str(t["alpha"]) for t in others if t["horizon"] in (horizon, None)}
        copies |= {name: leader for name, leader in answered.items() if name in same}
        for name in sorted(set(copies) - {verdict.alpha_hash for verdict in verdicts}):
            through = oos.index[-1].date()
            record_copy(conn, name, copies[name], snapshot, judgement_id, through)
        # Both segments, so the in-sample/out-of-sample gap is visible per alpha rather
        # than only in aggregate.
        for row, expr in zip(keep, parsed, strict=True):
            for name, ctx in (("train", train), ("validation", oos)):
                metrics = _metrics(expr, ctx, horizon)
                days = ctx.score_index
                record_evaluation(
                    conn, row.alpha_hash, snapshot, name, horizon, days, metrics, commit=False
                )
        # The whole set at once: after half of one, the next run would count too few tries.
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    elapsed = perf_counter() - started

    if bar:
        bar.close(f"accepted {len(result.accepted)}")
    print(f"judgement {judgement_id}: new, so it counts all {len(trials)} tries made up to now")
    if timing is not None:
        timing.update(
            {
                "seconds": elapsed,
                "candidates": len(parsed),
                "seconds_per_candidate": elapsed / max(len(parsed), 1),
                "gates": result.timing(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    from data.panels_io import latest_snapshot, load_context, load_factors

    parser = argparse.ArgumentParser(
        prog="python -m library validate",
        description="Judge stored alphas on the admission days, as one set with earlier runs.",
    )
    parser.add_argument("--limit", type=int, default=300, help="how many different ideas to judge")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--quiet", action="store_true", help="no progress bar")
    args = parser.parse_args()

    conn = connect()
    require_current_schema(conn)  # before minutes of loading
    print("loading panels...", flush=True)
    path = latest_snapshot()
    timing: dict[str, Any] = {}
    report = validate_library(
        conn,
        load_context(path),
        pd.Timestamp(path.name),
        load_factors(path),
        limit=args.limit,
        horizon=args.horizon,
        show_progress=not args.quiet,
        timing=timing,
    )

    if report.empty:
        print("no alphas to validate")
        return

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 46)
    pd.set_option("display.float_format", lambda v: f"{v:+.4f}")
    passed = report[report.accepted]
    print(
        f"\njudged {len(report)} ideas on the admission days; "
        f"{report.formulas.sum()} stored formulas state them"
    )
    print(
        f"accepted {len(passed)} ideas, stated by {passed.formulas.sum()} formulas; on average "
        "at most a tenth of those let in are luck. "
        f"{int(passed.strict.sum())} also pass the stricter rule\n"
    )
    if not passed.empty:
        print(passed.drop(columns=["accepted", "rejected_by"]).to_string(index=False))
    print("\nwhere the rest stopped:")
    print(report[~report.accepted].rejected_by.value_counts().to_string())

    gates = timing.get("gates")
    if gates is not None and not gates.empty:
        print(
            f"\nwhere the time went: {_duration(timing['seconds'])} total, "
            f"{timing['seconds_per_candidate']:.2f}s per candidate"
        )
        # Only checks that ran appear.
        shown = gates.copy()
        shown["share"] = shown["share"].map(lambda v: f"{v:.0%}")
        print(shown.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
