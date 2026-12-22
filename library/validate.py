"""Running the stored library through the acceptance gauntlet.

The search is deliberately permissive: it optimises in-sample fitness on the training
segment and writes whatever it finds. Nothing it stores has been tested. `split_context`
reserves a validation segment and a holdout segment that the search never loads, and
until this existed neither was ever read — the library held thousands of candidates whose
only evidence was the fit that selected them.

Measured on the first real library, in-sample ICIR of 0.145 became 0.042 out of sample:
**71% of the apparent edge was fitted noise**, and four of the top forty reversed sign.
That is the number this command exists to charge candidates against.

Which segment
-------------
Defaults to `validation`, not `holdout`. A holdout keeps its meaning only while it is
unexamined, and this command is meant to be re-run — after a search, after changing a
threshold, after adding a gate. Each run spends a little of the segment's independence,
so it spends the middle one and leaves the last for the ensemble and the final backtest.
`--segment holdout` is there for when that moment comes.

Order
-----
Candidates are offered best-first, because the redundancy gate judges each against those
already accepted. Offered the other way round, a weak alpha would be accepted first and
would then reject the stronger one that restates it.
"""

from __future__ import annotations

import argparse
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from backtesting.metrics import ic_summary, rank_ic, rank_ic_within_sector, sharpe
from backtesting.returns import alpha_returns, forward_returns
from data.factors import factors_on_realization, fetch_factors
from dsl import Context, Expr, evaluate_alpha, parse
from search.evolve import split_context
from validation.attribution import require_factor_coverage
from validation.pipeline import DEFAULT_PERMUTATIONS, Thresholds, Verdict, build_library
from validation.redundancy import PCAReport, effective_trials, pca_report

from .progress import Progress, _duration
from .store import (
    Connection,
    claim_holdout,
    connect,
    create_schema,
    record_evaluation,
    record_snapshot,
    record_verdict,
)

#: How many alphas the population PCA is estimated from. The correlation matrix is
#: pairwise over full panels, so this is quadratic; a sample of the strongest candidates
#: measures how much the search repeated itself just as well as the whole library would.
PCA_SAMPLE = 80


def candidates(conn: Connection, limit: int) -> pd.DataFrame:
    """Live alphas, strongest first by the only evidence available before validation.

    `in_sample_ic` comes along because the orientation of the alpha has to be decided on
    data the search already saw. Choosing it out of sample would be a free sign flip
    granted on the test segment.

    Both come from **the same run** — the one that produced the best fitness. Taking the
    max fitness and the *mean* IC let them disagree: `ic_mean` is signed, so an alpha
    scoring +0.04 in one run and -0.035 in another averages to +0.0025, and one scoring
    +0.04 and -0.04 averages to exactly zero. At zero the `in_sample_ic != 0` guard in
    `validate` fails, orientation silently falls back to the out-of-sample branch, and
    the leak closed in PR #23 reopens — for precisely the alphas whose in-sample sign was
    least stable, which are the ones that most need it closed.
    """
    return pd.DataFrame(
        conn.execute(
            """
            WITH ranked AS (
                SELECT a.alpha_hash, a.expression, r.fitness,
                       r.ic_mean AS in_sample_ic,
                       row_number() OVER (
                           PARTITION BY a.alpha_hash
                           ORDER BY r.fitness DESC NULLS LAST, r.run_id DESC
                       ) AS rank
                FROM alpha a JOIN search_result r USING (alpha_hash)
                WHERE a.superseded_by IS NULL
            )
            SELECT alpha_hash, expression, fitness, in_sample_ic
            FROM ranked
            WHERE rank = 1
            ORDER BY fitness DESC NULLS LAST, alpha_hash
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def total_trials(conn: Connection) -> int:
    """Every distinct candidate every search examined, across all runs.

    Reported as a cross-check rather than charged. See `charged_trials` below for what
    the multiple-testing gate actually uses and why the two differ.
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
        "ic_tstat": summary.get("tstat"),
        "n_dates": summary["n_dates"],
        "ic_universe": float(rank_ic(signal, fwd).mean()),
    }


def validate_library(
    conn: Connection,
    full: Context,
    as_of: pd.Timestamp,
    segment: str = "validation",
    limit: int = 300,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    permutations: int = DEFAULT_PERMUTATIONS,
    factors: pd.DataFrame | None = None,
    show_progress: bool = True,
    timing: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Score every stored alpha out of sample and record what stopped it.

    `timing`, when supplied, is filled in with how long the run took and where it went.
    An out-parameter rather than a second return value: every caller of this function
    wants the report, and only the command line wants the clock.
    """
    # Idempotent, and it carries the ALTER statements that add columns to a database
    # created before those columns existed — which every working library is.
    create_schema(conn)
    train, validation, holdout = split_context(full, purge=horizon)
    oos = {"validation": validation, "holdout": holdout}[segment]

    frame = candidates(conn, limit)
    if frame.empty:
        return pd.DataFrame()

    snapshot = record_snapshot(conn, full.panels, as_of)
    if segment == "holdout":
        claim_holdout(conn, snapshot.snapshot_id, "library validation")
    # Injectable so the suite can run without reaching Ken French's server.
    factors = fetch_factors() if factors is None else factors
    n_trials = total_trials(conn)

    # Two population statistics, both measured on the segment being judged and both
    # feeding the multiple-testing gate: how much the candidates repeat one another, and
    # how widely their Sharpe ratios actually spread.
    sample: dict[str, pd.DataFrame] = {}
    sample_returns: list[pd.Series] = []
    daily_fwd = forward_returns(oos.panels["close"], 1)
    thresholds = thresholds or Thresholds()

    # Checked before the first candidate, because verdicts are committed one at a time.
    earned = factors_on_realization(factors, oos.score_index, oos.index).notna().all(axis=1)
    paid = daily_fwd.loc[oos.score_index].notna().any(axis=1)
    covered, sessions = int((earned & paid).sum()), int(paid.sum())
    require_factor_coverage(covered, sessions, thresholds.min_oos_dates)
    if covered < sessions:
        print(
            f"no factor data for {sessions - covered} of {sessions} sessions; "
            "they are left out of the attribution"
        )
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
    for row in frame.itertuples():
        try:
            parsed.append(parse(str(row.expression)))
        except Exception:  # noqa: BLE001 - unparseable rows are damage, not results
            continue
        signs.append(getattr(row, "in_sample_ic", None))
        keep.append(row)

    rows: list[dict[str, Any]] = []
    bar = Progress(len(parsed), label="validating") if show_progress else None
    accepted_count = 0

    def persist(verdict: Verdict, signal: pd.DataFrame | None) -> None:
        """Record each decision as it is made, rather than after the whole run."""
        nonlocal accepted_count
        position = len(rows) + 1
        row = keep[position - 1]
        if verdict.accepted:
            accepted_count += 1
        if bar:
            bar.update(position, f"accepted {accepted_count}")

        try:
            record_verdict(
                conn,
                verdict,
                snapshot,
                n_trials,
                segment=segment,
                commit=False,
            )
            # Both segments, so the in-sample/out-of-sample gap is visible per alpha
            # rather than only in aggregate. One transaction prevents a verdict from
            # surviving without the measurements that explain it.
            for name, ctx in (("train", train), (segment, oos)):
                record_evaluation(
                    conn,
                    row.alpha_hash,
                    snapshot,
                    name,
                    horizon,
                    ctx.index,
                    _metrics(parsed[position - 1], ctx, horizon),
                    commit=False,
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        rows.append({"expression": row.expression, **verdict.row()})

    # One acceptance loop, shared with `build_library`. Reimplementing it here is how the
    # two paths drifted: this one passed the in-sample orientation and the empirical
    # trial dispersion, and the other did not.
    started = perf_counter()
    result = build_library(
        parsed,
        oos,
        factors,
        # Already discounted for redundancy, so `validate` must not discount again.
        n_trials=max(int(round(charged)), 1),
        horizon=horizon,
        thresholds=thresholds,
        permutations=permutations,
        population=None,
        in_sample_ic=signs,
        trial_sr_std=trial_sr_std,
        on_verdict=persist,
    )
    elapsed = perf_counter() - started

    if bar:
        bar.close(f"accepted {accepted_count}")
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
    from data.panels_io import latest_snapshot, load_context

    parser = argparse.ArgumentParser(
        prog="python -m library validate",
        description="Run stored alphas through the out-of-sample acceptance gates.",
    )
    parser.add_argument(
        "--segment",
        choices=("validation", "holdout"),
        default="validation",
        help="which reserved segment to judge on (default: validation, keeping the holdout clean)",
    )
    parser.add_argument("--limit", type=int, default=300, help="how many alphas to validate")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--quiet", action="store_true", help="no progress bar")
    args = parser.parse_args()

    conn = connect()
    print("loading panels...", flush=True)
    path = latest_snapshot()
    timing: dict[str, Any] = {}
    report = validate_library(
        conn,
        load_context(path),
        pd.Timestamp(path.name),
        segment=args.segment,
        limit=args.limit,
        horizon=args.horizon,
        permutations=args.permutations,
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
    print(f"\nvalidated {len(report)} alphas on the {args.segment} segment")
    print(f"accepted {len(passed)}\n")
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
        # Only gates that ran appear. A gate absent from this table was never reached,
        # which is a different statement from having cost nothing.
        shown = gates.copy()
        shown["share"] = shown["share"].map(lambda v: f"{v:.0%}")
        print(shown.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
