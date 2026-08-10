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
import warnings

import pandas as pd

from backtesting.metrics import ic_summary, rank_ic
from backtesting.returns import forward_returns
from dsl import Context, evaluate_alpha, parse
from search.evolve import split_context
from validation.factors import fetch_factors
from validation.pipeline import Thresholds, validate
from validation.redundancy import pca_report

from .progress import Progress
from .store import connect, create_schema, record_evaluation, record_snapshot, record_verdict

#: How many alphas the population PCA is estimated from. The correlation matrix is
#: pairwise over full panels, so this is quadratic; a sample of the strongest candidates
#: measures how much the search repeated itself just as well as the whole library would.
PCA_SAMPLE = 80


def candidates(conn, limit: int) -> pd.DataFrame:
    """Live alphas, strongest first by the only evidence available before validation."""
    return pd.DataFrame(
        conn.execute(
            """
            SELECT a.alpha_hash, a.expression, max(r.fitness) AS fitness
            FROM alpha a JOIN search_result r USING (alpha_hash)
            WHERE a.superseded_by IS NULL
            GROUP BY a.alpha_hash, a.expression
            ORDER BY max(r.fitness) DESC NULLS LAST
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    )


def total_trials(conn) -> int:
    """Every distinct candidate every search examined — what the DSR is charged against.

    Not the number of alphas stored. The library keeps the winners; the multiple-testing
    correction has to know how many draws they were the best of.
    """
    row = conn.execute("SELECT coalesce(sum(distinct_trials), 0) AS n FROM search_run").fetchone()
    return int(row["n"])


def _metrics(expr, ctx: Context, horizon: int) -> dict:
    signal = evaluate_alpha(expr, ctx)
    summary = ic_summary(rank_ic(signal, forward_returns(ctx.panels["close"], horizon)), horizon)
    return {
        "ic_mean": summary["mean"],
        "icir": summary["icir"],
        "ic_tstat": summary.get("tstat"),
        "n_dates": summary["n_dates"],
    }


def validate_library(
    conn,
    full: Context,
    as_of: pd.Timestamp,
    segment: str = "validation",
    limit: int = 300,
    horizon: int = 5,
    thresholds: Thresholds | None = None,
    permutations: int = 200,
    factors: pd.DataFrame | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Score every stored alpha out of sample and record what stopped it."""
    # Idempotent, and it carries the ALTER statements that add columns to a database
    # created before those columns existed — which every working library is.
    create_schema(conn)
    train, validation, holdout = split_context(full)
    oos = {"validation": validation, "holdout": holdout}[segment]

    frame = candidates(conn, limit)
    if frame.empty:
        return pd.DataFrame()

    snapshot = record_snapshot(conn, full.panels, as_of)
    # Injectable so the suite can run without reaching Ken French's server.
    factors = fetch_factors() if factors is None else factors
    n_trials = total_trials(conn)

    # How much the population repeats itself, which discounts the trial count the
    # deflated Sharpe gate charges. Estimated on the segment being judged.
    sample: dict[str, pd.DataFrame] = {}
    bar = Progress(min(len(frame), PCA_SAMPLE), label="pca sample") if show_progress else None
    for position, row in enumerate(frame.head(PCA_SAMPLE).itertuples(), start=1):
        if bar:
            bar.update(position)
        try:
            sample[row.expression] = evaluate_alpha(parse(row.expression), oos)
        except Exception:  # noqa: BLE001 - an unevaluable candidate contributes nothing
            continue
    if bar:
        bar.close()
    population = pca_report(sample)

    accepted: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []
    bar = Progress(len(frame), label="validating") if show_progress else None

    for position, row in enumerate(frame.itertuples(), start=1):
        if bar:
            bar.update(position, f"accepted {len(accepted)}")
        try:
            expr = parse(row.expression)
        except Exception:  # noqa: BLE001 - unparseable rows are library damage, not results
            continue

        verdict, signal = validate(
            expr,
            oos,
            factors,
            n_trials,
            accepted=accepted,
            horizon=horizon,
            thresholds=thresholds,
            permutations=permutations,
            population=population,
        )
        if verdict.accepted and signal is not None:
            accepted[verdict.expression] = signal

        record_verdict(conn, verdict, snapshot, n_trials)
        # Both segments, so the in-sample/out-of-sample gap is visible per alpha rather
        # than only in aggregate. This is the decay that motivated the whole command.
        for name, ctx in (("train", train), (segment, oos)):
            try:
                record_evaluation(
                    conn,
                    row.alpha_hash,
                    snapshot,
                    name,
                    horizon,
                    ctx.index,
                    _metrics(expr, ctx, horizon),
                )
            except Exception:  # noqa: BLE001 - a failed measurement must not lose the verdict
                continue

        rows.append({"expression": row.expression, **verdict.row()})

    if bar:
        bar.close(f"accepted {len(accepted)}")
    return pd.DataFrame(rows)


def main() -> None:
    warnings.filterwarnings("ignore")
    from research.panels_io import latest_snapshot, load_context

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
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--quiet", action="store_true", help="no progress bar")
    args = parser.parse_args()

    conn = connect()
    print("loading panels...", flush=True)
    path = latest_snapshot()
    report = validate_library(
        conn,
        load_context(path),
        pd.Timestamp(path.name),
        segment=args.segment,
        limit=args.limit,
        horizon=args.horizon,
        permutations=args.permutations,
        show_progress=not args.quiet,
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


if __name__ == "__main__":
    main()
