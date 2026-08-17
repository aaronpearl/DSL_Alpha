"""Tier 2: combine the admitted pool, trade it, and ask whether it was worth trading.

This is the command that was missing. `assess_strategy`, `fit_ensemble` and
`run_backtest` were all implemented, unit-tested and exported — and appeared nowhere
outside `tests/` and `benchmarks/`. The documented search-to-strategy pipeline stopped
after per-alpha validation, so the repository's own rule that every capability needs a
caller was being broken by the pipeline's own final stage.

It lives in `research/` rather than `library/` because CONFORMANCE.md §3 makes `research`
the orchestration layer and `library` the persistence one — and because the first attempt
put it in `library/`, where the import-graph test correctly rejected it. That rejection
was the more interesting finding: **no layer was permitted to compose ensemble,
backtesting and validation**, which is precisely why this stage had never been wired. The
contract mandated a pipeline ending at Tier 2 while forbidding the only edge that could
deliver one. See the 2026-08-16 amendment in §3.

The chain, in one command:

    accepted alphas -> signals on the target segment -> ensemble (nested, forward)
      -> net-of-cost backtest -> Tier 2 verdict

**Tier 2 is asked of the combined net forecast, not of any single alpha.** That is the
whole point of the two-tier design: pool admission is permissive because the value of a
pool is collective, and the strict question — deflated Sharpe, probability of backtest
overfitting, the Harvey-Liu-Zhu hurdle — is asked once, of the thing that would actually
be deployed.

The model ladder exists to give PBO something to be computed *from*. PBO measures how
often the configuration that looked best in training underperformed out of sample, so it
needs every configuration that was genuinely considered, not just the winner. Running
equal-weight and best-single alongside the booster is therefore not decoration — it is
the input the statistic requires, and it doubles as the check on whether the booster
earned its complexity.
"""

from __future__ import annotations

import argparse
import functools
import operator
from typing import Any

import pandas as pd

from backtesting import PortfolioConfig, run_backtest
from backtesting.costs import CostModel
from data.panels import UNIVERSE_PROVENANCE
from dsl import Context, parse
from ensemble import fit_ensemble, forecast
from library.store import Connection, accepted_alphas, connect, require_current_schema
from search import split_context
from validation.strategy import StrategyVerdict, Tier2Thresholds, assess_strategy

#: Smallest pool worth combining. Below this the "ensemble" is a rename of one alpha and
#: Tier 2 would be answering the per-alpha question it exists to avoid.
MIN_POOL = 3


def _segment(full: Context, name: str) -> Context:
    train, validation, holdout = split_context(full)
    return {"train": train, "validation": validation, "holdout": holdout}[name]


def build_signals(conn: Connection, ctx: Context, limit: int) -> dict[str, pd.DataFrame]:
    """Evaluate every accepted alpha on `ctx`, keyed by hash."""
    from dsl import evaluate_alpha

    rows = accepted_alphas(conn)
    if rows.empty:
        return {}
    signals: dict[str, pd.DataFrame] = {}
    for row in rows.head(limit).itertuples():
        try:
            signals[str(row.alpha_hash)[:12]] = evaluate_alpha(parse(str(row.expression)), ctx)
        except Exception as exc:  # noqa: BLE001 - one broken row must not stop the run
            print(f"  skipping {str(row.alpha_hash)[:12]}: {type(exc).__name__}: {exc}")
    return signals


def configuration_returns(
    signals: dict[str, pd.DataFrame],
    combined: pd.DataFrame,
    ctx: Context,
    config: PortfolioConfig,
    costs: CostModel,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Net return streams for every configuration actually considered.

    PBO is a statement about a *distribution* of configurations. Handing it one column
    would make it meaningless, and handing it only the winner would make it flattering.
    """
    close, volume = ctx.panels["close"], ctx.panels["volume"]

    def net(signal: pd.DataFrame) -> pd.Series:
        return run_backtest(
            signal, close, volume, config=config, costs=costs, sectors=ctx.sectors
        ).returns

    streams: dict[str, pd.Series] = {"ensemble": net(combined)}
    # Summed explicitly rather than with `sum()`, whose implicit `start=0` makes an empty
    # pool produce the integer zero — which `net` would then be handed as a signal. The
    # caller guards pool size, so this is defensive, but a defence that depends on a
    # caller's guard is one refactor away from being none.
    filled = [s.fillna(0.0) for s in signals.values()]
    if not filled:
        raise ValueError("cannot build an equal-weight stream from an empty pool")
    equal = functools.reduce(operator.add, filled) / len(filled)
    streams["equal_weight"] = net(equal)
    for name, signal in list(signals.items())[:8]:
        streams[f"single:{name}"] = net(signal)

    frame = pd.DataFrame(streams).dropna(how="all")
    return frame, streams


def assess(
    conn: Connection,
    full: Context,
    segment: str = "validation",
    limit: int = 50,
    horizon: int = 5,
    require_hlz: bool = False,
    seed: int = 0,
) -> tuple[StrategyVerdict, dict[str, Any]]:
    """Run the whole Tier 2 chain and return `(verdict, evidence)`."""
    ctx = _segment(full, segment)
    signals = build_signals(conn, ctx, limit)
    if len(signals) < MIN_POOL:
        raise ValueError(
            f"only {len(signals)} accepted alpha(s) available; Tier 2 judges a pool, and "
            f"below {MIN_POOL} it would be answering the per-alpha question instead. "
            "Run `python -m library validate` first."
        )

    print(f"combining {len(signals)} accepted alphas on the {segment} segment...")
    ensemble = fit_ensemble(signals, ctx, horizon=horizon, seed=seed, compute_importances=False)
    combined = forecast(ensemble, signals, ctx, horizon=horizon)

    config, costs = PortfolioConfig(), CostModel()
    frame, streams = configuration_returns(signals, combined, ctx, config, costs)

    result = run_backtest(
        combined,
        ctx.panels["close"],
        ctx.panels["volume"],
        config=config,
        costs=costs,
        sectors=ctx.sectors,
        # Threaded from the data layer rather than defaulted, so the Tier 2 verdict
        # carries what its universe rests on. `backtesting` cannot import this itself
        # without giving up being dependency-free.
        universe_provenance=UNIVERSE_PROVENANCE,
    )
    verdict = assess_strategy(
        net_returns=result.returns,
        gross_returns=result.gross_returns,
        configuration_returns=frame,
        # Every configuration considered, not only the one reported.
        n_configurations=frame.shape[1],
        thresholds=Tier2Thresholds(require_hlz=require_hlz),
    )
    evidence = {
        "n_alphas": len(signals),
        "n_configurations": frame.shape[1],
        "ensemble_cv": ensemble.mean_cv_score,
        "baselines": ensemble.baselines,
        "backtest": result,
    }
    return verdict, evidence


def main() -> None:
    from data.panels_io import latest_snapshot, load_context

    parser = argparse.ArgumentParser(
        prog="python -m research strategy",
        description="Combine the admitted pool and put the net forecast through Tier 2.",
    )
    parser.add_argument(
        "--segment",
        choices=("validation", "holdout"),
        default="validation",
        help="which reserved segment to judge on (default: validation)",
    )
    parser.add_argument("--limit", type=int, default=50, help="most accepted alphas to combine")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument(
        "--require-hlz",
        action="store_true",
        help="apply the Harvey-Liu-Zhu t > 3.0 hurdle, for an externally described claim",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    conn = connect()
    require_current_schema(conn)
    print("loading panels...")
    path = latest_snapshot()
    verdict, evidence = assess(
        conn,
        load_context(path),
        segment=args.segment,
        limit=args.limit,
        horizon=args.horizon,
        require_hlz=args.require_hlz,
        seed=args.seed,
    )

    result = evidence["backtest"]
    print(f"\nsnapshot {path.name}   segment {args.segment}")
    print(f"  pool          {evidence['n_alphas']} alphas")
    print(f"  ensemble cv   {evidence['ensemble_cv']:+.4f}  (daily within-sector IC)")
    for name, value in evidence["baselines"].items():
        print(f"    vs {name:<22} {value:+.4f}")
    print("\n" + result.report())
    print(f"\nTier 2: {verdict.summary()}")
    print(f"  configurations charged: {evidence['n_configurations']}")
    if not verdict.accepted and verdict.notes:
        print(f"  {verdict.notes}")


if __name__ == "__main__":
    main()
