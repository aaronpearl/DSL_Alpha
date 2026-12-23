"""Combine the admitted pool, trade it, and ask whether it was worth trading.

    accepted alphas -> signals in their stored direction -> walk-forward forecast
      -> net-of-cost backtest -> Tier 2 verdict

Tier 2 judges the combined net forecast, not any single alpha: admission to the pool is
permissive because its value is collective, and the strict question is asked once, of the
thing that would be traded.

It is asked on days that played no part in choosing the alphas: the best of many worthless
signals look good on the days that made them the best. The model learns from the admission
days, and the book that is judged holds only forecasts for later ones. The
equal-weight mix and every single alpha are traded beside it over the same days, names and
costs, from the same empty book. They are the configurations the ensemble was chosen over,
so the overfitting statistic and the spread of Sharpe ratios are measured on all of them.
"""

from __future__ import annotations

import argparse
import functools
import operator
from typing import Any

import pandas as pd

from backtesting import BacktestResult, run_backtest
from backtesting.metrics import TRADING_DAYS
from data.panels import UNIVERSE_PROVENANCE
from dsl import Context, evaluate_alpha, parse
from ensemble import default_model, walk_forward_forecast
from library.store import (
    Connection,
    accepted_alphas,
    connect,
    require_current_schema,
    require_unexposed,
)
from search import slice_context, split_context
from validation.strategy import StrategyVerdict, Tier2Thresholds, assess_strategy

#: Smallest pool worth combining. Below this the "ensemble" is a rename of one alpha and
#: Tier 2 would be answering the per-alpha question it exists to avoid.
MIN_POOL = 3


def build_signals(
    conn: Connection, ctx: Context, limit: int, first_judged: pd.Timestamp
) -> dict[str, pd.DataFrame]:
    """Every accepted alpha on `ctx` in the direction it was accepted in, keyed by hash.

    An alpha that was let in on a session from `first_judged` on is left out by name. So is
    one whose verdict does not say which sessions it read.
    """
    signals: dict[str, pd.DataFrame] = {}
    rows = accepted_alphas(conn)
    if rows.empty:
        return signals
    before = pd.to_datetime(rows["judged_through"]) < first_judged
    names = sorted(
        {str(name)[:12] for name in set(rows["alpha_hash"]) - set(rows["alpha_hash"][before])}
    )
    if names:
        print(
            f"  leaving out {len(names)} accepted on days about to be judged, or on days "
            f"nobody recorded: {', '.join(names)}. `python -m library validate` judges them "
            "again, except any that pruning has marked"
        )
    for row in rows[before].itertuples():
        if len(signals) == limit:
            break
        name = str(row.alpha_hash)[:12]
        if name in signals:
            continue  # judged more than once: the newest verdict comes first
        if row.orientation not in (1.0, -1.0):
            raise ValueError(f"{name} has no stored direction; validate it again")
        try:
            signal = evaluate_alpha(parse(str(row.expression)), ctx)
        except Exception as exc:  # noqa: BLE001 - one broken row must not stop the run
            print(f"  skipping {name}: {type(exc).__name__}: {exc}")
            continue
        signals[name] = signal if row.orientation == 1.0 else -signal
    return signals


def trade_configurations(
    signals: dict[str, pd.DataFrame], forecast: pd.DataFrame, ctx: Context
) -> dict[str, BacktestResult]:
    """Backtest the forecast, the equal-weight mix and every alpha on identical terms.

    `forecast` starts at the first out-of-sample session and its cells are the universe:
    no configuration may hold a name, or a day, that the ensemble could not.
    """
    equal = functools.reduce(operator.add, [s.fillna(0.0) for s in signals.values()])
    panels = {
        "ensemble": forecast,
        "equal_weight": equal / len(signals),
        **{f"single:{name}": signal for name, signal in signals.items()},
    }
    return {
        name: run_backtest(
            panel.loc[forecast.index].where(forecast.notna()),
            ctx.panels["close"],
            ctx.panels["volume"],
            sectors=ctx.sectors,
            universe_provenance=UNIVERSE_PROVENANCE,
        )
        for name, panel in panels.items()
    }


def assess(
    conn: Connection,
    full: Context,
    limit: int = 50,
    horizon: int = 5,
    require_hlz: bool = False,
    seed: int = 0,
) -> tuple[StrategyVerdict, dict[str, Any]]:
    """Run the whole Tier 2 chain and return `(verdict, evidence)`."""
    require_unexposed(conn, full.index)
    _, admission, judgement = split_context(full, purge=horizon)
    # From the first admission day on, because the model needs earlier days to learn from.
    ctx = slice_context(full, admission.warmup, len(full.index))
    signals = build_signals(conn, ctx, limit, judgement.score_index[0])
    if len(signals) < MIN_POOL:
        raise ValueError(
            f"only {len(signals)} accepted alpha(s) available; Tier 2 judges a pool, and "
            f"below {MIN_POOL} it would be answering the per-alpha question instead. "
            "Run `python -m library validate` first."
        )

    print(
        f"judging {len(signals)} accepted alphas on {len(judgement.score_index)} sessions "
        f"from {judgement.score_index[0]:%Y-%m-%d}..."
    )
    forecast, fits = walk_forward_forecast(
        signals,
        ctx,
        functools.partial(default_model, seed),
        horizon=horizon,
        min_train=judgement.warmup - admission.warmup,
    )
    books = trade_configurations(signals, forecast.loc[fits["first_prediction"].iloc[0] :], ctx)
    net_returns = pd.DataFrame({name: book.returns for name, book in books.items()})
    # Per session, not annualised: the unit the deflated Sharpe is computed in.
    spread = float((net_returns.mean() / net_returns.std()).std())
    verdict = assess_strategy(
        net_returns=books["ensemble"].returns,
        gross_returns=books["ensemble"].gross_returns,
        configuration_returns=net_returns,
        n_configurations=len(books),
        thresholds=Tier2Thresholds(require_hlz=require_hlz),
        trial_sr_std=spread,
    )
    evidence = {
        "n_alphas": len(signals),
        "n_configurations": len(books),
        "net_returns": net_returns,
        "fits": fits,
        "backtest": books["ensemble"],
    }
    return verdict, evidence


def main() -> None:
    from data.panels_io import latest_snapshot, load_context

    parser = argparse.ArgumentParser(
        prog="python -m research strategy",
        description="Combine the admitted pool and put the net forecast through Tier 2.",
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
        limit=args.limit,
        horizon=args.horizon,
        require_hlz=args.require_hlz,
        seed=args.seed,
    )

    fits = evidence["fits"]
    print(f"\nsnapshot {path.name}")
    print(f"  pool          {evidence['n_alphas']} alphas")
    print(
        f"  forecast      out of sample from {fits['first_prediction'].iloc[0]:%Y-%m-%d}, "
        f"refitted {len(fits)} times"
    )
    print("  net Sharpe of every configuration")
    net = evidence["net_returns"]
    for name, value in (net.mean() / net.std() * TRADING_DAYS**0.5).items():
        print(f"    {name:<22} {value:+.2f}")
    print("\n" + evidence["backtest"].report())
    print(f"\nTier 2: {verdict.summary()}")
    print(f"  configurations charged: {evidence['n_configurations']}")
    if not verdict.accepted and verdict.notes:
        print(f"  {verdict.notes}")


if __name__ == "__main__":
    main()
