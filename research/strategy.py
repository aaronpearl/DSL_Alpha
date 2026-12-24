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
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import pandas as pd

from backtesting import EXECUTION_GAP, BacktestResult, run_backtest
from backtesting.metrics import TRADING_DAYS
from data.panels import UNIVERSE_PROVENANCE
from dsl import Context, evaluate_alpha, parse
from ensemble import default_model, walk_forward_forecast
from library.store import (
    Connection,
    connect,
    recorded_verdicts,
    require_current_schema,
    require_unexposed,
)
from search import slice_context, split_context
from validation.strategy import StrategyVerdict, Tier2Thresholds, assess_strategy

#: Smallest pool worth combining. Below this the "ensemble" is a rename of one alpha and
#: Tier 2 would be answering the per-alpha question it exists to avoid.
MIN_POOL = 3
#: What a holding was worth when its stock had stopped trading. Nobody recorded it, so the book
#: is judged at both. Delistings for poor performance on the NYSE lost about 30% on average.
ENDINGS = {"its last price": 0.0, "a 30% loss": -0.30}


def _not_for_this_study(row: dict[str, Any], horizon: int, first_judged: pd.Timestamp) -> str:
    """Why this judgement may not speak for a study judged from `first_judged`, or ""."""
    if row["judgement_id"] is None:
        return "accepted before judgements were recorded"
    if row["horizon"] != horizon:
        return f"not judged at the {horizon}-session horizon"
    if row["last_session"] is None or pd.Timestamp(row["last_session"]) >= first_judged:
        return "judged on days about to be judged, or on days nobody recorded"
    return ""


def _unsupported(row: dict[str, Any]) -> str:
    """Why this acceptance cannot support a claim, or ""."""
    if row["segment"] != "validation":
        return "accepted on the wrong segment"
    if row["judged_through"] != row["last_session"]:
        return "its dates are not those of its judgement"
    if row["offered_before"] is None:
        return "found by no recorded search, or by one whose starting formulas nobody recorded"
    if row["offered_before"] > row["first_session"]:
        return "found by a search that read the days that admitted it, or started from them"
    return ""


def admitted(
    verdicts: Iterable[dict[str, Any]], horizon: int, first_judged: pd.Timestamp
) -> list[dict[str, Any]]:
    """The alphas whose newest judgement this study may use let them in.

    `verdicts` come newest first. The newest usable one is taken before asking what it said,
    so a rejection is not passed over for an older acceptance. Any other alpha that was once
    accepted is left out by name.
    """
    decided: set[str] = set()
    chosen: list[dict[str, Any]] = []
    left_out: dict[str, str] = {}
    for row in verdicts:
        name = str(row["alpha_hash"])
        if name in decided:
            continue
        reason = _not_for_this_study(row, horizon, first_judged)
        if not reason:
            decided.add(name)
            left_out.pop(name, None)
            reason = _unsupported(row)
            if row["accepted"] and not reason:
                chosen.append(row)
        if reason and row["accepted"]:
            left_out.setdefault(name, reason)
    for reason in sorted(set(left_out.values())):
        names = sorted(name[:12] for name, why in left_out.items() if why == reason)
        print(f"  leaving out {len(names)}, {reason}: {', '.join(names)}")
    return chosen


def build_signals(
    conn: Connection, ctx: Context, limit: int, first_judged: pd.Timestamp, horizon: int
) -> dict[str, pd.DataFrame]:
    """Every admitted alpha on `ctx` in the direction it was accepted in, keyed by hash."""
    signals: dict[str, pd.DataFrame] = {}
    for row in admitted(recorded_verdicts(conn), horizon, first_judged):
        if len(signals) == limit:
            break
        name = str(row["alpha_hash"])[:12]
        if row["orientation"] not in (1.0, -1.0):
            raise ValueError(f"{name} has no stored direction; validate it again")
        try:
            signal = evaluate_alpha(parse(str(row["expression"])), ctx)
        except Exception as exc:
            raise ValueError(
                f"{name} was admitted and cannot be evaluated: {type(exc).__name__}: {exc}"
            ) from exc
        signals[name] = signal if row["orientation"] == 1.0 else -signal
    return signals


def trade_configurations(
    signals: dict[str, pd.DataFrame],
    forecast: pd.DataFrame,
    ctx: Context,
    terminal_return: float,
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
    books: dict[str, BacktestResult] = {}
    for name, panel in panels.items():
        signal = panel.loc[forecast.index].where(forecast.notna())
        book = run_backtest(
            signal,
            ctx.panels["close"],
            ctx.panels["dollar_volume"],
            sectors=ctx.sectors,
            terminal_return=terminal_return,
            universe_provenance=UNIVERSE_PROVENANCE,
        )
        # With no signal at all the book holds nothing and earns exactly zero. That is a
        # missing day, not a result.
        book.returns = book.returns.where(signal.notna().any(axis=1))
        books[name] = book
    return books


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
    signals = build_signals(conn, ctx, limit, judgement.score_index[0], horizon)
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
    traded = forecast.loc[fits["first_prediction"].iloc[0] :]
    verdicts: dict[str, StrategyVerdict] = {}
    returns: dict[str, pd.DataFrame] = {}
    backtests: dict[str, BacktestResult] = {}
    for ending, terminal_return in ENDINGS.items():
        books = trade_configurations(signals, traded, ctx, terminal_return)
        returns[ending] = pd.DataFrame({name: book.returns for name, book in books.items()})
        backtests[ending] = books["ensemble"]
        verdicts[ending] = assess_strategy(
            returns[ending],
            judged="ensemble",
            declared=["ensemble", "equal_weight", *(f"single:{name}" for name in signals)],
            # The last signals are paid after the segment.
            sessions=judgement.score_index[: -(EXECUTION_GAP + 1)],
            gross_returns=books["ensemble"].gross_returns,
            thresholds=Tier2Thresholds(require_hlz=require_hlz),
        )
    # The worse of the two speaks.
    worse = min(verdicts, key=lambda e: (verdicts[e].accepted, verdicts[e].deflated_sharpe))
    verdict = verdicts[worse]
    if any(other.accepted for other in verdicts.values()) and not verdict.accepted:
        verdict = replace(
            verdict,
            rejected_by="depends on what a stock that stopped trading was worth",
            notes=f"at {worse}: {verdict.rejected_by}. {verdict.notes}".strip(),
        )
    evidence = {
        "n_alphas": len(signals),
        "n_configurations": len(returns[worse].columns),
        "net_returns": returns[worse],
        "fits": fits,
        "backtest": backtests[worse],
        "endings": verdicts,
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
    if len(evidence["backtest"].unresolved):
        print("  holdings whose price went missing")
        print(evidence["backtest"].unresolved.to_string(index=False))
    for ending, judged in evidence["endings"].items():
        print(f"\n  if a stock that stopped trading was worth {ending}: {judged.summary()}", end="")
    print(f"\nTier 2: {verdict.summary()}")
    print(f"  {verdict.explain_hurdle()}")
    if not verdict.accepted and verdict.notes:
        print(f"  {verdict.notes}")


if __name__ == "__main__":
    main()
