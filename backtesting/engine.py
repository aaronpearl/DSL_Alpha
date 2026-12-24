"""The portfolio simulation.

This turns a forecast into a strategy: positions, trades, costs and a net return series.
It is the first stage where anything is claimed about money rather than about prediction.

The timing contract is M6 in `docs/CONFORMANCE.md`, and it is the whole reason the engine
exists as a separate layer. A signal computed from data through the close of day *t* is
traded at the close of *t+1* and earns the return from *t+1* to *t+2*. Nothing here may
consult a price the signal could not have seen.

Rebalancing is sequential rather than vectorised, because it has to be. Positions drift
with returns between rebalances, and a turnover cap makes today's holdings depend on
yesterday's — neither can be expressed as a single frame operation without quietly
assuming the portfolio is rebuilt from scratch each day, which is precisely the
assumption that hides trading costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel, capacity_estimate
from .metrics import TRADING_DAYS, max_drawdown, sharpe
from .returns import EXECUTION_GAP
from .risk import (
    BETA_ALARM,
    balanced,
    book_beta,
    capacity_cap,
    concentration,
    feasible_weights,
    inverse_vol_scale,
    project_constraints,
    sector_risk_parity,
    trailing_volatility,
)

#: Sessions in a row without a price after which a stock counts as stopped. `data.adjust` uses the
#: same number for a price that only repeats itself.
STOPPED_AFTER = 5


def _cagr(returns: pd.Series) -> float:
    """Compounded annual growth rate — what the book actually grew at.

    Distinct from the arithmetic mean times 252 by roughly half the variance, which for
    a daily long/short book is not a rounding difference.
    """
    if returns.empty:
        return float("nan")
    growth = float((1.0 + returns).prod())  # type: ignore[arg-type]
    if growth <= 0:
        return float("nan")
    return float(growth ** (TRADING_DAYS / len(returns)) - 1.0)


@dataclass(frozen=True)
class PortfolioConfig:
    #: Total long plus short exposure, as a multiple of capital.
    gross_exposure: float = 1.0
    #: Largest absolute weight in any single name.
    max_weight: float = 0.02
    #: Cap on one-way turnover per day, as a fraction of capital. None disables it.
    max_turnover: float | None = 0.20
    #: Share of the way to the target that is traded in a day. `research strategy` sets one over
    #: the horizon: a five-day forecast does not need a new book every day. Not a setting to tune.
    trade_fraction: float = 1.0
    capital: float = 100_000_000.0
    #: Divide the signal by each name's trailing volatility before sizing, so a unit of
    #: signal means a unit of risk rather than a unit of conviction.
    risk_scaling: bool = True
    #: Give each sector gross exposure inversely proportional to its own volatility.
    sector_risk_parity: bool = True
    #: Clip positions to what the name's liquidity can carry. `capacity_estimate` used
    #: to report a ceiling that nothing enforced.
    enforce_capacity: bool = True
    max_participation: float = 0.05


@dataclass
class BacktestResult:
    returns: pd.Series = field(default_factory=pd.Series)
    gross_returns: pd.Series = field(default_factory=pd.Series)
    costs: pd.Series = field(default_factory=pd.Series)
    #: The same costs as `spread`, `impact` and `borrow`.
    costs_by_type: pd.DataFrame = field(default_factory=pd.DataFrame)
    turnover: pd.Series = field(default_factory=pd.Series)
    #: What was held after the day's trades. `targets` is what the signal asked for inside the
    #: limits, and `end_weights` is what the holdings had become when the return was in.
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)
    end_weights: pd.DataFrame = field(default_factory=pd.DataFrame)
    capacity: pd.Series = field(default_factory=pd.Series)
    #: Realised beta against the equal-weighted universe. Sector-neutral is not
    #: beta-neutral and nothing in the engine constrains it, so it is at least reported.
    beta: float = float("nan")
    #: Share of days the turnover cap bound. A strategy that constantly wants to trade
    #: more than it can is a capacity problem wearing a performance costume.
    turnover_cap_binding: float = float("nan")
    concentration: dict[str, float] = field(default_factory=dict)
    delisting_adjustment: pd.Series = field(default_factory=pd.Series)
    delisting_provenance: str = "not modelled"
    #: Every holding whose price went missing: the first day without one, the name, its weight,
    #: whether the stock counted as stopped (`ended`), and how far from the last price the next
    #: one was, if there was one. For a stock that had stopped, that move is not in the returns.
    unresolved: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["date", "name", "weight", "ended", "later"])
    )
    #: What a stock earned on the day it had stopped trading. An assumption, not a price.
    terminal_return: float = 0.0
    #: How the universe was established, supplied by whoever assembled the panels.
    #:
    #: Deliberately a plain string with a blunt default rather than an import from
    #: `data`: `backtesting` depends on nothing, which is what makes it a pure simulation
    #: core, and reaching upward for a constant would trade that for a convenience. The
    #: real text lives in `data.panels.UNIVERSE_PROVENANCE` and the orchestration layer
    #: threads it through. `report()` always prints the line, so an unthreaded caller
    #: shows "unspecified" rather than silently showing nothing.
    universe_provenance: str = "unspecified"

    @property
    def nav(self) -> pd.Series:
        """Value in units of starting capital after each reported day, and of no other day."""
        return (1.0 + self.returns.dropna()).cumprod().rename("nav")

    def summary(self) -> dict[str, float]:
        """Headline numbers, with the arithmetic and geometric returns kept apart.

        `*_annual_return` was the arithmetic mean daily return times 252, reported under
        a name every reader takes for a compounded figure. The two differ by roughly
        half the variance, so a volatile book looks materially better under the
        arithmetic name than it would ever have compounded. Both are reported now, and
        the geometric one is spelled `cagr` so it cannot be mistaken for the other.
        """
        net, gross = self.returns.dropna(), self.gross_returns.dropna()
        # The same trades. What a higher cost would do to later weights is far smaller.
        dear = (self.gross_returns - 2.0 * self.costs).dropna()
        by_type = self.costs_by_type.mean() * TRADING_DAYS
        return {
            "net_sharpe": sharpe(net),
            "gross_sharpe": sharpe(gross),
            "net_cagr": _cagr(net),
            "gross_cagr": _cagr(gross),
            "net_arithmetic_annual_return": float(net.mean() * TRADING_DAYS),
            "gross_arithmetic_annual_return": float(gross.mean() * TRADING_DAYS),
            "annual_cost_drag": float(self.costs.dropna().mean() * TRADING_DAYS),
            **{f"annual_{kind}": float(cost) for kind, cost in by_type.items()},
            "net_sharpe_at_twice_the_costs": sharpe(dear),
            "net_cagr_at_twice_the_costs": _cagr(dear),
            "max_drawdown": max_drawdown(net),
            "daily_turnover": float(self.turnover.dropna().mean()),
            "n_days": float(len(net)),
            "median_capacity": float(self.capacity.dropna().median())
            if len(self.capacity.dropna())
            else float("nan"),
            "beta": self.beta,
            "turnover_cap_binding": self.turnover_cap_binding,
            "annual_delisting_adjustment": float(
                self.delisting_adjustment.dropna().mean() * TRADING_DAYS
            )
            if len(self.delisting_adjustment.dropna())
            else 0.0,
            "unresolved_exits": float(len(self.unresolved)),
            "unresolved_weight": float(self.unresolved["weight"].abs().sum()),
            **self.concentration,
        }

    def report(self) -> str:
        s = self.summary()
        drifted = np.isfinite(s["beta"]) and abs(s["beta"]) > BETA_ALARM
        alarm = "  <- unhedged market exposure" if drifted else ""
        return (
            f"  net Sharpe {s['net_sharpe']:+.2f}   gross {s['gross_sharpe']:+.2f}"
            f"   (cost drag {s['annual_cost_drag']:.2%}/yr)\n"
            f"  costs:      spread {s.get('annual_spread', float('nan')):.2%}"
            f"   impact {s.get('annual_impact', float('nan')):.2%}"
            f"   borrow {s.get('annual_borrow', float('nan')):.2%}\n"
            f"  at twice the costs: net Sharpe {s['net_sharpe_at_twice_the_costs']:+.2f}"
            f"   net CAGR {s['net_cagr_at_twice_the_costs']:+.2%}/yr\n"
            f"  net CAGR {s['net_cagr']:+.2%}/yr   maxDD {s['max_drawdown']:.1%}"
            f"   turnover {s['daily_turnover']:.1%}/day\n"
            f"  capacity ~${s['median_capacity'] / 1e6:,.0f}m   over {s['n_days']:.0f} days\n"
            f"  beta {s['beta']:+.2f}{alarm}"
            f"   effective names {s.get('effective_names', float('nan')):.0f}"
            f"   turnover cap bound {s['turnover_cap_binding']:.0%} of days\n"
            f"  no price:   {s['unresolved_exits']:.0f} holdings, {s['unresolved_weight']:.1%} of "
            f"capital in all; {int(self.unresolved['ended'].sum())} had stopped and ended "
            f"at {self.terminal_return:+.0%}\n"
            f"  delistings: {self.delisting_provenance}\n"
            f"  universe:   {self.universe_provenance}"
        )


def target_weights(
    signal: pd.DataFrame, config: PortfolioConfig, max_passes: int = 8
) -> pd.DataFrame:
    """Convert a sector-neutral signal into position weights.

    The signal already nets to zero within each sector and carries unit gross per
    sector, courtesy of the root contract, so this rescales to the requested gross
    exposure and applies the per-name cap.

    Capping alone would shrink the book: clipping the largest positions removes exposure
    that is never put back, so a tight cap quietly leaves the portfolio under-invested.
    The excess is instead redistributed across the names still below the cap, repeating
    until the gross target is met or every name is capped.
    """
    gross = signal.abs().sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = signal.div(gross.replace(0.0, np.nan), axis=0) * config.gross_exposure
    weights = weights.fillna(0.0)

    cap = config.max_weight
    for _ in range(max_passes):
        clipped = weights.clip(-cap, cap)
        deficit = config.gross_exposure - clipped.abs().sum(axis=1)
        at_cap = clipped.abs() >= cap - 1e-15
        headroom = clipped.abs().where(~at_cap, 0.0).sum(axis=1)
        # Nothing left to redistribute into, or nothing left to redistribute.
        if (deficit <= 1e-12).all() or (headroom <= 1e-12).all():
            return clipped
        with np.errstate(divide="ignore", invalid="ignore"):
            boost = (1.0 + deficit / headroom.replace(0.0, np.nan)).fillna(1.0)
        weights = clipped.where(at_cap, clipped.mul(boost, axis=0))
    return weights.clip(-cap, cap)


def _rebalance(
    held: np.ndarray,
    target: np.ndarray,
    limit: np.ndarray,
    room: np.ndarray,
    sector: np.ndarray,
    n_sectors: int,
    cap: float | None,
    fraction: float,
) -> tuple[np.ndarray, bool]:
    """The weights after today's trades, and whether the turnover cap held them back.

    No name trades more than `room`. Within that, a holding above its `limit` comes down and every
    sector is brought back to zero, whatever the cap says. From there it goes `fraction` of the way
    to the target, or as far as the cap allows. Both ends obey the limits and net to zero, so every
    point between them does.
    """
    low, high = np.maximum(held - room, -limit), np.minimum(held + room, limit)
    # A holding too large to come down to its limit in one day comes down as far as it can.
    stuck = low > high
    low, high = np.where(stuck & (held < 0), high, low), np.where(stuck & (held > 0), low, high)
    least = balanced(held, low, high, sector, n_sectors)
    wanted = balanced(target, low, high, sector, n_sectors)
    # A holding that cannot be sold needs its other side, also when the target has none.
    net = np.bincount(sector, wanted, n_sectors)[sector]
    keep = (np.abs(net) > 1e-15) & (least * net < 0)
    wanted = balanced(np.where(keep, least, wanted), low, high, sector, n_sectors)
    # And when only the target has another side, that much of the way is not a choice.
    alone, matched = (np.abs(np.bincount(sector, w, n_sectors)) for w in (least, wanted))
    least = np.where((alone > matched + 1e-15)[sector], wanted, least)

    forced, chosen = (float(np.abs(trade).sum()) / 2.0 for trade in (least - held, wanted - least))
    # Scale the whole trade rather than dropping names, which would distort the book.
    bound = cap is not None and forced + fraction * chosen > cap
    if cap is not None and bound:
        fraction = max(cap - forced, 0.0) / chosen if chosen else 0.0
    return least + (wanted - least) * fraction, bound


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    config: PortfolioConfig | None = None,
    costs: CostModel | None = None,
    gap: int = EXECUTION_GAP,
    sectors: pd.DataFrame | None = None,
    variance: pd.DataFrame | None = None,
    delisting_returns: pd.DataFrame | None = None,
    delisting_provenance: str | None = None,
    terminal_return: float = 0.0,
    universe_provenance: str = "unspecified",
) -> BacktestResult:
    """Simulate trading a forecast, with costs.

    Returns are attributed to the *signal* date, so the series lines up with everything
    the evaluation harness produces for the same alpha.

    The prices may start before the signal does. Those sessions feed the trailing
    windows; the book starts empty on the first signal date and is judged from there.
    `close` is adjusted and gives the returns. `dollar_volume` is raw and limits the trades.

    Position cap, liquidity and sector neutrality hold together after every day's trades, and no
    trade is larger than the name's volume can carry. When they cannot all be met the book is
    smaller.

    A name that may no longer be ranked is sold at the next close, whatever the turnover cap says,
    and over several days when it is too large for its volume. Without a price it
    cannot be traded: it is kept at its last price, and the first price that comes back pays
    for the whole gap. After `STOPPED_AFTER` sessions the stock counts as stopped: the holding
    earns `terminal_return` on that day and is cash from then on, whatever trades later.
    """
    config = config or PortfolioConfig()
    costs = costs or CostModel()

    dates = signal.index
    if not close.index[max(len(close) - len(dates), 0) :].equals(dates):
        raise ValueError("the signal's dates must be the last sessions of the prices")
    volatility = trailing_volatility(close, variance=variance).loc[dates]
    if sectors is not None:
        sectors = sectors.loc[dates]
    sized = inverse_vol_scale(signal, volatility) if config.risk_scaling else signal

    # One constraint projection after every transformation. Each of these scales names
    # differently and none of them puts the neutrality contract back on its own —
    # measured, the chain drifted to 5.6% net-of-gross with `target_weights` alone
    # accounting for 3.1pp of it. These steps shape the target. What may be held is decided
    # after them, by `feasible_weights` and on each day by `_rebalance`.
    def _project(weights: pd.DataFrame) -> pd.DataFrame:
        if sectors is None:
            return weights
        return project_constraints(weights, sectors, config.gross_exposure, config.max_weight)

    targets = _project(target_weights(sized, config))
    if config.sector_risk_parity and sectors is not None:
        targets = _project(sector_risk_parity(targets, sectors, volatility))
    # Earned from t+gap to t+gap+1.
    seen = close.pct_change().shift(-(gap + 1)).loc[dates]
    eligible = seen if sectors is None else seen.where(sectors.notna())
    market = eligible.mean(axis=1)
    # A holding without a price is worth its last one, so a gap pays when it closes.
    priced = close.notna()
    daily_return = close.ffill().pct_change().shift(-(gap + 1)).loc[dates]
    can_trade = priced.shift(-gap, fill_value=True).loc[dates].to_numpy()
    paid = priced.shift(-(gap + 1), fill_value=True).loc[dates].to_numpy()
    so_far = (~priced).cumsum()
    lasts = (so_far - so_far.where(priced).ffill().fillna(0.0)).eq(STOPPED_AFTER)
    stopped = lasts.shift(-(gap + 1), fill_value=False).loc[dates].to_numpy()
    daily_return = daily_return.mask(stopped, terminal_return)
    if delisting_returns is not None:
        if not delisting_provenance:
            raise ValueError("delisting_returns require a non-empty provenance description")
        if terminal_return:
            raise ValueError("a known last return and an assumed one would both be paid")
        if not delisting_returns.index.equals(signal.index) or not delisting_returns.columns.equals(
            signal.columns
        ):
            raise ValueError("delisting_returns must align exactly with the signal")
        delisting = delisting_returns.fillna(0.0)
        daily_return = daily_return.add(delisting, fill_value=0.0)
    else:
        delisting = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    adv = costs.average_dollars(dollar_volume).loc[dates]
    if config.enforce_capacity:
        targets = _project(capacity_cap(targets, adv, config.capital, config.max_participation))

    # What a name may hold, and what it may trade in a day. No sector or no known volume: nothing.
    everyone = pd.DataFrame("all", index=signal.index, columns=signal.columns)
    today = everyone if sectors is None else sectors.reindex_like(signal)
    capital_share = config.max_participation / config.capital
    if config.enforce_capacity:
        limit = (adv * capital_share).clip(upper=config.max_weight).fillna(0.0)
        room = (adv.ffill() * capital_share).fillna(0.0).to_numpy()
    else:
        limit = pd.DataFrame(config.max_weight, index=signal.index, columns=signal.columns)
        room = np.full(signal.shape, np.inf)
    limit = limit.where(today.notna(), 0.0)
    targets = feasible_weights(
        targets, today, limit.where(signal.notna(), 0.0), config.gross_exposure
    )
    # A holding that waits to be sold still belongs to the last sector it had.
    codes, labels = pd.factorize(today.ffill().to_numpy().ravel())
    n_sectors = len(labels) + 1
    sector_values = np.where(codes < 0, len(labels), codes).reshape(signal.shape)

    raw_impact_scale = costs.impact_multiplier(volatility)
    impact_scale = (
        raw_impact_scale.reindex_like(targets)
        if isinstance(raw_impact_scale, pd.DataFrame)
        else raw_impact_scale
    )
    impact_values = impact_scale.to_numpy() if isinstance(impact_scale, pd.DataFrame) else None

    room = np.where(can_trade, room, 0.0)
    limit_values = limit.to_numpy()

    names = signal.columns
    held = np.zeros(len(names))

    gross_rows, cost_rows, turnover_rows, weight_rows, delisting_rows = [], [], [], [], []
    end_rows, bound_rows = [], []
    target_values = targets.to_numpy()
    return_values = daily_return.to_numpy()
    # After a halt the trailing window is empty, and a sale still costs what its size costs.
    adv_values = adv.ffill().to_numpy()
    delisting_values = delisting.to_numpy()

    for i in range(len(dates)):
        traded, bound = _rebalance(
            held,
            np.nan_to_num(target_values[i]),
            limit_values[i],
            room[i],
            sector_values[i],
            n_sectors,
            config.max_turnover,
            config.trade_fraction,
        )
        one_way = np.abs(traded - held).sum() / 2.0
        bound_rows.append(bound)

        trade_size = np.abs(traded - held)
        day_adv = adv_values[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            participation = np.where(day_adv > 0, trade_size * config.capital / day_adv, 0.0)
        spread_cost = trade_size * config.capital * (costs.spread_bps / 1e4)
        # Impact scales with the name's own volatility, not with a market-wide average.
        vol_factor = 1.0 if impact_values is None else np.nan_to_num(impact_values[i], nan=1.0)
        impact_cost = (
            trade_size
            * config.capital
            * np.sqrt(np.clip(np.nan_to_num(participation), 0, None))
            * (costs.impact_bps_at_full_adv / 1e4)
            * vol_factor
        )
        # Borrow is charged every day the short is held, not only on trading days, and
        # it has to be inside the loop: the drift denominator is the *net* return, and
        # adding borrow afterwards left NAV and the return series disagreeing by 0.14%.
        borrow_fraction = (
            float(np.abs(np.clip(traded, None, 0.0)).sum())
            * (costs.borrow_bps_per_year / 1e4)
            / 252.0
        )
        day_costs = (
            spread_cost.sum() / config.capital,
            impact_cost.sum() / config.capital,
            borrow_fraction,
        )
        cost_fraction = sum(day_costs)

        realised = np.nan_to_num(return_values[i])
        day_gross = float(traded @ realised)
        day_delisting = float(traded @ delisting_values[i])
        gross_rows.append(day_gross)
        delisting_rows.append(day_delisting)
        cost_rows.append(day_costs)
        turnover_rows.append(float(one_way))
        weight_rows.append(traded.copy())

        # Positions drift with the returns they just earned — *as a share of the new
        # NAV*. A weight is a fraction of the book, so when the book's value moves the
        # denominator moves with it. Multiplying by `(1 + r_i)` alone, which is what this
        # did, let gross exposure wander with cumulative P&L for no traded reason and
        # with no identity anywhere that would notice.
        #
        #     w_i(t+1) = w_i(t) * (1 + r_i) / (1 + r_portfolio)
        # `realised` already carries the delisting adjustment — it was added into
        # `daily_return` above — so `day_delisting` is a breakdown of `day_gross`, not an
        # addition to it. Including it here double-counted the adjustment and broke the
        # identity against `net = gross - cost`.
        day_net = day_gross - float(cost_fraction)
        held = traded * (1.0 + realised) / (1.0 + day_net) if day_net != -1.0 else traded * 0.0
        held[stopped[i]] = 0.0
        end_rows.append(held.copy())

    gross = pd.Series(gross_rows, index=dates, name="gross")
    weights = pd.DataFrame(weight_rows, index=dates, columns=names)
    # Borrow is already in `cost_rows`, charged per day inside the loop against the
    # positions actually held.
    by_type = pd.DataFrame(cost_rows, index=dates, columns=["spread", "impact", "borrow"])
    cost = by_type.sum(axis=1).rename("cost")
    lost_day, lost_name = np.nonzero((weights.to_numpy() != 0.0) & can_trade & ~paid)
    first = close.index.get_indexer(dates)[lost_day] + gap + 1
    unresolved = pd.DataFrame(
        {
            "date": close.index[first],
            "name": names[lost_name],
            "weight": weights.to_numpy()[lost_day, lost_name],
            "ended": lasts.shift(1 - STOPPED_AFTER, fill_value=False).to_numpy()[first, lost_name],
            "later": (close.bfill() / close.ffill() - 1.0).to_numpy()[first, lost_name],
        }
    )
    # The final `gap + 1` rows have no realised return yet. A day on which no name has a signal is
    # missing, not a zero: no series below reports it, and the final test refuses the gap.
    valid = daily_return.notna().any(axis=1) & signal.notna().any(axis=1)

    turnover_series = pd.Series(turnover_rows, index=dates, name="turnover").where(valid)
    net = (gross - cost).where(valid).rename("net")
    binding = float(np.mean(np.array(bound_rows)[valid.to_numpy()])) if valid.any() else 0.0

    return BacktestResult(
        returns=net,
        beta=book_beta(net, market),
        turnover_cap_binding=binding,
        concentration=concentration(weights, sectors),
        gross_returns=gross.where(valid),
        costs=cost.where(valid),
        costs_by_type=by_type.where(valid),
        turnover=turnover_series,
        weights=weights,
        targets=targets,
        end_weights=pd.DataFrame(end_rows, index=dates, columns=names),
        capacity=capacity_estimate(adv, weights),
        delisting_adjustment=pd.Series(
            delisting_rows, index=dates, name="delisting_adjustment"
        ).where(valid),
        delisting_provenance=delisting_provenance or "not modelled",
        unresolved=unresolved,
        terminal_return=terminal_return,
        universe_provenance=universe_provenance,
    )
