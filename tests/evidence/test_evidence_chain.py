"""The experiment must be able to fail. Synthetic data, known answers."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtesting import PortfolioConfig, run_backtest
from backtesting.costs import CostModel
from backtesting.metrics import deflated_sharpe_ratio, newey_west_tstat, rank_ic_within_sector
from backtesting.returns import alpha_returns, forward_returns
from data.factors import FACTOR_COLUMNS, factors_on_realization
from dsl import Context
from dsl.operators import normalize_sector_neutral
from ensemble.walk_forward import walk_forward_forecast
from validation.attribution import attribute

T, N, S = 1100, 200, 10
IDX = pd.bdate_range("2017-01-03", periods=T)
COLS = [f"A{i:03d}" for i in range(N)]
SEC = pd.DataFrame(np.tile([f"S{i % S}" for i in range(N)], (T, 1)), index=IDX, columns=COLS)


class SmallRidge:  # ridge that accepts sample_weight
    def fit(self, x, y, sample_weight=None):
        self.m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1000.0)).fit(
            x, y, ridge__sample_weight=sample_weight
        )
        return self

    def predict(self, x):
        return self.m.predict(x)


def gbt():
    return HistGradientBoostingRegressor(
        max_depth=3, max_iter=100, learning_rate=0.03, min_samples_leaf=2000, random_state=0
    )


def world(seed, edge=0.0, k=10):
    g = np.random.default_rng(seed)
    sig = {}
    drift = np.zeros((T, N))
    for j in range(k):
        z = g.normal(size=(T, N))
        for t in range(1, T):
            z[t] = 0.95 * z[t - 1] + np.sqrt(1 - 0.95**2) * z[t]
        sig[f"a{j}"] = z
        drift[2:] += edge * z[:-2]
    r = g.normal(0.0002, 0.015, (T, N)) + drift * 0.015
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=IDX, columns=COLS)
    vol = pd.DataFrame(1e8, index=IDX, columns=COLS)
    ctx = Context(
        panels={"close": close, "volume": vol, "dollar_volume": close * vol},
        market={"vix": pd.Series(20.0, index=IDX)},
        sectors=SEC,
    )
    return ctx, {
        n: normalize_sector_neutral(pd.DataFrame(z, index=IDX, columns=COLS), ctx)
        for n, z in sig.items()
    }


def oos(ctx, sig, model):
    f, log = walk_forward_forecast(sig, ctx, model, refit_every=63)
    ic = rank_ic_within_sector(f, forward_returns(ctx.panels["close"], 5), SEC).dropna()
    b = run_backtest(
        f,
        ctx.panels["close"],
        ctx.panels["dollar_volume"],
        config=PortfolioConfig(),
        costs=CostModel(),
        sectors=SEC,
    )
    live = f.notna().any(axis=1)
    return newey_west_tstat(ic, 20), b.returns[live].dropna(), f, log


@pytest.mark.parametrize(
    ("model", "seed"),
    [
        (SmallRidge, 0),
        *[
            pytest.param(m, s, marks=pytest.mark.slow)
            for m in (SmallRidge, gbt)
            for s in range(1, 5)
        ],
    ],
)
def test_noise_pool_shows_no_edge(model, seed):
    ctx, sig = world(seed)
    t, net, *_ = oos(ctx, sig, model)
    sr = net.mean() / net.std() * np.sqrt(252)
    print(f"noise seed {seed}: IC t={t:+.2f} net SR={sr:+.2f}")
    assert t < 3 and sr < 1.0


@pytest.mark.parametrize("model", [SmallRidge, pytest.param(gbt, marks=pytest.mark.slow)])
def test_planted_edge_is_found(model):
    ctx, sig = world(99, edge=0.02)
    t, net, *_ = oos(ctx, sig, model)
    print(f"planted: IC t={t:+.2f} net SR={net.mean() / net.std() * np.sqrt(252):+.2f}")
    assert t > 3


@pytest.mark.parametrize("model", [SmallRidge, pytest.param(gbt, marks=pytest.mark.slow)])
def test_the_forecast_is_no_worse_than_the_best_signal_in_it(model):
    """On days the model had not seen. Ten signals of equal worth should beat any one of them."""
    ctx, sig = world(99, edge=0.02)
    _, _, forecast, _ = oos(ctx, sig, model)
    paid = forward_returns(ctx.panels["close"], 5)

    def ic(panel):
        return rank_ic_within_sector(panel.where(forecast.notna()), paid, SEC).mean()

    best = max(ic(panel) for panel in sig.values())
    print(f"IC of the forecast {ic(forecast):.4f}, of the best signal {best:.4f}")
    assert ic(forecast) >= 0.9 * best


def test_latest_date_has_a_forecast_and_labels_were_known():
    ctx, sig = world(1)
    f, log, seen, _ = recorded(sig, ctx)
    assert f.iloc[-1].notna().all()
    assert (log.last_label_known < log.first_prediction).all()
    # What the model was really shown, not what the log says: a label dated t is known at
    # t + 6, and five more sessions are left out.
    for fitted, predicted in zip(seen["fit"], seen["predict"], strict=True):
        last, first = (IDX.get_loc(d[0]) for d in (fitted.index[-1], predicted.index[0]))
        assert first - last == 1 + 5 + 5


def test_future_cannot_change_the_past():
    ctx, sig = world(2)
    base, log = walk_forward_forecast(sig, ctx, SmallRidge)
    # From the session after a refit, so that a label known one session late already shows.
    edit = 904
    assert IDX[edit - 1] in set(log.first_prediction)
    close = ctx.panels["close"].copy()
    close.iloc[edit:, :5] = np.nan
    close.iloc[edit:, 5:] *= 3
    other = Context(panels={**ctx.panels, "close": close}, market=ctx.market, sectors=SEC)
    again, _ = walk_forward_forecast(sig, other, SmallRidge)
    pd.testing.assert_frame_equal(base.iloc[:edit], again.iloc[:edit])


def test_an_input_with_no_data_stops_the_forecast():
    ctx, sig = world(5)
    for market in ({}, {"vix": pd.Series(np.nan, index=IDX)}):
        blind = Context(panels=ctx.panels, market=market, sectors=SEC)
        with pytest.raises(ValueError, match="no data at all for .*vix"):
            walk_forward_forecast(sig, blind, SmallRidge)
    with pytest.raises(ValueError, match="no data at all for .*a3"):
        walk_forward_forecast({**sig, "a3": sig["a3"] * np.nan}, ctx, SmallRidge)
    ended = {name: values[:1000].reindex(IDX) for name, values in sig.items()}
    with pytest.raises(ValueError, match="no signal has a value"):
        walk_forward_forecast(ended, ctx, SmallRidge)


class Recorder:
    """Predicts nothing useful, and remembers every row it was shown."""

    def __init__(self, seen):
        self.seen = seen

    def fit(self, x, y, sample_weight=None):
        self.seen["fit"].append(x)
        return self

    def predict(self, x):
        self.seen["predict"].append(x)
        return np.arange(len(x), dtype=float)


def recorded(sig, ctx, **kwargs):
    seen = {"fit": [], "predict": []}
    forecast, log = walk_forward_forecast(sig, ctx, lambda: Recorder(seen), **kwargs)
    dates = {k: pd.concat(v).index.get_level_values(0) for k, v in seen.items()}
    return forecast, log, seen, dates


def test_the_warm_up_prefix_is_never_trained_on_or_predicted():
    ctx, sig = world(3)
    prefix = 300
    segment = Context(panels=ctx.panels, market=ctx.market, sectors=SEC, warmup=prefix)
    # `sig` has values in the prefix on purpose; a real signal is blank there.
    forecast, log, _, dates = recorded(sig, segment, min_train=504)
    assert dates["fit"].min() == IDX[prefix]
    assert dates["predict"].min() == log.first_prediction.iloc[0] == IDX[prefix + 504]
    assert forecast.iloc[: prefix + 504].isna().all(axis=None)


def test_a_sector_first_seen_after_training_is_missing_not_a_wrong_code():
    ctx, sig = world(4)
    sectors = SEC.copy()
    sectors.iloc[800:, :30] = "A new sector"  # sorts before every other label
    changed = Context(panels=ctx.panels, market=ctx.market, sectors=sectors)
    *_, before, _ = recorded(sig, ctx)
    *_, after, _ = recorded(sig, changed)
    old, new = pd.concat(before["predict"]), pd.concat(after["predict"])
    late = (new.index.get_level_values(0) >= IDX[800]) & new.index.get_level_values(1).isin(
        COLS[:30]
    )
    assert new["sector_code"][late].isna().all()
    pd.testing.assert_series_equal(old["sector_code"][~late], new["sector_code"][~late])


def test_an_alpha_with_no_training_values_yet_is_left_out_of_that_fit():
    ctx, sig = world(5)
    late = sig["a0"].copy()
    late.iloc[:700] = np.nan
    forecast, _, seen, _ = recorded({**sig, "a0": late}, ctx)
    assert "a0" not in seen["fit"][0] and "a0" not in seen["predict"][0]
    assert "a0" in seen["fit"][-1] and "a0" in seen["predict"][-1]
    booster, _ = walk_forward_forecast({**sig, "a0": late}, ctx, gbt, refit_every=300)
    assert booster.iloc[-1].notna().all() and forecast.iloc[-1].notna().all()


def test_too_little_history_is_an_error_not_an_empty_forecast():
    ctx, sig = world(6)
    with pytest.raises(ValueError, match="1100 sessions"):
        walk_forward_forecast(sig, ctx, SmallRidge, min_train=T)


def test_factor_clone_is_fully_explained():
    g = np.random.default_rng(0)
    k = len(FACTOR_COLUMNS)
    F = g.normal(0, 0.006, (T, k))
    B = g.normal(size=(N, k))
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(F @ B.T * 0.7 + g.normal(0, 0.01, (T, N)), 0)),
        index=IDX,
        columns=COLS,
    )
    ctx = Context(panels={"close": close}, market={}, sectors=SEC)
    s = normalize_sector_neutral(
        pd.DataFrame(np.tile(B[:, 5], (T, 1)), index=IDX, columns=COLS), ctx
    )
    r = alpha_returns(s, forward_returns(close, 1))
    fac = pd.DataFrame(F, index=IDX, columns=list(FACTOR_COLUMNS))
    good = attribute(r, factors_on_realization(fac, IDX, IDX)).r_squared
    bad = attribute(r, factors_on_realization(fac, IDX, IDX, exit_lag=0)).r_squared
    print(f"R2 aligned {good:.3f} misaligned {bad:.3f}")
    assert good > 0.9 and bad < 0.1


def test_dsr_matches_the_published_example():
    a = np.sqrt(250)
    assert deflated_sharpe_ratio(2.5 / a, 100, 1250, -3, 10, np.sqrt(0.5) / a) == pytest.approx(
        0.9004, abs=1e-3
    )
