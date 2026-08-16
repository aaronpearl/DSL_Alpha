"""Published alphas, and controls that must fail.

The question the library's `0 of 300` cannot answer on its own: *is the pipeline finding
nothing because there is nothing, or because the measurement is wrong?* Nothing
downstream means anything until that is settled, and after §2.12 turned out to be real
and large it is a live question rather than a formality.

**Six published effects**, each expressible in this DSL, each with a sign the literature
agrees on. If they do not recover, the measurement layer is wrong and no search result is
worth reading. If they do, the harness can see a real effect and a null result is
information about the alphas rather than about the plumbing.

**Three controls**, because a harness that recovers everything is as broken as one that
recovers nothing:

- a random signal, which must be flat;
- a real alpha shifted so its dates no longer line up, which must also be flat and
  additionally proves the first result was not an artefact of the scoring path;
- a **leaking canary** built from the forward return itself, which must come out strongly
  positive. Without it, "the reference alphas were flat" and "this harness cannot detect
  anything" are indistinguishable.

The canary cannot be written in the DSL — forward returns are structurally unreachable
from `Feature`, which is the leakage firewall — so it is constructed here, outside the
language, deliberately.

## A caveat about setting

These signs are established on the broad cross-section. This system scores **within
sector, on S&P 500 large caps**, which is a harder and narrower setting: the illiquidity
premium is largely a small-cap phenomenon and the S&P 500 has little cross-sectional
dispersion in liquidity to work with. Momentum and the two reversals are the load-bearing
tests; the rest are informative rather than decisive, and `GATE_ALPHAS` names the subset
whose failure should stop the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting.metrics import ic_summary, rank_ic, rank_ic_within_sector
from backtesting.returns import forward_returns
from dsl import Context, evaluate_alpha, parse
from dsl.evaluate import normalize_sector_neutral


@dataclass(frozen=True)
class Reference:
    name: str
    expression: str
    #: The sign the published effect predicts for the IC against forward returns.
    expected_sign: int
    source: str
    note: str = ""


#: Each is the effect as this DSL can express it, not a transcription of a paper's
#: formula. Where the two differ the difference is in the note.
REFERENCE_ALPHAS: tuple[Reference, ...] = (
    Reference(
        name="momentum_12_1",
        # Skip the most recent month, which is what separates momentum from reversal:
        # delay by 21 sessions, then take the return over the preceding eleven months.
        expression="cs_rank(ts_returns(ts_delay(close, 21), 231))",
        expected_sign=+1,
        source="Jegadeesh & Titman (1993)",
        note="Winners keep winning over 3-12 months once the reversal month is skipped.",
    ),
    Reference(
        name="reversal_1m",
        expression="cs_rank(ts_returns(close, 21))",
        expected_sign=-1,
        source="Jegadeesh (1990)",
        note="Last month's losers outperform over the next month.",
    ),
    Reference(
        name="reversal_5d",
        expression="cs_rank(ts_returns(close, 5))",
        expected_sign=-1,
        source="Lehmann (1990); Lo & MacKinlay (1990)",
        note="The strongest and most reliable of the three at a 5-day horizon.",
    ),
    Reference(
        name="low_volatility",
        # The signal is volatility; the effect is that it predicts *negatively*.
        expression="cs_rank(ts_mean(yz_var, 60))",
        expected_sign=-1,
        source="Ang, Hodrick, Xing & Zhang (2006)",
        note="Low-volatility names outperform, so volatility itself loads negatively.",
    ),
    Reference(
        name="amihud_illiquidity",
        expression="cs_rank(log(ts_mean(amihud_illiq, 60)))",
        expected_sign=+1,
        source="Amihud (2002)",
        note="Weakest here by construction: S&P 500 large caps have little illiquidity "
        "dispersion, and sector-neutrality removes more of it.",
    ),
    Reference(
        name="volume_shock",
        expression="cs_rank(div(dollar_volume, ts_mean(dollar_volume, 60)))",
        expected_sign=-1,
        source="Gervais, Kaniel & Mingelgrin (2001); Campbell, Grossman & Wang (1993)",
        note="Abnormal volume precedes reversal at short horizons. The literature is "
        "less unanimous than for the reversals.",
    ),
)

#: The subset whose failure means the measurement layer is broken rather than the setting
#: being hard. These three are the most robust cross-sectional effects in equities and
#: they do not depend on liquidity dispersion the S&P 500 does not have.
GATE_ALPHAS = ("momentum_12_1", "reversal_1m", "reversal_5d")


@dataclass(frozen=True)
class Control:
    name: str
    #: What the IC must do for the harness to be trustworthy.
    expectation: str


CONTROLS = (
    Control("random", "flat — a signal with no information must score nothing"),
    Control("misaligned", "flat — a real alpha whose dates no longer line up"),
    Control("leaking_canary", "strongly positive — proves a leak would be visible"),
)


def random_signal(ctx: Context, seed: int = 0) -> pd.DataFrame:
    """A signal with no information, normalised exactly as a real alpha would be."""
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(
        rng.normal(size=(len(ctx.index), len(ctx.columns))),
        index=ctx.index,
        columns=ctx.columns,
    )
    return normalize_sector_neutral(noise.where(ctx.panels["close"].notna()), ctx)


def misaligned_signal(
    ctx: Context, expression: str = "cs_rank(ts_returns(close, 5))"
) -> pd.DataFrame:
    """A real alpha with its dates rolled, so whatever edge it has cannot line up.

    Stronger than the random control: it keeps the alpha's cross-sectional structure,
    its coverage and its autocorrelation, and removes only the alignment. A harness that
    scores this as well as the aligned version is measuring something other than
    prediction.
    """
    signal = evaluate_alpha(parse(expression), ctx)
    rolled = signal.shift(len(signal) // 2)
    rolled.iloc[: len(signal) // 2] = signal.iloc[len(signal) // 2 :].to_numpy()
    return rolled


def leaking_canary(ctx: Context, horizon: int = 5) -> pd.DataFrame:
    """The forward return itself, as a signal. Must score very strongly.

    Deliberately outside the DSL: `Feature` resolves against a whitelist that excludes
    forward returns, which is the leakage firewall. Building the canary here is the only
    way to ask "would this harness notice a leak?" — and without that answer, a flat
    reference alpha and a blind harness look identical.
    """
    return normalize_sector_neutral(forward_returns(ctx.panels["close"], horizon), ctx)


def score_signal(signal: pd.DataFrame, ctx: Context, horizon: int = 5) -> dict[str, float]:
    """IC of a signal on one segment, in sector and whole-universe."""
    fwd = forward_returns(ctx.panels["close"], horizon)
    within = ic_summary(rank_ic_within_sector(signal, fwd, ctx.sectors), horizon)
    return {
        "ic": within["mean"],
        "icir": within["icir"],
        "n_dates": within["n_dates"],
        "ic_universe": float(rank_ic(signal, fwd).mean()),
    }


def score_references(ctx: Context, horizon: int = 5) -> pd.DataFrame:
    """Score every published alpha on one segment, with its expected sign."""
    rows: list[dict[str, object]] = []
    for reference in REFERENCE_ALPHAS:
        try:
            signal = evaluate_alpha(parse(reference.expression), ctx)
        except Exception as exc:  # noqa: BLE001 - a reference that will not build is a finding
            rows.append({"name": reference.name, "error": type(exc).__name__})
            continue
        scored = score_signal(signal, ctx, horizon)
        rows.append(
            {
                "name": reference.name,
                "expected": reference.expected_sign,
                **scored,
                "sign_ok": bool(np.sign(scored["ic"]) == reference.expected_sign),
                "is_gate": reference.name in GATE_ALPHAS,
            }
        )
    return pd.DataFrame(rows)


def score_controls(ctx: Context, horizon: int = 5) -> pd.DataFrame:
    """Score the three controls on one segment."""
    signals = {
        "random": random_signal(ctx),
        "misaligned": misaligned_signal(ctx),
        "leaking_canary": leaking_canary(ctx, horizon),
    }
    return pd.DataFrame(
        [{"name": name, **score_signal(signal, ctx, horizon)} for name, signal in signals.items()]
    )
