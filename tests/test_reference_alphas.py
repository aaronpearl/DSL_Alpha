"""The canary for every future data-layer change.

Two halves, because they can run in different places.

The **controls** work on synthetic fixtures and run everywhere: noise must be flat, a
misaligned real alpha must be flat, and a signal built from the forward return must score
overwhelmingly. That last one is what separates "the reference alphas were flat" from
"this harness cannot detect anything", and without it the other two prove nothing.

The **published effects** need real prices — a synthetic random walk has no momentum to
recover — so those skip when no snapshot is present. They are the check that the
measurement layer works at all, and they were run before Block 4 was started, on the
instruction that nothing downstream is worth building until they pass.
"""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, "tests")
from conftest import make_context  # noqa: E402

from validation.reference import (  # noqa: E402
    GATE_ALPHAS,
    REFERENCE_ALPHAS,
    leaking_canary,
    misaligned_signal,
    random_signal,
    score_controls,
    score_references,
    score_signal,
)


@pytest.fixture(scope="module")
def synthetic():
    return make_context(seed=17, n_dates=900)


# --- controls: these run everywhere ------------------------------------------


def test_a_random_signal_is_flat(synthetic):
    scored = score_signal(random_signal(synthetic), synthetic)
    assert abs(scored["ic"]) < 0.01, f"noise scored {scored['ic']:+.5f}"


def test_a_misaligned_alpha_is_flat(synthetic):
    """Keeps the alpha's structure, coverage and autocorrelation; removes only the
    alignment. A harness scoring this well is measuring something other than prediction."""
    scored = score_signal(misaligned_signal(synthetic), synthetic)
    assert abs(scored["ic"]) < 0.02, f"misaligned scored {scored['ic']:+.5f}"


def test_the_leaking_canary_is_caught(synthetic):
    """The load-bearing control. Without it, a flat reference alpha and a blind harness
    are indistinguishable."""
    scored = score_signal(leaking_canary(synthetic), synthetic)
    assert scored["ic"] > 0.9, f"a signal that IS the forward return scored {scored['ic']:+.4f}"


def test_the_canary_cannot_be_written_in_the_dsl():
    """It has to be built outside the language, which is the firewall working."""
    from dsl import ParseError, parse

    for name in ("fwd_ret_5d", "forward_return", "target", "future_return"):
        with pytest.raises(ParseError):
            parse(name)


def test_every_control_is_scored(synthetic):
    frame = score_controls(synthetic)
    assert set(frame.name) == {"random", "misaligned", "leaking_canary"}
    assert frame.n_dates.min() > 100


# --- the published effects: real prices only ---------------------------------


@pytest.fixture(scope="module")
def real_train():
    """The training segment of the pinned snapshot, or skip."""
    try:
        from data.panels_io import latest_snapshot, load_context
        from search.evolve import split_context

        return split_context(load_context(latest_snapshot()))[0]
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"no pinned panel snapshot: {exc}")


@pytest.mark.real_data
def test_the_gate_alphas_recover_with_the_published_sign(real_train):
    """If these do not recover, the measurement layer is wrong and no search result
    means anything. Measured 3/3 on the training segment after Blocks 1 and 2."""
    frame = score_references(real_train).set_index("name")
    for name in GATE_ALPHAS:
        row = frame.loc[name]
        assert row.sign_ok, f"{name} scored IC {row.ic:+.5f}, expected sign {row.expected:+d}"
        assert abs(row.icir) > 0.02, f"{name} recovered the sign but not a usable magnitude"


@pytest.mark.real_data
def test_short_term_reversal_is_the_strongest_of_the_three(real_train):
    """The literature's ordering at a 5-day horizon. A harness that inverted it would be
    measuring something, but not what it claims to."""
    frame = score_references(real_train).set_index("name")
    assert abs(frame.loc["reversal_5d"].icir) > abs(frame.loc["momentum_12_1"].icir)


@pytest.mark.real_data
def test_within_sector_ic_exceeds_whole_universe_ic(real_train):
    """The §2.12 fix, checked on signals whose edge is known to be real rather than on
    search output."""
    frame = score_references(real_train).set_index("name")
    for name in GATE_ALPHAS:
        row = frame.loc[name]
        assert abs(row.ic) > abs(row.ic_universe), name


def test_every_reference_alpha_builds():
    """A reference that will not parse is a finding about the DSL, not about the alpha."""
    from dsl import parse

    for reference in REFERENCE_ALPHAS:
        assert parse(reference.expression).type is not None, reference.name
        assert reference.expected_sign in (-1, +1)
        assert reference.source


def test_the_gate_subset_is_the_robust_one():
    """Illiquidity and volume effects are weak on sector-neutral large caps by
    construction, so they inform rather than gate."""
    assert set(GATE_ALPHAS) == {"momentum_12_1", "reversal_1m", "reversal_5d"}
    assert len(REFERENCE_ALPHAS) == 6
