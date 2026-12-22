"""W13 — recalibrate the acceptance thresholds against the current panel.

`validation/calibration.py` has been able to compute thresholds since it was written and
`calibrate()` is called **only by tests**. There is no way to regenerate
`data/reference/thresholds.json` from a command, which is why it still identifies snapshot
`2026-08-09` while `latest_snapshot()` resolves to `2026-08-17` — and why
`require_compatible` fails closed on every acceptance decision, blocking validation
entirely.

A threshold is the 95th percentile of a null distribution computed on specific data under a
specific statistic. Reusing one across a panel change is an unrecorded assumption sitting
underneath every acceptance, which is exactly what the fail-closed rule exists to prevent —
so the remedy is to recompute, not to relax.

**This lives in `research/` rather than `validation/` because of the layer contract.** The
random-alpha null needs the search's generator, and `CONFORMANCE.md` section 3 does not
permit `validation -> search`; `research` is the layer allowed to import both. The first
version sat in `validation/` and `test_the_import_graph_matches_the_declared_contract`
caught it — the architecture test doing exactly its job.

Two nulls, because they answer different questions:

- **random alphas from the generator** — what |ICIR| does an expression with no thesis
  reach on this panel? This is the bar a candidate must clear to be more than a draw.
- **block-resampled forward returns** — what |ICIR| does *this* alpha reach against returns
  whose date alignment has been destroyed but whose cross-sections are intact? This
  separates a real relationship from one the panel's own structure would produce anyway.

    python -m research.calibrate --iterations 300
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from data.thresholds import CALIBRATION_FILE
from dsl import Context
from search.evolve import TRAIN_FRACTION

#: Statistic names, which must match what `require_compatible` is asked for at the gates.
RANDOM_ALPHA = "abs_icir"
SHUFFLED_RETURNS = "abs_icir_shuffled_returns"

#: The alpha the shuffled-return null is computed against. A null for "this signal against
#: broken returns" needs a signal; using a well-understood, unambiguously real one keeps the
#: threshold interpretable rather than dependent on whatever the generator happened to draw.
REFERENCE_ALPHA = "cs_rank(ts_returns(close, 5))"


def calibrate_all(
    ctx: Context,
    snapshot: str,
    segment: str = "train",
    horizon: int = 5,
    iterations: int = 300,
    shuffle_iterations: int = 200,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Both nulls, recorded with the provenance `require_compatible` checks against."""
    from dsl import evaluate_alpha, parse
    from search.calibration import random_alpha_null
    from validation.calibration import calibrate, shuffled_return_null

    provenance: dict[str, Any] = {
        "snapshot": snapshot,
        "segment": segment,
        "horizon": horizon,
        "computed_at": date.today().isoformat(),
    }

    draws = random_alpha_null(ctx, horizon=horizon, n_iter=iterations, seed=seed)
    random_alpha = calibrate(draws, RANDOM_ALPHA, "random alphas from the generator", **provenance)

    signal = evaluate_alpha(parse(REFERENCE_ALPHA), ctx)
    shuffled = shuffled_return_null(
        signal, ctx, horizon=horizon, n_iter=shuffle_iterations, seed=seed
    )
    shuffled_returns = calibrate(
        shuffled, SHUFFLED_RETURNS, "block-resampled forward returns", **provenance
    )

    return {
        RANDOM_ALPHA: asdict(random_alpha),
        SHUFFLED_RETURNS: asdict(shuffled_returns),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m research.calibrate",
        description="Recalibrate acceptance thresholds against a panel snapshot.",
    )
    cal = parser
    cal.add_argument("--snapshot", type=Path, default=None, help="defaults to the latest")
    cal.add_argument("--horizon", type=int, default=5)
    cal.add_argument("--train-fraction", type=float, default=TRAIN_FRACTION)
    cal.add_argument("--iterations", type=int, default=300, help="random-alpha draws")
    cal.add_argument("--shuffle-iterations", type=int, default=200, help="block resamples")
    cal.add_argument("--seed", type=int, default=0)
    cal.add_argument(
        "--output", type=Path, default=CALIBRATION_FILE, help="where thresholds are written"
    )
    cal.add_argument(
        "--dry-run",
        action="store_true",
        help="print the thresholds without writing; the file gates every acceptance",
    )
    args = parser.parse_args(argv)

    if args.iterations < 1 or args.shuffle_iterations < 1:
        parser.error("iteration counts must be positive")

    from data.panels_io import latest_snapshot, load_context
    from search import split_context

    snapshot_path = args.snapshot or latest_snapshot()
    ctx = load_context(snapshot_path)
    # Calibrated on the *training* segment, like the search it sets the bar for. A null
    # computed on validation data would be a threshold that had already seen the segment it
    # is used to judge.
    train, *_ = split_context(ctx, args.train_fraction, purge=args.horizon)

    print(f"snapshot   {snapshot_path.name}")
    print(f"segment    train ({len(train.index)} dates)")
    print(f"drawing    {args.iterations} random alphas, {args.shuffle_iterations} resamples")
    print()

    thresholds = calibrate_all(
        train,
        snapshot=snapshot_path.name,
        horizon=args.horizon,
        iterations=args.iterations,
        shuffle_iterations=args.shuffle_iterations,
        seed=args.seed,
    )

    for name, recorded in thresholds.items():
        q: dict[str, float] = recorded["quantiles"]
        print(f"{name}")
        print(f"  n={recorded['n_samples']}  p95={recorded['value']:.6f}")
        print(f"  p50={q['p50']:.4f}  p75={q['p75']:.4f}  p90={q['p90']:.4f}  p99={q['p99']:.4f}")

    if args.dry_run:
        print("\ndry run; nothing written")
        return

    args.output.write_text(json.dumps(thresholds, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
