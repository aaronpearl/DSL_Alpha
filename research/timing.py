"""What the campaign actually cost, read back from what it recorded.

Instrumenting a run is half the job. Fields nobody reads are indistinguishable from
fields nobody wrote, which is the failure this repository has shipped four times, so the
timings need a consumer that turns them into the two decisions they exist to inform:

**Is the machine the bottleneck, or the configuration?** `efficiency` is the share of the
pool that was busy. Low efficiency with a small population means the generation is too
small to fill the workers, and more cores would buy nothing — the fix is a larger
population. Low efficiency with a large population means something serial is in the way.
High efficiency and slow generations means the machine genuinely is the limit, and only
then is a bigger box the answer.

**What does a candidate cost?** Every projection in the build plan is `candidates x
t_c / workers`, and `t_c` has never been measured on the hardware the projection is for.
`$/10k candidates` converts a measured campaign into the number an instance is chosen on,
which is the same figure `deploy/benchmark.sh` reports — deliberately, so a prediction
made before renting can be compared against the run that followed it.

Reads the event log rather than the database: telemetry is written from the first
generation onward, so a campaign can be priced while it is still running, and a campaign
that never reached a commit still leaves a record.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from data.paths import CACHE_DIR

#: Where `research/__main__.py` points the sink by default.
DEFAULT_EVENT_LOG = CACHE_DIR / "logs" / "events.jsonl"


@dataclass(frozen=True)
class Pace:
    """Summary of how fast a campaign ran, and what that implies per candidate."""

    generations: int
    seconds_median: float
    seconds_p90: float
    scored_total: int
    cached_total: int
    score_share: float
    efficiency_median: float
    seconds_per_candidate: float

    def cost_per_10k(self, rate: float) -> float:
        """Dollars per 10,000 unique candidates at `rate` dollars an hour.

        The comparison unit across instance types. Wall time favours the big box by
        construction; this is the number that says whether it earned the price.
        """
        return (self.seconds_per_candidate * 10_000 / 3600) * rate

    def report(self, rate: float | None = None) -> str:
        lines = [
            f"generations measured : {self.generations}",
            f"seconds per generation: median {self.seconds_median:.1f}  p90 {self.seconds_p90:.1f}",
            f"candidates scored     : {self.scored_total} "
            f"({self.cached_total} served from the cache)",
            f"time inside scoring   : {self.score_share:.0%}",
            f"pool efficiency       : {self.efficiency_median:.2f}"
            if np.isfinite(self.efficiency_median)
            else "pool efficiency       : not measured (no parallel evaluator)",
            f"seconds per candidate : {self.seconds_per_candidate:.2f}",
        ]
        if rate is not None:
            lines.append(f"cost per 10k candidates: ${self.cost_per_10k(rate):.2f} at ${rate}/hour")
        if np.isfinite(self.efficiency_median) and self.efficiency_median < 0.7:
            lines.append(
                "\nThe pool was idle for more than 30% of the scoring window. On a wide "
                "machine that usually means the generation is too small to fill it: "
                "raise --population before renting more cores."
            )
        return "\n".join(lines)


def read_events(path: Path, event_type: str = "generation_completed") -> list[dict[str, Any]]:
    """Every event of one type in an append-only log, oldest first."""
    if not path.exists():
        return []
    events = []
    with path.open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a partial final line while the campaign is still writing
            if record.get("type") == event_type:
                events.append(record)
    return events


def _values(events: list[dict[str, Any]], key: str) -> np.ndarray:
    """One field across events, dropping the entries where it was never measured.

    `None` in the payload means the generation did not complete. Coercing it to zero
    would report a campaign that stalled as one that ran instantaneously.
    """
    raw = [event.get("payload", {}).get(key) for event in events]
    return np.array([v for v in raw if isinstance(v, int | float)], dtype=float)


def summarise(events: list[dict[str, Any]]) -> Pace | None:
    """Turn generation events into the two numbers an instance is chosen on."""
    seconds = _values(events, "seconds")
    if seconds.size == 0:
        return None
    scored = _values(events, "scored")
    score_seconds = _values(events, "score_seconds")
    efficiency = _values(events, "efficiency")
    cached = _values(events, "cached")

    total_scored = float(scored.sum())
    return Pace(
        generations=int(seconds.size),
        seconds_median=float(np.median(seconds)),
        seconds_p90=float(np.quantile(seconds, 0.9)),
        scored_total=int(total_scored),
        cached_total=int(cached.sum()),
        score_share=float(score_seconds.sum() / seconds.sum()) if seconds.sum() else float("nan"),
        efficiency_median=float(np.median(efficiency)) if efficiency.size else float("nan"),
        # Against candidates *scored*, not candidates seen: a cache hit costs nothing and
        # counting it would make a repetitive search look like a fast machine.
        seconds_per_candidate=(
            float(seconds.sum() / total_scored) if total_scored else float("nan")
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m research timing",
        description="What the last campaign cost per generation and per candidate.",
    )
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENT_LOG, help="event log to read")
    parser.add_argument(
        "--rate",
        type=float,
        default=None,
        help="dollars per hour for this machine, to price 10k candidates",
    )
    args = parser.parse_args(argv)

    events = read_events(args.events)
    if not events:
        print(
            f"no generation events in {args.events}.\n"
            "A campaign records them only when run with --events; "
            "pass the same path here that the run was given."
        )
        return
    pace = summarise(events)
    if pace is None:
        print("generation events carry no timings; they predate the instrumentation")
        return
    print(f"{args.events}  ({len(events)} generation events)\n")
    print(pace.report(args.rate))


if __name__ == "__main__":
    main()
