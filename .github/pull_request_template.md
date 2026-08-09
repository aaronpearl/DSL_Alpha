## What changed

<!-- One or two sentences. -->

## Checklist

Mark N/A where a line doesn't apply to this change.

- [ ] **Look-ahead / leakage:** no future information reachable at decision time —
      or N/A, this change touches no data path
- [ ] **Point-in-time data:** universe membership, sectors and adjustment factors are as-of the
      evaluation date, not as-of today — or N/A
- [ ] **Out-of-sample:** any reported performance comes from a held-out period, not the fitting
      sample — or N/A, no performance claimed
- [ ] **New DSL operators** documented in `docs/BLUEPRINT.md`, with causality covered by a test — or N/A
- [ ] `docs/STATE.md` updated
- [ ] `pytest tests/` and `ruff check .` pass locally
