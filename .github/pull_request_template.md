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
- [ ] **New DSL operators** follow the operator rules in `docs/spec/dsl.md`, with causality covered by a test — or N/A
- [ ] `docs/STATE.md` updated if a decision, a blocker or the next step changed — or N/A
- [ ] `bash scripts/check.sh full` passes locally, and anything it skipped is named above
