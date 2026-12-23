# DSL Alpha

Solo research system. A typed DSL turns daily S&P 500 prices into sector-neutral signals,
and the research engine tests whether a combined book survives costs out of sample.
A well-measured "no" is a good result. A number nobody can reproduce is not a result.

## Working here

- One task at a time, from `tasks.json`. `/next-task` runs the whole routine.
- `docs/STATE.md` and the ready tasks are printed when the session starts. While the
  overhaul runs, each task's detail is in `MASTER_PLAN.md` under `### <task id>`: read that
  section only, never the whole file.
- `docs/CONFORMANCE.md` holds the rules a change may not break. Read it before touching
  scores, labels, splits, orders or stored evidence.
- Before proposing a new method, tool or design, read docs/DECISIONS.md. Do not retry a rejected idea without new evidence.
- Read docs/RESULTS.md before quoting any number.
- If two documents disagree, or a document disagrees with the code, stop and say so.

## Rules

1. **Show it failing first.** Every behaviour change starts with a test that fails for the
   expected reason, on the path the CLI really uses.
2. **Nothing without a caller.** New code needs a production caller in the same change. An
   optional argument that defaults to "off" is a feature nobody has.
3. **Measure, then claim.** Report a before/after number, what you ran and what you
   skipped. Never report an unrun check as passed.
4. **Missing is an error.** No fallback numbers, no silent `except`, no NaN that passes.
5. **The reserved segment is closed.** Do not read it, score on it or summarise it.
6. **Do not make tests easier to pass.** A changed threshold or expected value is the
   owner's decision and goes in `docs/DECISIONS.md`.
7. **Replace, do not add.** Delete what a change makes obsolete. No new documents, no
   session diaries, no post-mortems in docstrings. Say why the code is so, not how it
   used to be wrong.
8. **Results live in the run store,** commits hold history, documents hold only what is
   true now.

## Commands

```bash
bash scripts/check.sh quick        # lint + evidence tests, runs automatically on Stop
bash scripts/check.sh full         # before every PR
.venv/bin/python -m research --help
.venv/bin/python -m library --help
```

Python 3.12 in `.venv/`. Flags and defaults are in `--help` and the typed config; operators
are in `dsl/registry.py`. Do not copy either into a document.

## Git

Branch `task/<id>`. Stage named paths only. Run the full check, push the branch, open a PR
with `gh pr create`. The owner reviews and merges.
