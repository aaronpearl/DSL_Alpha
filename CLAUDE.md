# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## The standard

**`docs/CONFORMANCE.md` is what every change is checked against.** It states invariants,
layer contracts and parameter values as properties that must hold, and ends with a
pass/fail checklist in §11. Walk that checklist before proposing a change as done.

When the code and CONFORMANCE.md disagree, **the code is wrong** — unless you can make the
case that the document is wrong, in which case edit the document first and record why.

When a rule cannot be evaluated because nothing measures it, that is a **conformance
failure in its own right**, not a blank to skip past.

Precedence when documents conflict:

```
docs/CONFORMANCE.md          the invariants and the §11 checklist — highest authority
approved code + measurements what the tree actually does, with evidence
docs/BLUEPRINT.md            design decisions and the active execution plan
docs/STATE.md                what has happened so far
```

`docs/BLUEPRINT.md` is the **single design and execution document**, and its §23 is the
active build list. Eight superseded reviews, audits and plans were consolidated into it on
2026-08-16 and deleted; their reasoning is in Git history. Do not resurrect them — if
something in one of them was live and is missing from the blueprint, that is a defect in
the blueprint, so fix it there.

`CONFORMANCE.md` stays separate and supreme on purpose: it is a stable contract that gates
every commit, while the blueprint is a plan that changes constantly. Merging them would let
a plan edit quietly relax an invariant.

## Every capability needs a caller, a reachability test, and a measurement

This project has shipped the same failure four times: a validation pipeline that sat
unwired while the library filled with 638 untested alphas; a factor matrix that
`evaluate_fitness` accepted, `evolve` forwarded and `runner.py` never supplied; a
`capacity_estimate` that was reported and never acted on; and five operators that are
legal in the type system, correctly implemented, unit-tested, and cannot appear in any
expression the search will score.

All four passed a green test suite. So for any new operator, feature, gate or parameter:

1. **A caller.** A default of `None` that silently disables a feature is
   indistinguishable from the feature being absent.
2. **A reachability test.** Not "does it compute the right answer" but *can the system
   actually produce it end to end* — generator emits it, construction rules accept it,
   fitness scores it. Structural rejection rules interact; an unrelated cap elsewhere can
   make a correct operator unreachable, and a unit test on that operator will not notice.
3. **A measurement.** After wiring, measure the thing changing: how often the operator
   appears in a real population, how often the gate fires, how much the parameter moves
   the result. A gate that fires zero times and a feature whose ablation changes nothing
   are both indistinguishable from not having done the work.

*Tests confirm that code does what it was written to do; they do not notice when what it
was written to do is wrong.*

Docstrings are load-bearing here. A module docstring describing code that no longer exists
is a defect, not a cosmetic issue — update it in the same commit as the change it
describes.

## Project Purpose

This is an end-to-end alpha generation system for U.S. equities (S&P 500 universe), built around a
custom domain-specific language (DSL) for expressing quantitative trading signals.

- **DSL**: expresses alphas as compositions of time-series operators (`ts_rank`, `sma`, `std`, `sum`,
  `diff`, `delay`, volatility measures), cross-sectional operators (`cs_rank`), arithmetic/logical
  primitives (`+ - * / > <`, `returns`), and market-context inputs (e.g. VIX). Every alpha is evaluated
  on a **sector-neutral, cross-sectional** basis — the DSL is for producing a relative ranking of stocks
  within their sector at each point in time, not single-name or absolute-return signals. Keep this
  cross-sectional/sector-neutral framing in mind when adding or evaluating operators — an operator that
  only makes sense for an absolute-return, single-name signal doesn't fit this DSL.
- **Alpha search**: a genetic algorithm searches the space of DSL expressions, evolving populations of
  candidate alphas toward genuine predictive power while resisting overfitting (rather than hand-written
  formulas).
- **Validation pipeline**: every candidate alpha must pass, before acceptance:
  - Statistical significance / predictive power tests (information coefficient, decay analysis)
  - PCA-based dimensionality reduction to detect redundancy/correlation clustering across the alpha
    population
  - Risk-factor attribution against Fama-French factor models, to confirm an alpha isn't just
    re-expressing known risk premia
  - Explicit safeguards against look-ahead bias, data leakage, and overfitting — enforced throughout
    both alpha generation and backtesting, not bolted on afterward
- **Ensembling**: surviving alphas are combined via a gradient-boosted tree ensemble that learns how to
  aggregate signals into a final forecast used for daily portfolio rebalancing.
- **Backtesting engine**: custom-built, purpose-designed to eliminate look-ahead bias and data leakage
  at the data-handling level (not just the strategy level), so reported alpha performance is trustworthy
  before reaching live consideration.
- **Persistence**: a PostgreSQL database stores the alpha library (DSL expressions, evaluation metrics,
  metadata) alongside historical data, enabling reproducible research and reuse of validated alphas.

When implementing or reviewing anything in this repo, treat look-ahead bias / data leakage prevention as
a correctness requirement, not an optimization — it applies to data loading and feature computation, not
only to backtest simulation.

## Project docs

Before starting work, read `docs/BLUEPRINT.md` for architecture and design rationale, and
`docs/STATE.md` for current progress. Update `docs/STATE.md` at the end of every session to reflect
what changed. Do not modify `docs/BLUEPRINT.md` without flagging the change to me first — it
represents settled decisions, not work-in-progress.

## Toolchain

Python 3.12 (`.python-version`), dependencies in `requirements.txt`, virtualenv at `.venv/`.

```bash
.venv/bin/pytest tests/           # test suite
.venv/bin/ruff check .            # lint
.venv/bin/ruff format .           # format
```

CI runs lint, format check, and tests on every PR. Vendored skills under `.agents/` are excluded
from linting. `pyproject.toml` sets `pythonpath = ["."]` — without it, bare `pytest` cannot import
the `data` package.

## Repository State

Every package listed under Directory Layout is implemented and tested: the typed DSL, the
point-in-time data layer, the backtesting engine, genetic and random search, the validation
pipeline, the ensemble, the PostgreSQL evidence library, CLI orchestration, a container and
benchmark kit under `deploy/`, and a private read-only dashboard.

This section previously said `dsl/` and `backtesting/` were "still empty scaffolding" and
that the genetic algorithm, validation pipeline, ensemble and library "are not started" —
all four had been built, tested and used for weeks. Stale state in the file an agent reads
first is worse than no file: it argues confidently for rebuilding what already exists.

`docs/STATE.md` carries what actually changed and when; `docs/BLUEPRINT.md` §23 is the
active build list.

## Directory Layout

- `dsl/` — the DSL itself: operator definitions, expression representation/parsing, and evaluation
  against price/volume/market data.
- `backtesting/` — the custom backtesting engine used both for alpha validation and for full strategy
  backtests; responsible for enforcing no-look-ahead / no-leakage data handling.
- `data/` — data access/loading, universe and sector reference data.
  - `data/reference/` — **committed** curated reference data (the one exception to the `*.csv`
    gitignore rule).
  - `data/cache/` — local scratch, gitignored. Never treat as source of truth.
- `tests/` — pytest suite.

Components not yet reflected in the layout: the genetic algorithm, the validation pipeline (IC/decay,
PCA redundancy checks, Fama-French attribution), the gradient-boosted ensemble, and the
PostgreSQL-backed alpha library. When these are added, prefer locating them consistently with the
separation above (DSL concerns in `dsl/`, simulation concerns in `backtesting/`) rather than
introducing a parallel structure.

## Git workflow

- Never commit directly to `main`.
- For any code change: create a branch first (`git checkout -b feature/<short-name>`)
- After making changes: `git add .`, commit with a clear message describing the change
- Push the branch: `git push -u origin <branch-name>`
- Open a PR: `gh pr create --fill`
- Do not merge the PR yourself — I will review and merge.
- Before opening a PR, confirm CI-relevant checks pass locally: `.venv/bin/pytest tests/` and
  `.venv/bin/ruff check .`

---

# Working guidelines

Behavioral guidelines to reduce common LLM coding mistakes.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
