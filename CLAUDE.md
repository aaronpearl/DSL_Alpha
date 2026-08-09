# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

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

## Repository State

This repository is currently a scaffold: `dsl/`, `backtesting/`, `data/`, and `tests/` exist but are
empty, and `requirements.txt` / `README.md` have no content yet. There is no build, lint, or test
tooling configured yet. Python is the intended language (given `requirements.txt`); confirm the actual
toolchain (test runner, linter, formatter) once it's introduced, and update this file with the real
commands rather than assuming defaults.

## Intended Directory Layout

- `dsl/` — the DSL itself: operator definitions, expression representation/parsing, and evaluation
  against price/volume/market data.
- `backtesting/` — the custom backtesting engine used both for alpha validation and for full strategy
  backtests; responsible for enforcing no-look-ahead / no-leakage data handling.
- `data/` — data access/loading (note: `data/cache/` and `*.csv`/`*.pkl` are gitignored — treat that
  path as local cache, not source-controlled data).
- `tests/` — test suite (framework not yet chosen).

Components not yet reflected in the directory layout but described as part of the system: the genetic
algorithm for alpha search, the validation pipeline (IC/decay, PCA redundancy checks, Fama-French
attribution), the gradient-boosted ensemble, and the PostgreSQL-backed alpha library. When these are
added, prefer locating them consistently with the separation above (DSL concerns in `dsl/`, simulation
concerns in `backtesting/`) rather than introducing a parallel structure.
# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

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
