# DSL_Alpha — Code Review

**Scope.** Full read of the repository as of the eight-PR response to
`DSL_Alpha_Master_Review.md`, cross-checked against that review and against
`REVIEW_RESPONSE.md`.

**Structure.**
- §1 — What actually landed (verification of the response's claims)
- §2 — New defects in the new code, ordered by severity
- §3 — Master-review items still outstanding, declared
- §4 — Master-review items still outstanding, **not** declared
- §5 — Findings beyond the master review
- §6 — Suggested order of work

Read alongside `CONFORMANCE.md`, which states the target the findings below are measured
against.

---

## 1. What landed

Verified present in the code, not merely claimed. This is the large majority of the review
and the work is good.

| Master review item | Status | Where |
|---|---|---|
| Sign-orientation leak fixed | ✅ | `validation/pipeline.py` — `in_sample_ic` decides orientation; disagreement is a rejection, not a flip |
| Purge between temporal splits | ✅ | `search/evolve.py` — `DEFAULT_PURGE = 5`, applied to all but the final segment |
| Trial count switched to the tested set | ✅ | `library/validate.py::charged_trials` |
| Empirical `trial_sr_std` | ✅ | `population_sharpe_dispersion`, threaded through to the DSR |
| Correlation shrinkage before eigendecomposition | ✅ | `validation/redundancy.py::shrink_correlation` |
| Walk-forward gated, not just computed | ✅ | `min_walk_forward_agreement = 0.5` |
| Permutations raised | ✅ | `DEFAULT_PERMUTATIONS = 1000` |
| `typical_price`, `dollar_volume` | ✅ | `data/derived.py` |
| Overnight / intraday decomposition | ✅ | `overnight_ret`, `intraday_ret` |
| Four range-based variance estimators | ✅ | `pk_var`, `gk_var`, `rs_var`, `yz_var` |
| Amihud illiquidity | ✅ | `amihud_illiq` |
| 16 technical indicators, normalised where unbounded | ✅ | `data/indicators.py` — OBV differenced and turnover-divided, MACD and ATR price-divided |
| EMA family as operators | ✅ | `ts_ewma`, `ts_dema`, `ts_tema`, `ts_hull` |
| `ts_resid`, `vector_neut` | ✅ | `dsl/registry.py` |
| `hump`, `trade_when`, `xor`, `ts_entropy` | ⚠️ Registered but unreachable — see §2.1 |
| MACROS with `ts_volatility`, expanded before hashing | ✅ | `search/generate.py` |
| Cap on conditional nesting | ✅ | `MAX_LOGICAL_NODES = 2` — but see §2.1 |
| 2018 GICS restructure encoded | ✅ | `data/panels.py::sector_frame` + reference CSV |
| Time-varying sector frame | ✅ | `sector_frame` returns date × asset |
| Liquidity floor in the tradeable mask | ✅ | `liquidity_mask` |
| Panel-level outlier rejection | ✅ | `outlier_mask` — reversal-required, which correctly keeps crash days |
| VIX read from cache by default | ✅ | `refresh_vix: bool = False` |
| `PanelSet.summary()` | ✅ | Coverage, names-per-date, sectors by year |
| Factor-orthogonal fitness | ✅ | `search/fitness.py::factor_residual_ic` — but see §2.2–2.5 |
| Sub-period stability term | ✅ | `block_stability` — but see §2.4, §2.6 |
| Skeleton cap on elites | ✅ | `MAX_PER_SKELETON = 3`, hard |
| Elite similarity screen made hard and lowered | ✅ | `MAX_ELITE_SIMILARITY = 0.6` |
| Hoist mutation | ✅ | `mutate_hoist` at 0.15; `mutate_subtree` reduced to 0.20 |
| Adaptive mutation rate | ✅ | Tied to `population_diversity` |
| `max_depth` default 4 | ✅ | |
| `ts_zscore`/`ts_rank` normalisation stacks rejected | ✅ | |
| Ensemble context features | ✅ | VIX, VIX change, dispersion, sector code, month |
| Tail-weighted samples | ✅ | `tail_weights` with a floor |
| Iterations selected on folds | ✅ | `select_iterations` with an explicit grid |
| Ensemble baselines | ✅ | `equal_weighted_alphas`, `best_single_alpha` |
| Embargo lengthened | ✅ | `DEFAULT_EMBARGO = 10` |
| Permutation importance repeats | ✅ | 10, with std |
| LightGBM optional | ✅ | `backend="lightgbm"`, `lightgbm_available()` |
| Inverse-vol sizing | ✅ | `backtesting/risk.py` |
| Sector risk parity | ✅ | `sector_risk_parity` |
| Capacity enforced, not just reported | ✅ | `capacity_cap`, wired into `run_backtest` |
| Volatility-scaled impact | ✅ | `impact_multiplier` |
| Short borrow charged | ✅ | `borrow_bps_per_year = 40` |
| Beta, concentration, turnover-binding reported | ✅ | `book_beta`, `concentration` |
| Import-graph cycles removed | ✅ | Four moves; acyclicity test |
| `correlation_matrix` deduplicated | ✅ | |
| Dependencies pinned | ✅ | |
| Integration test | ✅ | Claimed; not in the dump, so unverified here |

Five bugs the response reports catching by measurement rather than by tests
(factor regression scoring exactly `0.0000`, `hump` holding back zero cells, the iteration
selector always returning the maximum, `book_beta`'s `ddof` mismatch, the memory budget
against total RAM) are all fixed in the code as described. The discipline that found them
is the most valuable thing in this response.

---

## 2. New defects

Ordered by severity. Each is in code that shipped in the eight PRs.

### 2.1 — Five operators are structurally unreachable

**Severity: high. This is the exact failure mode the response's own closing section names.**

`search/fitness.py`:

```python
LOGICAL_OPS = frozenset({"and","or","not","xor","gt","lt","ge","le","where","trade_when"})
MAX_LOGICAL_NODES = 2
...
if logical_nodes(expr) > MAX_LOGICAL_NODES:
    return Fitness(value=-np.inf, ..., rejected="too conditional")
```

The cap counts **comparison operators as logical nodes**. But a boolean value can only be
produced by a comparison or a logical connective — there is no other source of `BoolPanel`
in the type system. So the minimum node count for each consumer is:

| Expression | Logical nodes | Verdict |
|---|---|---|
| `where(gt(a,b), x, y)` | `where` + `gt` = **2** | Legal — exactly at the cap |
| `trade_when(gt(a,b), x, lt(c,d))` | `trade_when` + `gt` + `lt` = **3** | Always rejected |
| `xor(gt(a,b), lt(c,d))` | `xor` + `gt` + `lt` = **3** | Always rejected |
| `where(and(gt,lt), x, y)` | `where` + `and` + `gt` + `lt` = **4** | Always rejected |
| `where(not(gt(a,b)), x, y)` | `where` + `not` + `gt` = **3** | Always rejected |

**`trade_when`, `xor`, `and`, `or`, and `not` cannot appear in any expression the search
will score.** Two of them (`trade_when`, `xor`) were added in PR #24 specifically to fill
gaps; they were dead on arrival. The other three predate the review and are now dead as
collateral.

`trade_when` is the more painful loss: the review added it as a turnover brake and a regime
gate, and it was a direct answer to the lookback-60 gradient problem.

**Fix — separate the budgets.** The overfitting risk the cap targets is *branching*, not
*comparing*. A comparison feeding one consumer carves history once; a comparison feeding a
nested boolean tree carves it many times.

```python
BRANCHING_OPS = frozenset({"where", "trade_when"})
CONNECTIVE_OPS = frozenset({"and", "or", "not", "xor"})
COMPARISON_OPS = frozenset({"gt", "lt", "ge", "le"})

MAX_BRANCHING = 2  # how many times the tree may split into cases
MAX_CONNECTIVES = 1  # how complex any one condition may be
# Comparisons are not capped directly; they are bounded by their consumers.
```

Under this, `trade_when(gt(a,b), x, lt(c,d))` is 1 branching node and 0 connectives —
legal. `where(and(gt(a,b), lt(c,d)), x, y)` is 1 branching and 1 connective — legal, and
the tightest genuinely-conditional form worth allowing. Deeply nested boolean trees still
die.

**And add the reachability test** (`CONFORMANCE.md` §4): for every operator in the
registry, assert the full path — generator emits it, construction rules accept it,
`evaluate_fitness` returns something other than `-inf` on a valid tree. A unit test on
`trade_when`'s semantics passes today and tells you nothing.

### 2.2 — `factor_residual_ic` returns a Sharpe ratio, not an information ratio

**Severity: high (correctness of the fitness scale).**

```python
def factor_residual_ic(signal, daily_fwd, factors) -> tuple[float, float]:
    returns = np.nansum(weights * daily_fwd.to_numpy(), axis=1)
    ...
    unexplained = y - exposures @ coefficients[1:]
    return float(unexplained.mean()), float(unexplained.std(ddof=1))
```

and at the call site:

```python
residual_icir = mean_residual / std_residual
icir = residual_icir
```

`unexplained` is a **daily residual return series**. Its mean over its standard deviation is
a **per-period Sharpe ratio**. It is not an information coefficient, and
`mean(IC)/std(IC)` — the thing `icir` meant everywhere else in the codebase — is a different
statistic on a different object with a different scale.

The response's own note records the consequence: the term "dropped by an order of
magnitude, to roughly 0.005–0.05." That is exactly the gap between a per-period Sharpe and
an IC information ratio. The penalties then had to be rescaled to compensate — which was
the right fix for the wrong reason. The scale did not change because the residual is
smaller; it changed because the quantity was replaced with a different one.

**Two consequences:**

1. **The name lies in three places** — the function (`factor_residual_ic`), the field
   (`Fitness.residual_icir`), and the variable it overwrites (`icir`). Anyone reading
   `Fitness.icir` downstream — the library store, `library/show.py`, any analysis notebook —
   gets a number whose meaning depends on whether factors were supplied.
2. **`Fitness.icir` is now polysemous.** Same field, two units, silently switched by whether
   `factors is not None`. Stored rows from before and after the change are not comparable,
   and nothing marks which is which.

**Fix:**

```python
def factor_residual_sharpe(signal, daily_fwd, factors) -> tuple[float, float]:
    """Per-period mean and std of the alpha's return stream after the known factors."""
```

Keep `Fitness.icir` as the IC information ratio, always. Add
`Fitness.residual_sharpe` as its own field. Score on whichever the config selects, and
**record which one in the Fitness object and in the library row** so stored results are
self-describing.

### 2.3 — `nansum` fabricates zero returns on empty dates

**Severity: high (silent bias).**

```python
returns = np.nansum(weights * daily_fwd.to_numpy(dtype=float), axis=1)
usable = np.isfinite(returns) & np.isfinite(factors).all(axis=1)
```

`np.nansum` over an all-NaN row returns `0.0`, not `NaN`. `np.isfinite(0.0)` is `True`, so
the `usable` mask does not filter it. Every date where the alpha has no coverage — warm-up
dates, thin-sector dates, dates where the whole cross-section is masked — enters the
regression as a genuine zero return.

The effect is directional and it runs against the search: spurious zeros pull the mean
toward zero and deflate the standard deviation, and the *ratio* of the two is exactly the
fitness term. Alphas with long warm-ups (a 252-day window) are penalised hardest, which is
a systematic bias toward short windows on top of everything else.

`validation/attribution.py::alpha_returns` gets this right with
`.sum(axis=1, min_count=1)`. The fitness path reimplemented it in numpy and lost the guard.

**Fix:** use the existing `alpha_returns` rather than reimplementing it — the duplicate is
also a §3-ownership violation — or add an explicit mask:

```python
covered = np.isfinite(weights).any(axis=1) & np.isfinite(daily_fwd.to_numpy()).any(axis=1)
returns = np.where(covered, np.nansum(weights * daily_fwd.to_numpy(), axis=1), np.nan)
```

### 2.4 — The fitness terms measure different objects

**Severity: high (the factor orthogonalisation is partly defeated).**

```python
ic = rank_ic(signal, fwd)  # raw IC
mono = monotonicity(quantile_returns(signal, fwd, ...))  # raw signal vs raw returns
stability = block_stability(ic)  # raw IC
...
icir = residual_icir  # factor residual
edge = abs(icir) * (0.5 + 0.5 * mono) * (1 - w + w * stability)
```

The magnitude term is the factor residual. Both multipliers are computed on the **raw**
signal.

A momentum clone is precisely the case where these diverge: its raw IC is strong,
monotone, and stable across sub-periods, so it collects near-full credit from both
multipliers, while the residual it is scored on collapses. The multipliers were introduced
to discount an alpha whose edge is concentrated or regime-bound — they now discount
based on properties of a quantity that is no longer being scored.

Worse, the direction of the error favours exactly the alphas PR #26 was built to suppress.
A genuinely factor-orthogonal alpha with a modest raw IC gets a weaker multiplier than the
momentum clone sitting next to it.

**Fix:** compute all three terms on the same object.

```python
residual_returns = factor_residual_series(signal, daily_fwd, factors)  # a pd.Series
magnitude = abs(residual_returns.mean() / residual_returns.std(ddof=1))
stability = block_stability_from_returns(residual_returns)
monotone = residual_quantile_monotonicity(signal, residual_fwd)  # see note
```

The monotonicity term needs more thought than the other two, because quantile spread is
naturally defined against returns, not against a residual return series. Two workable
options: (a) residualize the **forward returns panel** against the factor exposures once
per segment and compute quantile monotonicity against that; or (b) drop monotonicity from
the search entirely and make it a Tier-1 validation gate, where it can be estimated on more
data and a binary reject is a cleaner statement than a continuous discount. Option (b) is
simpler and probably better — the stability term now does most of the work monotonicity was
added for.

### 2.5 — `ICIR_SCREEN` now screens on the wrong quantity, backwards

**Severity: medium-high.**

```python
if abs(icir) < ICIR_SCREEN:  # icir here is still the RAW icir
    directional_mono, churn = 0.0, 1.0  # worst-case assumptions
```

The screen runs **before** the residual overwrites `icir`. Its comment says screening "can
only ever under-rate" a candidate, which was true when the raw ICIR was the thing being
scored. It is no longer true.

An alpha with a weak raw IC and a strong factor residual — which is the *ideal* candidate
under the new scoring — gets `mono = 0.0` and `churn = 1.0` assigned, costing it 50% from
the monotonicity multiplier and 30% from the churn factor. A momentum clone with a strong
raw IC sails past the screen and gets its terms computed properly.

The screen is now a systematic subsidy to factor-loaded alphas.

**Fix:** screen on the quantity being scored. That means computing the residual first
(it is cheap — one `lstsq` against a cached matrix) and screening on it, or removing the
screen. Given that the quantile computation it avoids is no longer on the critical path
under fix 2.4(b), removing it is the simpler answer.

### 2.6 — `block_stability` is generous in exactly the wrong cases

**Severity: medium.**

```python
if len(values) < n_blocks * 20:
    return 1.0  # full credit
...
aligned = means / overall
return float(np.clip(aligned.min(), 0.0, 1.0))
```

Two problems:

1. **Fewer than 60 scored dates returns full credit.** Thin data is where instability is
   most likely and least detectable. Returning `1.0` there means the alphas with the least
   evidence get the largest multiplier. Return the neutral value the caller would use
   without the term (or reject outright — `MIN_SCORED_DATES = 100` already applies, so this
   branch is only reachable when IC coverage is sparse within a long segment, which is
   itself a warning sign).
2. **Sign flips cost at most 50%.** A block with the opposite sign gives a negative
   `aligned`, clipped to `0.0`, so the multiplier bottoms out at
   `1 − stability_weight = 0.5`. An alpha that reverses direction in a third of the
   training window keeps half its edge. That is not a discount; a sign flip within the
   *training* window should be close to disqualifying.

**Fix:** floor the multiplier much lower, or make a sign flip a hard rejection:

```python
if np.sign(means).min() != np.sign(means).max():
    return Fitness(value=-np.inf, rejected="sign unstable in sample")
```

That is a stronger and cheaper statement than a multiplier, and it is consistent with how
out-of-sample sign flips are handled in `validate()`.

### 2.7 — `build_library` has diverged from the production path

**Severity: medium.**

`validation/pipeline.py::build_library` calls `validate()` **without** `in_sample_ic` and
**without** `trial_sr_std`. `library/validate.py::validate_library` passes both.

So the two paths now behave differently in ways that matter:

| | `validate_library` | `build_library` |
|---|---|---|
| Orientation | In-sample (correct) | Out-of-sample, with a 2× trial charge |
| Trial dispersion | Empirical | Null sampling error |
| Sign-flip rejection | Active | Never fires |

`build_library` is presumably test-and-fixture surface now, which is worse rather than
better: the tests exercise a path that no longer resembles production, so a regression in
the orientation logic would not be caught.

This is the same pattern the response's closing section names, one layer up: not a feature
without a caller, but a *caller* that has quietly stopped matching the feature.

**Fix:** make `build_library` take the same arguments and forward them, or delete it and
have tests drive `validate_library` against an in-memory fixture. One path.

### 2.8 — `in_sample_ic` is an average across runs

**Severity: medium.**

```sql
SELECT a.alpha_hash, a.expression, max(r.fitness) AS fitness,
       avg(r.ic_mean) AS in_sample_ic
FROM alpha a JOIN search_result r USING (alpha_hash)
```

Fitness takes the **max** across runs; orientation takes the **mean**. These can disagree,
and `ic_mean` is signed — an alpha that scored +0.04 in one run and −0.035 in another
averages to +0.0025, and one that scored +0.04 and −0.04 averages to exactly zero.

At zero, the guard `in_sample_ic != 0` fails and `validate()` silently falls through to the
out-of-sample orientation branch, applying the 2× trial charge and logging
`"oriented out of sample; trials doubled"`. The leak that PR #23 closed reopens for exactly
the alphas whose in-sample sign was least stable — which are the ones that most need it
closed.

**Fix:** take the `ic_mean` of the run that produced the max fitness, so orientation and
selection come from the same evidence:

```sql
SELECT DISTINCT ON (a.alpha_hash)
       a.alpha_hash, a.expression, r.fitness, r.ic_mean AS in_sample_ic
FROM alpha a JOIN search_result r USING (alpha_hash)
WHERE a.superseded_by IS NULL
ORDER BY a.alpha_hash, r.fitness DESC NULLS LAST
```

Also: an alpha whose in-sample sign is inconsistent *across runs* is a finding, not a
nuisance. Record the disagreement rate and surface it.

### 2.9 — Penalty semantics changed under unchanged names and defaults

**Severity: medium (silent behaviour change).**

`turnover_penalty = 0.30` and `complexity_penalty = 0.01` kept their names and values while
changing from subtraction to a multiplicative factor:

```python
# before: value = edge - 0.30*churn - 0.01*complexity
# now:    value = edge * (1 - 0.30*churn) * (1 - 0.01*complexity)
```

Any stored `LoopConfig`, checkpoint, CLI invocation, or notebook carrying `0.30` now means
something entirely different. Nothing in the code or the persisted format marks which
semantics a stored result was produced under, so the library now mixes fitness values from
two incompatible scoring functions with no way to tell them apart.

**Fix:** rename to `turnover_discount` / `complexity_discount`, and add a
`fitness_version` integer to `Fitness` and to the `search_result` row. Old rows get
version 1; anything scored under the new function gets 2. `library show` should refuse to
rank across versions, or at minimum flag it.

### 2.10 — `sector_risk_parity` allocates a full panel per sector

**Severity: medium (memory, in a codebase that just lost three runs to memory).**

```python
for label in pd.unique(sectors.to_numpy().ravel()):
    ...
    scale = scale.where(~mask, pd.DataFrame({c: factor for c in weights.columns}))
```

`pd.DataFrame({c: factor for c in weights.columns})` materialises a full date × asset frame
by broadcasting a Series across ~500 columns, **inside the loop**, once per sector. With 11
sectors that is 11 full-panel allocations plus 11 `.where` copies per call.

The same result is one `mul` on an axis:

```python
sector_vol = pd.DataFrame(np.nan, index=weights.index, columns=weights.columns)
for label in labels:
    mask = sectors.eq(label)
    sector_vol = sector_vol.where(~mask, volatility.where(mask).mean(axis=1), axis=0)
scale = (1.0 / sector_vol).replace([np.inf, -np.inf], np.nan)
```

Same pattern in `normalize_sector_neutral` is already handled correctly via precomputed
masks in `Context`. Reuse that machinery here rather than rebuilding it.

### 2.11 — Module docstrings describe code that no longer exists

**Severity: medium. These are load-bearing in this codebase.**

`search/fitness.py` opens with:

> *So fitness combines four things a tradeable alpha needs simultaneously: ICIR —
> Monotonicity — Turnover — Parsimony.*

It no longer scores ICIR (it scores a residual Sharpe), the terms are multiplicative not
additive, and the two most important additions — factor orthogonalisation and sub-period
stability — are not mentioned at all. The one place a reader looks first to understand what
the search optimizes describes the version from before the change that mattered most.

`validation/pipeline.py` opens with a numbered list of six gates. There are now nine, and
the walk-forward gate, the sign-agreement gate and the doubled-trial path are all
undocumented.

This is the same class of problem as a stale comment, but larger: in a codebase where the
docstrings carry the reasoning, a stale docstring actively misleads the next reader — and
the next reader is increasingly an agent that will take it as specification.

### 2.12 — IC is measured against the wrong benchmark

**Severity: high, but not a regression — this predates the review and the review did not
flag it.**

```python
def rank_ic(signal, fwd, min_names=20):
    """Cross-sectional Spearman correlation of signal against forward return, per date."""
```

The signal reaching this function has been through `normalize_sector_neutral`, which
demeans and L1-scales within `(date, sector)`. It therefore carries **zero cross-sector
variation by construction**. The forward return panel carries a great deal. All of that
cross-sector variance is noise with respect to this signal, and it sits in the denominator
of the correlation.

If sector effects account for a fraction `f` of cross-sectional return variance — commonly
0.3–0.5 in US equities — measured IC is depressed by roughly `√(1−f)`, so the system has
been reading something like 70–85% of the IC its alphas actually have.

There is a second, subtler part. The per-sector L1 scaling divides each sector by a
different constant. That is monotone *within* a sector but not *across* them, so it
actively reshuffles whole-universe ranks in a way that carries no information at all.

This matters more now than it did before. Every acceptance threshold in the system
(`min_abs_icir`, `ICIR_SCREEN`) is calibrated against a systematically depressed number,
and the `0 of 300` result was produced with it in place.

**Fix:** make within-sector IC the default.

```python
def rank_ic_within_sector(signal, fwd, sectors, min_names=10):
    """Per-date IC computed inside each sector, aggregated weighted by group size."""
    numerator = denominator = 0
    for label in sector_labels:
        mask = sectors.eq(label)
        s = rank_rows(signal.where(mask))
        f = rank_rows(fwd.where(mask))
        n = valid_count(s & f, axis=1)
        rho = row_corr(s, f)  # NaN where n < min_names
        numerator += rho.fillna(0) * n.where(n >= min_names, 0)
        denominator += n.where(n >= min_names, 0)
    return numerator / denominator
```

Weighting by group size stops a five-name sector counting as much as a seventy-name one.
Keep the existing whole-universe version under a new name and report both — the gap between
them is a genuinely useful diagnostic, because it measures how much of a signal is
cross-sector, which for a sector-neutral book is exactly the part that is never traded.

**Then recalibrate every threshold downstream.** They were set against the old number.

---

## 3. Master-review items outstanding — declared

`REVIEW_RESPONSE.md` names these. Listed for completeness with my read on priority.

| Item | Review location | Priority | Note |
|---|---|---|---|
| **Two-tier acceptance** | Part I (headline) | **1** | The judgement that it is "premature until there is a population worth admitting" is defensible but circular: the current gate is what prevents a population existing. Tier 1 is cheap — it is mostly relaxing one threshold and moving the DSR to the strategy level. Do it before the next long run, not after |
| `logging` instead of `print` | Part II | 4 | 55 `print` sites, 0 `getLogger`. An hours-long run wants levels and a file |
| Split `validation/pipeline.py` into gates | Part II | 3 | Prerequisite for two-tier: Tier 1 and Tier 2 need different orderings of the same gates |
| Unify `AlphaReport` | Part II | 5 | Same refactor as the gate split |
| Split `data/panels.py` | Part II | 5 | Isolates the leak-prone masking logic for testing |
| Dated symbol map `resolve(ticker, date)` | Part V | 2 | Needs a re-ingest. Recovers thousands of bar-dates including a current member (`IR`) |
| `raw_volume` | Part IV | 3 | Same re-ingest |
| VIX3M term-structure ratio | Part IV.2 | 2 | Same re-ingest. The sharpest daily regime variable available, and cheap |
| Holdout unspent | — | — | Correct as-is |

---

## 4. Master-review items outstanding — not declared

These are in the review, are not implemented, and are not listed in `REVIEW_RESPONSE.md`'s
outstanding section. That last part is what makes them worth calling out separately.

### 4.1 — Library fingerprints in the crowding reference set

**This is the review's second headline recommendation and it is absent.**

Part VII: *"You already have `shared_fitness` and fingerprints; you just never include the
**library's** fingerprints in the `seen` set. Load the top-N library fingerprints at cycle
start and prepend them to the crowding reference."*

Part XV.3.2 lists it as one of the three load-bearing anti-monoculture mechanisms.

In `search/evolve.py`:

```python
def shared_fitness(population, crowding_penalty):
    shared, seen = [], []  # <- seen starts empty, every generation
    for ind in population:
        crowding = max((similarity(ind.fitness.fingerprint, f) for f in seen), default=0.0)
```

Crowding is measured only against the current generation. Nothing in the search knows what
the library already contains. Every cycle is free to rediscover the same idea, and with
`random_fraction = 0.75` starting three cycles in four from scratch, it very likely does.

This is also the most plausible remaining explanation for the finding the response could not
explain: **sign spread stuck at 20/0** while structural and behavioural diversity both
improved. A search with no memory of what it has already found will keep re-entering the
same basin from different random starts. Structural diversity metrics measure *within* a
top-20; they cannot see that this cycle's top-20 is the same region as the last five
cycles'.

**Fix — this is genuinely about ten lines:**

```python
def library_fingerprints(conn, ctx, n=50) -> list[np.ndarray]:
    """Fingerprints of the strongest library alphas, for the crowding reference."""
    rows = top_alphas(conn, n)
    return [fingerprint(evaluate_alpha(parse(r.expression), ctx)) for r in rows]


# in evolve():
def shared_fitness(population, crowding_penalty, prior: list[np.ndarray] = ()):
    shared, seen = [], list(prior)  # <- the library goes in first
    ...
```

Cache the fingerprints per snapshot so they are computed once per cycle, not per
generation.

### 4.2 — Seeding the population with knowledge

Part VII: *"Translate 15–30 Alpha101 expressions that your DSL can express, plus a few
hand-written economically-motivated candidates, and insert them as library rows the seeding
path already consumes."*

The seeding *path* exists (`library_seed`, `seed_from_library`), but it seeds from whatever
the search found last time — which is the feedback loop `--random-fraction 0.75` was added
to break. There is no set of hand-written expressions anywhere in the repo.

This is the cheap, interpretable half of LLM-assisted generation, and with 30 features now
available a great deal more of Alpha101 is expressible than was before. It also gives you
something the system currently lacks entirely: **a set of alphas known to work, against
which the measurement layer can be sanity-checked.**

That second use is arguably more valuable than the seeding. Six published alphas
(12-1 momentum, 5-day reversal, 1-month reversal, low-volatility, Amihud, volume shock)
implemented as DSL expressions and scored end to end answer the question the `0 of 300`
result cannot answer on its own: *is the pipeline finding nothing because there is nothing,
or because the measurement is wrong?* Given §2.12, that question is open.

### 4.3 — PBO / CPCV at the strategy level

Part IX: *"Add PBO at the strategy level via combinatorial purged CV — your
`ensemble/cv.py` is one function from supporting it."*

Not present. This is the check that catches overfitting introduced *after* the alpha
stage — in ensemble hyperparameters, iteration selection, cost assumptions — which nothing
else in the pipeline is looking for. It becomes necessary the moment two-tier acceptance
lands, because Tier 2 is defined in terms of it.

### 4.4 — Harvey-Liu-Zhu t > 3.0 at the strategy level

Part IX: keep `min_alpha_tstat = 2.0` for pool admission, adopt t > 3.0 for anything
described externally as a discovered factor. Only the 2.0 threshold exists.

### 4.5 — Threshold calibration against a bootstrapped null

Part IX: *"`ICIR_SCREEN=0.02` and `min_abs_icir=0.03` are arbitrary. A block bootstrap of
the actual return data gives the empirical null distribution of ICIR; set the threshold at
its 95th percentile."*

Still round numbers. This compounds with §2.12: they are round numbers calibrated by
intuition against a statistic that is itself systematically depressed.

### 4.6 — Semantic crossover for the top quartile

Part VII: prefer grafts whose donor subtree is less correlated with the target's, for the
best individuals only. Not implemented. Lower priority than 4.1 but same family.

### 4.7 — Marginal-effective-rank ranking instead of the 0.7 correlation threshold

Part IX: *"rank accepted alphas by a blend of own-Sharpe and marginal contribution to the
library's effective rank, so an alpha that adds a new dimension at lower Sharpe beats one
restating an existing dimension at higher Sharpe."*

Still a hard 0.7 cut in `screen_correlation`. The machinery to do better already exists in
`PCAReport.effective_rank`.

### 4.8 — Redundancy fed back to the search as a report

Part IX: *"When two alphas correlate at 0.85, identify which operators/inputs/windows they
share and surface it automatically — you discovered the `ts_slope` domination by reading
STATE.md by hand; make it a report."*

`skeleton_diversity` is a step toward this and is genuinely good. What is missing is the
attribution: *which* operator families, features, and window values drive the redundancy.
The monoculture was found twice by hand; it should be found automatically the third time.

### 4.9 — Penalise very small windows

Part IV.8: *"Penalise very small windows (d<5) that chase noise and inflate turnover."*

`WINDOWS = (2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 252)` still includes 2 and 3
with equal draw probability. Either drop them or weight the draw toward the middle of the
range.

### 4.10 — Delisting-return modelling

Part V: model performance-delisting returns (≈ −30% NYSE/AMEX, ≈ −55% NASDAQ per Shumway)
or document the residual optimism. Neither done. Small for this universe, but it is the
kind of thing that should be written down rather than forgotten.

### 4.11 — Cross-source price validation

Part V: cross-check a random 50-ticker sample of closes against a second free source
(Stooq). Not done. Rank IC lives in the tails, so a handful of bad prints can dominate it —
and `outlier_mask` only catches moves that reverse.

---

## 5. Findings beyond the master review

### 5.1 — The DSL cannot see the regime, but the ensemble can

`FEATURES` has exactly one market series: `vix`. The ensemble computes `dispersion`,
`vix_change`, `month` and `sector_code` for itself in `ensemble/features.py::context_frame`.

So the combiner can condition on cross-sectional dispersion and the search cannot — even
though `where` exists specifically to express regime conditioning, and `trade_when` was
added for it (and is unreachable, per §2.1).

Add to `Context.market`: `dispersion`, `market_return`, `market_vol20`, `breadth`. They are
derivable from panels already in memory, they cost one column each, and they make an entire
family of expressions reachable in one node.

**Then unify:** the ensemble's `context_frame` and the DSL's market series should compute
the same quantity from the same code. Two implementations of "cross-sectional dispersion"
that can drift apart is the `correlation_matrix` duplication that PR #30 just fixed,
recreated in a new place.

### 5.2 — The search is smaller than it was, against a much larger space

`LoopConfig` still defaults to `population_size = 120`, `generations_per_cycle = 10`. The
feature set went from 6 to 30 — a fivefold increase in leaf cardinality, and more than that
in reachable expressions once the new operators are counted. The population did not move.
Meanwhile the memory fix correctly reduced the worker pool from 10 to 4.

So the search space grew by roughly an order of magnitude while throughput fell. A
population of 120 over a space this size cannot hold more than a handful of distinct
lineages, which is why cycles converge and `patience` fires — that early stop is the loop
correctly detecting that it has run out of ideas at that population size.

Two directions, and they compose:

1. **Raise population, cut cycles.** The memory work makes the budget explicit; spend it on
   population rather than on more short cycles. Population 400–600 over 20–25 generations
   in fewer cycles is a better shape for this space than 120 over 10 in fifty cycles.
2. **Bootstrap the training window per cycle.** Sample a contiguous 8-year block from the
   training segment for each cycle rather than using all of it. Cycles then produce alphas
   that are structurally unable to be fitted to the same regime, which does more for
   genuine diversity than any within-population crowding penalty. It also costs nothing —
   less data per evaluation is faster.

### 5.3 — The stale-price and liquidity masks are not applied to `close`

Worth verifying explicitly and asserting in a test: `tradeable` is computed and applied to
`sectors` via `.where(tradeable)`, which correctly removes a name from the cross-section.
Confirm the same mask reaches the price panels themselves, so a stale close cannot leak
into a `ts_mean(close, 60)` for a name that is out of the universe on those dates but back
in later. A name that exits and re-enters is the case to test.

### 5.4 — Two-block stability is a weak test with three blocks

`STABILITY_BLOCKS = 3` over a ~13-year training window means blocks of roughly four years.
That detects a signal that worked only in one third of history; it does not detect one that
worked in 2008–2010 and 2020 and nowhere else, which is the more common shape for a
volatility-adjacent alpha.

Consider rolling 12-month IC and scoring on the fraction of windows with the correct sign,
which is a finer instrument for the same cost and reuses machinery that already exists in
`walk_forward`.

### 5.5 — `min_names_per_sector = 5` interacts badly with the liquidity floor

The liquidity mask removes the bottom decile of each sector by trailing dollar volume. In a
sector that is already near the five-name floor, that can push it under, and the whole
sector then yields NaN for that date. Pre-2018 Telecommunication Services is the known
case; the liquidity floor makes it bite more often.

Consider merging chronically thin sectors into a residual group rather than dropping them,
so their names stay tradeable. Report how often the floor binds, by sector and year.

### 5.6 — `MAX_ELITE_SIMILARITY` was tuned against one population

The move from 0.9 to 0.6 was measured properly (six seeds, then four at full size) and the
reasoning is right: a screen set above the population's median correlation never fires. But
0.6 is now calibrated against a population whose median correlation was 0.64, and the fixes
in §2 and §4.1 should move that median substantially.

Make the threshold adaptive rather than fixed — e.g. the 25th percentile of the current
generation's pairwise similarity — so it keeps biting as diversity improves. Otherwise the
screen goes quiet again the moment it succeeds.

### 5.7 — `float32` panels and the variance estimators

The dtype change is well-reasoned and the analysis is right for rank-based operations. One
place to check: `gk_var`, `rs_var`, and `yz_var` are built from differences of logs of
nearby quantities — `ln(H/L)`, `ln(C/O)` — and for a name with a narrow intraday range
those logs are small numbers whose difference is smaller still. In `float32`, with ~7
significant digits, a `ln(H/L)` of 1e-4 leaves ~3 significant digits in the squared term.

Compute the variance estimators in `float64` and cast to `float32` afterward. The cost is
one temporary per feature at panel-build time, not per evaluation.

---

## 6. Suggested order of work

Grouped so each block is independently shippable and each leaves the system in a
verifiable state.

### Block 1 — Correctness. Nothing downstream is meaningful until these land.

1. §2.12 — within-sector IC, and recalibrate every threshold that reads it
2. §2.3 — the `nansum` zero-fabrication in `factor_residual_ic`
3. §2.1 — separate branching, connective, and comparison budgets; unblock five operators
4. §2.7 — collapse `build_library` and `validate_library` onto one path
5. §2.8 — orientation from the max-fitness run, not the mean

### Block 2 — Make the fitness function coherent.

6. §2.2 — rename the residual Sharpe; give it its own field; version the `Fitness` record
7. §2.4 — compute magnitude, stability, and monotonicity on the same object (and probably
   move monotonicity to validation)
8. §2.5 — screen on the scored quantity, or drop the screen
9. §2.6 — make in-sample sign instability a rejection
10. §2.9 — rename the discount parameters and add `fitness_version`
11. §2.11 — bring the `fitness.py` and `pipeline.py` docstrings back in line

### Block 3 — Answer the open question: is there anything here at all?

12. §4.2 — implement six published reference alphas as DSL expressions
13. Score them end to end on all three segments. Expected signs, plausible ICIR
14. Add three negative controls: random signal, backward-shifted alpha, and a
    deliberately-leaking canary that must come out strongly positive
15. Make all of it a permanent test — this is the canary for every future data-layer change

**Do not proceed past this block until it passes.** If published alphas do not recover on
this data with this harness, the problem is the data or the plumbing, and every hour spent
on search is wasted. Given §2.12 this is a live possibility, not a formality.

### Block 4 — Close the monoculture loop.

16. §4.1 — library fingerprints in the crowding reference set
17. §4.2 — seed 15–30 hand-written expressions into the library
18. §5.2 — raise population, cut cycle count, bootstrap the training window per cycle
19. §5.6 — make the elite similarity threshold adaptive
20. §4.8 — attribute redundancy to operator families and report it automatically

### Block 5 — Two-tier acceptance.

21. §3 — split `validation/pipeline.py` into composable gates
22. Wire Tier 1 (permissive, per-alpha) and Tier 2 (strict, per-ensemble, net-of-cost)
23. §4.3 — PBO via CPCV at the strategy level
24. §4.4 — the t > 3.0 hurdle at the strategy level
25. §4.5 — calibrate every threshold against a block-bootstrapped null

### Block 6 — Data and features.

26. §3 — dated symbol map, `raw_volume`, VIX3M ratio (one re-ingest, all three together)
27. §5.1 — market series for dispersion, market return, breadth; unify with the ensemble's
    context computation
28. §5.7 — variance estimators computed in `float64`
29. §4.11 — cross-source price validation on a 50-ticker sample

### Block 7 — Housekeeping.

30. §3 — `logging` throughout
31. §3 — `AlphaReport` unification, `data/panels.py` split
32. §2.10 — `sector_risk_parity` allocation
33. §4.6, §4.7, §4.9, §4.10, §5.3, §5.4, §5.5

---

## 7. One closing observation

The response document ends with a genuinely useful piece of self-knowledge: *five of the
bugs were mine, and every one was caught by measuring rather than by tests passing.*

Every defect in §2 of this review is the same shape. §2.1 is an operator that unit-tests
perfectly and can never be produced. §2.3 is an aggregation that returns a plausible number
instead of a missing one. §2.4 and §2.5 are terms that compute correctly and measure the
wrong object. §2.7 and §2.8 are paths that work in isolation and disagree in composition.
§2.12 is a function that does exactly what its docstring says and answers the wrong
question.

None of these would be caught by any test of the form "does this function return the right
value." They are all caught by asking, after the code is written and running: *did the
thing I changed actually change what I wanted it to change, and by how much?*

That is why `CONFORMANCE.md` §4 asks for a **measurement** alongside every test — the firing
rate of a new gate, the usage frequency of a new operator, the ablation of a new feature. A
gate that fires zero times, an operator that appears zero times, and a feature whose
removal changes nothing are all indistinguishable from not having done the work — and all
three are invisible to a green test suite.
