<!-- kind: how-to -->
# Shrink each group's fit toward a parent

When fitting one `ewridge` per group (such as per store or per ticker), small groups often hold too few observations for a stable fit of their own. Fit a pooled parent spec over all rows and a grouped child spec with `prior_from` and `prior_weight` so sparse groups borrow from the parent while data-rich groups rely on their own rows.

For a static prior vector or an external row-varying `List(Float64)` column, see [Start from a prior fit](start-from-a-prior-fit.md). To blend each new session's moments with a long-run slow twin within each group, see [Blend each session with the long run](blend-each-session-with-the-long-run.md).

## Prerequisites

Prepare the following before configuring hierarchical shrinkage:

- rheon installed with Polars, plus NumPy for the synthetic Parquet example.
- A group column alongside target and feature columns in [clock](../GLOSSARY.md#time) order.
- Familiarity with per-group specs ([Fit one model per group](fit-one-model-per-group.md)).
- The parameter rules in [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) and the normal equations in [MODELS.md](../models/regression.md#ewridge--exponentially-weighted-ridge-regression).

## Shrink each group toward the whole

The hierarchical prior adds `prior_weight * (β - β_parent)` to each child group's sum-scale normal equations, pulling its coefficients toward the parent's. Under `standardize=False` (the default), `prior_weight` counts rows of a variance-1 feature, so a group's own slope takes over once its data outweighs that count. Under `standardize=True`, `prior_weight` counts rows consistently across any feature units. With a `weight` column, one of those rows has the group's own mean weight, decayed as its rows are, so multiplying every weight by one constant changes no fit.

1. **Define the parent spec** as an `ewridge` without `group` so it pools every row.
2. **Define the grouped child spec with matching `targets`, `features`, and `fit_intercept`.** Within each chunk, the model bank executes the parent before the child in topological order. Neither parent nor child sees row `t`'s target before predicting row `t`. After predicting, the child solves toward the parent's post-row-`t` coefficients, where the parent would itself predict a row from them.
3. **Set `prior_from` to the parent's name and `prior_weight` to a positive row count**, such as `3`, `10`, or `30`.
4. **Set `prior_include_intercept=False` when group baselines differ** so only the slopes shrink toward the parent while each group estimates its own intercept.
5. **Run several `prior_weight` choices beside the parent alone and the unpooled groups alone**, comparing out-of-sample error on the same rows.

Simulate 3,000 sales rows across 60 stores (~50 rows per store), where store intercepts vary widely (spread `1` around `5`) while slopes cluster tightly (spread `0.2` around `1`):

<details>
<summary>Generate synthetic input data (<code>stores.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 60 stores with distinct levels (spread 1 around 5), similar slopes (spread 0.2 around 1), and unit noise.
rng = np.random.default_rng(26)
stores, n = 60, 3_000
store = rng.integers(0, stores, n)
level = 5.0 + rng.standard_normal(stores)
slope = 1.0 + 0.2 * rng.standard_normal(stores)
x = rng.standard_normal(n)
sales = level[store] + slope[store] * x + rng.standard_normal(n)
pl.DataFrame({"store": [f"s{s:02d}" for s in store], "x": x, "sales": sales}).write_parquet("stores.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 and 2. Define the pooled parent spec and the unpooled per-store baseline.
inf = float("inf")
common = dict(targets=["sales"], features=["x"], half_life=inf)
specs = [
    rp.spec.ewridge("parent", **common),
    rp.spec.ewridge("alone", **common, group="store"),
]
# 3 and 4. Add child specs across three prior weights, shrinking both level and slope or slope only.
for weight in (3.0, 10.0, 30.0):
    for level_too in (True, False):
        name = f"{weight:g} rows, {'level and slope' if level_too else 'slope only'}"
        specs.append(rp.spec.ewridge(name, **common, group="store", prior_from="parent",
                                     prior_weight=weight, prior_include_intercept=level_too))
out = pl.scan_parquet("stores.parquet").rheon.fit_predict(specs).collect()

# 5. Compare overall MSE and early MSE (each store's first 15 rows) on rows predicted by every spec.
out = out.with_columns(nth=pl.int_range(pl.len()).over("store"))
rows = out.filter(pl.all_horizontal(pl.col(s["name"]).struct.field("resid_sales").is_not_null() for s in specs))
for spec in specs:
    resid = pl.col(spec["name"]).struct.field("resid_sales")
    every, first = rows.select((resid ** 2).mean().alias("every"), (resid ** 2).filter(pl.col("nth") < 15).mean().alias("first")).row(0)
    print(f"{spec['name']}: {every:.2f} on every row, {first:.2f} on the first 15")
```

```text
parent: 2.12 on every row, 2.17 on the first 15
alone: 1.10 on every row, 1.37 on the first 15
3 rows, level and slope: 1.07 on every row, 1.27 on the first 15
3 rows, slope only: 1.06 on every row, 1.23 on the first 15
10 rows, level and slope: 1.15 on every row, 1.44 on the first 15
10 rows, slope only: 1.05 on every row, 1.18 on the first 15
30 rows, level and slope: 1.37 on every row, 1.73 on the first 15
30 rows, slope only: 1.04 on every row, 1.17 on the first 15
```

With unit noise variance, `1.04` MSE is nearly optimal. The pooled `parent` misses per-store intercepts, while unpooled stores (`alone`) read `1.37` on their first 15 rows, against `1.17` for the best child. Shrinking only the slope (`prior_include_intercept=False`) performs best because store intercepts differ far more than slopes. Once the parent predicts, every child spec predicts from a group's very first row by borrowing its fit (`min_weight` defaults to `0` under a prior), whereas unpooled groups wait through warm-up. Their noise gate holds each store's first 5 rows, which this comparison leaves out, so `alone`'s early error here starts at row 5.

### Wait for the parent's own gates

**The parent hands its coefficients down only where it would itself predict from them**, target by target: past its `min_weight` and `min_settled_frac`, and with its noise gate (`max_error_inflation`, `sqrt(2)` by default on `ewridge`) open. Until then a child has no prior. A group with no rows is null, and one with rows is its own plain fit, withheld by its own noise gate as the same spec without `prior_from` would be. Under a `window_size` the spec alone also withholds a row far from those it holds, a rule a child under `prior_from` does not have. A parent of `p` coefficients opens at about `2p + 1` pooled rows. Before that its coefficients are mostly estimation error, and a group with few rows of its own would take that error whole.

The gate can shut again, after one row far heavier than the rest for example, and the children go back to their own plain fits until it opens. A child with a half-life that solves rarely (`solve_every`) takes either change at its next solve. A fast parent of many features may hardly ever open: at `half_life=4` and a row a clock unit, Kish's size stays under 12, and 24 features need more than 50. Pool more rows per clock unit, lengthen the parent's `half_life`, or give it a larger `max_error_inflation`. With `inf` the parent hands down every fit it has.

### Keep delays, step-backs, and formula targets causal

When combining `prior_from` with clocks, delays, or forward-looking targets, the model bank enforces strict causality between parent and child:

- **Delayed targets (`embargo` and `label_clock`).** The parent must carry an `embargo` at least as long as the child's on the same clock (or the exact same `clock` and `label_clock`). Without a clock, an `embargo` counts rows per group, so a grouped child refuses a pooled parent whose bank-wide rows elapse sooner. Give both specs a `clock` with clock-unit embargoes, or match their `group`. Two embargoes compare only if both are counted on the same delay clock. So the parent must also share the child's `session`, `session_gap`, `restart_after_step_back` and `on_step_back`, because a session change steps that clock by `session_gap` and a reset starts it over. Without a clock it must also share the child's `weight` column, since a row of weight 0 counts in no row clock.
- **Skipped late rows (`on_step_back="skip"`) and zero-weight rows behind the parent's clock.** When a pooled parent skips a stale row or predicts a zero-weight row behind its clock, its fit already holds rows from future clock times. On such rows, the parent hands the child no prior so future targets never leak backward.
- **Formula targets built from window operators.** Each spec resolves formula targets over its own groups and clock policy. When parent and child share a formula target using window operators, the bank requires identical `group`, `clock`, `gap_cap`, `session`, `session_gap`, `restart_after_step_back`, and `on_step_back` on both specs so both shrink toward the same quantity.

## Key parameters

Configure parent-to-child pooling strength, intercept shrinkage, feature scaling, and causal delay alignment on `rp.spec.ewridge` with these parameters:

| parameter | default | effect |
|---|---|---|
| `prior_from` | `None` | Name of an upstream `ewridge` spec in the same bank whose coefficients act as the hierarchical prior (must share `targets`, `features`, and `fit_intercept`). |
| `prior_weight` | `None` | Positive row-count strength pulling each child group's normal equations toward the parent; required whenever `prior_from` is set. |
| `prior_include_intercept` | `True` | Shrinks both intercept and slopes toward the parent; set `False` when group baseline levels differ widely. |
| `standardize` | `False` | Scales features by running spread so `prior_weight` measures equivalent rows consistently across any feature units. |
| `min_weight` | `0.0` (with a prior) | Defaults to `0` when `prior_from` is set so sparse groups predict from row 1 by borrowing the parent's fit, once the parent itself predicts. |
| `max_error_inflation` (on the parent) | `sqrt(2)` on `ewridge` | The parent hands down nothing while this gate withholds its own predictions. |
| `embargo` / `label_clock` | `None` | Enforces causality across delayed targets: parent's embargo must be at least as long as child's on the same clock. |

## Check the result

**Compare every child spec against both the parent alone and the unpooled groups on identical rows.** A well-tuned child beats the parent overall by adapting to each group and beats unpooled groups on early rows by borrowing strength. **Test a small range of `prior_weight` values in one bank** and keep the lowest-error choice.

| what you see | what it means | what to do |
|---|---|---|
| child matches unpooled groups | every group already has plenty of rows | drop the prior or reduce `prior_weight` |
| child matches the parent | groups share the same fit, or `prior_weight` dominates every group | use the parent alone or reduce `prior_weight` |
| shrinking level and slope hurts relative to slope only | group intercepts vary more than slopes | set `prior_include_intercept=False` |
| error requiring matching `targets`, `features`, or `fit_intercept` | prior shrinkage maps coefficient by coefficient | align `targets`, `features` (same order), and `fit_intercept` on parent and child |
| error requiring `prior_weight` | `prior_from` has no shrinkage strength without it | set `prior_weight` to a positive row count |
| error naming `embargo`, `label_clock`, a delay clock that runs another way, or differing clock policies on formula targets | parent would learn earlier or evaluate a different formula target than child | match delays and clock policies across parent and child |
| children null, or no better than unpooled groups, while the parent is null | the parent's own gate is shut, so there is no prior | give the parent more rows or a longer `half_life`, or a larger `max_error_inflation` |
| tiny-scale feature (such as returns) sticks to the parent's slope for thousands of rows | under `standardize=False`, `prior_weight` counts rows of a unit-variance feature | set `standardize=True` so `prior_weight` counts rows in any units |

To shrink toward a fixed offline fit or external vector column instead of a live parent spec, switch to `coef_prior` in [Start from a prior fit](start-from-a-prior-fit.md). To blend each session with a group's own long-run twin, use [Blend each session with the long run](blend-each-session-with-the-long-run.md).

## Next steps

Extend this workflow with these related guides and references:

- [Start from a prior fit](start-from-a-prior-fit.md) — shrink `ewridge`, `rls`, or `kalman` toward a static vector or external column prior.
- [Blend each session with the long run](blend-each-session-with-the-long-run.md) — pair fast session fits with a slow long-run twin using `session_shrink`.
- [`ewridge` reference](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) — normal equations and topological parent-child execution rules.
- [Build a streaming multi-asset panel pipeline](../tutorials/multi-asset-panel-pipeline.md) — end-to-end tutorial combining `prior_from` with embargoed multi-asset windows.
