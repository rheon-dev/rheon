<!-- kind: how-to -->
# Fit targets that go missing on different rows

Fit multiple targets on shared features when each target is null on different rows—keeping every target learning from all rows where it is present. Use one `rls` spec per target, or a single `ewridge` (or `lasso` or `glm`) spec whose per-target handling fits each target from its own rows.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the examples (which generate their own synthetic data and save it to Parquet).
- Multiple targets that are [null](../GLOSSARY.md#the-model-bank-and-what-it-reads) on different rows. A null target still receives a prediction and advances the clock without moving that target's fit.
- Familiarity with [`rheon.spec.rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls) and [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge).

## Give each target its own `rls` spec

`rls` (recursive least squares) folds each row into a shared matrix factor so its ridge fit stays exact on every row.

**Because all targets in one `rls` spec share a single factor, a row with any null target is predicted for every target and learned for none.** Split targets with different missingness patterns into separate `rls` specs. Keep targets together in one `rls` spec only when they are always null on the exact same rows.

1. **Check whether targets share the same missingness pattern** using Polars (treating NaN as null, just like the bank): `pl.scan_parquet(...).select((pl.col("a").fill_nan(None).is_null() != pl.col("b").fill_nan(None).is_null()).sum()).collect()`. If the count is 0, one `rls` spec covers both.
2. **Otherwise, build one `rls` spec per target**, passing a single column in `targets=` and the shared `features`.
3. **Pass all specs to one model bank.** The bank reads the stream in a single pass across all specs.

## Fit them all in one `ewridge` spec

`ewridge` (exponentially weighted ridge regression) solves coefficients from running sums on a schedule. Even when a target is null, the model predicts it and counts the row in [`weight_sum`](../GLOSSARY.md#warm-up-and-readiness). The `target_gaps` parameter controls which feature rows back each target's fit, and `lasso` takes the same two options. By contrast, `glm` always tracks per-target feature moments independently, so a null in one target moves nothing in that target.

| `target_gaps` | feature covariance computed over | behavior and memory |
|---|---|---|
| `"own_rows"` (default) | each target's own non-null rows, matching an isolated fit on those rows; targets present on identical rows share one matrix until one goes missing and branches its own copy | keeps one `k × k` matrix per distinct missingness pattern (and one for a single target) |
| `"pairwise"` | every row, matching pandas' `DataFrame.cov` pairwise-complete covariance: one shared matrix regardless of missingness patterns | unbiased only when missingness is independent of the features; otherwise each slope scales by the ratio of feature variance on the target's rows to overall feature variance |

1. **List all targets in one `ewridge` spec.**
2. **Keep the default `target_gaps="own_rows"` when missingness depends on the features**, such as a target populated only on trade rows interleaved with quote rows. Each target fits strictly on its own non-null rows.
3. **Set `target_gaps="pairwise"` only when missingness is independent of the features** and you want a single shared matrix despite many distinct gap patterns.

This example builds two targets on one feature `x`. At row 3,000, target `b` becomes null for the rest of the stream while target `a`'s true slope on `x` steps from 2 to 3. It compares `a`'s final slope across a combined `rls` spec, a dedicated `rls` spec, and `ewridge` under both `target_gaps` modes:

<details>
<summary>Generate synthetic input data (<code>two_targets.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate two targets on x: at row 3,000, a's slope jumps from 2 to 3 and b becomes missing.
rng = np.random.default_rng(3)
n = 6_000
x, e1, e2 = rng.standard_normal((3, n))
second_half = np.arange(n) >= 3_000
a = 1.0 + np.where(second_half, 3.0, 2.0) * x + 0.3 * e1
b = np.where(second_half, np.nan, -1.0 + 0.5 * x + 0.3 * e2)        # NaN counts as null in targets
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "a": a, "b": b}).write_parquet("two_targets.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Compare shared rls, per-target rls, and ewridge under own_rows vs. pairwise.
common = dict(features=["x"], clock="t", gap_cap=10.0, half_life=500.0)
specs = [
    rp.spec.rls("rls_both", targets=["a", "b"], **common),
    rp.spec.rls("rls_a", targets=["a"], **common),
    rp.spec.rls("rls_b", targets=["b"], **common),
    rp.spec.ewridge("ridge_own_rows", targets=["a", "b"], **common),                          # default target_gaps="own_rows"
    rp.spec.ewridge("ridge_pairwise", targets=["a", "b"], target_gaps="pairwise", **common),
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("two_targets.parquet"))

# Print target a's estimated slope on x at the end of the stream (true slope is 3).
slopes = bank.coef().filter(target="a", term="x")
for spec, slope in slopes.select("spec", "coef").iter_rows():
    print(f"{spec:>14}: a's slope {slope:.3f} (planted 3)")
```

```text
      rls_both: a's slope 2.000 (planted 3)
         rls_a: a's slope 2.978 (planted 3)
ridge_own_rows: a's slope 2.979 (planted 3)
ridge_pairwise: a's slope 2.979 (planted 3)
```

`rls_both` stops learning at row 3,000 because `b` is null on every remaining row, leaving `a`'s slope frozen at `2.000`. Both `rls_a` and the two `ewridge` specs track `a` up to `2.978`–`2.979` (slightly under 3 because ~2% weight from before row 3,000 remains at a 500-row half-life). Because `a` itself has no gaps, `"own_rows"` and `"pairwise"` compute identical fits for `a`.

## Read the weight each target's floor reads

`min_weight` is enforced per target against that target's own accumulated weight, so a sparse target stays withheld longer than a dense one. Because the overall `weight_sum` counts every row, a row can show `weight_sum` well above `min_weight` alongside `withheld_reason = "below_min_weight"`. Enable `emit_target_weight=True` to inspect each target's individual weight.

1. **Set `emit_target_weight=True` on the spec.** Each target `<t>` gets a `weight_sum_<t>` field alongside `weight_sum`, holding that target's weight before learning the current row and before that row's decay.
2. **Inspect `weight_sum_<t>` wherever `pred_<t>` is null.** A falling `weight_sum_<t>` beside a steady `weight_sum` shows that target `<t>` has stopped arriving.

This example fits both targets in one `ewridge` spec with `min_weight=200` and inspects each target's weight before and after `b` drops out at row 3,000:

```python
# 1. Fit both targets with min_weight=200 and per-target weight fields enabled.
gated = rp.spec.ewridge("gated", targets=["a", "b"], min_weight=200.0, emit_target_weight=True, **common)
out = pl.scan_parquet("two_targets.parquet").rheon.fit_predict([gated]).collect()

# 2. Sample rows before and after target b goes missing at row 3,000.
rows = out.select("t", pl.col("gated").struct.unnest()).filter(pl.col("t").is_in([2_999.0, 3_500.0, 4_000.0, 5_999.0]))
fields = ["weight_sum", "weight_sum_a", "weight_sum_b", "pred_b", "withheld_reason"]
print(f"{'row':<5} " + " ".join(f"{f:>16}" for f in fields))
for t, *values in rows.select("t", *fields).iter_rows():
    shown = [f"{v:>16.1f}" if isinstance(v, float) else f"{v!s:>16}" for v in values]
    print(f"{t:<5.0f} " + " ".join(shown))
```

```text
row         weight_sum     weight_sum_a     weight_sum_b           pred_b  withheld_reason
2999             710.6            710.6            710.6             -0.6             None
3500             716.2            716.2            355.3             -0.9             None
4000             719.0            719.0            177.6             None below_min_weight
5999             721.7            721.7             11.1             None below_min_weight
```

After row 3,000, `weight_sum_b` halves every 500 rows because `b` receives no non-null values to learn. Once `weight_sum_b` drops below 200 just before row 4,000, `pred_b` is withheld and the bank issues a readiness warning after a half-life below the floor. Meanwhile, `weight_sum` and `weight_sum_a` remain near 720. Because `withheld_reason` is one row-level field, it reports `below_min_weight` whenever any target is withheld.

## Key parameters

Control per-target missingness handling, readiness diagnostics, and coefficient visibility across multi-target specs with these parameters:

| parameter | default | effect |
|---|---|---|
| `target_gaps` (`ewridge`, `lasso`) | `"own_rows"` | `"own_rows"` branches one feature Gram per distinct missingness pattern; `"pairwise"` shares one matrix across all rows (unbiased only when missingness is independent of features). |
| `emit_target_weight` | `False` | Emit per-target `weight_sum_<t>` alongside overall `weight_sum` so sparse targets dropping below `min_weight` are visible. |
| `min_weight` | model default | Enforced per target against `weight_sum_<t>`; a target that stops arriving decays below `min_weight` and withholds `pred_<t>`. |
| `coef_every` | `None` (chunk ends) | Set `0` to write `coef` on every row and confirm sibling targets keep moving when another target is null. |

## Check the result

**Inspect per-target slopes with `bank.coef()`**, filtering by the `target` column to verify each target matches its expected relationship, and spot-check per-row coefficient movement with `coef_every=0`.

| what you see | what it means | what to do |
|---|---|---|
| one target's slopes freeze when a sibling target goes null | both targets share one `rls` spec (whose shared factor skips any row with a null target) | split targets into separate `rls` specs, or switch to `ewridge`, `lasso`, or `glm` |
| `withheld_reason = "below_min_weight"` while `weight_sum` stays high | one target's own `weight_sum_<t>` decayed below `min_weight` while other targets kept arriving | enable `emit_target_weight=True` and inspect `weight_sum_<t>` per target |
| `target_gaps="pairwise"` slopes drift away from isolated per-target fits | target missingness correlates with feature values, biasing the shared feature variance | switch back to default `target_gaps="own_rows"` |
| memory climbs across many targets under `target_gaps="own_rows"` | each distinct missingness pattern keeps its own `k × k` Gram | check `bank.total_bytes()`, group targets that share gaps, or use `"pairwise"` only if missingness is independent of features |

When a target arrives late in time rather than going missing permanently, delay learning with `embargo` or `label_clock` in [Learn targets known late](learn-targets-known-late.md). To hold specific rows out of learning without altering target nulls, assign weight `0` in [Hold a row back](hold-a-row-back.md).

## Next steps

Extend this workflow with these related guides and references:

- [Hold a row back](hold-a-row-back.md) — compare null targets, weight `0`, skipped rows, and `bank.predict`.
- [Learn targets known late](learn-targets-known-late.md) — pair `embargo` and `label_clock` with targets that become known after prediction time.
- [Decide when a model is ready](decide-when-a-model-is-ready.md) — read `withheld_reason` and resolve readiness warnings when sparse targets decay below `min_weight`.
- [`ewridge` reference](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) and [`rls` reference](../models/regression.md#rls--recursive-least-squares) — multi-target update equations and Gram branching rules.
