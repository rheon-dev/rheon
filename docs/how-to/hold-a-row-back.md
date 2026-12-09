<!-- kind: how-to -->
# Hold a row back

Predict selected rows without learning from them—for instance, when a target is known to be corrupted or when rows come from a venue you want to serve rather than fit on.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The examples read `df` (400 rows on clock `t`) and `ticks.parquet` (the same rows on disk, where `venue` alternates between `"X"` and `"Y"`).
- A spec with `weight=` configured when holding rows back via weight `0` ([Weight rows](weight-rows.md)).

## Choose a way to hold a row back

**A null target skips learning for that target while still predicting the row and advancing the clock.** By contrast, a null in any feature or in the weight produces a [skipped row](../GLOSSARY.md#the-model-bank-and-what-it-reads): the model neither predicts nor learns it, and takes no clock step.

In features, targets, and weights, NaN, ±inf, and magnitudes above `1e100` count as [null](../GLOSSARY.md#the-model-bank-and-what-it-reads), as do nonzero weights below `1e-100` in magnitude ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)). Out-of-range sentinels such as `1e300` never reach a model, whereas in-range sentinels such as `-999` do. Replace in-range sentinels with null via Polars' `when` before the bank ([Check a stream's data quality](check-data-quality.md) detects recurring sentinels). Float clock values (`clock` and `label_clock`) cannot be null, NaN, ±inf, or above `1e100` in magnitude: invalid `clock` values are refused by row ([What the bank refuses](../MODELS.md#what-the-bank-refuses)), and invalid `label_clock` values never arrive.

Compare the three deliberate ways to hold a row back—a null target, weight `0`, and `predict`—alongside a skipped row:

| method | predicts the row | advances the clock | moves the fit | `weight_sum` | best for |
|---|---|---|---|---|---|
| **a null target** | yes | yes | not for that target (except under `target_gaps="pairwise"`) | counts the row; in regressions that target's own weight decays, so long null runs can drop it below `min_weight` | withholding a single target |
| **weight `0`** | yes | no | no | frozen | predicting rows inside a fitting stream without learning them |
| **`predict`** | yes | no | no | frozen | serving from frozen state ([Serve from a saved state](serve-from-a-saved-state.md)) |
| **a skipped row** (null feature or weight) | no | not at the row (the next learned row steps from the last learned row, spanning the skipped row) | no | frozen | passing rows with unusable features or weights |

Pick the mechanism based on whether the row should still advance the clock and count toward `weight_sum`. A weight-`0` row receives the same prediction as `predict`, and the next learned row decays directly from the row before it.

1. **To exclude one target on a row, null that target** with Polars' `with_columns` before the bank.
2. **To predict a row inside a streaming fit without learning or advancing the clock, assign it weight `0`:** create a weight column with `with_columns` and pass its name to `weight=`.
3. **To [serve](../GLOSSARY.md#saving-and-serving) rows from a fitted bank without touching its clock or state, call `bank.predict`** instead of `fit_predict`.

This example holds row 100 of `df` back in all three ways beside a normal run. For each method, it prints whether row 100 was predicted, the clock after row 100, whether the fit moved, and `weight_sum` on row 101. It uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
# Compare normal learning against all three hold-back methods on row 100.
held = rp.spec.ewridge("held", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=300.0,
                       weight="w", max_rows_between_solves=1)   # solve every row so coef changes show immediately
rows = df.with_columns(w=pl.lit(1.0))
row_100 = pl.int_range(pl.len()) == 100
ways = {
    "learned": rows,
    "a null target": rows.with_columns(y=pl.when(row_100).then(None).otherwise(pl.col("y"))),   # 1. null target
    "weight 0": rows.with_columns(w=pl.when(row_100).then(0.0).otherwise(pl.col("w"))),          # 2. zero weight
    "predict": rows,                                                                             # 3. serve via predict()
}
# Capture reference coefficients after rows 0..99 to detect whether row 100 moved the fit.
before = rp.ModelBank([held])
before.fit_predict(rows.head(100))                            # baseline state through row 99
print(f"{'':<14} {'predicted':>9} {'clock':>6} {'fit moved':>9} {'weight_sum':>10}")
# Run each method on rows 0..99, then row 100, then observe weight_sum on row 101.
for way, frame in ways.items():
    bank = rp.ModelBank([held])
    bank.fit_predict(frame.head(100))
    if way == "predict":
        predicted = bank.predict(frame.slice(100, 1))         # predict row 100 without learning
    else:
        predicted = bank.fit_predict(frame.slice(100, 1))
    # Record prediction presence, clock position, coefficient change, and row 101's weight_sum.
    clock = bank.groups()["clock_last"][0]
    moved = bank.coef()["coef"].to_list() != before.coef()["coef"].to_list()
    after = bank.fit_predict(frame.slice(101, 1))["held"].struct.field("weight_sum")[0]
    is_predicted = predicted["held"].struct.field("pred_y")[0] is not None
    print(f"{way:<14} {'yes' if is_predicted else 'no':>9} {clock:>6g} {'yes' if moved else 'no':>9} {after:>10.2f}")
```

```text
               predicted  clock fit moved weight_sum
learned              yes    100       yes      72.89
a null target        yes    100        no      72.89
weight 0             yes     99        no      72.39
predict              yes     99        no      72.39
```

## Check the result

**Verify clock position, fit movement, and the next row's `weight_sum` against the learned baseline.** In [Choose a way to hold a row back](#choose-a-way-to-hold-a-row-back), all three methods predict row 100 without moving the coefficients. A null target advances the clock to 100 and keeps `weight_sum` at `72.89`, whereas weight `0` and `predict` leave the clock at 99 and `weight_sum` at `72.39` when row 101 arrives.

## Keep a model from learning rows in a query

**Assign weight `0` with `with_columns` rather than filtering rows before the bank.** Filtering before the bank drops those rows from output and forces Polars to decode extra Parquet blocks ahead. Assigning weight `0` keeps predictions on every row while letting learned rows decay smoothly across the zero-weight rows.

1. **Create a weight column equal to `1.0` on rows to learn and `0.0` on the rest** via `pl.when(...).then(1.0).otherwise(0.0)` inside `with_columns`.
2. **Pass that column to `weight=`**, such as `weight="w"`.
3. **Run the query** and check the count of predictions against `weight_sum`.

This example fits only on venue `"X"` (200 of 400 rows) while predicting both venues on `ticks.parquet` from [Example data](../EXAMPLE-DATA.md). Because `half_life=float("inf")` disables decay, `weight_sum` counts learned rows directly:

```python
learn_from_x = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                               clock="t", half_life=float("inf"), gap_cap=300.0, weight="w")   # 2. attach weight column
fitted = (
    pl.scan_parquet("ticks.parquet")
    .with_columns(pl.when(pl.col("venue") == "X").then(1.0).otherwise(0.0).alias("w"))  # 1. learn from venue X only
    .rheon.fit_predict([learn_from_x])
    .collect()                                                                           # 3. execute query
)
# Verify that both venues receive predictions while only venue X's 200 rows are learned.
predicted = fitted["ridge"].struct.field("pred_y").is_not_null().sum()
print(f"rows predicted: {predicted} of {fitted.height}; weight_sum on the last row: {fitted['ridge'].struct.field('weight_sum')[-1]:.0f}")
```

```text
rows predicted: 395 of 400; weight_sum on the last row: 200
```

## Know what a null skips

**A null in any feature or in the weight skips the entire row:** every output field is null, nothing is learned, and the clock does not advance. The next non-skipped row measures its clock step from the last row the model learned.

**A null in one target skips learning only for that target on most multi-target models.** The row still writes that target's `pred` and leaves its `resid` null. Exact behavior depends on the model:

- **`rls`:** all targets share one matrix factor, so a null in any target skips learning for all targets on that row.
- **`glm`:** each target tracks its own feature moments and refits independently, so a null in one target moves nothing in that target.
- **`ewridge` and `lasso`:** under the default `target_gaps="own_rows"`, a missing target branches its own copy of the running sums so its coefficients stay unchanged across null rows. Under `"pairwise"`, all targets share one feature matrix, so a null target's coefficients can drift with feature noise ([Fit targets that go missing on different rows](fit-targets-that-go-missing-on-different-rows.md)).
