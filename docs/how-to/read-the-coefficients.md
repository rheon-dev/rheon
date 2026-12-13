<!-- kind: how-to -->
# Read the coefficients

Extract regression coefficients from a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) at the end of a run, row by row as a fit evolves, from saved Parquet files, or as a dense NumPy matrix. You can control which rows emit `coef` with a clock or row cadence.

A model bank exposes coefficients in two places, both reflecting the fit *after* learning the current row:

| from | represents the fit after | how to read it |
|---|---|---|
| a live bank or [state file](../GLOSSARY.md#saving-and-serving) (no data needed) | the last row each [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) learned | `bank.coef()` |
| stream output columns | each individual row | the `coef` field, unpacked into columns with `.rheon.unnest` |

By contrast, each row's `pred_<target>` always comes from the fit *before* learning that row ([Predictions made before learning](../explanation/out-of-sample.md)).

## Prerequisites

You need rheon with Polars and NumPy, plus a spec for a model that emits coefficients:

- rheon, Polars, and NumPy installed, and [Example data](../EXAMPLE-DATA.md) built. The examples read `lf` (a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `ticks.parquet`) and `df` (the same 400 rows in memory). Both cycle across four stocks (`b0` to `b3` in `stock_id`) with target `y` equal to `1 + 2·x0 − x1` plus noise.
- A spec whose model produces coefficients, such as `ewridge` ([OUTPUTS.md](../OUTPUTS.md) lists every model's `coef` field).

## Read the coefficients four ways

Pick the method that fits your workflow stage: inspecting a bank directly, unpacking live query output, unpacking a saved output file, or converting to a NumPy array.

1. **From a bank, call `bank.coef()`.** It returns one row per coefficient. Pivot on `term` to get one row per group and one column per term.
2. **From live output, chain `.rheon.unnest(specs)` after `fit_predict`.** That expands the `coef` list into scalar columns such as `coef_y_x0`. Set `coef_every=0` on the spec to emit `coef` on every non-skipped row.
3. **From a saved Parquet output, call `.rheon.unnest` on `pl.scan_parquet(...)`.** Pass the spec list, a bank, or the path to the saved state file.
4. **As a NumPy matrix, filter out null `coef` rows and cast to a fixed-width array** with `.list.to_array(k)`, where `k` is the height of `rheon.spec.coef_index(spec)`.

This example runs all four methods on `lf` and verifies that each recovers the planted coefficients (using `lf` from [Example data](../EXAMPLE-DATA.md)):

```python
# Configure a per-stock ridge that emits coefficients on every non-skipped row.
ols = rp.spec.ewridge("ols", targets=["y"], features=["x0", "x1"], clock="t",
                      half_life=600.0, gap_cap=300.0, group="stock_id",
                      coef_every=0)         # emit coef on every non-skipped row

# 1. Read final coefficients directly from the bank (live or reloaded from state).
bank = rp.ModelBank([ols])
bank.fit(lf)
betas = bank.coef()                  # one row per coefficient: spec, group, instance, weight_sum, ..., term, coef
wide = betas.pivot("term", index=["group", "instance"], values="coef")   # one row per (group, instance)
print(wide.select("group", pl.col("intercept", "x0", "x1").round(2)).rows())

# 2. Unpack per-row coefficients into regular columns as the fit evolves.
path = (
    lf.rheon.fit_predict([ols])
    .rheon.unnest([ols])            # expand pred_y, resid_y, weight_sum, coef_y_intercept, coef_y_x0, coef_y_x1, ...
    .select("t", "stock_id", "^coef_.*$")
    .collect()
)
for t, x0 in path.filter(pl.col("t").is_in([0.0, 8.0, 12.0, 40.0, 200.0, 396.0])).select("t", "coef_y_x0").iter_rows():
    print(f"b0 at t {t:>3.0f}: coef on x0 {'null' if x0 is None else f'{x0:.2f}'}")

# 3. Unpack a saved Parquet output using only the saved state file for column metadata.
lf.rheon.fit_predict([ols], save_state="ols.state").sink_parquet("fitted.parquet")
saved = pl.scan_parquet("fitted.parquet").rheon.unnest("ols.state").collect()
print(saved.select(path.columns).equals(path))

# 4. Extract non-null coefficient vectors as a dense 2D NumPy array.
k = rp.spec.coef_index(ols).height   # 3 terms: intercept, x0, x1
matrix = (
    pl.read_parquet("fitted.parquet")
    .select(pl.col("ols").struct.field("coef"))
    .filter(pl.col("coef").is_not_null())
    .select(pl.col("coef").list.to_array(k))
    .to_series()
    .to_numpy()
)
print(matrix.shape)
```

```text
[('b0', 1.0, 2.02, -1.01), ('b1', 1.01, 2.03, -1.06), ('b2', 0.93, 1.94, -0.99), ('b3', 1.03, 1.99, -0.97)]
b0 at t   0: coef on x0 null
b0 at t   8: coef on x0 null
b0 at t  12: coef on x0 2.13
b0 at t  40: coef on x0 2.24
b0 at t 200: coef on x0 2.06
b0 at t 396: coef on x0 2.02
True
(388, 3)
```

Stock `b0` appears every fourth row starting at `t = 0`. A three-parameter fit first solves once the rows' effective number (Kish's size) reaches three. Under the decay three rows count a hair under three, so the model does not solve on each stock's first three rows (12 rows out of 400). On its fourth row (`t = 12`), `b0`'s slope on `x0` starts at 2.13, reads 2.24 by the eleventh row, and finishes at 2.02, matching `bank.coef()`.

## Choose which rows carry `coef`

**Setting `coef_every=0` emits `coef` on every non-skipped row** as a float list with one entry per term. Without a schedule, the bank emits `coef` only on each group's last non-[skipped](../GLOSSARY.md#the-model-bank-and-what-it-reads) row per chunk (and on no row if all of that group's rows in the chunk were skipped).

1. **Set `coef_every` to a clock interval** (such as `"5m"` on a temporal clock) to emit `coef` whenever the clock advances by that span since the group's last emission, matching how `solve_every` schedules solves.
2. **Or set `max_rows_between_coefs` to a row count** to emit `coef` after that many rows. When both are set, whichever threshold is reached first triggers emission.

Because both schedules depend only on the clock and rows, which rows carry `coef` stays independent of chunk size ([Chunk invariance and streaming](../explanation/chunk-invariance-and-streaming.md)).

**`coef` is stored as a list so null rows take almost no space.** Without a schedule, `coef` is null on most rows, which is why step 4 drops nulls before converting to a fixed-width array.

**Pass `separator="."` to `.rheon.unnest` to prefix columns with their spec name** (such as `ols.coef_y_x0`), matching Polars' own `unnest(separator=)`. That lets multiple specs targeting the same column unnest side by side without name collisions.

## Read the blocks of a grid

**Multiple targets or a [grid](../GLOSSARY.md#grids) pack one coefficient block per target and grid point (`ridge`, `feature_sets`, or `penalties`) into `coef`.** Each `half_life` value in a grid gets its own `coef` field (such as `coef@h500`).

1. **Unpack every block into named columns with `.rheon.unnest([spec])`.** Column names follow the same grid grammar as `pred` fields ([Find an output field by what it holds](find-an-output-field.md)).
2. **Or inspect them via `bank.coef()`,** where `target`, `ridge`, `feature_set`, and `penalty` columns identify each block. Pivot on `term` for one row per block.

Here a 2 × 2 `half_life` × `ridge` grid shows the 0.5 ridge shrinking both slopes by over a third (using `df` from [Example data](../EXAMPLE-DATA.md)):

```python
# Fit a 2x2 grid over half_life and ridge on df.
grid = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], clock="t",
                       gap_cap=300.0, half_life=[100.0, 500.0], ridge=[1e-6, 0.5])
grid_bank = rp.ModelBank([grid])
out = grid_bank.fit_predict(df)                             # adds output column "m" to df

# 1. Unpack grid blocks into regular columns matching the prediction field grammar.
cols = out.rheon.unnest([grid])                             # expands coef@h100 and coef@h500 into scalar columns
print(cols.select("pred_y__r0.5@h500", "coef_y_x0__r0.5@h500").columns)

# 2. Read the same blocks directly from the bank and pivot to one row per grid point.
betas = grid_bank.coef()                                    # includes target, ridge, feature_set, and penalty columns
blocks_wide = betas.pivot("term", index=["instance", "ridge"], values="coef")
for instance, ridge, b0, b1, b2 in blocks_wide.sort("instance", "ridge").iter_rows():
    print(f"{instance} ridge {ridge}: intercept {b0:.2f}, x0 {b1:.2f}, x1 {b2:.2f}")
```

```text
['pred_y__r0.5@h500', 'coef_y_x0__r0.5@h500']
@h100 ridge 1e-06: intercept 0.99, x0 1.97, x1 -1.00
@h100 ridge 0.5: intercept 0.97, x0 1.25, x1 -0.60
@h500 ridge 1e-06: intercept 0.99, x0 1.99, x1 -1.00
@h500 ridge 0.5: intercept 0.97, x0 1.30, x1 -0.63
```

## Key parameters

Control when per-row coefficient lists are emitted and how unpacked columns are named with these core parameters:

| parameter | default | effect |
|---|---|---|
| `coef_every` (on spec) | `None` | Clock span between `coef` emissions (`0` emits on every non-skipped row; unset emits once per group per chunk). |
| `max_rows_between_coefs` (on spec) | `None` | Row cap between `coef` emissions; triggers alongside `coef_every` when both are set. |
| `separator` (on `.rheon.unnest`) | `None` | Prefixes unpacked columns with `<spec><separator>` so multiple specs sharing targets do not collide. |
| `spec` / `group` (on `bank.coef()`) | `None` | Filters the bank's final coefficient table to a single spec or group key. |

## Check that it worked

**Each group's final row in the unpacked output matches `bank.coef()`** (such as 2.02 for `b0`'s slope on `x0`). Step 3 prints `True`, confirming that unpacking a saved Parquet file via its state file reproduces the live unpacked columns identically.

| what you see | what it means | what to do |
|---|---|---|
| `coef` is null on most output rows | no cadence was set, so `coef` appears only on each group's last non-skipped row per chunk | set `coef_every=0` for every row, or set a clock or row cadence |
| different rows carry `coef` when `chunk_size` changes | unscheduled `coef` follows chunk boundaries | set `coef_every` or `max_rows_between_coefs` for chunk-invariant emission |
| duplicate column error in `.rheon.unnest(specs)` | two specs share target or diagnostic column names | pass `separator="."` to `.rheon.unnest(specs, separator=".")` |
| opening rows have null `coef` even with `coef_every=0` | the model has not yet seen enough rows to solve its parameters | evaluate coefficients once warm-up completes |

When you only need one specific field name or list index without unpacking every coefficient column, use `rp.spec.output_index` and `rp.spec.coef_fields` in [Find an output field by what it holds](find-an-output-field.md). To inspect coefficient standard errors and t-statistics alongside slopes, see [Check a coefficient's standard error](check-standard-errors.md).

## Next steps

Extend this workflow with related guides and references:

- [Find an output field by what it holds](find-an-output-field.md) — look up exact grid field names and list positions programmatically.
- [Check a coefficient's standard error](check-standard-errors.md) — enable plain, HC, and HAC standard errors on regression coefficients.
- [Set the chunk size](set-the-chunk-size.md) — understand how chunking interacts with unscheduled `coef` and `support_coef` rows.
- [OUTPUTS.md](../OUTPUTS.md) — full list of models emitting `coef` and their term order.
