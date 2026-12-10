<!-- kind: how-to -->
# Read Grams from saved files

Persist per-block [Grams](../GLOSSARY.md#fitting-a-model) to Parquet and a state file during a single pass (`group_close="monotone"` and `closed_groups=`), reload them with `rheon.gram.from_row` or NumPy alone, and shrink exported Grams by 2× to 4× with `dtype="float32"` and `layout="packed"`.

## Prerequisites

Prepare the following before writing, reloading, or compacting Grams:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipe builds its own 40-week dataset.
- A timestamp column to derive an integer, text, or categorical block key for `group_close="monotone"` on the [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) (the recipe casts each week's Monday date to an integer day number).
- An `ewridge`, `lasso`, or `ew_cov` spec accumulating weekly Grams ([Keep weekly Grams of hundreds of features](fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features)).
- Familiarity with [Wide fits from Grams](../GRAM.md) and [A compact Gram](../GRAM.md#a-compact-gram) for how float32 rounding and packed triangles behave in downstream solves.

## Write each finished week's Gram to a file

Setting `group_close="monotone"` closes each completed week as soon as the next week starts, and `closed_groups=` writes every closed week's Gram to Parquet when `fit` completes. While `fit` runs, closed weeks wait in process memory. To keep only one chunk's closed weeks in RAM at a time, iterate `bank.fit_predict_batches(lf)` and write `bank.closed_groups()` to a per-chunk file (such as `"blocks-*.parquet"`), then reload all files together with `pl.read_parquet("blocks-*.parquet")`.

1. **Build an integer week key in the query** via `pl.col("ts").dt.truncate("1w").dt.date().cast(pl.Int32)`. Every [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) using `group_close="monotone"` must be integer, text, or categorical.
2. **Set `group="week"` and `group_close="monotone"`** on the spec.
3. **Run `bank.fit(lf, closed_groups="blocks.parquet")`** to write one Parquet row per closed week when the pass finishes.
4. **Save the bank state with `bank.save`** to preserve the final open week, which remains open because no subsequent week arrives ([Close groups and read each one's row](close-groups.md)).

This standalone script builds 40 weeks of 200 features (six active), streams them once, and writes both `blocks.parquet` and `blocks.state`:

<details>
<summary>Generate synthetic input data (<code>weeks.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# Generate 40 weeks (1 row every 20m) of 200 correlated features in 40 families of 5 (r = 0.5).
# Six features drive y; x25's true slope varies randomly each week around 0.15.
rng = np.random.default_rng(7)
n_weeks, per_week, k = 40, 504, 200
n = n_weeks * per_week
x = 0.7 * (rng.standard_normal((n, k)) + np.repeat(rng.standard_normal((n, k // 5)), 5, axis=1))
b25 = 0.15 + 0.3 * rng.standard_normal(n_weeks)
y = x[:, [0, 5, 10, 15, 20]] @ [0.5, 0.4, 0.3, 0.2, 0.1] + b25.repeat(per_week) * x[:, 25]
y += rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]

# Stamp rows from Monday onward and write Parquet.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, **dict(zip(features, x.T)), "y": y}).write_parquet("weeks.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1. Derive an orderable Int32 week key (Monday's days since 1970).
features = [f"x{j}" for j in range(200)]
lf = pl.scan_parquet("weeks.parquet").with_columns(
    week=pl.col("ts").dt.truncate("1w").dt.date().cast(pl.Int32)
)

# 2 to 4. Stream once, closing finished weeks to blocks.parquet and saving the final open week to blocks.state.
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week", group_close="monotone",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
bank = rp.ModelBank([spec])
bank.fit(lf, closed_groups="blocks.parquet")  # writes one row per closed week when the pass finishes
bank.save("blocks.state")  # preserves the final open week that never closed
```

## Read the Grams back without running a model

A separate process can reload all 40 weeks from `blocks.parquet` and `blocks.state` without scanning raw rows or running a model.

1. **Read `blocks.parquet` with `pl.read_parquet` and convert each row via `rheon.gram.from_row`.** Each returned dictionary matches `bank.gram()` to the bit (including accurately scaled `target_n_kish`).
2. **Load `blocks.state` with `rp.ModelBank.load` and call `.gram(name)`** to recover the final open week.
3. **Pool all weeks with `rheon.gram.merge` and fit with `rheon.gram.solve`** ([Pool blocks, and score a fit on blocks held out](fit-weekly-grams-in-one-pass.md#pool-blocks-and-score-a-fit-on-blocks-held-out)).

Continuing from the previous block, reload all 39 closed weeks plus the open week and fit all 40 together:

```python
# 1. Reconstruct one Gram dict per closed week from blocks.parquet.
closed = pl.read_parquet("blocks.parquet")
blocks = [rp.gram.from_row(row) for row in closed.iter_rows(named=True)]

# 2. Append the final open week from the saved bank state.
blocks += rp.ModelBank.load("blocks.state").gram("blocks")
print(f"{closed.height} weeks from blocks.parquet and {len(blocks) - closed.height} from blocks.state")

# 3. Pool all 40 weeks and solve least squares to check recovered slopes.
coef = rp.gram.solve(rp.gram.merge(blocks))
print("x0, x5 and x10, planted 0.5, 0.4, 0.3, found " + ", ".join(f"{coef[i]:.3f}" for i in (1, 6, 11)))
```

```text
39 weeks from blocks.parquet and 1 from blocks.state
x0, x5 and x10, planted 0.5, 0.4, 0.3, found 0.489, 0.389, 0.297
```

Together, the 39 Parquet rows and 1 state week reproduce the exact coefficients from [Keep weekly Grams of hundreds of features](fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features).

## Read a closed row with numpy alone

Programs with NumPy but without rheon can unpack any closed-group Parquet row directly. For non-Python tools that cannot read Parquet list columns, export full state as JSON via `bank.write_json(path)` instead ([Read a state without this library](read-a-state-without-this-library.md)).

Each closed-group row lays out its Gram arrays flat:

| field | what it holds | layout |
|---|---|---|
| `columns` | `"intercept"` followed by feature names | flat list |
| `comoments` | centered co-moment matrix | upper triangle, row by row |
| `cross_moments` | target cross-moments (entry 0 is target mean) | flat list, one target's row after another |
| `cross_centered` | centered target cross-moments | flat list, one target's row after another |
| `means_by_target` | column means centering each target's cross-moments | flat list, one target's row after another |

With one target, each of the last three lists holds that single target's row directly.

1. **Unpack `comoments` into the upper triangle** with `numpy.triu_indices` and mirror it into the lower triangle.
2. **Solve the centered system for slopes:** the feature co-moment submatrix against `cross_centered` past index 0.
3. **Recover the intercept** as the target mean minus `means_by_target` (past index 0) dotted with the slopes.

Continuing from the previous block, solve week 0 with NumPy alone and verify agreement with `rheon.gram.solve`:

```python
# 1. Unpack the upper triangle of comoments and mirror it across the diagonal.
row = closed.row(0, named=True)
m = len(row["columns"])  # intercept plus 200 features
cov = np.zeros((m, m))
cov[np.triu_indices(m)] = row["comoments"]  # row-major upper triangle
cov += np.triu(cov, 1).T

# 2 and 3. Solve centered slopes and recover the intercept, then compare against rheon.gram.solve.
slopes = np.linalg.solve(cov[1:, 1:], np.asarray(row["cross_centered"])[1:])
intercept = row["cross_moments"][0] - np.asarray(row["means_by_target"])[1:] @ slopes
same = np.allclose(np.r_[intercept, slopes], rp.gram.solve(blocks[0]), rtol=0, atol=1e-10)
print(f"numpy alone and rp.gram agree on the first week within 1e-10: {same}")
```

```text
numpy alone and rp.gram agree on the first week within 1e-10: True
```

## Choose a compact form

Cut exported Gram memory and storage by 2× to 4× by passing `dtype="float32"`, `layout="packed"`, or both to `bank.gram()`. Only `comoments` — and `lag_comoments` on `ew_cov` with `lags` — scale as `k²`, reaching 800 MB per float64 block at 10,000 columns. Both options affect only exported arrays: internal bank state stays float64, and `rheon.gram` promotes every compact form to float64 before merging or solving. Because `lag_comoments` is asymmetric, it is never packed and shrinks by half under float32 alone.

| `bank.gram(...)` | precision and range trade-off | what stays exact |
|---|---|---|
| `dtype="float32"` | rounds each co-moment within relative `2⁻²⁴` (`~6e-8`); refuses with `ValueError` naming the column if any entry exceeds float32 max (`~3.4e38`) or falls nonzero below float32 min normal (`~1.2e-38`) | `means` and all target moments stay float64 |
| `layout="packed"` | none — symmetry makes the lower triangle an exact mirror of the upper triangle, bit for bit | every co-moment entry, bit for bit |

1. **Pool and solve in float64** with `rheon.gram.merge` and `rheon.gram.solve` to establish a reference fit.
2. **Compute the feature correlation condition number `κ`** via `np.linalg.cond(rheon.gram.correlation(g)[1:, 1:])` (skipping row and column 0, where the constant intercept is `nan`).
3. **Enable `dtype="float32"` if `κ × 6e-8` sits well below your precision budget.** That product bounds worst-case relative coefficient shift.
4. **Enable `layout="packed"` in either dtype** to halve matrix bytes with zero precision loss.
5. **Pass compact Grams directly into `rheon.gram`** just like full float64 Grams.

Reusing `weeks.parquet` above, accumulate all 40 open weekly Grams, compare all four `(dtype, layout)` formats against the float64 reference, and check how float32 refuses an out-of-range variance:

```python
# Accumulate all 40 weeks in memory to compare export formats across bank.gram().
compact_lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
compact_spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
compact_bank = rp.ModelBank([compact_spec])
compact_bank.fit(compact_lf)
open_blocks = compact_bank.gram("blocks")

# 1 and 2. Fit the float64 reference and compute kappa on the feature correlation matrix.
pooled = rp.gram.merge(open_blocks)
reference = rp.gram.solve(pooled)
r = rp.gram.correlation(pooled)  # row/col 0 is the constant intercept (nan)
kappa = np.linalg.cond(r[1:, 1:])
print(f"condition number {kappa:.1f}; float32's rounding times it, {kappa * 2**-24:.1e}")

# 3 to 5. Measure byte size and relative coefficient shift across all four compact formats.
for dtype in ("float64", "float32"):
    for layout in ("full", "packed"):
        parts = compact_bank.gram("blocks", dtype=dtype, layout=layout)
        coef = rp.gram.solve(rp.gram.merge(parts))  # promoted to float64 during merge and solve
        moved = np.abs(coef - reference).max() / np.abs(reference).max()
        size = parts[0]["comoments"].nbytes
        print(f"{dtype} {layout:>6}: {size:>7,} bytes a week; the fit moved by {moved:.0e} of its largest coefficient")

# Verify float32 refusal when a column's variance exceeds float32 range (~3.4e38).
pl.DataFrame({"a": 1e20 * rng.standard_normal(1_000), "y": rng.standard_normal(1_000)}).write_parquet("huge.parquet")
huge = rp.spec.ewridge(
    "huge", targets=["y"], features=["a"], half_life=float("inf"), solve_every=float("inf")
)
huge_bank = rp.ModelBank([huge])
huge_bank.fit(pl.scan_parquet("huge.parquet"))
try:
    huge_bank.gram("huge", dtype="float32")
except ValueError as e:
    print(e)
```

```text
condition number 7.8; float32's rounding times it, 4.7e-07
float64   full: 323,208 bytes a week; the fit moved by 0e+00 of its largest coefficient
float64 packed: 162,408 bytes a week; the fit moved by 0e+00 of its largest coefficient
float32   full: 161,604 bytes a week; the fit moved by 7e-09 of its largest coefficient
float32 packed:  81,204 bytes a week; the fit moved by 7e-09 of its largest coefficient
ModelBank.gram(dtype="float32"): the co-moment of "a" with itself is 1.03e40, larger in size than float32's largest number, 3.40e38, where it reads inf. Change the scale of "a" before the bank learns the rows, or leave dtype at its default, "float64".
```

Packed float64 reproduces full float64 bit for bit. Float32 shifts the fit by only `7e-9` of the largest coefficient — well below the `4.7e-7` bound for `κ = 7.8` — while `float32` + `packed` quarters storage to `81,204` bytes per week. For the `1e20`-scale feature, `gram()` refuses to overflow variance `1.03e40` to `inf` and names the offending column.

## Key parameters

These options control flushing closed Grams to disk, reloading them, and choosing compact export layouts:

| parameter | default | effect |
|---|---|---|
| `group_close` | `None` | `"monotone"` closes completed integer, text, or categorical blocks as soon as the next block starts |
| `closed_groups` (`bank.fit`) | `None` | Parquet path receiving one flat row per closed block when `fit` finishes |
| `bank.save` / `rp.ModelBank.load` | required path | persists and reloads the final open block that never closed |
| `dtype` (`bank.gram`) | `"float64"` | `"float32"` halves co-moment bytes with `~6e-8` relative rounding |
| `layout` (`bank.gram`) | `"full"` | `"packed"` stores only the upper triangle, halving symmetric co-moment bytes with zero precision loss |

## Check the result

Confirm that closed Parquet rows plus open state blocks equal your stream's total blocks (39 plus 1 equals 40 here), a standalone NumPy solve matches `rheon.gram.solve` within `1e-10`, and compact float32 solves stay within `κ × 6e-8` relative shift:

| what you see | what it means | what to do |
|---|---|---|
| `WrongTypeError` stating `group_close` needs an orderable group column | the week key is a datetime rather than an integer, text, or categorical column | cast the truncated week date to integer days with `.dt.date().cast(pl.Int32)` |
| one block missing from `blocks.parquet` | the final week never closed because no subsequent week arrived | reload the open week from the saved state with `rp.ModelBank.load(path).gram(name)` |
| NumPy solve disagrees with `rheon.gram.solve` | upper triangle unpacked in column order or not mirrored | index with row-major `numpy.triu_indices(m)` and add `np.triu(cov, 1).T` |
| wrong target solved on multi-target Grams | each flat list concatenates every target's `m = len(columns)` entries | slice chunks of length `m` for each target in turn |
| `ValueError` from `gram(dtype="float32")` naming a column | that column's co-moment overflows float32 max or underflows below float32 min normal | rescale the feature before fitting, or keep `dtype="float64"` |
| float32 shifts coefficients more than you can accept | high condition number `κ` amplifies float32 rounding | keep `dtype="float64"` with `layout="packed"`, and check collinearity via [Find the columns that leave a fit undetermined](fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined) |

When all blocks fit easily in memory, skip Parquet flushing and work straight from `bank.gram()` ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)); for non-Python tools that cannot read Parquet list columns, export JSON state via [Read a state without this library](read-a-state-without-this-library.md).

## Next steps

Extend this workflow with these related guides:

- [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md): accumulate, pool, age, and within-demean weekly Grams.
- [Close groups and read each one's row](close-groups.md): full details on `group_close="monotone"` and chunk-by-chunk flushing.
- [Fit hundreds of features](fit-hundreds-of-features.md): accelerate wide Gram passes with `gram_block_rows` and `gram_threads`.
- [Wide fits from Grams](../GRAM.md#a-compact-gram): mathematical perturbation bounds for float32 and packed Grams.
