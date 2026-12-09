<!-- kind: how-to -->
# Store a compact Gram

Cut the memory and storage footprint of exported wide [Grams](../GLOSSARY.md#fitting-a-model) by 2× to 4× by asking `bank.gram()` for `dtype="float32"`, `layout="packed"`, or both. Check your correlation condition number first to confirm float32 rounding fits your precision budget.

Use this guide when storing or passing many wide Grams (such as weekly blocks of thousands of features). To write closed-block Grams to Parquet during a pass, see [Read Grams from saved files](read-grams-from-saved-files.md). To speed up wide Gram passes themselves, see [Fit hundreds of features](fit-hundreds-of-features.md).

## Prerequisites

You need rheon with Polars and NumPy, plus a bank accumulating Grams:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipe generates its own synthetic data.
- A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) with an `ewridge`, `lasso`, or `ew_cov` spec keeping one Gram per block (one value of `group`, such as a week). See [Keep weekly Grams of hundreds of features](fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features).

Only `comoments` — and `lag_comoments` on `ew_cov` with `lags` — scale as `k²`, reaching 800 MB per float64 block at 10,000 columns. [A compact Gram](../GRAM.md#a-compact-gram) derives how float32 rounding and packed triangles affect subsequent solves.

## Choose a form

Both `dtype` and `layout` affect only the arrays `gram()` exports: the bank's own state remains full float64, and `rheon.gram` promotes every compact form to float64 before merging or solving. Choosing float32 or packed layout cuts `comoments` bytes roughly in half. Combining both cuts them to one quarter. Because `lag_comoments` is asymmetric, it is never packed and shrinks by half from float32 alone.

| `bank.gram(...)` | precision / range trade-off | what stays exact |
|---|---|---|
| `dtype="float32"` | rounds each co-moment to within relative `2⁻²⁴` (~6e-8); raises `ValueError` naming the column if any entry exceeds float32 max (~3.4e38) or falls nonzero below float32 min normal (~1.2e-38), as a feature spread 1e20 or 1e-20 wide does | `means` (used by `merge` for spread terms) and all target moments stay in float64 |
| `layout="packed"` | none — internal symmetry makes the lower triangle an exact mirror of the upper triangle, bit for bit | every co-moment entry, bit for bit |

1. **Pool and solve in float64** with `rheon.gram.merge` and `rheon.gram.solve` to establish a reference fit.
2. **Compute the feature correlation condition number `κ`** via `np.linalg.cond(rheon.gram.correlation(g)[1:, 1:])` (skipping row and column 0, where the constant intercept is `nan`).
3. **Enable `dtype="float32"` if `κ × 6e-8` sits well below your precision tolerance.** That product estimates worst-case relative coefficient shift. Typical shifts are much smaller.
4. **Enable `layout="packed"` in either dtype** to halve matrix bytes with zero precision loss.
5. **Pass compact Grams directly into `rheon.gram`** just like full float64 Grams.

This recipe accumulates 40 weekly Grams of 200 features, compares all four `(dtype, layout)` combinations against the float64 reference, and shows how float32 refuses an out-of-range variance:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from rheon import polars as rp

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

# Stream once to accumulate one blocked Gram per week.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
bank = rp.ModelBank([spec])
bank.fit(lf)  # learn every row without building an output frame
blocks = bank.gram("blocks")  # one Gram dict per week, oldest first

# 1 and 2. Fit the float64 reference and compute kappa on the feature correlation matrix.
pooled = rp.gram.merge(blocks)
reference = rp.gram.solve(pooled)
r = rp.gram.correlation(pooled)  # row/col 0 is the constant intercept (nan)
kappa = np.linalg.cond(r[1:, 1:])
print(f"condition number {kappa:.1f}; float32's rounding times it, {kappa * 2**-24:.1e}")

# 3 to 5. Measure byte size and relative coefficient shift across all four compact formats.
for dtype in ("float64", "float32"):
    for layout in ("full", "packed"):
        parts = bank.gram("blocks", dtype=dtype, layout=layout)
        coef = rp.gram.solve(rp.gram.merge(parts))  # promoted to float64 during merge and solve
        moved = np.abs(coef - reference).max() / np.abs(reference).max()
        size = parts[0]["comoments"].nbytes
        print(f"{dtype} {layout:>6}: {size:>7,} bytes a week; the fit moved by {moved:.0e} of its largest coefficient")

# Verify float32 refusal when a column's variance exceeds float32 range (~3.4e38).
pl.DataFrame({"a": 1e20 * rng.standard_normal(1_000), "y": rng.standard_normal(1_000)}).write_parquet("huge.parquet")
huge = rp.spec.ewridge(
    "huge", targets=["y"], features=["a"], half_life=float("inf"), solve_every=float("inf")
)
bank = rp.ModelBank([huge])
bank.fit(pl.scan_parquet("huge.parquet"))
try:
    bank.gram("huge", dtype="float32")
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

Packed float64 reproduces full float64 bit for bit. Float32 shifts the fit by only `7e-9` of the largest coefficient — well below the `4.7e-7` bound for `κ = 7.8` — while `float32` + `packed` quarters storage to 81,204 bytes per week. For the `1e20`-scale feature, `gram()` refuses to overflow variance `1.03e40` to `inf` and names the offending column.

## Check the result

**Compare pooled solves from your compact Grams against the float64 reference:** the maximum relative coefficient shift should stay within `κ × 6e-8`.

| symptom | cause | fix |
|---|---|---|
| `ValueError` from `gram(dtype="float32")` naming a column | that column's co-moment overflows float32 max or underflows below float32 min normal | rescale the feature before fitting, or keep `dtype="float64"` |
| float32 shifts coefficients more than you can accept | high condition number `κ` amplifies float32 rounding | keep `dtype="float64"` with `layout="packed"`, and inspect collinearity via [Check that a fit is determined](check-a-fit-is-determined.md) |
