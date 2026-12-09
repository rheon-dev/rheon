<!-- kind: how-to -->
# Fit a ridge from a Gram

Fit a whole grid of ridge penalties on a [Gram](../GLOSSARY.md#fitting-a-model) in one call with `rheon.gram.solve` and pick the best penalty on held-out Grams without re-reading rows. Then read classical standard errors and t statistics with `rheon.gram.coef_stats`.

Use this guide once you have per-block Grams ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)) and want regularized least squares on pooled blocks. Check collinearity in [Check that a fit is determined](check-a-fit-is-determined.md), check weekly slope stability in [Fit per-block coefficients](fit-per-block-coefficients.md), or use [Fit a Huber regression on a Gram](fit-huber-on-a-gram.md) for outlier resistance.

## Prerequisites

You need rheon with Polars and NumPy, plus per-block Grams:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipe builds its own 40-week, 200-feature dataset (six active features).
- Per-block Grams from a single pass ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)).
- [A ridge and its t](../GRAM.md#a-ridge-and-its-t) explains the centered ridge system, slope constraints and box bounds (`constraints`, `coef_min`, `coef_max`, `coef_sum`), and what `coef_stats` assumes.

## Choose a ridge on blocks held out, and read its t

Tune a ridge penalty whenever the fitting blocks have relatively few rows per column — such as two weeks (1,008 rows) across 201 columns — where unpenalized least squares overfits noise.

1. **Accumulate one unweighted Gram per week** using `ewridge(..., group="week", half_life=float("inf"))` and read `bank.gram(name)` (oldest first).
2. **Pool the fitting weeks and held-out weeks separately** with `rheon.gram.merge`.
3. **Fit a penalty grid in one call via `rheon.gram.solve(train, ridge=[...], standardize=True)`.** It returns one coefficient vector per penalty (intercept first), and `standardize=True` puts every penalty in scale-free correlation units.
4. **Evaluate every grid row on the held-out Gram** using `mean_squared_error`, reading only Gram arrays.
5. **Select the penalty with the lowest held-out MSE.**
6. **Inspect standard errors and t statistics with `rheon.gram.coef_stats(train, coef)`** for both ordinary least squares (`ridge=0.0`) and the chosen ridge.

Step 1 builds the 40-week Parquet stream and extracts weekly Grams:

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

# 1. Stream once to accumulate one blocked Gram per week.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
bank = rp.ModelBank([spec])
bank.fit(lf)  # learn every row without building an output frame
blocks = bank.gram("blocks")  # one Gram dict per week, oldest first
```

Steps 2 through 6 fit six ridge values on weeks 1–2 and score each on weeks 3–40. The code then compares OLS and ridge t statistics and verifies ridge-0 standard errors against the raw two-week rows:

```python
# Step 4 helper: exact MSE from Gram moments alone without reading raw rows.
def mean_squared_error(g, coef):
    """A fit's mean squared error over the rows behind g, from g's arrays alone."""
    b0, b = coef[0], coef[1:]
    gap = g["cross_moments"][0][0] - b0 - g["means"][1:] @ b
    spread = g["target_vars"][0] - 2 * b @ g["cross_centered"][0][1:] + b @ g["comoments"][1:, 1:] @ b
    return spread + gap**2


# 2 to 5. Fit on weeks 1-2 across a penalty grid and select the lowest MSE on weeks 3-40.
train, held_out = rp.gram.merge(blocks[:2]), rp.gram.merge(blocks[2:])  # 2 weeks to fit, 38 held out
ridges = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
grid = rp.gram.solve(train, ridge=ridges, standardize=True)  # shared eigendecomposition across penalties
errors = [mean_squared_error(held_out, coef) for coef in grid]
print("held-out error by ridge: " + ", ".join(f"{r} {e:.4f}" for r, e in zip(ridges, errors)))
best = int(np.argmin(errors))

# 6. Compare least-squares vs. optimal-ridge coefficients and t statistics on planted features.
plain, ridged = rp.gram.coef_stats(train, grid[0]), rp.gram.coef_stats(train, grid[best])
print(f"{'column':>6} {'coef':>6} {'t':>5} {'ridge ' + str(ridges[best]):>12} {'t':>5}")
for name in ["x0", "x5", "x10", "x15", "x20", "x25"]:
    i = train["columns"].index(name)
    print(f"{name:>6} {grid[0][i]:>6.3f} {plain['t'][i]:>5.1f} {grid[best][i]:>12.3f} {ridged['t'][i]:>5.1f}")

# Cross-check ridge-0 standard errors (including intercept) against NumPy OLS on the raw rows.
rows = pl.read_parquet("weeks.parquet").head(2 * per_week)
design = np.column_stack([np.ones(rows.height), rows.select(features).to_numpy()])
resid = rows["y"].to_numpy() - design @ grid[0]
dof = rows.height - design.shape[1]
se = np.sqrt(np.diag(np.linalg.inv(design.T @ design)) * (resid @ resid) / dof)
gap = np.abs(plain["se"] / se - 1).max()  # max relative error across intercept and all slopes
print(f"coef_stats' standard errors equal the rows' within 1e-9 relative, the intercept's included: {gap < 1e-9}")
```

```text
held-out error by ridge: 0.0 1.3521, 0.01 1.3433, 0.03 1.3285, 0.1 1.2959, 0.3 1.2706, 1.0 1.3050
column   coef     t    ridge 0.3     t
    x0  0.487  10.0        0.320   6.4
    x5  0.344   7.0        0.225   4.5
   x10  0.204   4.2        0.139   2.8
   x15  0.200   4.2        0.134   2.7
   x20  0.138   3.0        0.078   1.6
   x25  0.085   1.8        0.057   1.2
coef_stats' standard errors equal the rows' within 1e-9 relative, the intercept's included: True
```

A standardized ridge of 0.3 cuts held-out MSE from 1.3521 to 1.2706. Every slope shrinks toward zero (`x0` drops from 0.487 to 0.320), pulling its t down proportionally (10.0 to 6.4). The standard errors barely change because `coef_stats` computes classical least-squares covariance at the ridge's residual variance.

## Check the result

**At `ridge=0.0` with unit weights and `half_life=float("inf")`, `rheon.gram.coef_stats` matches direct NumPy OLS standard errors** (within `1e-9` relative here, including the intercept).

| symptom | cause | fix |
|---|---|---|
| high t on a feature whose slope fluctuates week to week | pooled t assumes one constant coefficient across all pooled rows | fit each week separately and check the weekly spread ([Fit per-block coefficients](fit-per-block-coefficients.md)) |
| ridge t values look smaller than least-squares t values | ridge shrinks slopes while standard errors omit shrinkage bias | use ridge t values only to rank features against each other, not as hypothesis tests |
| residuals are autocorrelated or heteroskedastic | classical standard errors underestimate true sampling variance | enable `emit_robust_se` on the stream ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)) or use per-block fits |
| intercept standard error and t are `nan` | the Gram was pooled with `within=True`, leaving no single intercept | read the slopes ([Pool within blocks to leave their levels out](pool-grams.md#pool-within-blocks-to-leave-their-levels-out)) |
| `rheon.gram.solve` disagrees with `bank.coef()` | the spec used `ridge_scale="sum"`, `coef_prior`, or a `solve_every` lagging the latest row | match the spec's `ridge` and `standardize` in `rheon.gram.solve`; read `ridge_scale="sum"` or `coef_prior` directly from `bank.coef()` (for latest-row fits, solve the Gram) |

See the API reference for [`rheon.gram.solve`](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.solve) and [`rheon.gram.coef_stats`](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.coef_stats) for every option, including linear equality constraints and slope bounds.
