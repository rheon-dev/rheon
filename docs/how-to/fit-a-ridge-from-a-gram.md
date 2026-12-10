<!-- kind: how-to -->
# Fit a ridge from a Gram

Fit a whole grid of ridge penalties on a [Gram](../GLOSSARY.md#fitting-a-model) with `rheon.gram.solve`, diagnose near-collinearity with `rheon.gram.condition` and `rheon.gram.vif`, and run converged offline Huber regression reusing one fixed feature Gram.

## Prerequisites

Prepare the following before fitting ridge, collinearity diagnostics, or Huber models from a Gram:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). Each recipe generates its own synthetic Parquet file.
- Per-block or pooled Grams from an `ewridge`, `lasso`, or `ew_cov` spec ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)).
- Input rows stored on disk (such as Parquet) if you run Algorithm H Huber regression, which runs two lazy Polars queries per pass over the rows.
- Familiarity with [A ridge and its t](../GRAM.md#a-ridge-and-its-t), [Is the fit determined?](../GRAM.md#is-the-fit-determined), and [Huber regression on a Gram](../GRAM.md#huber-regression-on-a-gram) for the underlying math and assumptions.

## Choose a ridge on blocks held out, and read its t

Tune a ridge penalty whenever the fitting blocks have relatively few rows per column — such as two weeks (1,008 rows) across 201 columns — where unpenalized least squares overfits noise.

1. **Accumulate one unweighted Gram per week** using `ewridge(..., group="week", half_life=float("inf"))` and read `bank.gram(name)` (oldest first).
2. **Pool the fitting weeks and held-out weeks separately** with `rheon.gram.merge`.
3. **Fit a penalty grid in one call via `rheon.gram.solve(train, ridge=[...], standardize=True)`.** It returns one coefficient vector per penalty (intercept first), and `standardize=True` puts every penalty in scale-free correlation units.
4. **Evaluate every grid row on the held-out Gram** using `mean_squared_error`, reading only Gram arrays.
5. **Select the penalty with the lowest held-out MSE.**
6. **Inspect standard errors and t statistics with `rheon.gram.coef_stats(train, coef)`** for both ordinary least squares (`ridge=0.0`) and the chosen ridge.

Step 1 builds the 40-week Parquet stream and extracts weekly Grams:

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

A standardized ridge of `0.3` cuts held-out MSE from `1.3521` to `1.2706`. Every slope shrinks toward zero (`x0` drops from `0.487` to `0.320`), pulling its t down proportionally (`10.0` to `6.4`). The standard errors barely move because `coef_stats` uses classical least-squares covariance at the ridge's residual variance.

## Find the columns that leave a fit undetermined

Run these collinearity diagnostics before interpreting slopes whenever correlated or derived columns could split a true effect unpredictably across coefficients.

1. **Compute Belsley's diagnostics with `rheon.gram.condition(g)`.** It returns `condition_indexes` and `proportions` (each column's share of coefficient variance per singular component, including `"intercept"` in `columns`).
2. **Flag any index above 30 where two or more columns have variance shares above 0.5.** Those columns form the near-dependency.
3. **Inspect variance inflation factors with `rheon.gram.vif(g)`.** A VIF of 10 widens a standard error by `3.2×` relative to an orthogonal feature. Treat a VIF above `1e10` as an exact linear dependency, and call `rheon.gram.correlation(g)` to view the underlying correlation matrix.
4. **Drop one collinear column and refit via `rheon.gram.subset(g, ["intercept", ...])` and `rheon.gram.solve`.** Keep `"intercept"` in the subset list, or the refit passes through the origin.
5. **Compare t statistics before and after dropping the column** with `rheon.gram.coef_stats`.

This recipe generates five independent features plus a sixth column `x5 = x1 + x2` with small noise, then detects and removes the dependency directly from the Gram:

```python
# Build five independent features plus a near-linear combination: x5 = x1 + x2 + small noise.
rng = np.random.default_rng(11)
n = 5_000
x = rng.standard_normal((n, 5))
x5 = x[:, 1] + x[:, 2] + 0.05 * rng.standard_normal(n)
y = x @ [0.5, 0.4, 0.3, 0.2, 0.1] + rng.standard_normal(n)
near_features = ["x0", "x1", "x2", "x3", "x4", "x5"]
pl.DataFrame({**dict(zip(near_features, [*x.T, x5])), "y": y}).write_parquet("near.parquet")

# Accumulate one unweighted Gram across all 5,000 rows.
spec = rp.spec.ewridge(
    "fit", targets=["y"], features=near_features, half_life=float("inf"), solve_every=float("inf")
)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("near.parquet"))
g = bank.gram("fit")[0]

# 1 to 3. Read Belsley's condition indexes, last-component variance shares, and VIFs.
cond = rp.gram.condition(g)  # includes "intercept" alongside all features
print("condition indexes: " + ", ".join(f"{v:.1f}" for v in cond["condition_indexes"]))
last = cond["proportions"][-1]  # variance shares on the largest condition index
print("shares of the last: " + ", ".join(f"{c} {p:.2f}" for c, p in zip(cond["columns"], last)))
print("VIF: " + ", ".join(f"{c} {v:.0f}" for c, v in zip(near_features, rp.gram.vif(g))))

# 4 and 5. Compare feature t statistics with x5 included vs. dropped.
for cols in (near_features, near_features[:5]):
    part = rp.gram.subset(g, ["intercept", *cols])  # keep "intercept" to avoid forcing fit through origin
    t = rp.gram.coef_stats(part, rp.gram.solve(part))["t"]
    print(f"t with {len(cols)} features: " + ", ".join(f"{c} {v:.1f}" for c, v in zip(cols, t[1:])))
```

```text
condition indexes: 1.0, 1.4, 1.4, 1.4, 1.4, 1.5, 57.1
shares of the last: intercept 0.00, x0 0.00, x1 1.00, x2 1.00, x3 0.00, x4 0.00, x5 1.00
VIF: x0 1, x1 411, x2 399, x3 1, x4 1, x5 816
t with 6 features: x0 35.7, x1 0.3, x2 0.0, x3 14.8, x4 8.2, x5 1.1
t with 5 features: x0 35.7, x1 29.1, x2 22.2, x3 14.8, x4 8.2
```

One condition index (`57.1`) stands far above the rest, and its component accounts for 100% of the variance of `x1`, `x2`, and `x5` (VIFs 399 to 816). Including `x5` collapses the t statistics of `x1` and `x2` from `29.1` and `22.2` down to `0.3` and `0.0`, while leaving orthogonal columns (`x0`, `x3`, `x4`) untouched.

## Run algorithm H over one Gram

Use Huber's algorithm H when you want a converged offline robust fit over a disk-backed file while factoring its feature Gram only once. Algorithm H adjusts the target (the pseudo-response) instead of reweighting `X'X`, allowing every iteration and every target to share one Cholesky factorization.

1. **Accumulate the unweighted Gram once** via `bank.fit` and read `bank.gram(name)[0]`.
2. **Factor the centered feature co-moments once** with `np.linalg.cholesky(g["comoments"][1:, 1:])`. They stay constant across passes.
3. **Initialize from `rheon.gram.solve(g)` (least squares)** or from the target's median as an intercept-only fit. Never start from all zeros — if the target has a nonzero level, every initial residual reflects that level and wastes passes.
4. **In each pass, compute the residual scale via a Polars query:** the MAD of `|r|` about 0, `s = median(|r|) / 0.6745`, from the current residuals. Note that an exact median holds one residual per row in RAM during this query.
5. **Form the pseudo-response as a Polars expression:** `y* = x'b + s·clip(r/s, −c, c)` with `c = 1.345`.
6. **Compute `y*`'s mean and centered cross-moments in a second Polars query,** centered at the Gram's `means`.
7. **Solve against the cached Cholesky factor** to obtain the next slopes, and recover the intercept from the means.
8. **Repeat until coefficients converge** (ten passes stabilize the fourth decimal place here).

Steps 1 and 2 build 20,000 rows of `y = 1000 + 2x` plus noise, adding 50 to 10% of rows where `x > 0`, then accumulate and factor the Gram once:

```python
# Generate 20,000 rows of y = 1000 + 2x + noise, adding 50 to 10% of rows where x > 0 (5% overall).
rng = np.random.default_rng(3)
n = 20_000
x = rng.standard_normal(n)
y = 1000.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
y[(rng.random(n) < 0.10) & (x > 0)] += 50.0
pl.DataFrame({"x": x, "y": y}).write_parquet("level.parquet")

# 1. Stream once to accumulate the unweighted feature Gram.
huber_features = ["x"]
spec = rp.spec.ewridge(
    "g", targets=["y"], features=huber_features, half_life=float("inf"), solve_every=float("inf")
)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("level.parquet"))
g = bank.gram("g")[0]

# 2. Factor the centered feature co-moments once; every iteration reuses this Cholesky factor.
means = np.asarray(g["means"])[1:]  # feature means (entry 0 is the intercept)
factor = np.linalg.cholesky(np.asarray(g["comoments"])[1:, 1:])
```

Steps 4 through 7 define one iteration of algorithm H (reusing `huber_features`, `means`, and `factor`):

```python
def refit(coef: np.ndarray, c: float = 1.345) -> np.ndarray:
    """One pass of algorithm H: this fit's scale, then its pseudo-response's mean and
    centered cross-moments, each read in a query over the file, then its least squares."""
    # 4. Compute current residuals and their MAD scale in one lazy query.
    fit = coef[0] + sum(b * pl.col(f) for b, f in zip(coef[1:], huber_features))
    r = pl.col("y") - fit
    s = pl.scan_parquet("level.parquet").select(r.abs().median()).collect().item() / 0.6745
    # 5. Clip standardized residuals at +/-c to form the pseudo-response.
    target = fit + s * (r / s).clip(-c, c)
    # 6. Compute the pseudo-response mean and centered cross-moments in a second lazy query.
    moments = (
        pl.scan_parquet("level.parquet")
        .select(
            mean=target.mean(),
            **{f: ((pl.col(f) - m) * target).mean() for f, m in zip(huber_features, means)},
        )
        .collect()
    )
    # 7. Solve for the next slopes using the cached Cholesky factor and recover the intercept.
    cross = np.asarray(moments.select(huber_features).row(0))
    slopes = np.linalg.solve(factor.T, np.linalg.solve(factor, cross))
    return np.r_[moments["mean"][0] - means @ slopes, slopes]
```

Steps 3 and 8 run ten passes starting from both least squares and the target median:

```python
# 3. Initialize from Gram least squares and from the target's median alone.
least_squares = rp.gram.solve(g)
median = pl.scan_parquet("level.parquet").select(pl.col("y").median()).collect().item()
print(f"least squares: slope {least_squares[1]:.4f}, where the planted slope is 2")

# 8. Run 10 iterations of algorithm H from each starting point.
for name, coef in [("least squares", least_squares), ("the median", np.r_[median, 0.0])]:
    slopes = []
    for step in range(1, 11):
        coef = refit(coef)
        if step in (1, 2, 5, 10):
            slopes.append(f"{coef[1]:.4f}")
    print(f"from {name}: slope after 1, 2, 5, 10 passes {', '.join(slopes)}; intercept {coef[0]:.3f}")
```

```text
least squares: slope 4.0626, where the planted slope is 2
from least squares: slope after 1, 2, 5, 10 passes 2.6203, 2.1988, 2.0415, 2.0393; intercept 1000.049
from the median: slope after 1, 2, 5, 10 passes 1.7377, 1.9865, 2.0388, 2.0393; intercept 1000.049
```

Outliers pull ordinary least squares to a `4.06` slope. Algorithm H converges to slope `2.0393` and intercept `1000.049` within ten passes from either least squares or the median.

## Key parameters

These options control ridge solves, subset diagnostics, and Huber clipping on a Gram:

| parameter | default | effect |
|---|---|---|
| `ridge` (`rheon.gram.solve`) | `0.0` | scalar or sequence of L2 penalties; a list solves the entire grid from one eigendecomposition when standardized |
| `standardize` (`rheon.gram.solve`) | `False` | `True` solves on the feature correlation matrix so `ridge` is scale-free |
| `features` / `rheon.gram.subset` | all columns | restricts the fit to a column subset; include `"intercept"` in `subset()` unless fitting through the origin |
| `constraints`, `coef_min`, `coef_max`, `coef_sum` | `None` | linear equality constraints or per-slope box/sum bounds ([`rheon.gram.solve`](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.solve)) |
| `c` (algorithm H) | `1.345` | standardized residual clipping threshold giving 95% Gaussian efficiency |

## Check the result

Check three things after fitting. At `ridge=0.0` with `half_life=float("inf")`, `rheon.gram.coef_stats` matches NumPy OLS standard errors within `1e-9`. After dropping collinear columns, `rheon.gram.condition` shows no index above 30 with two columns sharing over `0.5`. Algorithm H matches statsmodels' `RLM` (`HuberT(1.345)`, `scale_est="mad"`, `tol=1e-12`: slope `2.0392520`, intercept `1000.049`) within `1.2e-6` after 10 passes; replacing `0.6745` with full-precision Φ⁻¹(3/4) reaches `1e-12`:

| what you see | what it means | what to do |
|---|---|---|
| high t on a feature whose slope fluctuates week to week | pooled t assumes one constant coefficient across all pooled rows | fit each week separately and check the weekly spread ([Fit each block alone, and read the spread](select-columns-stably-over-weeks.md#fit-each-block-alone-and-read-the-spread)) |
| ridge t values look smaller than least-squares t values | ridge shrinks slopes while standard errors omit shrinkage bias | use ridge t values only to rank features against each other, not as hypothesis tests |
| residuals are autocorrelated or heteroskedastic | classical standard errors underestimate true sampling variance | enable `emit_robust_se` on the stream ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)) or use per-block fits |
| intercept standard error and t are `nan` | the Gram was pooled with `within=True`, leaving no single intercept | read the slopes ([Pool within blocks to leave their levels out](fit-weekly-grams-in-one-pass.md#pool-within-blocks-to-leave-their-levels-out)) |
| `rheon.gram.solve` disagrees with `bank.coef()` | the spec used `ridge_scale="sum"`, `coef_prior`, or a `solve_every` lagging the latest row | match the spec's `ridge` and `standardize` in `rheon.gram.solve`, or read `bank.coef()` for `ridge_scale="sum"` and `coef_prior` |
| condition index above 30 with two or more columns sharing over 0.5 | those columns are nearly collinear, so only their combined effect is identified | drop one column, combine them before the bank ([Data quality](../DATA-QUALITY.md#collinear)), or add standardized ridge shrinkage |
| VIF past `1e10` or `"intercept"` share past `0.5` on a high index | exact linear dependency or a feature whose mean dwarfs its spread | drop one dependent column, or center large-offset features |
| algorithm H intercept inches by `c·s` per pass or slope diverges | scale was held fixed from outside, or weights were applied only to cross-moments | re-estimate MAD from each pass's residuals, start from OLS or median, and use the clipped pseudo-response `y*` |
| algorithm H breaks down under heavy outlier fractions | sum-based scales (Proposal 2) break down sooner than MAD | keep the MAD scale (resists up to half outliers) |

When you want single-pass online robust updates without re-reading disk, use [`huber`](../models/regression.md#huber--robust-regression) or [`quantile`](../models/regression.md#quantile--robust-regression); when you want sparse L1 variable selection instead of L2 ridge shrinkage, walk the lasso path ([Choose columns on the lasso path](choose-columns-on-the-lasso-path.md)).

## Next steps

Extend this workflow with these related guides:

- [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md): build, pool, age, and within-demean per-block Grams.
- [Select columns that hold across the weeks](select-columns-stably-over-weeks.md): stability selection across week halves and Fama–MacBeth weekly slope checks.
- [Choose columns on the lasso path](choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path): trace exact LARS knots or coordinate-descent elastic-net paths on a Gram.
- [Wide fits from Grams](../GRAM.md): complete mathematical reference and API links for `rheon.gram.solve`, `coef_stats`, `condition`, `vif`, and `correlation`.
