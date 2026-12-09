<!-- kind: how-to -->
# Fit per-block coefficients

Fit a chosen feature subset separately on every block's [Gram](../GLOSSARY.md#fitting-a-model) in one call with `rheon.gram.solve_subsets`. Then compute Fama–MacBeth t statistics and sign consistency across blocks to spot slopes that fluctuate despite a strong pooled t.

Run this check after selecting columns in [Select columns that hold across the weeks](select-columns-stably-over-weeks.md). Use it before trusting pooled t statistics from [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) or [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md).

## Prerequisites

You need rheon with Polars and NumPy, plus per-block Grams and a compact feature subset:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipe generates 40 weeks of 200 features (six active, with `x25`'s slope redrawn each week).
- Per-block Grams from a single pass ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)).
- A pre-selected feature subset. Fitting 201 columns on a single 504-row week is noisy, so screen features first ([Select columns that hold across the weeks](select-columns-stably-over-weeks.md)).
- [Per-block coefficients](../GRAM.md#per-block-coefficients) explains Fama and MacBeth's t statistic and its independence assumption.

## Fit each block alone, and read the spread

Check per-block slope stability before relying on any pooled t statistic.

1. **Accumulate one unweighted Gram per week** using `ewridge(..., group="week", half_life=float("inf"))`.
2. **Fit every week independently in one call via `rheon.gram.solve_subsets(blocks, [[0], [1], ...], features=chosen)`.** It returns one list per subset, with one fit dictionary (coefficients, standard errors, and t statistics) per target.
3. **Compute the pooled fit on the same subset** using `rheon.gram.merge`, `rheon.gram.solve(..., features=chosen)`, and `rheon.gram.coef_stats`.
4. **Compute Fama and MacBeth's t for each column:** divide the mean of its weekly slopes by `sd / √B`, where `sd` is their sample standard deviation and `B` is the number of weeks. Compare it side by side with the pooled t.
5. **Measure sign consistency:** the fraction of weeks whose slope shares the pooled fit's sign.

`rheon.gram.solve_subsets` ingests all Grams once and solves every subset in Rust. Across 38 Grams and 100 subsets of 19 blocks fitted on all columns, it ran in 0.015 s at 200 columns and 3.3 s at 2,000 columns. A Python loop over `rheon.gram.merge`, `rheon.gram.solve`, and `rheon.gram.coef_stats` took 0.51 s and 80 s (M4 Pro, 2026-11-08, load average near 10, best of three runs).

Step 1 generates the 40-week Parquet dataset and collects one Gram per week:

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

Steps 2 through 5 fit the six selected features separately on every week and pooled across all 40 weeks, then compare pooled t against Fama–MacBeth t:

```python
# 2 and 3. Fit the six chosen columns on each week alone and pooled across all 40 weeks.
chosen = ["x0", "x5", "x10", "x15", "x20", "x25"]
each = rp.gram.solve_subsets(blocks, [[i] for i in range(n_weeks)], features=chosen)  # one fit per week
pooled = rp.gram.merge(blocks)
coef = rp.gram.solve(pooled, features=chosen)
t = rp.gram.coef_stats(pooled, coef, features=chosen)["t"]

# 4 and 5. Print pooled vs. weekly mean, weekly standard deviation, Fama-MacBeth t, and sign consistency.
columns = pooled["columns"]
print(f"{'column':>6} {'pooled':>7} {'t':>5} {'weekly mean':>12} {'sd':>6} {'t':>5} {'same sign':>10}")
for name in chosen:
    i = columns.index(name)
    # Treat the 40 weekly slopes as a sample for Fama-MacBeth inference.
    weekly = np.array([fits[0]["coef"][i] for fits in each])
    sd = weekly.std(ddof=1)
    t_weeks = weekly.mean() / (sd / np.sqrt(n_weeks))
    sign = np.mean(np.sign(weekly) == np.sign(coef[i]))
    print(f"{name:>6} {coef[i]:>7.3f} {t[i]:>5.1f} {weekly.mean():>12.3f} {sd:>6.3f} {t_weeks:>5.1f} {sign:>10.0%}")
```

```text
column  pooled     t  weekly mean     sd     t  same sign
    x0   0.496  65.8        0.494  0.049  63.7       100%
    x5   0.390  51.7        0.392  0.041  60.5       100%
   x10   0.307  40.9        0.308  0.040  48.9       100%
   x15   0.196  26.3        0.193  0.038  32.2       100%
   x20   0.092  12.4        0.096  0.051  11.9        98%
   x25   0.196  26.2        0.195  0.303   4.1        75%
```

Because the pooled regression includes only six features instead of all 200, its t statistics exceed those in [Keep weekly Grams of hundreds of features](fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features). For steady features (`x0` through `x20`), weekly means match pooled slopes and weekly t values (11.9 to 63.7) track pooled t values (12.4 to 65.8). By contrast, `x25`'s pooled t (26.2) looks as firm as `x15`'s (26.3), yet its weekly slopes vary with a 0.303 standard deviation. Its Fama–MacBeth t falls to 4.1, and its sign flips in a quarter of weeks.

## Check the result

**A slope is stable across blocks when its Fama–MacBeth t stays close to its pooled t and its sign rarely flips.**

| symptom | cause | fix |
|---|---|---|
| weekly t sits far below pooled t | the true slope shifts from block to block, variance the pooled t ignores | rely on the weekly t instead of the pooled t |
| weekly slopes drift gradually across consecutive blocks | block estimates are autocorrelated, violating Fama–MacBeth independence | substitute Newey–West long-run variance for `sd²` ([Per-block coefficients](../GRAM.md#per-block-coefficients)) |
| weekly slopes swing wildly with huge standard errors | each block has too few rows for the fitted column count | fit fewer columns or use longer blocks |

## Sources

Fama–MacBeth t statistics and Newey–West long-run variance are defined in these papers:

| source | for |
|---|---|
| Fama, E. F. and MacBeth, J. D. (1973). Risk, return, and equilibrium: empirical tests. *Journal of Political Economy* 81(3), 607–636. | computing a coefficient's t statistic from period-by-period estimates |
| Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. | estimating variance when per-block coefficients drift across periods |
