<!-- kind: how-to -->
# Find an influential row

Isolate individual rows — such as misprinted ticks or corrupted sensor readings — that pull a streaming regression off course. Compute per-row influence (`influence_<t>`), Cook's distance, and `dfbetas`, then decide whether to filter, keep, or down-weight flagged rows.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example stream.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) of `ewridge`, `rls`, or `kalman` — the three models supporting `emit_influence`, `emit_cooks_distance`, and `emit_dfbetas`.

## Rank the rows by influence

A single row that sits far out in feature space and far off the regression line can pull coefficients more than a thousand clean rows combined. `influence_<t>` implements the online equivalent of Belsley, Kuh, and Welsch's DFFITS, measuring how strongly each row moved the fit that predicted it ([Which row moved it?](../DIAGNOSTICS.md#which-row-moved-it)).

1. **Enable `emit_influence=True` on the spec.** Each row gains `influence_<t>` per target `<t>`.
2. **Run the query and slice past the diagnostic start.** `influence_<t>` remains null until the fit reaches 95% of steady state (~4.3 half-lives: row 867 at a half-life of 200 rows). Slicing from row 1,000 keeps noisy warm-up rows out of the ranking.
3. **Flag rows where `|influence_<t>|` exceeds `4 · sqrt((k + 1) / weight_sum)`** for `k` features, using the per-row [`weight_sum`](../GLOSSARY.md#warm-up-and-readiness) emitted alongside it. Because fits with more features or shorter memory naturally show larger per-row leverage, this cutoff adapts automatically (`0.41` for two features at `half_life=200.0`).
4. **Sort flagged rows by `|influence_<t>|` descending** and inspect the top hits.

This script plants three bad prints at rows 2,500, 6,000, and 8,200 (`x0 = 6` standard deviations out and `y` `6` noise standard deviations off the line). It then ranks the five most influential rows beside the clean distribution:

<details>
<summary>Generate synthetic input data (<code>prints.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 10,000 rows of y = 1.0 x0 + 0.5 x1 + noise with three planted bad prints.
rng = np.random.default_rng(7)
n = 10_000
x0, x1, e = rng.standard_normal((3, n))
y = 1.0 * x0 + 0.5 * x1 + e
# Inject three high-leverage outliers at rows 2,500, 6,000, and 8,200.
bad = [2_500, 6_000, 8_200]
x0[bad] = 6.0  # 6 standard deviations out in feature space ...
y[bad] = 1.0 * x0[bad] + 0.5 * x1[bad] - 6.0  # ... and 6 noise standard deviations off the line
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("prints.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

prints = pl.scan_parquet("prints.parquet").with_row_index("row")

# 1. Fit a ridge emitting per-row influence and solving coefficients on every row.
model = rp.spec.ewridge(
    "m", targets=["y"], features=["x0", "x1"], half_life=200.0,
    emit_influence=True,  # influence_y: online DFFITS for each row
    coef_every=0, max_rows_between_solves=1,  # solve and emit coef on every row
)
# 2. Stream the query, unnest outputs, and slice past row 1,000.
out = prints.rheon.fit_predict([model]).rheon.unnest([model]).collect().slice(1_000)
moved = out.with_columns(step=pl.col("coef_y_x0").diff().abs())  # single-row shift in x0's slope

# 3 and 4. Print the five largest influence values beside clean-row maxima.
print("the five rows that moved the fit most:")
top = moved.sort(pl.col("influence_y").abs(), descending=True, nulls_last=True).head(5)
for row, influence, step in top.select("row", "influence_y", "step").iter_rows():
    print(f"  row {row:>5}: influence {influence:+.2f}, x0's coefficient moved by {step:.3f}")
clean = moved.filter(~pl.col("row").is_in(bad))["influence_y"].abs()
print(f"every other row: |influence| at most {clean.max():.2f}, 99.9th percentile {clean.quantile(0.999):.2f}")
```

```text
the five rows that moved the fit most:
  row  8200: influence -1.63, x0's coefficient moved by 0.122
  row  6000: influence -1.55, x0's coefficient moved by 0.110
  row  2500: influence -1.49, x0's coefficient moved by 0.114
  row  2360: influence -0.55, x0's coefficient moved by 0.035
  row  3593: influence -0.43, x0's coefficient moved by 0.035
every other row: |influence| at most 0.55, 99.9th percentile 0.30
```

All three planted errors rank at the top near `−1.5`, each shifting `x0`'s slope by `0.11` to `0.12` in a single row. Across the remaining 8,997 clean rows, `|influence|` peaks at `0.55` with a 99.9th percentile of `0.30`. Applying the step 3 cutoff (`0.41`) catches all three planted errors and only two clean rows (`2,360` and `3,593`).

## See which coefficient a row moved

`influence_<t>` summarizes total impact on predictions, while `dfbetas` isolates each individual coefficient's shift in units of its standard error. `cooks_distance_<t>` offers a complementary overall scale matching statsmodels' `OLSInfluence` ([Which row moved it?](../DIAGNOSTICS.md#which-row-moved-it)).

1. **Enable `emit_dfbetas=True` and `emit_cooks_distance=True`.** Each row gains `dfbetas` (same layout as `coef`) and `cooks_distance_<t>`, both evaluated at `influence_half_life` from the same start row as `influence_<t>`.
2. **Expand `dfbetas` with `.rheon.unnest`** into scalar columns `dfbetas_<t>_<term>`.
3. **Compare each flagged row's DFBETAS against clean-row maxima** to see which coefficient was distorted.

This script inspects Cook's distance and per-term DFBETAS on the three planted rows from `prints.parquet`:

```python
# 1 and 2. Enable Cook's distance and DFBETAS, expanding dfbetas via rheon.unnest.
which = rp.spec.ewridge(
    "w", targets=["y"], features=["x0", "x1"], half_life=200.0,
    emit_influence=True, emit_cooks_distance=True, emit_dfbetas=True,
)
out = prints.rheon.fit_predict([which]).rheon.unnest([which]).collect().slice(1_000)

# 3. Compare planted bad prints against the largest absolute values across clean rows.
fields = ["cooks_distance_y", "dfbetas_y_intercept", "dfbetas_y_x0", "dfbetas_y_x1"]
print(f"{'':>9} " + " ".join(f"{f:>19}" for f in fields))
for row in out.filter(pl.col("row").is_in(bad)).select("row", *fields).iter_rows():
    print(f"row {row[0]:>5} " + " ".join(f"{v:>+19.2f}" for v in row[1:]))
largest = out.filter(~pl.col("row").is_in(bad)).select(pl.col(fields).abs().max()).row(0)
print("clean max " + " ".join(f"{v:>19.2f}" for v in largest))
```

```text
             cooks_distance_y dfbetas_y_intercept        dfbetas_y_x0        dfbetas_y_x1
row  2500               +1.25               -0.29               -1.97               -0.43
row  6000               +1.35               -0.34               -2.08               -0.30
row  8200               +1.48               -0.18               -2.15               -0.38
clean max                0.19                0.25                0.63                0.44
```

Each bad print shifts `x0`'s slope by roughly `2` standard errors — more than `3×` the clean maximum of `0.63` — while leaving the intercept and `x1` well inside clean bounds. Cook's distance separates the same three rows cleanly (`1.25` to `1.48` vs. `0.19` max on clean rows).

## Decide what a flagged row is

Once you isolate influential rows, act based on what caused them:

| row cause | action |
|---|---|
| data error or misprint | filter it out in Polars before the model bank |
| genuine event the model should learn | keep it |
| genuine but rare extreme draw that should not dominate the fit | switch to `huber`, whose loss grows linearly past `huber_delta` |

## Key parameters

Enable per-row influence diagnostics on `ewridge`, `rls`, or `kalman` with these five parameters:

| parameter | default | effect |
|---|---|---|
| `emit_influence` | `False` | Emits `influence_<t>` (online DFFITS) for each target once the fit reaches 95% of steady state. |
| `emit_cooks_distance` | `False` | Emits `cooks_distance_<t>` matching statsmodels' `OLSInfluence` scale from the same start row. |
| `emit_dfbetas` | `False` | Emits per-coefficient `dfbetas` shifts in units of each slope's standard error; expand with `.rheon.unnest`. |
| `influence_half_life` | `None` (model `half_life`) | Sets the residual-variance memory used to normalize influence diagnostics. |
| `coef_every` / `max_rows_between_solves` | `None` | Controls how often `coef` is emitted and solved; set `coef_every=0` and `max_rows_between_solves=1` to measure single-row slope steps directly. |

## Check that it worked

Re-run the query after cleaning or switching models and re-rank rows by `|influence_<t>|`. On clean streams across half-lives of `20` to `1,000` rows and `2` to `10` features, four times `sqrt((k + 1) / weight_sum)` flags only `0.001%` to `0.014%` of rows. Individual runs vary slightly (`2` of `8,997`, or `0.022%`, in the bad-prints example).

| what you see | what it means | what to do |
|---|---|---|
| too many flagged rows under a fixed cutoff like `0.5` | short memory or high feature count increases baseline leverage (`0.5` flagged `7.3%` of clean rows at `half_life=20` with three features) | use the scaling cutoff `4 · sqrt((k + 1) / weight_sum)` from step 3 |
| `influence_<t>` is null across opening rows | influence waits until the fit reaches 95% of steady state (~4.3 half-lives) | slice past warm-up or wait until `settled_frac` passes `0.95` |
| `ValueError` refusing `emit_influence` | only `ewridge`, `rls`, and `kalman` expose the hat-matrix diagonal needed for influence | run a parallel `ewridge` spec beside your main model to rank influential rows |

To flag unusual feature combinations before fitting a target regression, switch to `ew_cov` in [Flag joint outliers](flag-joint-outliers.md) or tree ensembles in [Detect streaming anomalies](detect-streaming-anomalies.md).

## Next steps

Extend this workflow with related guides and references:

- [Which row moved it?](../DIAGNOSTICS.md#which-row-moved-it) — exact online DFFITS, Cook's distance, and DFBETAS formulas.
- [Weight rows by a robust scale](weight-rows-by-a-robust-scale.md) — down-weight extreme draws automatically with `huber` and redescending norms.
- [Check a stream's data quality](check-data-quality.md) — catch sentinels, frozen feeds, and heavy tails with `bank.check()`.
- [Flag joint outliers](flag-joint-outliers.md) — detect multivariate feature anomalies with `ew_cov`'s Mahalanobis distance.
