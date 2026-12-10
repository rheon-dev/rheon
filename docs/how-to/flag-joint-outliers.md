<!-- kind: how-to -->
# Flag joint outliers

Flag rows whose feature values look normal individually but violate joint correlations across columns using [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments)'s Mahalanobis distance (`mahal`), online quantile thresholds (`mahal_quantiles`), and Gaussian `loglik`. For nonlinear, ringed, multi-modal, or temporal sequence anomalies where distance from a single mean fails, see [Detect streaming anomalies](detect-streaming-anomalies.md) (`half_space_trees` and `random_cut_forest`).

## Prerequisites

Prepare the environment and input columns before configuring `ew_cov`:

- rheon installed with Polars, plus NumPy to generate the synthetic example streams.
- A stream with two or more numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads). Mahalanobis distance inverts the `k × k` covariance matrix on each row, taking `O(k³)` time for `k` columns.
- A [half-life](../GLOSSARY.md#time) controlling how far back the mean and covariance reach ([Time and decay](../explanation/time-and-decay.md)).

## Flag the rows far from the mean

`ew_cov`'s `mahal` field measures each row's Mahalanobis distance from the running mean in standard deviations while accounting for feature correlations. With a single column and a negligible `precision_prior`, `mahal` equals `|z|`. Using an online quantile of prior distances as the cutoff avoids assuming normality.

1. **Add `"mahal"` to `stats`.** Each row receives `mahal` before the model learns that row, keeping every flag strictly [out-of-sample](../explanation/out-of-sample.md).
2. **Set `precision_prior=1e-6`.** `mahal` requires a positive ridge on the co-moments (in squared feature units) so the covariance matrix is invertible from the earliest rows. Its weight decays as rows arrive, so a small value works well.
3. **Set `mahal_quantiles=[0.99]`.** Each row gains `mahal_q0.99`, the exponentially weighted 99th percentile of prior distances at the model's half-life. The current row enters the quantile only after comparison.
4. **Chain `rheon.fit_predict([mv])` onto the query.** Each row receives the spec's output column, `mv`.
5. **Expand the output column with Polars' `unnest("mv")`.** Every field becomes a top-level column.
6. **Execute the query with `collect()`.** Both `mahal` and `mahal_q0.99` are now materialized columns.
7. **Filter for `mahal > mahal_q0.99`.** Roughly 1% of rows cross the threshold, surfacing joint outliers that single-column z-scores miss.

This example creates two columns correlated at 0.9 plus an independent third column, then plants four rows with `x0 = 1.5` and `x1 = −1.5`. Each value sits inside its marginal range, but moving 1.5 standard deviations in opposite directions violates the strong positive correlation:

<details>
<summary>Generate synthetic input data (<code>joint.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate two columns correlated at 0.9, an independent third column, and four joint outliers.
rng = np.random.default_rng(7)
n = 5_000
a, b, c = rng.standard_normal((3, n))
x0, x1 = a, 0.9 * a + np.sqrt(1 - 0.9**2) * b
planted = [1_500, 2_500, 3_500, 4_500]
x0[planted], x1[planted] = 1.5, -1.5
pl.DataFrame({"x0": x0, "x1": x1, "x2": c}).write_parquet("joint.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Stream through ew_cov to compute Mahalanobis distances and flag rows above the 99th percentile.
mv = rp.spec.ew_cov(
    "mv", features=["x0", "x1", "x2"], half_life=1_000.0,
    stats=["mean", "std", "mahal"],      # 1. Mahalanobis distance alongside per-column mean and std
    precision_prior=1e-6,                # 2. small ridge required by mahal; decays away over time
    mahal_quantiles=[0.99],              # 3. online 99th-percentile threshold (mahal_q0.99)
)
out = pl.scan_parquet("joint.parquet").with_row_index("row").rheon.fit_predict([mv]).unnest("mv").collect()   # 4 to 6. run spec and unnest fields
flagged = out.filter(pl.col("mahal") > pl.col("mahal_q0.99"))   # 7. keep rows exceeding the adaptive cutoff
print(f"flagged {flagged.height} of {out.height} rows")
# Compare each planted outlier's univariate z-scores against its joint Mahalanobis distance.
for r in out.filter(pl.col("row").is_in(planted)).iter_rows(named=True):
    z0, z1 = ((r[f"x{i}"] - r[f"mean_x{i}"]) / r[f"std_x{i}"] for i in (0, 1))
    print(f"row {r['row']}: x0 {z0:+.1f} sd, x1 {z1:+.1f} sd; mahal {r['mahal']:.1f} > {r['mahal_q0.99']:.1f}: "
          f"{r['row'] in flagged['row']}")
```

```text
flagged 53 of 5000 rows
row 1500: x0 +1.5 sd, x1 -1.4 sd; mahal 6.8 > 3.4: True
row 2500: x0 +1.5 sd, x1 -1.5 sd; mahal 7.1 > 3.3: True
row 3500: x0 +1.5 sd, x1 -1.5 sd; mahal 7.0 > 3.4: True
row 4500: x0 +1.5 sd, x1 -1.5 sd; mahal 6.7 > 3.4: True
```

Every planted row stays near ±1.5 standard deviations on both `x0` and `x1`, easily passing univariate checks. Their Mahalanobis distances land near 7.0—roughly twice the 3.4 threshold—catching all four anomalies cleanly.

## Choose the half-life by the log-density

Because `mahal_q0.99` adapts to flag roughly 1% of rows regardless of `half_life`, the flag rate alone cannot tell which half-life tracks the stream best. Too long a half-life clings to stale correlations after a regime shift, while too short a half-life produces noisy covariance estimates. Adding `"loglik"` emits each row's out-of-sample Gaussian log-density, `−(k ln 2π + ln|S| + mahal²) / 2`. Higher mean `loglik` identifies the half-life whose covariance best matches incoming rows.

1. **Add `"loglik"` to `stats`** alongside `"mahal"`. Both require `precision_prior`.
2. **Pass one named `ew_cov` spec per half-life** in the same model bank.
3. **Run the query and average each spec's `loglik`** after skipping the initial warm-up period.
4. **Select the half-life with the highest mean `loglik`.**

This example flips the correlation between `x0` and `x1` from 0.9 to −0.5 at row 5,000 and evaluates five half-lives in a single pass:

```python
# Generate two columns whose correlation switches from 0.9 to -0.5 at row 5,000.
rng = np.random.default_rng(8)
n = 10_000
rho = np.where(np.arange(n) < 5_000, 0.9, -0.5)
a, b = rng.standard_normal((2, n))
pl.DataFrame({"x0": a, "x1": rho * a + np.sqrt(1 - rho**2) * b}).write_parquet("drift.parquet")

# 1 and 2. Build one ew_cov spec per half-life, emitting both mahal and loglik.
specs = [
    rp.spec.ew_cov(f"hl{h:.0f}", features=["x0", "x1"], half_life=h, stats=["mahal", "loglik"],
                   precision_prior=1e-6, mahal_quantiles=[0.99])
    for h in (10.0, 30.0, 100.0, 300.0, 3_000.0)
]
out = pl.scan_parquet("drift.parquet").rheon.fit_predict(specs).slice(1_000).collect()

# 3. Compare mean out-of-sample log-density and flag rate across half-lives.
for spec in specs:
    fields = pl.col(spec["name"]).struct
    mean_loglik, flagged = out.select(
        fields.field("loglik").mean(), (fields.field("mahal") > fields.field("mahal_q0.99")).mean()
    ).row(0)
    print(f"half-life {spec['name'][2:]:>5}: mean loglik {mean_loglik:.3f}, flagged {flagged:.1%}")
```

```text
half-life    10: mean loglik -2.471, flagged 2.8%
half-life    30: mean loglik -2.407, flagged 1.6%
half-life   100: mean loglik -2.395, flagged 1.3%
half-life   300: mean loglik -2.419, flagged 1.0%
half-life  3000: mean loglik -2.684, flagged 1.3%
```

A half-life of 100 rows achieves the highest mean `loglik` (`−2.395`). At 3,000 rows the covariance retains the old 0.9 correlation long after row 5,000, while at 10 rows sample noise degrades the inverse. Flag rates stay between 1% and 3% across all five specs, confirming why `loglik` is the right tuning metric.

## Key parameters

Configure these five `ew_cov` parameters to control Mahalanobis distance, adaptive flagging, and covariance tracking speed:

| parameter | default | effect |
|---|---|---|
| `stats` | `["mean", "std", "corr"]` | Include `"mahal"` for Mahalanobis distance and `"loglik"` for Gaussian log-density to tune `half_life`. |
| `precision_prior` | `None` | Positive ridge (in squared feature units) added to the co-moments so `mahal` and `loglik` invert cleanly from row 1; decays away over time. Required for both. |
| `mahal_quantiles` | `None` | List of quantile levels (such as `[0.99]`) emitting exponentially weighted online thresholds (`mahal_q0.99`). Requires `"mahal"` and refuses `window_size`. |
| `half_life` | required (or `lam`) | Controls how quickly the mean, covariance, and `mahal_quantiles` forget older observations. Tune by maximizing mean out-of-sample `loglik`. |
| `min_weight` | `len(features) + 1` (for `mahal`) | Minimum `weight_sum` before emitting statistics; rows below it emit null while the covariance warms up. |

## Check the result

Inject synthetic anomalies whose marginal values look normal and verify that `mahal` exceeds `mahal_q0.99`. Do not treat the ~1% flag rate at `mahal_quantiles=[0.99]` as proof of accuracy, because the quantile adapts to flag ~1% under any covariance—even a misconfigured one.

| what you see | what it means | what to do |
|---|---|---|
| `mahal` and `mahal_q0.99` are null on early rows | `ew_cov` is still in [warm-up](../GLOSSARY.md#warm-up-and-readiness) until `weight_sum` reaches `min_weight` | Filter on `>`, which skips nulls, or evaluate after warm-up |
| `ValueError` naming `mahal_quantiles` and `window_size` | `mahal_quantiles` decays over full history and cannot pair with a [hard window](../GLOSSARY.md#fitting-a-model) | Drop `window_size`, or apply a separate threshold to `mahal` |
| `ValueError` naming `precision_prior` | `mahal` and `loglik` invert the co-moment matrix, requiring a positive ridge | Pass a finite `precision_prior > 0` |
| Planted anomalies inside a ring or between clusters score low on `mahal` | Outliers near the global mean have small Mahalanobis distance on non-Gaussian shapes | Switch to tree-based anomaly detection in [Detect streaming anomalies](detect-streaming-anomalies.md) |

For ringed, multi-modal, or temporal sequence streams where distance from one center misses outliers, switch to [Detect streaming anomalies](detect-streaming-anomalies.md) (`half_space_trees` or `random_cut_forest`) or `gmm` in [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md).

## Next steps

Extend this workflow with these related guides and references:

- [Detect streaming anomalies](detect-streaming-anomalies.md) — isolate anomalies on ringed, multi-modal, or shingled sequence streams with `half_space_trees` and `random_cut_forest`.
- [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md) — flag low-density outliers across multiple Gaussian components.
- [`ew_cov` reference](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) — exact centered covariance updates, `precision_prior` scaling, and `loglik` formula.
- [Output fields for `ew_cov`](../OUTPUTS.md#ew_cov) — exact field types and null rules for `mahal`, `mahal_q*`, and `loglik`.
