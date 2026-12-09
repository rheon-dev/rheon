<!-- kind: how-to -->
# Flag joint outliers

Flag rows whose feature values look normal individually but form an unusual combination across columns. Choose between parametric Mahalanobis distance (`ew_cov`) for correlated unimodal clouds and tree-based streaming anomaly detectors (`half_space_trees` and `random_cut_forest`) for nonlinear, ringed, or multi-modal distributions where outliers can sit near the mean.

| detector | best for | key requirements & outputs | jump to |
|---|---|---|---|
| [`ew_cov`](../MODELS.md#ew_cov--exponentially-weighted-moments) (`mahal`) | Correlated, unimodal clouds where distance from the mean captures joint anomalies | Requires `precision_prior`; `O(k³)` per row for `k` columns. Writes `mahal`, built-in `mahal_quantiles` thresholds, and Gaussian `loglik` to tune `half_life`. | [Flag the rows far from the mean](#flag-the-rows-far-from-the-mean) |
| [`half_space_trees`](../MODELS.md#half_space_trees--streaming-half-space-trees-anomaly-detection) | Nonlinear or multi-modal streams when feature bounds are known and fixed memory matters | Bounded `score` in `[0, 1]`, weight-scale invariant, fixed state (`max_state_bytes` defaults to 256 KiB). Requires `limits` (omitted columns default to `(0, 1)`); withholds the first `window_rows` (250 by default). | [Flag rows that no mean and covariance describe](#flag-rows-that-no-mean-and-covariance-describe) |
| [`random_cut_forest`](../MODELS.md#random_cut_forest--robust-random-cut-forest-anomaly-detection) | Nonlinear or multi-modal streams with unknown feature ranges, or temporal patterns | Requires no feature bounds; supports `shingle_size=k` for multi-row sequence patterns. Keeps a FIFO ring of `tree_size` points per tree; accepts only `0` or `1` row weights. | [Flag rows that no mean and covariance describe](#flag-rows-that-no-mean-and-covariance-describe) |

## Prerequisites

Prepare the environment and input columns before configuring any detector:

- rheon installed with Polars, plus NumPy to generate the synthetic example streams.
- A stream with two or more numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads). For [`ew_cov`](../MODELS.md#ew_cov--exponentially-weighted-moments), Mahalanobis distance inverts the `k × k` covariance matrix on each row, taking `O(k³)` time for `k` columns.
- For `ew_cov`, a [half-life](../GLOSSARY.md#time) controlling how far back the mean and covariance reach ([Time and decay](../explanation/time-and-decay.md)). For `half_space_trees`, approximate feature ranges for `limits`.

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

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate two columns correlated at 0.9, an independent third column, and four joint outliers.
rng = np.random.default_rng(7)
n = 5_000
a, b, c = rng.standard_normal((3, n))
x0, x1 = a, 0.9 * a + np.sqrt(1 - 0.9**2) * b
planted = [1_500, 2_500, 3_500, 4_500]
x0[planted], x1[planted] = 1.5, -1.5
pl.DataFrame({"x0": x0, "x1": x1, "x2": c}).write_parquet("joint.parquet")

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

## Flag rows that no mean and covariance describe

Mahalanobis distance assumes anomalies lie far from a single center. When normal data forms a ring, manifold, or multiple separated clusters, an outlier can sit right at the global mean and earn the lowest `mahal` in the stream. [`half_space_trees`](../MODELS.md#half_space_trees--streaming-half-space-trees-anomaly-detection) and [`random_cut_forest`](../MODELS.md#random_cut_forest--robust-random-cut-forest-anomaly-detection) make no parametric assumption about shape: both measure how isolated each row is relative to recent rows and write an out-of-sample `score` (higher means more anomalous) before learning the row.

1. **Pick the tree detector that matches your stream.**
   - **`half_space_trees`** runs faster in fixed memory (`max_state_bytes` defaults to 256 KiB, and the default 10 trees of height 8 take ~82 KiB) and outputs a bounded `score` in `[0, 1]`. Supply each feature's expected range in `limits`, such as `{"u": (-5.0, 5.0)}`. Any column omitted from `limits` defaults to `(0, 1)`, and values outside the bounds fall to one side of every split. Its score is invariant to multiplying all weights by a positive constant.
   - **`random_cut_forest`** requires no `limits`, adapts to shifting feature scales through a FIFO ring of `tree_size` points per tree, and supports `shingle_size=k` to group `k` consecutive rows into one vector for temporal anomaly detection. Because trees count active points, usable row weights must be `0` or `1`.
2. **Pass the columns in `features` and set `seed`** so tree geometry stays deterministic across runs and state restores.
3. **Run the query and flag high `score` values,** for instance above a high quantile of prior scores. `half_space_trees` withholds scores during its first tumbling window of `window_rows` learned rows (250 by default, reporting `withheld_reason` `"below_warm_rows"`).

This example places points on a ring of radius 3 and plants four outliers at the empty origin `(0, 0)`, comparing both tree detectors against `ew_cov`'s Mahalanobis distance:

```python
# Generate points on a ring of radius 3 and plant four outliers at the empty center (0, 0).
rng = np.random.default_rng(4)
n = 5_000
angle = rng.uniform(0, 2 * np.pi, n)
u = 3 * np.cos(angle) + 0.2 * rng.standard_normal(n)
v = 3 * np.sin(angle) + 0.2 * rng.standard_normal(n)
center = [1_500, 2_500, 3_500, 4_500]
u[center], v[center] = 0.0, 0.0
pl.DataFrame({"u": u, "v": v}).write_parquet("ring.parquet")

# Run half_space_trees, random_cut_forest, and ew_cov side by side on the ring stream.
specs = [
    rp.spec.half_space_trees("hst", features=["u", "v"], limits={"u": (-5.0, 5.0), "v": (-5.0, 5.0)}, seed=1),
    rp.spec.random_cut_forest("rcf", features=["u", "v"], seed=1),
    rp.spec.ew_cov("mv", features=["u", "v"], half_life=1_000.0, stats=["mahal"], precision_prior=1e-6),
]
scored = pl.scan_parquet("ring.parquet").with_row_index("row").rheon.fit_predict(specs).collect().select(
    "row", hst=pl.col("hst").struct.field("score"), rcf=pl.col("rcf").struct.field("score"),
    mahal=pl.col("mv").struct.field("mahal"),
)
# Print the share of stream rows scoring higher than each planted center point.
higher = scored.with_columns((1 - pl.col(c).rank() / pl.col(c).count()).alias(c) for c in ("hst", "rcf", "mahal"))
for r in higher.filter(pl.col("row").is_in(center)).iter_rows(named=True):
    print(f"row {r['row']}: rows scoring higher: hst {r['hst']:.1%}, rcf {r['rcf']:.1%}, mahal {r['mahal']:.1%}")
```

```text
row 1500: rows scoring higher: hst 2.7%, rcf 0.4%, mahal 100.0%
row 2500: rows scoring higher: hst 4.1%, rcf 0.5%, mahal 100.0%
row 3500: rows scoring higher: hst 0.1%, rcf 0.3%, mahal 99.9%
row 4500: rows scoring higher: hst 0.1%, rcf 0.4%, mahal 99.9%
```

Both tree detectors isolate all four center points cleanly: `half_space_trees` ranks them in the top 5% (and top 0.1% on subsequent windows), and `random_cut_forest` puts every one in the top 0.5%. Because the ring's mean lies at `(0, 0)`, `mahal` ranks them as the least anomalous rows in the entire stream (99.9%–100.0% of rows score higher).

## Check that it worked

**Inject synthetic anomalies whose marginal values look normal and verify your detector isolates them.** For `ew_cov`, print each column's univariate z-score beside `mahal` and `mahal_q0.99`. Do not treat the ~1% flag rate at `mahal_quantiles=[0.99]` as proof of accuracy. Because the quantile adapts to the stream's own distances, roughly 1% of rows exceed it under any distribution—even when the covariance is misconfigured.

| what you see | what it means | what to do |
|---|---|---|
| `mahal` and `mahal_q0.99` null on early rows | `ew_cov` is still in [warm-up](../GLOSSARY.md#warm-up-and-readiness) until `weight_sum` reaches `min_weight` (number of features plus one by default) | filter on `>`, which skips nulls, or evaluate after warm-up |
| `ValueError` naming `mahal_quantiles` and `window_size` | `mahal_quantiles` decays over the full history and cannot pair with a [hard window](../GLOSSARY.md#fitting-a-model) | drop `window_size`, or apply an external threshold to `mahal` |
| `ValueError` naming `precision_prior` | `mahal` and `loglik` invert the co-moment matrix, requiring a positive ridge | set a finite `precision_prior > 0` |
| `half_space_trees` `score` null on early rows | no reference window exists until `window_rows` positive-weight rows arrive (`withheld_reason` `"below_warm_rows"`) | wait past the first `window_rows` rows, or shorten `window_rows` |
| `half_space_trees` misses anomalies on wide columns | columns omitted from `limits` default to `(0, 1)`, so out-of-range rows collapse onto boundary leaves | pass explicit `(lo, hi)` bounds in `limits` covering each feature's normal range |
| `random_cut_forest` refuses a weight or nulls after a gap | trees accept only `0` or `1` weights; with `shingle_size > 1`, a clock break clears the shingle buffer (`below_warm_rows`) | drop continuous weights (or switch to `half_space_trees`), and allow `shingle_size` consecutive rows after clock breaks |

See the API docstrings for [`ew_cov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov), [`half_space_trees`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.half_space_trees), and [`random_cut_forest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.random_cut_forest), and field tables in [OUTPUTS.md](../OUTPUTS.md#half_space_trees) and [`random_cut_forest` outputs](../OUTPUTS.md#random_cut_forest). For density-based anomaly flagging on clustered data, see [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md).
