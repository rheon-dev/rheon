<!-- kind: how-to -->
# Cluster rows with a Gaussian mixture

Cluster streaming rows whose groups differ in weight, spread, or orientation with `gmm`. Select component counts and covariance shapes using out-of-sample `loglik`, inspect recovered mixture parameters with `bank.coef()`, and flag anomalous rows that no component explains.

## Prerequisites

Prepare the environment and feature scale before fitting `gmm`:

- rheon installed with Polars, plus NumPy to generate the example Parquet files.
- Clock-ordered numeric columns ([clock](../GLOSSARY.md#time)). Under the default `reg_covar="scale"`, `gmm` sizes its covariance floor to `1e-6` times each feature's start-buffer variance (`"diag"`, `"tied"`, `"full"`) or the mean variance (`"spherical"`). Small-scale series such as raw basis-point returns start without manual rescaling. Pass a numeric `reg_covar` to use scikit-learn's absolute variance floor.
- Familiarity with [`rheon.spec.gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm) and its equations in [MODELS.md](../models/clustering.md#gmm--a-gaussian-mixture-by-online-em).

## Fit the mixture and choose its shape

On each row, `gmm` emits the highest-likelihood component (`cluster`), per-component posterior probabilities (`p_<j>`), and the mixture log-density (`loglik`), all evaluated before learning that row. Because mean `loglik` is strictly out-of-sample, it compares different component counts and covariance shapes fairly on the same stream — higher values indicate a better density fit to unseen rows.

1. **Set `features` and `n_components`** to the columns and cluster count to evaluate.
2. **Choose `covariance_type`:** `"full"` (default) for arbitrarily tilted ellipses, `"diag"` for axis-aligned spreads, `"spherical"` for round clusters, or `"tied"` for one shared covariance matrix across all components. Under `"tied"`, rheon accumulates the shared covariance directly as the weighted sum of within-component covariances, keeping it numerically accurate even when cluster centers sit many orders of magnitude apart.
3. **Set `half_life`:** use `float("inf")` for stationary clusters, or a finite half-life so centers and covariances track drifting clusters.
4. **Pass `seed`** for reproducible EM initialization across runs.
5. **Run competing specs in one bank and compare mean `loglik` over identical post-warm-up rows.** Outputs remain null until full-buffer EM on the buffered initial rows cleanly identifies and separates all components.

This example simulates 6,000 rows from three differently shaped clusters (round tight, tilted diagonal, and flat) and injects 2% uniform outliers starting at row 5,000:

<details>
<summary>Generate synthetic input data (<code>mix.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate three clusters (weights 50%, 30%, 20%) with distinct shapes, plus 2% scattered outliers after row 5,000.
rng = np.random.default_rng(31)
n = 6_000
which = rng.choice(3, n, p=[0.5, 0.3, 0.2])
centers = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 4.0]])
covs = np.array([[[0.3, 0.0], [0.0, 0.3]], [[2.0, 1.8], [1.8, 2.0]], [[1.0, 0.0], [0.0, 0.1]]])
points = centers[which] + np.einsum("nij,nj->ni", np.linalg.cholesky(covs)[which], rng.standard_normal((n, 2)))
# Replace 2% of rows from row 5,000 onward with uniform points across [-6, 10] x [-6, 10].
odd = (np.arange(n) >= 5_000) & (rng.random(n) < 0.02)
points[odd] = rng.uniform(-6.0, 10.0, (odd.sum(), 2))
pl.DataFrame({"a": points[:, 0], "b": points[:, 1], "odd": odd}).write_parquet("mix.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 5. Fit 2, 3, and 4 full components alongside simpler 3-component shapes in one pass.
inf = float("inf")
shapes = [("full", 2), ("full", 3), ("full", 4), ("diag", 3), ("spherical", 3)]
specs = [
    rp.spec.gmm(f"{kind} {k}", features=["a", "b"], n_components=k, covariance_type=kind, half_life=inf, seed=0)
    for kind, k in shapes
]
out = pl.scan_parquet("mix.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Print each spec's start row and mean out-of-sample log-density across rows 1,000 to 4,999.
for spec in specs:
    fit = out[spec["name"]].struct
    started = out.filter(fit.field("loglik").is_not_null())["row"].min()
    if started is None:
        print(f"{spec['name']}: no fit on any row")
        continue
    print(f"{spec['name']}: first fit at row {started}, mean log-density {fit.field('loglik').slice(1_000, 4_000).mean():.3f}")
```

```text
full 2: first fit at row 128, mean log-density -3.643
full 3: first fit at row 128, mean log-density -2.992
full 4: no fit on any row
diag 3: first fit at row 256, mean log-density -3.222
spherical 3: first fit at row 128, mean log-density -3.323
```

Three full components achieve the highest log-density (`−2.992`). Two components underfit the three clusters, while `"diag"` and `"spherical"` miss the tilted covariance. Four full components never initialize because four clusters do not beat three by `delta_bic`, so rows from 128 onward report `withheld_reason` `"not_separated"`.

**Inspect fitted weights, means, and covariances with `bank.coef()`.** Each component's parameters appear as rows indexed by `cluster` and `term`:

```python
bank = rp.ModelBank([specs[1]])
bank.fit(pl.scan_parquet("mix.parquet"))
found = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
for r in found.iter_rows(named=True):
    a, b = round(r["a"], 2) + 0.0, round(r["b"], 2) + 0.0  # + 0.0 avoids printing "-0.0"
    print(f"{r['cluster']}: weight {r['weight']:.2f}, mean ({a:.2f}, {b:.2f}), "
          f"variances {r['cov_a_a']:.2f} and {r['cov_b_b']:.2f}, covariance {r['cov_a_b']:.2f}")
```

```text
0: weight 0.49, mean (-0.02, 0.00), variances 0.30 and 0.31, covariance 0.01
1: weight 0.30, mean (3.95, -0.04), variances 2.00 and 2.04, covariance 1.81
2: weight 0.21, mean (2.02, 4.02), variances 1.01 and 0.17, covariance -0.06
```

Every weight, mean, and variance recovers the planted mixture — including cluster 1's off-diagonal covariance (`1.81` vs. planted `1.8`). Components are ordered by descending weight at initialization and keep those indices throughout the run.

## Flag the rows that no component describes

Because `loglik` is computed before learning each row, points sitting far from every fitted component receive very low `loglik` values, turning `gmm` into a multi-modal density anomaly detector.

1. **Pick a cutoff from `loglik` over a clean reference stretch,** such as its `0.1%` quantile.
2. **Flag rows falling below that cutoff** with a Polars boolean condition.

This example calibrates the `0.1%` quantile on clean rows `1,000` through `4,999` and tests detection on rows `5,000` onward:

```python
# 1. Calibrate the 0.1% log-density cutoff on clean rows 1,000 to 4,999.
loglik = out["full 3"].struct.field("loglik")
threshold = loglik.slice(1_000, 4_000).quantile(0.001)

# 2. Flag rows below the cutoff from row 5,000 onward and compare with planted outliers.
late = out.slice(5_000).with_columns(flag=loglik.slice(5_000) < threshold)
caught = late.filter(pl.col("flag") & pl.col("odd")).height
print(f"threshold {threshold:.2f}: {late['flag'].sum()} rows flagged, {caught} of the {late['odd'].sum()} scattered rows")
```

```text
threshold -8.56: 14 rows flagged, 12 of the 15 scattered rows
```

The `−8.56` threshold catches `12` of the `15` scattered outliers with only two false alarms. The remaining three scattered points landed inside the normal clusters' support, where density alone cannot distinguish them from normal rows.

## Key parameters

Configure mixture component count, covariance geometry, initialization gates, and reproducibility with these core `gmm` parameters:

| parameter | default | effect |
|---|---|---|
| `n_components` | required | Number of Gaussian components fitted to the stream (at least `1`). |
| `covariance_type` | `"full"` | Component covariance shape: `"full"`, `"diag"`, `"spherical"`, or `"tied"`. |
| `reg_covar` | `"scale"` | Covariance diagonal floor: `"scale"` (`1e-6` times each feature's start-buffer variance for `"full"`, `"diag"`, `"tied"`, or `1e-6` times the mean variance for `"spherical"`), or a finite positive number in squared feature units. |
| `delta_bic` | `10.0` | Minimum BIC improvement required over `n_components - 1` components before initialization passes. |
| `n_init` | `1` | Number of k-means++ EM starts attempted during initialization; higher values reduce merged components. |
| `seed` | `None` (`0`) | Random seed controlling reproducible k-means++ initialization across runs. |

## Check the result

**Verify each spec's start row, mean `loglik`, and recovered parameters.** A well-matched mixture initializes within a few hundred rows, beats simpler covariance shapes on out-of-sample `loglik`, and recovers interpretable weights and means.

| what you see | what it means | what to do |
|---|---|---|
| `withheld_reason` `"not_separated"` on every row | the stream holds fewer distinct clusters than `n_components`, or clusters overlap too closely to pass `delta_bic` | lower `n_components`, or reduce `delta_bic` to require less separation evidence |
| `withheld_reason` `"not_identified"` on every row | a component's spread sits below `reg_covar` (under `"scale"`, below `1e-3` of its feature's start-buffer standard deviation), or the buffer cannot hold enough rows to initialize | check for constant or collinear features, lower a numeric `reg_covar`, or increase `max_state_bytes` |
| `withheld_reason` `"above_max_state_bytes"` | the initialization buffer hit `max_state_bytes` before passing start gates | increase `max_state_bytes`, or reduce `n_components` or feature count |
| `withheld_reason` `"ill_conditioned"` mid-stream | a component covariance (even with `reg_covar`) failed Cholesky factorization; on a positive-weight row `gmm` automatically resets to its start buffer to re-initialize (zero-weight rows report `"ill_conditioned"` without resetting) | inspect the stream for extreme spikes or singular features, or increase `reg_covar` |
| one component's weight decays toward `0` under finite `half_life` | that cluster stopped receiving rows | no action required; the component regains weight if rows return near it |
| one component spans two distinct clusters | initial EM merged them | increase `n_init` for more starting attempts and compare `loglik` |

For distance-only clustering without covariance matrices, switch to `kmeans` in [Keep `kmeans` centers on the data](keep-kmeans-centers-on-the-data.md). For single-Gaussian Mahalanobis screening, use [Flag joint outliers](flag-joint-outliers.md), or switch to non-parametric trees in [Detect streaming anomalies](detect-streaming-anomalies.md) when normal data are non-Gaussian.

## Next steps

Extend this workflow with related guides and references:

- [`gmm` in MODELS.md](../models/clustering.md#gmm--a-gaussian-mixture-by-online-em) — online EM equations, initialization criteria, and memory bounds.
- [`gmm` in OUTPUTS.md](../OUTPUTS.md#gmm) — exact field names, dtypes, and withholding rules.
- [Keep `kmeans` centers on the data](keep-kmeans-centers-on-the-data.md) — compare distance-based clustering and density micro-clusters.
- [Detect streaming anomalies](detect-streaming-anomalies.md) — detect non-Gaussian and sequence anomalies with `half_space_trees` and `random_cut_forest`.
