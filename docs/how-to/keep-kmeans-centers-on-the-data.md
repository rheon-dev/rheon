<!-- kind: how-to -->
# Keep `kmeans` centers on the data

Keep streaming `kmeans` centers anchored to active clusters when old clusters disappear and new ones form (`init`, `dead_frac`, and `inertia`), switch to `gmm` when clusters differ in spread, and tune `eps` and `macro_link` for density-based `micro` clustering when cluster shapes or counts are unknown.

## Prerequisites

Prepare the environment, stream, and cluster choices before configuring `kmeans`, `gmm`, or `micro`:

- rheon installed with Polars, plus NumPy to generate the example streams.
- A clock-ordered Parquet file of numeric [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns scanned with `pl.scan_parquet`.
- A [half-life](../GLOSSARY.md#time) setting how quickly each cluster mean or summary forgets older rows ([Time and decay](../explanation/time-and-decay.md)).
- A target cluster count `n_clusters` for `kmeans` (or `n_components` for `gmm`), or a radius bound `eps` for density-based `micro` ([Clustering and classification](../models/clustering.md)).

## Re-place the center of a cluster that vanished

When a cluster stops receiving rows, its center retains its old coordinates while its accumulated weight decays by half every `half_life`. Once that share drops below `dead_frac`, `kmeans` drops the dead center and relocates it onto rows sitting far from every active center.

1. **Leave `init` at its default (`"lloyd"`).** This runs Lloyd's passes from ten k-means++ starts and picks the best solution. A single start can trap one center across two clusters. Once seeded that way, subsequent rows lie inside that center's radius and never split ([Seeding: a model that places its starting values](../explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values)).
2. **Choose `dead_frac` based on how quickly clusters turn over.** A center is relocated once its weight falls below `dead_frac` of an equal share (`1 / n_clusters`). For a completely silent cluster, that takes `log2(1/dead_frac)` half-lives — `4.3` half-lives at the default `0.05`, and `2` half-lives at `0.25`. Increase `dead_frac` (staying strictly below `0.5`) when clusters rotate faster.
3. **Construct the spec with `rheon.spec.kmeans`,** passing `n_clusters`, `half_life`, and `dead_frac`. Add `coef_every=0` to emit every center's coordinates on every row after learning that row.
4. **Stream the file with `pl.scan_parquet(...).rheon.fit_predict([km])`.**
5. **Expand fields with `.rheon.unnest([km])`.** Each row includes `cluster` (the nearest center before learning the row) alongside every center coordinate as `coef_cluster<j>_<feature>`.

This example simulates three spherical clusters and swaps the cluster at `(0, 6)` to `(6, 6)` at row 4,000. Fitting three centers at a half-life of `500` rows, it measures how fast the abandoned center reaches `(6, 6)` under three `dead_frac` values:

<details>
<summary>Generate synthetic input data (<code>swap.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate three clusters; at row 4,000, the cluster at (0, 6) disappears and a new one starts at (6, 6).
rng = np.random.default_rng(6)
n = 8_000
centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0], [6.0, 6.0]])
blob = rng.integers(0, 3, n)
blob[4_000:] = rng.choice([0, 1, 3], n - 4_000)               # retire cluster 2 and activate cluster 3
xy = centers[blob] + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}).write_parquet("swap.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp


# Euclidean distance from center j to coordinates (x, y) on each row.
def distance(j, x, y):
    return ((pl.col(f"coef_cluster{j}_x") - x) ** 2 + (pl.col(f"coef_cluster{j}_y") - y) ** 2).sqrt()


for dead_frac in (0.0, 0.05, 0.25):                           # 0 disables dead-center relocation; 0.05 is default
    # 2 and 3. Configure dead_frac and record center coordinates on every row.
    km = rp.spec.kmeans("km", features=["x", "y"], n_clusters=3, half_life=500.0,
                        dead_frac=dead_frac, coef_every=0)
    # 4 and 5. Run the stream and expand center coordinates into columns.
    out = pl.scan_parquet("swap.parquet").rheon.fit_predict([km]).rheon.unnest([km]).collect()
    # Identify the center tracking (0, 6) at row 3,999 and find when it arrives within 0.5 of (6, 6).
    j = min(range(3), key=lambda j: out.slice(3_999, 1).select(distance(j, 0.0, 6.0)).item())
    after = out.with_row_index("row").filter(pl.col("row") >= 4_000)
    moved = after.filter(distance(j, 6.0, 6.0) < 0.5)["row"][0]
    print(f"dead_frac {dead_frac}: center {j} reaches the new cluster at row {moved}")
```

```text
dead_frac 0.0: center 1 reaches the new cluster at row 6091
dead_frac 0.05: center 1 reaches the new cluster at row 6091
dead_frac 0.25: center 1 reaches the new cluster at row 5199
```

At `dead_frac=0.25`, dead-center relocation jumps center 1 straight onto the new cluster at row `5,199`. That is `2.4` half-lives after row `4,000` — slightly beyond the silent-cluster formula's `2` half-lives because center 1 absorbed a few distant rows while drifting. With `dead_frac` set to `0.0` or the default `0.05`, the center instead drifts gradually and arrives at row `6,091` before `4.3` half-lives elapse. Distant rows initially widen the nearest center's radius until the center starts pulling toward them. See *Far rows, split and merge* in [`kmeans`'s docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) for the exact rule.

## Watch fixed centers leave the data

You can pass fixed offline centers to `kmeans` to assign rows without learning. Because frozen centers never move, cluster assignments alone will not warn you when the underlying data shifts. Tracking `inertia / weight_sum` — the exponentially weighted mean squared distance of recent rows to their nearest center — reveals drift immediately.

1. **Pass `centers=[[...], ...]`,** one coordinate list per center in raw feature units. Setting `centers` fixes `n_clusters` to `len(centers)` and sets `learn=False`. Distances stay in raw feature units (matching scikit-learn's `KMeans.transform`) unless you pass `standardize=True`.
2. **Enable `emit_inertia=True`** (and optionally `emit_distances=True` to emit `dist_<j>` for every center beside the nearest center's `dist`).
3. **Divide `inertia` by `weight_sum` on each row.** Both fields are evaluated before learning the row, giving the recent mean squared distance to the active centers.
4. **Compare the ratio against its healthy baseline.** When `inertia / weight_sum` climbs and stays elevated, switch to adaptive learning by dropping `centers` and passing `n_clusters` and `dead_frac`.

This example compares frozen initial centers against an adaptive `dead_frac=0.25` spec on `swap.parquet` before and after the cluster swap at row `4,000`:

```python
# 1 and 2. Compare frozen pre-swap centers against adaptive centers (dead_frac=0.25), emitting inertia.
specs = [
    rp.spec.kmeans("fixed", features=["x", "y"], centers=[[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]],
                   half_life=500.0, emit_distances=True, emit_inertia=True),
    rp.spec.kmeans("learned", features=["x", "y"], n_clusters=3, half_life=500.0, dead_frac=0.25,
                   standardize=False, emit_inertia=True),
]
out = pl.scan_parquet("swap.parquet").rheon.fit_predict(specs).collect()

# 3. Print recent mean squared distance (inertia / weight_sum) before and after row 4,000.
print(f"{'row':<5} {'fixed':>6} {'learned':>8}")
for row in (3_999, 5_000, 6_000, 7_999):
    fixed, learned = (out.row(row, named=True)[name] for name in ("fixed", "learned"))
    print(f"{row:<5} {fixed['inertia'] / fixed['weight_sum']:>6.2f} {learned['inertia'] / learned['weight_sum']:>8.2f}")
```

```text
row    fixed  learned
3999    2.04     2.04
5000    9.67     9.43
6000   11.69     5.36
7999   11.79     2.10
```

Before row `4,000`, both specs sit near `2.04` (the theoretical mean squared distance `2` of unit-variance 2D Gaussian blobs). Once a third of rows shift to `(6, 6)` — at least `6` units from every fixed center — the frozen ratio climbs to `11.8` and stays stuck. The adaptive spec peaks briefly and returns to `2.10` once its center relocates near row `6,100`.

## Fit a mixture where the clusters differ in spread

`kmeans` assigns every row to its nearest center using Euclidean distance alone. When one cluster is much wider than its neighbor, points from the wide cluster that fall near the tight center are misassigned to the tight cluster. `gmm` fits an online Gaussian mixture via online EM, learning each component's covariance and assigning rows to the highest-likelihood component. It emits component probabilities (`p_<j>`) and per-row out-of-sample `loglik` as an anomaly score ([Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md)).

1. **Swap `kmeans(n_clusters=K)` for `gmm(n_components=K)`,** passing `seed` for deterministic starts. `gmm` initializes via full-buffer EM once buffered rows cleanly identify and separate all components.
2. **Read `cluster` and per-component probabilities `p_<j>` on each row.**

This example generates one tight cluster (spread `0.4`) beside a wide cluster five times its spread (`2.0`) and compares `kmeans` against `gmm`:

```python
# Simulate a tight cluster at (0, 0) (sd 0.4) beside a wide cluster at (3, 0) (sd 2.0).
rng = np.random.default_rng(14)
n = 6_000
truth = rng.integers(0, 2, n)
spread = np.where(truth == 0, 0.4, 2.0)[:, None]
points = np.where(truth[:, None] == 0, [0.0, 0.0], [3.0, 0.0]) + spread * rng.standard_normal((n, 2))
pl.DataFrame({"a": points[:, 0], "b": points[:, 1], "truth": truth}).write_parquet("spreads.parquet")

# Fit distance-based kmeans alongside covariance-aware gmm on the same stream.
inf = float("inf")
specs = [
    rp.spec.kmeans("kmeans", features=["a", "b"], n_clusters=2, half_life=inf),
    rp.spec.gmm("gmm", features=["a", "b"], n_components=2, half_life=inf, seed=0),
]
out = pl.scan_parquet("spreads.parquet").rheon.fit_predict(specs).collect().slice(1_000)
for name in ("kmeans", "gmm"):
    agree = (out[name].struct.field("cluster") == out["truth"]).mean()     # account for arbitrary cluster numbering
    print(f"{name}: {max(agree, 1 - agree):.1%} of the rows after the first 1,000 in their true cluster")
```

```text
kmeans: 82.7% of the rows after the first 1,000 in their true cluster
gmm: 96.9% of the rows after the first 1,000 in their true cluster
```

## Choose `micro`'s `eps`

When cluster shapes are non-convex or the cluster count is unknown, switch to density-based `micro` and tune `eps` — its single required parameter. `micro` compresses incoming rows into micro-cluster summaries, each storing a decayed weight, center, and radius (bounded by `max_clusters` and `max_state_bytes`). A summary absorbs a row only while its radius stays within `eps·√p` for `p` features, so one `eps` value means the same thing across dimensions. Under the default `standardize=True`, `eps` is measured in units of each feature's exponentially weighted standard deviation. Summaries become established once their weight reaches `beta_mu` times the stream's mean row weight (default `3`), and only established summaries link into clusters.

1. **Start around `0.07` for 2D non-convex shapes and around `0.3` for well-separated clusters in 20 dimensions.** On 20,000-row benchmarks, two moons (`eps=0.07`), concentric rings (`eps=0.1`), and five 20D Gaussians (`eps=0.3`) each achieved an adjusted Rand index of `1.000`.
2. **Construct the spec with `rheon.spec.micro`,** passing `features`, `half_life`, and `eps`.
3. **Run it over a sample stretch with `pl.scan_parquet(...).rheon.fit_predict([mc])`** and expand `mc` with Polars' `unnest("mc")`.
4. **Inspect `n_clusters`, `n_micro`, and `outlier` on the trailing rows.** `n_clusters` counts active clusters, `n_micro` counts active summaries, and `outlier` flags rows that no established summary absorbed.
5. **Increase `eps` if nearly every row is an `outlier`.** Overly tiny summaries never reach `beta_mu` before pruning removes them.
6. **Lower `eps` — or set `macro_link=2` — if `n_micro` matches your expected cluster count while `n_clusters` is smaller.** With `macro_link` unset, link distance derives from inter-summary spacing, causing coarse summaries to bridge separate clusters. Setting `macro_link=2` links only summaries whose radii physically touch.

This example simulates three spherical clusters of spread `0.3` spaced `5` units apart, comparing an overly small `eps` (`0.002`), a well-tuned one (`0.07`), and a coarse one (`0.3`, with and without `macro_link=2`):

```python
# Generate three spherical clusters (spread 0.3) spaced 5 units apart.
rng = np.random.default_rng(6)
n = 6_000
centers = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
xy = centers[rng.integers(0, 3, n)] + 0.3 * rng.standard_normal((n, 2))
pl.DataFrame({"a": xy[:, 0], "b": xy[:, 1]}).write_parquet("blobs3.parquet")

# 2 to 4. Fit each (eps, macro_link) combination and summarize the final 1,000 rows.
for eps, macro_link in ((0.002, None), (0.07, None), (0.3, None), (0.3, 2.0)):
    mc = rp.spec.micro("mc", features=["a", "b"], half_life=1_000.0, eps=eps, macro_link=macro_link)
    late = pl.scan_parquet("blobs3.parquet").rheon.fit_predict([mc]).collect().unnest("mc").tail(1_000)
    print(f"eps {eps}, macro_link {macro_link}: clusters {late['n_clusters'][-1]}, "
          f"summaries {late['n_micro'][-1]}, outliers {late['outlier'].mean():.0%}")
```

```text
eps 0.002, macro_link None: clusters 0, summaries 105, outliers 100%
eps 0.07, macro_link None: clusters 3, summaries 23, outliers 1%
eps 0.3, macro_link None: clusters 1, summaries 3, outliers 0%
eps 0.3, macro_link 2.0: clusters 3, summaries 3, outliers 0%
```

At `eps=0.002`, no summary reaches `beta_mu`, leaving every row flagged as an outlier. At `eps=0.07`, 23 fine summaries resolve all 3 clusters cleanly with a 1% outlier rate. At `eps=0.3`, each cluster collapses into one summary and automatic spacing links all 3 into 1 cluster — until `macro_link=2` separates them cleanly. On a benchmark of four clusters plus 5% uniform background noise across a box three times their span, `micro` flagged 94% of scattered points and only `0.3%` of true cluster members.

Poor values of `eps` show up directly in `micro`'s outputs:

| what you see | what it means | what to do |
|---|---|---|
| nearly every row flagged `outlier` with null `cluster` | `eps` is too small for summaries to reach `beta_mu` before pruning | increase `eps` |
| `n_micro` near expected clusters, but `n_clusters` is smaller | `eps` is too coarse, causing the derived link distance to bridge separate clusters | lower `eps`, or set `macro_link=2` |
| `TypeError` naming `eps` | required parameter `eps` was omitted | pass `eps`, starting from step 1's benchmarks |
| `ValueError` naming `eps` | `eps` is `0`, negative, or non-finite | pass a finite positive value |

## Key parameters

These settings control center seeding, dead-center relocation, drift tracking, and density clustering:

| parameter | default | effect |
|---|---|---|
| `init` (`kmeans`) | `"lloyd"` | runs Lloyd passes from ten k-means++ starts so one center does not straddle two clusters |
| `dead_frac` (`kmeans`) | `0.05` | relocates any center whose weight share drops below `dead_frac / n_clusters` (must be `< 0.5`) |
| `centers`, `emit_inertia` (`kmeans`) | `None`, `False` | freezes offline centers (`learn=False`) and emits `inertia` to monitor `inertia / weight_sum` drift |
| `eps` (`micro`) | required | maximum standardized radius (`eps·√p`) of each micro-cluster summary |
| `macro_link` (`micro`) | `None` | multiplier linking established summaries; set `2.0` to link only summaries whose radii touch |
| `beta_mu` (`micro`) | `3.0` | weight multiple required before a micro-cluster summary becomes established and links into clusters |

## Check that it worked

Set `coef_every=0` on `kmeans` to verify that every center tracks an active cluster and `inertia / weight_sum` returns to baseline after a cluster turnover. For `micro`, verify on a known segment that `n_clusters` matches the true count and in-cluster `outlier` rates stay near zero:

| what you see | what it means | what to do |
|---|---|---|
| a center lingers on an abandoned cluster for many half-lives | its decayed weight has not yet dropped below `dead_frac` of an equal share | increase `dead_frac` |
| a small active cluster loses its center whenever outliers arrive | any cluster with weight share below `dead_frac / n_clusters` counts as dead | lower `dead_frac` |
| one center covers two distinct clusters from the start | a single seeding start merged them, preventing split-merge from separating them | keep `init="lloyd"` |
| `ValueError` naming `dead_frac` | `dead_frac` is negative, non-finite, `>= 0.5`, or positive with `split_merge=0` | keep `dead_frac` below `0.5` and leave `split_merge` above `0` |

When clusters are elliptical or you need per-cluster probabilities and log-likelihood anomaly scores, switch to `gmm` ([Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md)); when shapes are non-convex or the cluster count is unknown, use `micro` above.

## Next steps

Extend this workflow with these related guides:

- [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md): online EM for clusters of unequal covariance and probability outputs.
- [Clustering and classification](../models/clustering.md): reference equations and update rules for `kmeans`, `gmm`, and `micro`.
- [`kmeans` output fields](../OUTPUTS.md#kmeans) and [`micro` output fields](../OUTPUTS.md#micro): complete schema for cluster IDs, distances, inertia, summaries, and outliers.
- [`rheon.spec.kmeans`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) and [`rheon.spec.micro`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro): full API parameter documentation including split-merge rules and `prune_every`.
