<!-- kind: reference -->
# Clustering and classification

Fourteen models assign each row to a cluster discovered from features alone or to a supervised class learned from a `label` column. Every assignment, distance, and class probability is computed strictly before learning the row so predictions remain out-of-sample. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`kmeans`](#kmeans--exponentially-weighted-k-means) | step | $O(K p)$ centers and per-row distances | decays center weights and scaler | refused | known count of roughly spherical clusters |
| [`gmm`](#gmm--a-gaussian-mixture-by-online-em) | step | $O(K p^2)$ covariances, $O(K p^3)$ | decays component weights & moments | refused | soft responsibilities or unequal elliptical clusters |
| [`micro`](#micro--density-based-clustering-any-shape) | step | $O(M p)$ micro-clusters, $O(M p)$ | decays micro-cluster weights | refused | arbitrary non-convex shapes, unknown count, or noise flags |
| [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) | accumulate | $O(C p^2)$ full or $O(C p)$ diag | decays per-class moments & shares | snapshot subtraction | supervised QDA, LDA, or naive Bayes (Gaussian, multinomial, Bernoulli, complement, categorical) |
| [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree) | step | leaf observers capped by `max_state_bytes` | refused (weights are importances) | refused | nonlinear piecewise classification boundaries |
| [`amf_classifier`](#amf_classifier--aggregated-mondrian-forest-classification) | step | $O(T \cdot N (k + C))$ nodes (default 64 MiB cap), $O(T \cdot \text{depth} \cdot (k + C))$ | refused (accumulates every row alike) | refused | nonlinear classification with calibrated probabilities from the first rows |
| [`hat_classifier`](#hat_classifier--hoeffding-adaptive-tree-classification) | step | leaf observers and ADWIN detectors capped by `max_state_bytes` | refused (drift detectors forget instead) | refused | class boundaries that move over the stream |
| [`sgt_classifier`](#sgt_classifier--stochastic-gradient-tree-classification) | step | leaf statistics and quantization bins capped by `max_state_bytes` | refused | refused | nonlinear class boundaries split by a test of the log-loss itself |
| [`arf_classifier`](#arf_classifier--adaptive-random-forest-classification) | step | trees, leaf observers and ADWIN detectors capped by `max_state_bytes` | refused (drift detectors forget instead) | refused | moving class boundaries, voted by a forest |
| [`knn_classifier`](#knn_classifier--nearest-neighbors-over-a-window) | solve | $O(W k)$ window rows, $O(W k)$ scan | decays each neighbor's weight | exact row or clock window (required) | class boundaries of any shape that move as fast as the window turns over |
| [`multinomial`](#multinomial--softmax-logistic-regression) | step | $O(C^2 k^2)$ information, $O(C^3 k^3)$ its factor | decays the information and the start's rows | refused | class probabilities linear in the features on the log-odds scale, with coefficients to read |
| [`ordinal`](#ordinal--ordered-classes-by-a-cumulative-link) | step | $O(m^2)$ Gram, $m = k + C - 1$; $O(m^3)$ a row | decays the rows' information | refused | classes with an order: ratings, grades, size bands |
| [`online_bagging_classifier`](#online_bagging_classifier--online-bagging-of-a-classifier) | step | `n_models` copies of the base, capped by `max_state_bytes` | the base's (`ew_class`, `sgd`, `ftrl`, `glm`); the trees refuse it | refused | a classifier you already use, steadier or following moving boundaries |
| [`online_boosting_classifier`](#online_boosting_classifier--online-boosting-of-a-classifier) | step | `n_models` copies of the base, capped by `max_state_bytes` | the base's (`ew_class`, `sgd`, `ftrl`, `glm`); the trees refuse it | refused | a classifier you already use that underfits |

### `kmeans` — exponentially weighted k-means

*API:* [`rheon.spec.kmeans`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) — *Rust:* [`cluster/kmeans.rs`](../../crates/rheon-core/src/cluster/kmeans.rs) — *Outputs:* [fields](../OUTPUTS.md#kmeans)

Exponentially weighted k-means clustering over numeric feature columns.

| property | specification |
|---|---|
| **Use when** | Cluster count `n_clusters` is fixed and clusters are roughly spherical; switch to [`gmm`](#gmm--a-gaussian-mixture-by-online-em) for elliptical soft clusters or [`micro`](#micro--density-based-clustering-any-shape) for arbitrary shapes. |
| **Inputs & outputs** | `features` (no `targets`) → `cluster`, `dist`, `dist_second`, `coef`, optional `dist_<j>` and `inertia`. |
| **Cost & state** | $O(K p)$ distance scan per row; $O(K p)$ center state (+ temporary `warm_rows` seeding buffer). |
| **Decay & window** | `half_life` decays center weights and standardization; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals `p + 1` (0 when fixed `centers` passed); withholds `below_warm_rows` during seeding (default 500 rows). |

Use `kmeans` when cluster count is known and clusters are roughly spherical: each row is assigned to the nearest of `n_clusters` centers before learning. Use [`micro`](#micro--density-based-clustering-any-shape) for arbitrary cluster shapes or unknown counts, and [`hmm`](regimes.md#hmm--which-regime-are-we-in) when cluster membership depends on the preceding row's regime.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans), and output fields in [OUTPUTS.md](../OUTPUTS.md#kmeans). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each center tracks the exponentially weighted mean of rows assigned to it (`ew_cov`'s mean recursion per cluster). For feature vector `x`, center `c_j`, and decayed cluster weight `n_j`:

```math
\begin{aligned}
j^* &= \arg\min_j \lVert x - c_j \rVert^2 && \text{(EW sd units; raw units when } \texttt{standardize=False}\text{)} \\
n'_j &= \lambda n_j && \text{(every other center)} \\
n'_{j^*} &= \lambda n_{j^*} + w, & c'_{j^*} &= c_{j^*} + \frac{w}{n'_{j^*}}(x - c_{j^*})
\end{aligned}
```

Three maintenance rules keep centers tracking live data: initial seeding, split-merge moves to capture clusters born after seeding, and dead-center re-placement when a cluster vanishes. Extreme outliers leave `n_j` and `c_j` unchanged and wait for a split-merge move. See *Seeding*, *Far rows, split and merge*, and *Dead centers* in the docstring's Notes.

Pass `centers` to assign rows against fixed centers without learning (`learn=False`, defaulting `standardize=False` and `min_weight=0`). Set `emit_distances=True` to emit distances `dist_0..dist_{k-1}` to every center, and `emit_inertia=True` to emit pre-row exponentially weighted `inertia` (weighted sum of squared distances to the nearest center). Set `emit_radius=True` to read each row against its cluster's spread. `radius` is the root of the cluster's weighted mean squared distance from its center, and `cluster_weight` is the weight it rests on. `dist_scaled` is `dist / radius`. `far` says whether the row is beyond the cut that keeps a row out of its cluster, which reads the typical cluster's radius. For a round Gaussian cluster, `dist_scaled²` is close to an `F(p, p·m)` draw, with `m` the cluster's effective number of rows. That is `cluster_weight` without decay, and about twice it at long half-lives. So `scipy.stats.f.sf(dist_scaled**2, p, p * m)` is a tail probability that carries the uncertainty of a radius read from few rows.

#### Example

**Capture a cluster that appears mid-stream via split-merge.** Three spherical clusters run through row `4,000`, when a fourth cluster appears. `n_clusters=4` reallocates a redundant center onto the new cluster:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate three spherical clusters, introducing a fourth cluster at row 4,000.
rng = np.random.default_rng(6)
n = 8000
centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0], [6.0, 6.0]])
blob = rng.integers(0, 3, n)                                  # three initial clusters
late = np.arange(n) >= 4000
blob[late] = rng.integers(0, 4, late.sum())                   # fourth cluster added from row 4,000
xy = centers[blob] + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}).write_parquet("blobs.parquet")

# Fit exponentially weighted k-means and inspect cluster counts before and after row 4,000.
km = rp.spec.kmeans("km", features=["x", "y"], half_life=1000.0, n_clusters=4, warm_rows=500)
label = pl.scan_parquet("blobs.parquet").rheon.fit_predict([km]).collect()["km"].struct.field("cluster")
for lo, hi in ((3000, 4000), (7000, 8000)):
    counts = label[lo:hi].value_counts().sort("cluster")
    print(f"rows {lo}-{hi - 1}: " + ", ".join(f"cluster {c}: {k}" for c, k in counts.iter_rows()))
```

```text
rows 3000-3999: cluster 0: 322, cluster 1: 164, cluster 2: 338, cluster 3: 176
rows 7000-7999: cluster 0: 237, cluster 1: 266, cluster 2: 255, cluster 3: 242
```

Before row `4,000`, clusters `1` and `3` split one blob (~`170` rows each). Once the fourth blob appears, split-merge moves cluster `3` onto it so all four clusters stay near a quarter of incoming rows.

#### See also

Guides and related models:

- Tune `init` and `dead_frac` in [Keep `kmeans` centers on the data](../how-to/keep-kmeans-centers-on-the-data.md).
- [`micro`](#micro--density-based-clustering-any-shape): arbitrary-shape density clustering with automatic cluster count and noise flags.
- [`hmm`](regimes.md#hmm--which-regime-are-we-in): temporal Gaussian regimes seeded with `kmeans`'s `init`.
- [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments): supervised Gaussian classes from a `label=` column.

#### Notes

**Buffered seeding and bounded warm-up.** Seeding collects `warm_rows` rows (or `warm_span` on the clock), places starting centers, and replays the buffer. The seeding buffer defaults to a `256 MiB` ceiling, and an explicit `max_state_bytes` replaces that bound directly (both below and above `256 MiB`). Past `512` buffered rows under decay, warm-up weight ageing switches to $O(1)$ per-row lazy power-of-two scaling so long warm-ups avoid quadratic work and subnormal underflow. See [Seeding](../explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values) for why `10` starts are evaluated by default, Fränti benchmark results, and per-group overhead.

**Parity with scikit-learn.** `init="lloyd"` matches scikit-learn's `KMeans(n_init=10)` on identical weighted rows, and `init="k-means++"` matches scikit-learn's `kmeans_plusplus` in distribution. Across hundreds of thousands of rows, streaming assignments match both ground-truth clusters and scikit-learn's `KMeans`.

### `gmm` — a Gaussian mixture by online EM

*API:* [`rheon.spec.gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm) — *Rust:* [`cluster/gmm.rs`](../../crates/rheon-core/src/cluster/gmm.rs) — *Outputs:* [fields](../OUTPUTS.md#gmm)

Streaming Gaussian mixture model fitted row by row via online expectation-maximization.

| property | specification |
|---|---|
| **Use when** | Observations come from a fixed count of Gaussian components differing in spread, orientation, or mixing weight and you need soft responsibilities; use [`kmeans`](#kmeans--exponentially-weighted-k-means) for hard spherical assignments. |
| **Inputs & outputs** | `features` (no `targets`), `n_components` → `cluster`, `loglik`, `dist`, `p_<j>`, `coef`. |
| **Cost & state** | $O(K p^3)$ per row (`"full"`) or $O(K p)$ (`"diag"`); $O(K p^2)$ covariances (+ offline EM startup buffer). |
| **Decay & window** | `half_life` decays component weights, means, and covariances; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; buffers offline EM until separation and convergence pass (`below_warm_rows`, `not_identified`, `not_separated`, `not_converged`, `above_max_state_bytes`). |

Use `gmm` when observations come from a fixed number of Gaussian clusters differing in weight, spread, or covariance orientation. Before learning each row, `gmm` emits component responsibilities, mixture log-density, and the most probable component. Use [`kmeans`](#kmeans--exponentially-weighted-k-means) when distance to nearest spherical centers suffices.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm), and output fields in [OUTPUTS.md](../OUTPUTS.md#gmm). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each component maintains an exponentially weighted mean and covariance updated with weight `w r_j`, using pre-row responsibilities (Cappé and Moulines' online EM in mean form) and diagonal regularization matrix $D$:

```math
\begin{aligned}
r_j &= \frac{\pi_j \mathcal{N}(x;\, \mu_j, \Sigma_j)}{\sum_l \pi_l \mathcal{N}(x;\, \mu_l, \Sigma_l)}, & \Sigma_j &= C_j + D \\
W'_j &= \lambda W_j + w r_j, & \mu'_j &= \mu_j + \frac{w r_j}{W'_j}(x - \mu_j) \\
C'_j &= \frac{\lambda W_j}{W'_j}\!\left(C_j + \frac{w r_j}{W'_j}(x - \mu_j)(x - \mu_j)^\top\right)
\end{aligned}
```

**Scale-relative covariance regularization (`reg_covar`).** Under the default `reg_covar="scale"`, $`D`$ is fixed from the start buffer as $`\mathop{\mathrm{diag}}\nolimits(10^{-6} \cdot \mathop{\mathrm{var}}\nolimits_f)`$ for `"full"`, `"diag"`, and `"tied"` (or $`10^{-6} \cdot \overline{\mathop{\mathrm{var}}\nolimits} \cdot I`$ for `"spherical"`), and k-means++ seeding scales distances by those buffer standard deviations. That keeps assignments and startup equivariant under per-feature rescaling and lets small-scale series (such as returns) start cleanly. Passing a positive float keeps scikit-learn's absolute floor $`D = \texttt{reg\_covar} \cdot I`$ in squared feature units (`reg_covar=1e-6` matches `sklearn.mixture.GaussianMixture`).

**Tied covariance.** Under `covariance_type="tied"`, all components share one pooled covariance matching the offline M-step `Σ_j W_j C_j / W` (`W = Σ_j W_j`). Because the scatter step is linear in `W_j C_j`, summing across components advances the shared covariance directly without storing per-component `C_j`:

```math
C'_W = \frac{\lambda W}{W'} C_W + \sum_j \frac{\lambda W_j}{W'_j} \frac{w r_j}{W'}(x - \mu_j)(x - \mu_j)^\top, \qquad \Sigma = C_W + D
```

Every term is a positive weighted outer product, avoiding subtraction cancellation regardless of cluster separation. Subtracting between-component scatter from total covariance instead retains error of order `(separation / σ)² ε`—losing all covariance digits when components sit `1e8` noise scales apart.

Before handoff, `gmm` buffers rows and runs offline EM whenever the buffer doubles. Online stepping opens once every component is identified, the fit beats `n_components − 1` by `delta_bic` (both on the buffer and on rows unseen by the previous try), and parameters stabilize between tries. See *The start* in the docstring's Notes for exact criteria.

#### Example

**Recover unequal mixture weights and component centers online.** Simulate two clusters (`65%` and `35%` weight) and read back fitted parameters from `bank.coef()`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two bivariate Gaussian clusters with 65/35 mixture weights.
rng = np.random.default_rng(1)
n = 4_000
far = rng.random(n) < 0.65
x = rng.standard_normal((n, 2)) * 0.5 + np.where(far[:, None], [4.0, 3.0], [0.0, 0.0])
pl.DataFrame(x, schema=["a", "b"]).write_parquet("pair.parquet")

# Fit a 2-component GMM with no decay and inspect learned weights and means.
gm = rp.spec.gmm("gm", features=["a", "b"], n_components=2, half_life=float("inf"))
bank = rp.ModelBank([gm])
bank.fit(pl.scan_parquet("pair.parquet"))
found = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
for r in found.iter_rows(named=True):
    a, b = round(r["a"], 1) + 0.0, round(r["b"], 1) + 0.0  # avoid printing "-0.0"
    print(f"weight {r['weight']:.2f} at ({a}, {b})")
```

```text
weight 0.66 at (4.0, 3.0)
weight 0.34 at (0.0, 0.0)
```

### `micro` — density-based clustering, any shape

*API:* [`rheon.spec.micro`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro) — *Rust:* [`cluster/micro.rs`](../../crates/rheon-core/src/cluster/micro.rs) — *Outputs:* [fields](../OUTPUTS.md#micro)

Streaming density-based clustering over numeric features by linking decayed micro-cluster summaries into arbitrary shapes.

| property | specification |
|---|---|
| **Use when** | Clusters have non-convex shapes (rings, moons), unknown count, or isolated noise points; use [`kmeans`](#kmeans--exponentially-weighted-k-means) when cluster count is known and spherical. |
| **Inputs & outputs** | `features` (no `targets`), `eps` → `cluster`, `dist`, `micro_id`, `outlier`, `n_clusters`, `n_micro`. |
| **Cost & state** | $O(M p)$ nearest-summary scan + periodic pruning/linking; at most `max_clusters` summaries ($O(M p)$ state). |
| **Decay & window** | `half_life` decays micro-cluster summary weights and feature scales; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals `p + 1`; `cluster` stays null until a summary reaches `beta_mu` times mean weight. |

Use `micro` when clusters are non-convex (rings, moons, filaments), their count is unknown, or isolated points should be flagged as noise. Clusters emerge, merge, and expire automatically as the stream evolves. Use [`kmeans`](#kmeans--exponentially-weighted-k-means) when cluster count is fixed and shapes are roughly spherical.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro), and output fields in [OUTPUTS.md](../OUTPUTS.md#micro). See [Choose `micro`'s `eps`](../how-to/keep-kmeans-centers-on-the-data.md#choose-micros-eps) for setting `eps` and diagnosing poor values. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Extending DenStream's micro-clusters with periodic linking, each *summary* stores a decayed weight `n`, center `c`, and RMS radius `ν`. A summary becomes *established* once its weight reaches `beta_mu` times the stream's mean row weight `w̄`. Distances are measured in units of each feature's exponentially weighted standard deviation floored by `scale_floor` (as in [`kmeans`](#kmeans--exponentially-weighted-k-means)). For `p` features, a row merges into a summary only if the resulting radius stays within `eps·√p`:

```math
\begin{aligned}
r^2(j, v) &= a \nu_j^2 + a b \lVert x - c_j \rVert^2, \qquad a = \frac{n_j}{n_j + v},\quad b = \frac{v}{n_j + v} \\
n_j &\leftarrow \lambda n_j \qquad \text{(every summary)} \\
j^* &= \begin{cases}
\text{nearest established summary}, & \text{if } r^2(j, \bar{w}) \le \text{eps}^2 p \\
\text{nearest non-established summary}, & \text{else if } r^2(j, \bar{w}) \le \text{eps}^2 p \\
\text{new summary at } x, & \text{otherwise}
\end{cases} \\
\nu_{j^*}^2 &\leftarrow \min\!\bigl(r^2(j^*, w),\; \text{eps}^2 p\bigr), \qquad c_{j^*} \leftarrow c_{j^*} + \frac{w}{n_{j^*} + w}(x - c_{j^*}), \qquad n_{j^*} \leftarrow n_{j^*} + w
\end{aligned}
```

Every `prune_every` clock units—or `max_rows_between_prunes` learned rows—weak summaries are pruned and established summaries within link distance `L` share a cluster ID. See *Pruning*, *The prune schedule*, and *The link* in the docstring's Notes.

#### Example

**Separate concentric rings and flag uniform background noise.** Two rings plus `5%` uniformly scattered noise are streamed through `micro`, evaluating the final `4,000` rows:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two concentric rings (radii 1 and 3) with 5% uniform background noise.
rng = np.random.default_rng(7)
n = 10000
ring = rng.integers(0, 2, n)                                  # 0 = inner ring (r=1), 1 = outer ring (r=3)
angle = rng.uniform(0.0, 2 * np.pi, n)
radius = np.where(ring == 0, 1.0, 3.0) + rng.normal(0.0, 0.1, n)
xy = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
# Replace 5% of rows with uniform noise over [-4, 4]^2.
noise = rng.random(n) < 0.05                                  # 5% uniform outliers
xy[noise] = rng.uniform(-4.0, 4.0, (noise.sum(), 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "ring": ring, "noise": noise}).write_parquet("rings.parquet")

# Cluster online with micro and inspect the final 4,000 rows.
mc = rp.spec.micro("mc", features=["x", "y"], half_life=3000.0, eps=0.07)
out = pl.scan_parquet("rings.parquet").rheon.fit_predict([mc]).collect().unnest("mc")
late = out.tail(4000)                                         # after summaries stabilize
# Report discovered cluster count and outlier rates by true region.
print(f"clusters: {late['n_clusters'][-1]}")
for name, ring_id in (("inner ring", 0), ("outer ring", 1)):
    rows = late.filter(~pl.col("noise") & (pl.col("ring") == ring_id))
    labels = rows.filter(~pl.col("outlier"))["cluster"].n_unique()
    print(f"{name}: {labels} label, {rows['outlier'].mean():.1%} flagged as noise")
print(f"scattered rows: {late.filter(pl.col('noise'))['outlier'].mean():.1%} flagged as noise")
```

```text
clusters: 2
inner ring: 1 label, 0.4% flagged as noise
outer ring: 1 label, 1.5% flagged as noise
scattered rows: 61.1% flagged as noise
```

Scattered rows that happen to fall directly onto a ring naturally join that ring's summaries and take its cluster ID.

#### See also

Related clustering and regime models:

- [`kmeans`](#kmeans--exponentially-weighted-k-means): fixed count of spherical clusters.
- [`hmm`](regimes.md#hmm--which-regime-are-we-in): temporal Gaussian regimes with learned transitions.

#### Notes

**Cluster persistence.** An idle summary lingers for `half_life · log2(n / (beta_mu · w̄))` clock units given its peak weight `n`. Each linked cluster uses the smallest summary ID in its component, keeping that ID until that summary decays away.

**Arbitrary shapes and outlier separation.** Over `20,000` rows (`half_life=3,000`), `micro` reaches ARI `1.000` on moons (`eps=0.07`), concentric rings (`0.1`), and five `20`-dimensional Gaussians (`0.3`), where `kmeans` fails on moons and rings. On four clusters with `5%` uniform noise in a `3×`-wide box (`40,000` rows, `half_life=2,000`, `eps=0.07`), `94%` of noise rows flagged `outlier` versus `0.3%` of cluster rows. (In the concentric-rings example, the `61%` rate reflects noise landing directly on the rings.) On four clusters where one stops mid-stream and a fifth appears (`half_life=1,000`), the new cluster received its ID within `31` rows.

### Keeping a covariance invertible: four words

Covariance matrices estimated from few rows are singular, yet density and Mahalanobis computations require an invertible matrix. Each model retains the regularization parameter name of its reference library:

| word | in | what it adds | does it fade? |
|---|---|---|---|
| `precision_prior` | `ew_cov`, `ew_class`, `hmm` | `ω I`, `ω = precision_prior · s` with `s` falling as rows arrive, to the co-moments (`hmm`'s states forget toward a prior and use it only where a feature has no pooled variance, or under `"tied"` and `learn=False`) | yes |
| `reg_covar` | `gmm` | under `"scale"` (default), `diag(1e-6 · var_f)` from the start buffer for `"full"`, `"diag"`, and `"tied"` (`1e-6 · mean(var_f) · I` for `"spherical"`); under a number, `reg_covar · I` as scikit-learn's `GaussianMixture(reg_covar=)` | no |
| `reg_param` | `ew_class` | the mix `(1 − reg_param) · C + reg_param · I`, as scikit-learn's `QuadraticDiscriminantAnalysis(reg_param=)` | no |
| `var_smoothing` | `ew_class` under `"diag"` | `var_smoothing · max_i (total variance)_i` to every class variance, as scikit-learn's `GaussianNB(var_smoothing=)` | no |
| `shrinkage` | `ew_cov`, `ew_class` | a pull toward a target, `(1 − s) C + s T`, `s` estimated (`"ledoit_wolf"`, `"oas"`) or given, `T = diag(C)` (default `shrinkage_target="diagonal"`), `μ I` (`"identity"`), or a custom PSD matrix | `s` is read afresh on each row |

`precision_prior` is a fading diagonal ridge (in squared feature units) that enables prediction from row `1` and washes out as data accumulate. The remaining parameters apply persistent regularization or dynamic shrinkage. Models supporting multiple regularizers refuse conflicting combinations on the same matrix (such as `reg_param` alongside `var_smoothing` or `shrinkage`).

<a id="ew_class--gaussian-classification-on-ew_cov-moments"></a>
### `ew_class` — Gaussian and naive Bayes classification

*API:* [`rheon.spec.ew_class`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class) — *Rust:* [`ewclass.rs`](../../crates/rheon-core/src/ewclass.rs) — *Outputs:* [fields](../OUTPUTS.md#ew_class)

Supervised classifier maintaining per-class exponentially weighted moments or counts: posterior predictive Student-t Gaussian classification (QDA, LDA, or Gaussian naive Bayes), or discrete naive Bayes over counts, indicators, or categories (`likelihood`).

| property | specification |
|---|---|
| **Use when** | You classify rows from a known `label` column with Gaussian QDA (`"full"`), LDA (`"tied"`), or Gaussian naive Bayes (`"diag"`), or with discrete naive Bayes (`"multinomial"`, `"bernoulli"`, `"complement"`, `"categorical"`); use [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree) for piecewise boundaries or [`hmm`](regimes.md#hmm--which-regime-are-we-in) for unlabeled regimes. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>`, `coef`. |
| **Cost & state** | Gaussian: $O(C p^3)$ Cholesky per row (`"full"`), $O(p^3)$ (`"tied"`), or $O(C p)$ (`"diag"`); discrete naive Bayes: $O(C p)$ (or $O(C \sum m_j)$ state for `"categorical"`). |
| **Decay & window** | `half_life` decays per-class moments, counts, and class shares; supports snapshot-based `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals `p + 1`; fading `precision_prior` or smoothing `alpha` enables prediction once a class is seen. |

Use `ew_class` to classify rows against a known `label` column with declared `classes`. Under the default `likelihood="gaussian"`, `covariance_type` selects quadratic discriminant analysis (`"full"`), linear discriminant analysis (`"tied"`), or Gaussian naive Bayes (`"diag"`), scored by each class's posterior predictive Student-t density (or scikit-learn's plug-in Gaussian when `reg_param` or `var_smoothing` is set). For count, binary, or integer-coded categorical features, set `likelihood` to `"multinomial"`, `"bernoulli"`, `"complement"`, or `"categorical"`. Use [`hmm`](regimes.md#hmm--which-regime-are-we-in) when regimes are unlabeled and sequential, and [`kmeans`](#kmeans--exponentially-weighted-k-means) for unsupervised clustering.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class), and output fields in [OUTPUTS.md](../OUTPUTS.md#ew_class). It takes `label` instead of `targets`. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each class `c` maintains an [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments) state (`n_c`, mean `μ_c`, and population centered covariance `C_c` without a `ddof` correction, matching `ew_cov(bias=True)`). With class share `π_c` and fading ridge `ω_c = precision_prior · s_c`, each row is classified by Bayes rule before updating its true class, each class scored by the density its rows predict for the next one:

```math
\begin{aligned}
\pi_c &= \frac{n_c}{\sum n}, \qquad \omega_c = \text{precision\_prior} \cdot s_c, \qquad M_c = C_c + \omega_c I, \qquad M = \sum \pi_c M_c \\
\kappa_c &= \frac{n_c^2}{\sum_{i \in c} w_i^2}, \qquad N = \frac{(\sum n)^2}{\sum_i w_i^2}, \qquad \delta = \frac{N}{\max\!\left(N - \sum \pi_c \tfrac{N}{\kappa_c},\; 1\right)} \\
M_P &= \sum \pi_c (\delta C_c + \omega_c I), \qquad P = \frac{N M_P + (p + 2) \mathop{\mathrm{diag}}\nolimits(M_P)}{N + p + 2}, \qquad P_{\text{tied}} = \frac{N M + (p + 2) \mathop{\mathrm{diag}}\nolimits(M)}{N + p + 2} \\
\tau_c &= e^{u} \;\text{at}\; \kappa_c t_c e^{-u} - (\kappa_c - 1) - 3u = 0, \qquad t_c = \mathop{\mathrm{mean}}\nolimits_i \frac{C_{c,ii}}{\sum \pi_{c'} C_{c',ii}} \\
\nu_c &= \kappa_c + p + 1, \quad S_c = \frac{\kappa_c M_c + (p + 2) \tau_c P}{\nu_c}\left(1 + \tfrac{1}{\kappa_c}\right) \;(\texttt{"full"}) \\
\nu &= \max\!\left(N - \sum \pi_c \tfrac{N}{\kappa_c},\; 0\right) + 3, \quad S_c = \frac{(N + p + 2) P_{\text{tied}}}{\nu}\left(1 + \tfrac{1}{\kappa_c}\right) \;(\texttt{"tied"}) \\
q_c &= \frac{N \pi_c + 1/C}{N + 1}, \qquad \ell_c = \ln q_c + \ln t_{\nu_c}(x;\, \mu_c, S_c) \\
p_c &= q_c \;\text{for a class not yet seen, the rest divided by}\; \exp(\ell_c), \qquad \text{class} = \arg\max_c p_c \\
n_c &\leftarrow \lambda n_c + w \cdot \mathbf{1}[y = c], \qquad \mu_c, C_c \leftarrow \text{weighted Welford on the row's own class} \\
s_c &\leftarrow s_c \frac{\lambda n_c}{\lambda n_c + w} \quad \text{(on the row's own class, and } 1 \text{ on its first row)}
\end{aligned}
```

`"diag"` is `"full"` at one feature, a feature at a time.

**The first rows.** Plugging running moments directly into a Gaussian density treats noisy early estimates as exact truth. While a class has few rows, its sample covariance can collapse along some direction and assign the true class near-zero probability. `t_ν` is each class's posterior predictive density, a multivariate Student t averaging the Gaussian over means and covariances consistent with the class's rows (Murphy, 2007, *Conjugate Bayesian analysis of the Gaussian distribution*). It stays wide when a class has few rows and converges smoothly to the Gaussian as rows accumulate, with no hard switch. Under `"full"`, the inverse-Wishart prior carries $\nu_0 = 2p + 1$ degrees of freedom and scale matrix $(p + 2)\tau_c P$, where $P$ debiases the pooled scatter by $\delta$. So the prior weighs $p + 2$ rows, and for a class spread like the pool the scale matrix averages $\mathbb{E}[S_c] = \Sigma(1 + 1/\kappa_c)$ at every number of rows and features. A class of one row, which shows no scatter, is scored at the scale $2\tau_c P$ with $\nu_c = p + 2$. Degrees that did not grow with $p$ would score a class of few rows about $p$ times too wide, and it would lose its own rows to the older classes. Under `"tied"`, all classes share one pooled matrix, so its width favors none of them. It keeps the weakest prior with a finite mean, $\nu_0 = p + 2$ ($\nu = N - \text{means} + 3$), whose heavier tails temper the first rows. The spread factor `τ_c` carries 3 rows of prior toward the pool on its log scale so tight and wide classes shrink symmetrically. On heavy-tailed or skewed features it adds noise: at a half-life of 20 and 12 lognormal features, `"full"` has a log loss from row 200 onward of 1.32 with it versus 1.17 without. A declared class not yet seen keeps `1/C` of one row's share regardless of features. `"diag"` applies the $p = 1$ prior ($\nu_0 = 3$, scale $3\tau_c P_{ii}$, $\nu_c = \kappa_c + 2$) independently to each feature, so `"full"` and `"diag"` agree identically at $p = 1$, while `"diag"` still assumes independent features and stays overconfident when features are correlated.

**A far row.** The class with the fewest rows has the density with the heaviest tails, so a row far from every class goes to it. With 3,000 rows of two classes of 2 features, one at 3% of them, a row 10 standard deviations out gives the rare class 0.9995 under `"full"`. A wild value that is learned widens the matrix the classes share, and so every class's, until it decays. Over the 200 rows after one of 1e4, at 3 features and a half-life of 100, 50% are called rightly, as many as by the plug-in Gaussians, at half their log loss. `"tied"` moves by less than half a point. Winsorize features that can do this first.

**Priors and regularization.** Pass `priors` (a list aligned with `classes` or a dict keyed by class name) to override empirical class shares `π_c`. For persistent regularization, pass `reg_param` in `[0, 1]` for `(1 - reg_param) · C_c + reg_param · I`. Under `covariance_type="diag"`, pass `var_smoothing` to add `var_smoothing · max_i total_var_i` via the law of total variance. Setting either regularizer defaults `precision_prior` to `0.0`. It also scores each class by scikit-learn's Gaussian at the running moments, `ln π_c − ½ ln det M_c − ½ (x − μ_c)ᵀ M_c⁻¹ (x − μ_c)`. That score is overconfident on a class's first rows, and a class not yet seen has `0`.

**Discrete naive Bayes (`likelihood`).** Gaussian naive Bayes is `covariance_type="diag"`, the default `likelihood="gaussian"`. For features that are counts, indicators or categories, `likelihood` selects scikit-learn's other four naive Bayes estimators. Each class keeps decayed weighted counts, `N_c = λ n_c` and `S_cj = λ n_c μ_cj`, held in mean form like a `"diag"` class's means. So the fit at a row is exact. It is the estimator of the same name fitted on every learned row before it, each weighted by its weight times `0.5 ** (age / half_life)`. `alpha` (the count each slot starts with, default `1`), `binarize` and `norm` are scikit-learn's. With `π_c` the class share (or `priors`) and `p` features:

```math
\begin{aligned}
\texttt{"multinomial"}:\quad \ell_c &= \ln \pi_c + \textstyle\sum_j x_j \left[\ln(S_{cj} + \alpha) - \ln(\sum_i S_{ci} + \alpha p)\right] \\
\texttt{"bernoulli"}:\quad \ell_c &= \ln \pi_c + \textstyle\sum_j \left[b_j \ln(S_{cj} + \alpha) + (1 - b_j) \ln(N_c - S_{cj} + \alpha)\right] - p \ln(N_c + 2\alpha), \quad b_j = \mathbf{1}[x_j > \texttt{binarize}] \\
\texttt{"complement"}:\quad \ell_c &= -\textstyle\sum_j x_j L_{cj}, \quad L_{cj} = \ln \frac{r_{cj}}{\sum_i r_{ci}}, \quad r_{cj} = \sum_{c'} S_{c'j} - S_{cj} + \alpha \quad (\texttt{norm}: L_{cj} / \textstyle\sum_i L_{ci}) \\
\texttt{"categorical"}:\quad \ell_c &= \ln \pi_c + \textstyle\sum_j \left[\ln(S_{c,j,x_j} + \alpha) - \ln(N_c + \alpha m_j)\right]
\end{aligned}
```

`"multinomial"` and `"complement"` read counts or frequencies at `0` or above (a tf-idf weight is one); `"complement"` reads no class prior, as scikit-learn's does with two or more classes. `"categorical"` reads codes `0` to `m_j − 1`, with `n_categories=[m_1, …, m_p]` declared up front, so its state is bounded before the first row. A row a likelihood cannot read (a count below `0`, or a value that is not one of its feature's codes) is withheld as `feature_negative` or `feature_not_a_category` and teaches nothing. `coef` holds each class's mean of what it counts, one entry per category under `"categorical"` (named `<feature>=<code>`). Each class keeps `24 k'` bytes, `k' = p` (or `Σ m_j` under `"categorical"`), and about `100` bytes besides; a window adds `16 k'` a class and its stored copies. The classes are held to `max_state_bytes`, by default the larger of `256 KiB` and what `"multinomial"` holds at the same width.

**Covariance shrinkage (`shrinkage`, `shrinkage_target`).** On `"full"` or `"tied"` covariances, setting `shrinkage` to `"ledoit_wolf"`, `"oas"`, or a fixed weight in `[0, 1]` shrinks each class covariance (or the pooled covariance under `"tied"`) before `precision_prior` is added. Under the default `shrinkage_target="diagonal"`, the target is $\mathop{\mathrm{diag}}\nolimits(C_c)$ and shrinkage intensity is estimated on the off-diagonal entries of the correlation matrix, excluding diagonal self-variance and trace terms. That keeps the discriminant equivariant under per-feature rescaling. At two or three strongly correlated features, shrinkage can still move correlations slightly farther from the truth than no shrinkage. Pass `shrinkage_target="identity"` for eigenvalue shrinkage toward $\mu_c I$ when features share units, or pass a custom PSD matrix with a fixed float `shrinkage`.

#### Example

**Match the oracle Bayes classifier out-of-sample.** Three Gaussian classes with distinct spreads are classified online and evaluated on the final `5,000` rows against the true Bayes decision rule:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate three bivariate Gaussian classes with distinct per-class spreads.
rng = np.random.default_rng(8)
n = 6000
means = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]])
spread = np.array([[1.0, 0.6], [0.6, 1.0], [0.8, 0.8]])        # per-class standard deviations
label = rng.integers(0, 3, n)                                 # balanced class draws
xy = means[label] + rng.standard_normal((n, 2)) * spread[label]
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "kind": np.array(["a", "b", "c"])[label]}).write_parquet("classes.parquet")

# Evaluate online QDA strictly out-of-sample over the last 5,000 rows.
cl = rp.spec.ew_class("cl", features=["x", "y"], label="kind", classes=["a", "b", "c"],
                      precision_prior=0.1, half_life=float("inf"))
scored = pl.scan_parquet("classes.parquet").rheon.fit_predict([cl]).collect().unnest("cl").tail(5000)
print(f"classed right, out-of-sample: {(scored['class'] == scored['kind']).mean():.3f}")
# Compare against the oracle Bayes rule knowing exact means and spreads.
z = (xy[:, None, :] - means[None]) / spread[None]             # standardized residuals under true parameters
best = np.argmax(-0.5 * (z**2).sum(axis=2) - np.log(spread).sum(axis=1), axis=1)
print(f"the Bayes rule, on the same rows: {(best == label)[-5000:].mean():.3f}")
```

```text
classed right, out-of-sample: 0.857
the Bayes rule, on the same rows: 0.860
```

Online QDA reaches `85.7%` out-of-sample accuracy versus `86.0%` for the oracle Bayes rule.

#### See also

Guides and related models:

- Choose `covariance_type`, `window_size`, and `embargo` in [Choose a covariance type](../how-to/choose-a-covariance-type.md).
- [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments): single-population running moments backing each class.
- [`hmm`](regimes.md#hmm--which-regime-are-we-in): unsupervised Gaussian regimes with state transitions.
- [`kmeans`](#kmeans--exponentially-weighted-k-means): unsupervised spherical clustering.

#### Notes

**Bayes-rate convergence and calibration.** On `200,000` rows of three `6`-dimensional Gaussian classes (shares `0.5`, `0.3`, `0.2`, distinct covariances), second-half accuracy stays within `0.01` of the Bayes rate and every probability bin calibrates within `0.03` of observed class frequency.

### `hoeffding_tree_classifier` — incremental classification tree

*API:* [`rheon.spec.hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier) — *Rust:* [`hoeffding_tree_classifier.rs`](../../crates/rheon-core/src/hoeffding_tree_classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#hoeffding_tree_classifier)

Incremental decision tree classifier (Domingos and Hulten's Very Fast Decision Tree, VFDT) growing axis-aligned splits from per-feature Gaussian observers under a fixed memory cap.

| property | specification |
|---|---|
| **Use when** | Supervised class boundaries are nonlinear or piecewise (such as checkerboards or thresholds); use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) for Gaussian classes or exponential forgetting. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>`, and `n_replaced` under `emit_n_replaced=True` (no `coef`). |
| **Cost & state** | $O(\text{depth} + k)$ routing and Gaussian observer update; active leaf observers capped by `max_state_bytes` (default 256 KB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size` (a weight is an importance: Kish's $W^2/\sum w^2$ is a split's evidence); `alternate_share` adapts to a change of concept by replacing a subtree whose error rose. |
| **Warm-up & gates** | Default `min_weight=0`; splits every `grace_period` effective rows ($W^2 / \sum w^2$) under Hoeffding bound (`info_gain`, `gini`, or `hellinger`). |

Use `hoeffding_tree_classifier` on a `label` column with declared `classes` when decision boundaries are nonlinear or piecewise. Use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) when classes are well modeled by Gaussian moments or require exponential forgetting.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#hoeffding_tree_classifier). It takes `label` instead of `targets` and refuses decay and hard windows.

**What a weight means to a split.** Under the default `merit_preprune = True` a weight is an importance, as in [`hoeffding_tree_regressor`](forecasting-and-trees.md#hoeffding_tree_regressor--incremental-regression-tree). The bound's $n$, `grace_period`, and `nb_threshold` all read Kish's effective sample size $W^2 / \sum w^2$ of the rows the leaf's observers saw. Multiplying every weight by a constant moves no split or prediction, and at unit weights $n$ is the row count. A row of class `c` updates every feature's class-`c` observer at one weight, so one $\sum w^2$ per class serves them all. Under `merit_preprune = False` the tree reads weights as river's counts, for parity with river.

#### The update

**Routing and leaf prediction.** Each row routes from the root (`x[f] <= threshold` left) to a leaf and emits `class` and `p_<label>` before learning. Each active leaf tracks class weights `n_c`, per-class squared-weight sums $W_{2,c} = \sum w^2$, and per-`(feature, class)` Gaussian observers `(W, mean, S, min, max)`. Each observer uses the reliability-weights variance $S / (W - W_2 / W)$ (matching `numpy.cov(aweights=...)`, or $S / (W - 1)$ under `merit_preprune=False`, where both agree at unit weights). `"majority"` predicts class shares $s_c = n_c / \sum n$, while `"naive_bayes"` switches from shares to Gaussian naive Bayes once the leaf's observed Kish size (or raw leaf weight under `merit_preprune=False`) reaches `nb_threshold`.

**Adaptive Brier-optimal leaf mixing.** The default `leaf_prediction="adaptive"` mixes class shares $`s`$ and naive Bayes probabilities $`b`$ as $`s + a (b - s)`$, where $`a = \mathop{\mathrm{clamp}}\nolimits(A / B, 0, 1)`$, $`A = \sum w \langle b - s, e_y - s \rangle`$, and $`B = \sum w \lVert b - s \rVert^2`$ over the leaf's prior rows ($`e_y`$ is the one-hot class vector and $`a = 0`$ while $`B = 0`$). That slope $`a`$ minimizes the leaf's cumulative out-of-sample Brier score $`\sum w \sum_c (p_c - [c = y])^2`$. A leaf with no evidence predicts its shares, the lean grows with evidence, and `class` is the argmax of the mixture. Because following the leader on quadratic loss has logarithmic regret ($`4 w_{\max}(1 + \ln(B_T / B_1))`$), the mixture tracks the better of shares and naive Bayes while rewarding calibrated probabilities. Under `merit_preprune=False`, `"adaptive"` follows river's rule instead and picks whichever model has higher prior leaf accuracy.

**Sparse zero-inflated features (hurdle scoring).** Under `merit_preprune=True`, naive Bayes scores only features where every seen class has positive variance, preventing a one-row class from winning on its prior alone. Whenever a leaf has seen both exact zeros and nonzero values on a feature, it scores that feature as a two-part hurdle. Letting $n$ be a class's observed weight, $d = W_{2,c}/n$ its mean row weight, $(n_+, \mu_+, S_+)$ its nonzero weight, mean, and sum of squares, and $\bar v$ the leaf's pooled nonzero variance:

```math
\begin{aligned}
p &= \frac{n_+ + d}{n + 2d}, \qquad \ln P(x = 0) = \ln(1 - p) \\
\ln P(x \ne 0) &= \ln p + \ln \mathcal N\!\left(x;\ \mu_+,\ \frac{S_+ + 5 d \bar v}{n_+ - d + 5 d}\right)
\end{aligned}
```

At unit weights, $p$ is Laplace's $(n_+ + 1)/(n + 2)$ (matching scikit-learn's `BernoulliNB(alpha=1)`), and the variance shrinks toward $\bar v$ with five rows of prior weight. When every nonzero value is constant (such as a `0`/`1` indicator), only the firing rate enters the score. Opting into `nb_prior="two_part"` (with `nb_prior_odds`, default `1.0`) replaces Laplace's rate with a spike-and-slab prior mixing the leaf's pooled rate $\hat q = (N_+ + d_{\text{leaf}})/(W + 2 d_{\text{leaf}})$ against a class-specific $\mathop{\mathrm{Beta}}\nolimits(1, 1)$ rate using effective counts $k_+ = n_+ / d$ and $k_0 = (n - n_+) / d$. That keeps sparse uninformative columns near-invariant without adding leaf state. Hurdle statistics take $24C + 4$ bytes per mixed feature on first zero/nonzero mix, so dense streams allocate nothing and keep plain Gaussian naive Bayes to the bit. If a feature's log-density overflows to `-inf` for every seen class on a row, that feature is skipped. If no finite score remains, the leaf falls back to majority shares.

**Causal observer clipping.** Under `merit_preprune=True`, once a feature has seen at least two classes and pooled Kish effective size exceeds `3`, incoming values entering class observers are causally clipped to the pre-row pooled mean plus or minus its predictive Student-$`t`$ span (converging smoothly to $`\pm 4\ \text{sd}`$). That stops an isolated outlier or heavy tail from inflating one class's variance into a phantom split while leaving clean Gaussian leaves untouched. The hurdle statistics take each nonzero value clipped the same way, to the span of the nonzero values before it. So an outlier leaves the same mark before the feature's first zero as after it. A rare value is not taken for an outlier because the zeros around it are many.

**Incremental split schedule and null-split test.** Split attempts fire whenever the incremental Kish effective size since the last attempt, $(W - W_{\text{at}})^2 / (W_2 - W_{2,\text{at}})$, reaches `grace_period` (or learned weight since the last attempt when `merit_preprune=False`). The Hoeffding bound itself reads the whole leaf's observed Kish size $n = W^2 / W_2$. Each feature evaluates `n_splits` evenly spaced Gaussian-CDF thresholds under `"info_gain"`, `"gini"`, or `"hellinger"` (binary only). With `merit_preprune=True`, those thresholds span pooled $\text{mean} \pm 3\ \text{sd}$ clipped to observed $[\min, \max]$. Without `merit_preprune`, they span observed $[\min, \max]$ directly:

```math
\begin{aligned}
\varepsilon &= \sqrt{\frac{R^2 \ln(1 / \delta)}{2 n}}, \qquad n = \frac{W^2}{W_2}, \qquad R = \begin{cases} 1 - 1 / \max(\text{classes seen}, 2), & \texttt{"gini"} \\ \sqrt{2}, & \texttt{"hellinger"} \\ \log_2(\max(\text{classes seen}, 2)), & \texttt{"info\_gain"} \end{cases} \\
\text{split when} &\quad \text{beats\_null}(\text{best}) \;\wedge\; \bigl(\neg\text{beats\_null}(\text{second}) \;\lor\; G(\text{best}) - G(\text{second}) > \varepsilon \;\lor\; \varepsilon < \tau\bigr)
\end{aligned}
```

With `merit_preprune=True`, the null split at merit `0.0` competes on every attempt, so ties on uninformative features never split once $\varepsilon < \tau$, and an informative winner does not have to clear $\varepsilon$ over a runner-up that fails the null check. Under the default `split_test="class_means"`, `beats_null` runs a one-way ANOVA $F$-test across the feature's per-class Gaussian observers, scaling each class by its Kish size $n_c = W_c^2 / W_{2,c}$ and testing $F(m - 1, \sum_c (n_c - 1))$ at Bonferroni level $\delta / k$ across $k$ features. The gate passes if that test rejects equal class means or if $G > \varepsilon$, keeping Hoeffding as the fallback for spread-only splits. Setting `split_test="hoeffding"` uses $G > \varepsilon$ alone. Setting `merit_preprune=False` follows river's rule: no null candidate, unclipped class observers, min-max thresholds, and range `1` for `"gini"` and `"hellinger"`. All transcendentals (`erf`, `log`, `log2`, `exp`, and the $F$ survival function's incomplete beta) route through pure-Rust `libm` so trees and saved states stay the same to the bit across platforms.

#### Example

**Separate a checkerboard boundary that linear and Gaussian classifiers miss.** Class `"a"` occupies opposite quadrants of `(x0, x1)` and class `"b"` occupies the remaining two:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a 2D quadrant checkerboard boundary over Gaussian features.
rng = np.random.default_rng(12)
n = 4_000
x0, x1 = rng.standard_normal((2, n))
kind = np.where((x0 > 0.35) == (x1 > 0.35), "a", "b")
df = pl.DataFrame({"x0": x0, "x1": x1, "kind": kind})

# Fit an incremental Hoeffding tree and measure accuracy on the last 1,000 rows.
tree = rp.spec.hoeffding_tree_classifier(
    "tree", features=["x0", "x1"], label="kind", classes=["a", "b"],
    grace_period=50.0, delta=1e-4,
)
scored = rp.ModelBank([tree]).fit_predict(df).unnest("tree").tail(1_000)
print(f"classed right, out-of-sample: {(scored['class'] == scored['kind']).mean():.3f}")
```

```text
classed right, out-of-sample: 0.991
```

#### Notes

**Drift adaptation by capped alternate subtrees.** The tree never forgets: after the concept changes, its leaves keep the old rows' class weights and its splits stay where the old concept put them. With `alternate_share` set (a share of `max_state_bytes` in $(0, 1)$; default none), each node of the tree, branches and leaves, watches the error $`e \in \{0, 1\}`$ of the read from below it (defined below) on the rows that pass it. The watch keeps two weighted means: of the rows before a cut, and of the rows since. The cut moves to the newest row whenever that lowers the earlier part's upper Hoeffding bound. A rise is flagged when

```math
\bar e_{\text{after}} - \bar e_{\text{before}} > 0 \quad\text{and}\quad (\bar e_{\text{after}} - \bar e_{\text{before}})^2 \ \ge\ \tfrac12 \ln\tfrac{1}{\delta_d} \left(\frac{1}{n_{\text{before}}} + \frac{1}{n_{\text{after}}}\right),
```

with each part counted by its Kish size $n = W^2/\sum w^2$ and $\delta_d$ = `alternate_delta` (default `0.002`); this is Hoeffding's inequality for the difference of two independent bounded means, the test of the HDDM-A drift detector (Frías-Blanco et al., 2015). Under a constant error, one look at a given cut flags with probability at most $\delta_d$. The cut is chosen and looked at again on every row, so over a long stationary stream a watch flags now and then by chance; the race below decides what such a flag costs. The watch also keeps the mirror cut, where the earlier part's lower bound is highest: once the later rows' error is below that part's by the same bound, the rows up to it are forgotten. A node's learning phase, its error falling as its leaf fills, so does not hide a later rise: the rise is measured from the level the error fell to. A flag grows an alternate subtree beside the node, from one empty leaf, and the flag's fall drops it: the change it was grown for is over, or was never there.

The alternate learns from the rows that pass its node. It races the read from below the node on the rows where exactly one is right (McNemar's discordant rows), and where the two err alike it is right on half of them. With $q$ its weighted share of them, $n$ their Kish size and $t$ their count,

```math
\varepsilon_t = \sqrt{\frac{\ln\bigl(2 t (t + 1) / \alpha\bigr)}{2 n}}, \qquad q - \tfrac12 \ge \varepsilon_t \Rightarrow \text{swap in}, \qquad \tfrac12 - q \ge \varepsilon_t \Rightarrow \text{prune},
```

at $\alpha$ = `switch_significance` (default `0.05`). The levels $\alpha / (t (t+1))$ sum to $\alpha$, so where the two err alike an alternate is swapped in or pruned with probability at most $\alpha$ over its whole life, and no count of rows is waited for. A prune starts the node's watch over, so the risen level becomes its reference and nothing grows there again without a new rise. A swap starts over the races of the alternates above it on the path, which raced the subtree swapped out; they keep what they learned.

**The read follows each race's leader.** Along a row's path, bottom-up, the read from below a node is the main leaf's read, or that of the lowest alternate under the node that leads its race ($q > \tfrac12$ so far). A node whose own alternate leads reads the alternate instead, and `class` and the probabilities are the read at the root. The read is taken again on every row and moves nothing, so it needs no significance, unlike the swap: the class emitted can come from an alternate not yet swapped in, and goes back to the main subtree the row it falls behind.

The alternates together hold at most `alternate_share * max_state_bytes` bytes, and their leaves' observers come out of the main tree's budget, so the tree stays within `max_state_bytes`; an alternate that would pass its share does not grow. Each node's watch adds 73 bytes, each live alternate 36 bytes beside its own nodes, and the three counters (`grown`, `swapped`, `pruned`) 24. With `alternate_share` set, `ModelBank.summary()` reports total swaps in `n_replaced`, and `emit_n_replaced=True` adds cumulative `n_replaced` (`Int64`) pre-row to every output row. The Hoeffding Adaptive Tree (Bifet and Gavaldà, 2009) adapts the same way but keeps an ADWIN detector at every node, about 1.1 KB a node at the default width, and may grow an alternate at every node at once. Here the watch is a fixed 73 bytes and the alternates are held to their share of the cap. A tree without `alternate_share` writes none of this and steps as before, to the bit.

**Memory cap and leaf observer management.** `max_state_bytes` defaults to `256 KiB` (at most `max_total_bytes`). Splits pause whenever the tree structure alone would exceed the cap. After every split—and every `ceil(grace_period) * max(1, active_leaves)` learned rows while capped—eligible leaves rank by majority-class error weight (`total - max(counts)`). Only the highest-promise leaves keep Gaussian observers within the remaining budget. Leaves past `max_share_to_split` or failing the null split test skip that attempt and retry after their next grace period. Cap-deactivated leaves keep stepping class counts and reactivate with fresh observers if their promise rises back into budget.

### `amf_classifier` — aggregated Mondrian forest classification

*API:* [`rheon.spec.amf_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_classifier) — *Rust:* [`amf/classifier.rs`](../../crates/rheon-core/src/amf/classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#amf_classifier)

A forest of Mondrian trees (Mourtada, Gaïffas and Scornet, 2021) grown online with no split test, whose class probabilities are each node's smoothed counts averaged exactly over every pruning of each tree.

| property | specification |
|---|---|
| **Use when** | Class boundaries are nonlinear and you want calibrated probabilities from the first rows, with no grace period or split threshold to tune; use [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree) for one tree with a Hoeffding test, [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) for Gaussian classes or forgetting. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>` (no `coef`). |
| **Cost & state** | $O(T \cdot \text{depth} \cdot (k + C))$ a row for $T$ trees and $C$ classes; $64 + T(16 + N(56 + 16k + 8C))$ bytes for $N$ nodes a tree, $N$ set by `max_state_bytes` (default 64 MiB, at most the run's `max_total_bytes`; a bound the nodes its rows cut fill). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the trees and their weights accumulate every row alike. |
| **Warm-up & gates** | Default `min_weight=0`; the first labeled row gives the prior's probabilities. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#amf_classifier). It takes `label` instead of `targets`, and its parameter names are river's `forest.AMFClassifier`'s.

#### The update

The trees grow as [`amf_regressor`](forecasting-and-trees.md#amf_regressor--aggregated-mondrian-forest-regression)'s do: a row outside a node's box may cut it, at an exponential time whose rate is how far outside it lies. Each node keeps class counts $n_v(c)$, and a row of class $c$ and weight $w$ updates each node on its path with the probability the node gave $c$ before the row, Dirichlet-smoothed with $\alpha$ = `dirichlet`:

```math
p_v(c) = \frac{n_v(c) + \alpha}{\sum_{c'} n_v(c') + \alpha C}, \qquad
\log w_v \leftarrow \log w_v + \texttt{step} \cdot w \ln p_v(c), \qquad n_v(c) \leftarrow n_v(c) + w
```

and Context Tree Weighting back up the path, $\bar w_v = \tfrac12 w_v + \tfrac12 \bar w_{\text{left}} \bar w_{\text{right}}$ in logs. A tree's probabilities mix the nodes on the row's path, stopping at $v$ with probability $\tfrac12 w_v / \bar w_v$; the forest's are its trees' mean. At `step=1` this is the Bayesian mixture over every pruning under the log-loss. A node seen to hold one class only is not cut unless `split_pure=True`.

#### Example

**Learn a round boundary with calibrated probabilities.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Class "in" inside a disc, "out" around it, with 5% of the labels flipped.
rng = np.random.default_rng(12)
n = 3_000
x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
inside = x0**2 + x1**2 < 0.5
inside ^= rng.uniform(size=n) < 0.05
df = pl.DataFrame({"x0": x0, "x1": x1, "kind": np.where(inside, "in", "out")})

# Fit the forest and score the last 1,000 rows, each before its label.
forest = rp.spec.amf_classifier(
    "forest", features=["x0", "x1"], label="kind", classes=["in", "out"]
)
scored = rp.ModelBank([forest]).fit_predict(df).unnest("forest").tail(1_000)
right = (scored["class"].cast(pl.String) == scored["kind"]).mean()
# The log-loss of the probabilities each row was given before its label.
p = np.where(scored["kind"] == "in", scored["p_in"], scored["p_out"])
print(f"classed right, out-of-sample: {right:.3f}")
print(f"log-loss: {-np.log(p).mean():.3f}")
```

```text
classed right, out-of-sample: 0.933
log-loss: 0.256
```

#### Notes

**Default 64 MiB cap and node budget.** Each cut adds two nodes, so a tree reaches its node budget `N` after `(N - 1) / 2` cuts (roughly `N / 2` impure rows, since pure nodes are not cut unless `split_pure=True`). `max_state_bytes` defaults to `64 MiB` per group (compared with `256 KiB` on other models) because a forest's accuracy on a long stream depends on how deep its trees can grow. Any cap up to `max_total_bytes` (`1 GiB` by default) is accepted, and increasing both gives each group more capacity ([Lift a cap](../how-to/bound-memory.md#lift-a-cap)). At `64 MiB` with `10` trees and `2` classes, each tree holds `64,527` nodes at `2` features (`32,263` cuts), `28,926` at `10` features, and `7,695` at `50`. With `10` classes at `10` features, each tree holds `22,671` nodes. The cap is a ceiling rather than an upfront allocation: a bank of `G` groups that each reach the cap holds `G` times it.

**Post-saturation behavior and resuming.** When a tree first reaches its node budget, the bank emits a one-time readiness warning (`ReadinessWarning`). The forest stops cutting and keeps learning in its existing nodes, stretching their leaf boxes without growing deeper. Increasing `max_state_bytes` on a saturated forest allows new splits only in newly reached regions outside already-stretched leaf boxes, so start under a larger `max_state_bytes` (or fewer `n_estimators`) when trees must deepen across a long stream. Loading a saved forest under a smaller `max_state_bytes` than its held bytes is refused. Pass `max_state_bytes` at least as large as the saved forest to resume.

**Accuracy, memory, and feature scale.** At `64 MiB` across `30` seeds of `1,500` rows, accuracy and log-loss matched river's `AMFClassifier` to `0.001` (`0.824` vs `0.823`, `0.410` vs `0.409`). On a ball in `3` of `10` features after `200,000` rows, tail log-loss stood `29%` above river's at `256 KiB`, `4.7%` above at `32 MiB`, and `2.3%` above at `64 MiB` (within seed spread). A node here takes `104` to `232` bytes versus `760` to `1,180` bytes in river. See [Choose a forest's memory cap](../how-to/choose-a-forests-memory-cap.md) to size the cap and `n_estimators`. Because cut rates depend on each feature's raw extent, give features of comparable spread.

### `hat_classifier` — Hoeffding adaptive tree classification

*API:* [`rheon.spec.hat_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hat_classifier) — *Rust:* [`hat/classifier.rs`](../../crates/rheon-core/src/hat/classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#hat_classifier)

A Hoeffding classification tree (Bifet and Gavaldà, 2009) whose every branch watches its own error rate with an ADWIN detector. When a branch's error rate rises, it grows an alternate subtree beside itself; once both have seen enough rows, a test swaps the alternate in when it errs less, or prunes it when it errs more.

| property | specification |
|---|---|
| **Use when** | Class boundaries are nonlinear and move over the stream, and you want river's adaptive tree: a detector at every node and a Poisson(1) weight for every row. [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree) with `alternate_share` adapts too, within a share of its cap and by a sequential sign test; use [`amf_classifier`](#amf_classifier--aggregated-mondrian-forest-classification) for calibrated probabilities from a forest. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>`, optional `n_replaced` (`emit_n_replaced=True`; no `coef`). |
| **Cost & state** | A row walks the main and alternate paths, stepping each node's detector, and updates an active leaf's `k * C` Gaussian observers. Each node reserves `1,040` bytes for its detector (a window of at most `2048` errors), each branch `48` more and each leaf `51 + 8C`, and an active leaf's observers `40kC + 8C`, all within `max_state_bytes` (default 256 KiB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the tree accumulates every row alike, and forgets a past concept through its detectors. |
| **Warm-up & gates** | Default `min_weight=0`; the first labeled row gives the first probabilities. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hat_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#hat_classifier). It takes `label` instead of `targets`, and its parameter names are river's `tree.HoeffdingAdaptiveTreeClassifier`'s.

#### The update

The tree splits as [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree)'s does. A row of class $c$ and weight $w$ is weighted at the leaves by a draw $k \sim \text{Poisson}(1)$ (online bagging's, $k = 1$ without `bootstrap_sampling`). Every node $v$ on its main and alternate paths adds to its detector $e_v = 1$ if its pre-row class differs from $c$, else $0$. A detected rise grows an alternate leaf at $v$. Once both $v$ and its alternate have seen more than `drift_window_threshold` rows, with $\hat p$ their pooled error rate:

```math
\varepsilon = \sqrt{2 \hat p (1 - \hat p) \ln\frac{2}{\texttt{switch\_significance}} \left(\frac{1}{n_v} + \frac{1}{n_{\text{alt}}}\right)}, \qquad
\bar e_v - \bar e_{\text{alt}} > \varepsilon \Rightarrow \text{swap}, \quad \bar e_{\text{alt}} - \bar e_v > \varepsilon \Rightarrow \text{prune}
```

A prediction combines every leaf the row reaches, main and alternate, each leaf's class distribution weighted by $1 / \min(\max(\bar e_L, 0.01), 1)^2$ ($1$ before the leaf has been scored), so a leaf that has erred less counts more.

#### Example

**Follow a class boundary that turns over halfway.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Class "up" where x0 is above x1, until the boundary turns over halfway.
rng = np.random.default_rng(21)
n = 8_000
x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
turned = np.arange(n) >= n // 2
up = (x0 > x1) ^ turned
df = pl.DataFrame({"x0": x0, "x1": x1, "side": np.where(up, "up", "down")})

# The adaptive tree and a Hoeffding tree without alternates, on the same rows.
kw = dict(features=["x0", "x1"], label="side", classes=["down", "up"], grace_period=50.0)
adaptive = rp.spec.hat_classifier("adaptive", **kw)
plain = rp.spec.hoeffding_tree_classifier("plain", **kw)
out = rp.ModelBank([adaptive, plain]).fit_predict(df).tail(2_000)
for name in ("adaptive", "plain"):
    right = (out[name].struct.field("class").cast(pl.String) == out["side"]).mean()
    print(f"{name:8} classed right after the turn: {right:.3f}")
```

```text
adaptive classed right after the turn: 0.944
plain    classed right after the turn: 0.402
```

#### Notes

**At the cap.** The leaves of least promise give up their observers and stop splitting, and no alternate is grown; the tree goes on learning its class counts and detectors. Loading a saved tree under a smaller `max_state_bytes` sheds observers, then alternates, to fit; a tree whose structure alone is larger is refused.

**Against river.** Over 12 seeds of 6,000 rows whose class boundary turns over halfway, tail accuracy `0.9990` against river 0.26.1's `0.9988`. On the core's stationary stream of four features with 5% noise, accuracy `0.894` and log-loss `0.401` against river's `0.889` and `0.490` (10 seeds).

### `sgt_classifier` — stochastic gradient tree classification

*API:* [`rheon.spec.sgt_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgt_classifier) — *Rust:* [`sgt/classifier.rs`](../../crates/rheon-core/src/sgt/classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#sgt_classifier)

A stochastic gradient tree (Gouk, Pfahringer and Frank, 2019) of logits: one tree for two classes, under a sigmoid, and one a class for more, under a softmax. Each leaf keeps the mean and variance of the log-loss's gradient and Hessian at its logit, overall and by quantization bin of each feature. It moves its logit by a Newton step, or splits at the best cut, only when an F-test at level `delta` finds that the step lowers the loss, or that the split lowers it further.

| property | specification |
|---|---|
| **Use when** | Class boundaries are nonlinear and you want the log-loss itself, not a proxy such as information gain, to decide each split; use [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree) for a tree of class counts, [`amf_classifier`](#amf_classifier--aggregated-mondrian-forest-classification) for calibrated probabilities from a forest. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>` (no `coef`). |
| **Cost & state** | A row walks one path a tree and updates its leaf's statistics and one bin a feature. Each leaf holds `155 + 8 k` bytes on $k$ features, `187 + 8 k` for more than two classes, and each branch `20`; an active leaf adds `34 + 56 * max_bins` bytes a feature (`1,826` at the default 32 bins) for two classes, `34 + 104 * max_bins` (`3,362`) for more, the trees together within `max_state_bytes` (default 256 KiB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the trees accumulate their gradients over every row alike. |
| **Warm-up & gates** | Default `min_weight=0`; the first labeled row gives the first probabilities. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgt_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#sgt_classifier). It takes `label` instead of `targets`, and its parameter names are river's `tree.SGTClassifier`'s, with `radius` and `std_prop` its `DynamicQuantizer`'s.

#### The update

With $p$ the pre-row probabilities, the tree of class $j$ takes, at the leaf $L$ a row of class $c$ and weight $w$ reaches, $g = p_j - [c = j]$ and $h = p_j (1 - p_j)$, and tests and steps as [`sgt_regressor`](forecasting-and-trees.md#sgt_regressor--stochastic-gradient-tree-regression)'s leaves do:

```math
v = -\frac{\bar g}{\bar h + \lambda}, \qquad
\Delta L = \sum_j \frac{W_j}{W} \left[ (v_j - v_0)\,\bar g_j + \tfrac{1}{2} (v_j^2 - v_0^2)\,\bar h_j \right]
```

with $v_0$ the step of the leaf as it stands and $v_j$ those of a cut's two sides. Where the leaf is all but certain of a class, $h$ is next to 0 or 0, and with a small $\lambda$ the step would leave any score the loss has a shape at. Let $m$ be the row's logit less the log of the other classes' summed exponentials. The log-loss lies under the quadratic of curvature $c = \tanh(m/2) / 2m$ that touches it at $m$.

Let $b$ be the rows' mean of $h$ where the step takes $m$ away from 0, since the loss only flattens there, and of $c$ where it takes $m$ toward 0. With $q = b/2$ for two classes and $q = b$ for more, whose trees step together, the leaf and each side of a cut step by $\bar h$ while $\bar h + \lambda \ge q$. Under that they step by $2q$ in its place, to where the bound is least. A cut's $\Delta L$ reads each step at the curvature it is taken at. At $\lambda \ge 0.05$ for two classes, and $0.11$ for more, every step is by $\bar h$.

One leaf's step alone cannot make its rows' loss larger: that is proved. For all the trees of more than two classes stepping at once it rests on an inequality that is checked, not proved. No search over rows of two to six classes broke it.

The cut of least $\Delta L$ splits the leaf when $\Delta L + 2\gamma / n < 0$, $n = W^2 / \sum w^2$ being Kish's count of its rows, and both F-tests of its slope pass at `delta` over the cuts scored. Otherwise the leaf moves by $v_0$ when that step's test passes on the rows since its last step. The slope of a cut is $d = (v_j - v_0)(g + v_0 h)$, tested as on that page.

The bins outlast a step of the leaf. Of two classes the rows of a leaf share one $p$, so each gradient moves by the change of $p$, exactly. Under a softmax each moves by $v_0 h$, its change to first order in the leaf's own logit; what the other classes' trees move is not followed. Every count of rows is Kish's, so multiplying the weights by a constant changes no output. A row's logit is the sum of the step values on its path from `init_pred`.

#### Example

**Learn a round boundary with noisy labels.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Inside a circle or out, 5% of the labels flipped.
rng = np.random.default_rng(32)
n = 4_000
x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
inside = x0**2 + x1**2 < 0.5
lab = np.where(inside ^ (rng.uniform(size=n) < 0.05), "in", "out")
df = pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})

# The gradient tree and the Hoeffding tree, on the same rows.
kw = dict(features=["x0", "x1"], label="lab", classes=["in", "out"], grace_period=50.0)
sgt = rp.spec.sgt_classifier("sgt", delta=0.01, **kw)
plain = rp.spec.hoeffding_tree_classifier("plain", **kw)

# Score each on the last 2,000 rows' accuracy and log-loss.
out = rp.ModelBank([sgt, plain]).fit_predict(df).tail(2_000)
truth = out["lab"]
for name in ("sgt", "plain"):
    p = out[name].struct.field("p_in").clip(1e-12, 1.0 - 1e-12)
    loss = -(pl.Series(np.where(truth == "in", np.log(p), np.log(1.0 - p)))).mean()
    acc = (out[name].struct.field("class").cast(pl.String) == truth).mean()
    print(f"{name:5} tail accuracy {acc:.3f}, log-loss {loss:.3f}")
```

```text
sgt   tail accuracy 0.897, log-loss 0.304
plain tail accuracy 0.815, log-loss 0.448
```

#### Notes

**At the cap.** The leaves of least promise give up their bins and stop splitting, and go on moving their values. Loading a saved tree under a smaller `max_state_bytes` sheds bins to fit; trees whose structure alone is larger are refused.

**What `delta` asks.** It is the level of one test, and a leaf tests every `grace_period`. A split needs about 40 rows on its smaller side at the defaults, however clean the cut.

**Against the paper.** Gouk et al. test a split against leaving the leaf as it is, and test the change of loss, not its slope. The notes of [`sgt_regressor`](forecasting-and-trees.md#sgt_regressor--stochastic-gradient-tree-regression) say what each costs.

**Against river.** river 0.26.1's `SGTClassifier` passes its sigmoid's output through the sigmoid again before it takes the gradient, so it is a second opinion only: on 6 seeds of a two-level rule with 5% of labels flipped, tail accuracy `0.92` against its `0.73`.

### `arf_classifier` — adaptive random forest classification

*API:* [`rheon.spec.arf_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.arf_classifier) — *Rust:* [`arf/classifier.rs`](../../crates/rheon-core/src/arf/classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#arf_classifier)

An adaptive random forest (Gomes et al., 2017): `n_models` Hoeffding classification trees, each learning from its own Poisson resample of the rows and splitting each new leaf on a random subset of the features. Each tree watches its own error rate with two ADWIN detectors. A warning starts a background tree beside it, and a confirmed rise replaces the tree with its background tree.

| property | specification |
|---|---|
| **Use when** | Class boundaries are nonlinear and move over the stream, and you want a forest's vote rather than one tree's; use [`hat_classifier`](#hat_classifier--hoeffding-adaptive-tree-classification) for one tree that regrows its branches, or [`amf_classifier`](#amf_classifier--aggregated-mondrian-forest-classification) for calibrated probabilities on a stationary stream. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>`, optional `n_replaced` (`emit_n_replaced=True`; no `coef`). |
| **Cost & state** | A row walks one path in each tree and its background tree, steps two detectors a tree, and updates an active leaf's `m * C` Gaussian observers for its `m` drawn features. Each tree reserves `1,040` bytes for each detector, each branch `20` and each leaf `35 + 4m + 8C`, and an active leaf's observers `40mC + 8C`, each tree within `max_state_bytes / n_models` (default 256 KiB in all). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the trees accumulate every row alike, and forget a past concept by replacing a tree its drift detector flags. |
| **Warm-up & gates** | Default `min_weight=0`; the first labeled row gives the first probabilities. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.arf_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#arf_classifier). It takes `label` instead of `targets`, and its parameter names are river's `forest.ARFClassifier`'s.

#### The update

Each tree $i$ grows as [`hoeffding_tree_classifier`](#hoeffding_tree_classifier--incremental-classification-tree)'s does, on the `max_features` features each new leaf draws. A row of class $c$ and weight $w$ gives each tree the error $e_i = 1$ if its pre-row class differs from $c$, else $0$, and its warning and drift detectors take $e_i$. A rise in the mean of $e_i$ at `warning_delta` starts a background tree; a rise at `adwin_delta` replaces tree $i$ with it. Then tree $i$ and its background tree learn the row at weight $k_i w$, $k_i \sim \text{Poisson}(\lambda)$ with $\lambda$ = `lambda_value`. The forest's probabilities weigh each tree by its accuracy $a_i$ since it last started:

```math
p(c) = \frac{\sum_i a_i\, p_i(c)}{\sum_i a_i}
```

with $a_i = 1$ without `weighted_vote`. A detector cut to a lower error is a tree converging, so it replaces nothing. On a stationary 3-class stream in 4 features uniform on $[-1, 1]$, the class set by $x_0 > x_1$ and $x_0 + x_1 > 0$ (5 runs of 20,000 rows, 10 trees), river's rule of acting on a cut either way replaced 79 trees and erred `0.055`, against `0.0475` without detectors. Acting on a rise alone, as the authors' own implementation does, replaced none and erred `0.048`.

#### Example

**Follow a class boundary that turns over halfway.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Class "up" where x0 is above x1, until the boundary turns over halfway;
# x2 and x3 are noise.
rng = np.random.default_rng(21)
n = 8_000
x = rng.uniform(-1.0, 1.0, (n, 4))
turned = np.arange(n) >= n // 2
up = (x[:, 0] > x[:, 1]) ^ turned
df = pl.DataFrame({f"x{j}": x[:, j] for j in range(4)} | {"side": np.where(up, "up", "down")})

# The forest and the adaptive tree, on the same rows.
kw = dict(features=["x0", "x1", "x2", "x3"], label="side", classes=["down", "up"])
forest = rp.spec.arf_classifier("forest", **kw)
tree = rp.spec.hat_classifier("tree", **kw)
out = rp.ModelBank([forest, tree]).fit_predict(df).tail(2_000)
for name in ("forest", "tree"):
    right = (out[name].struct.field("class").cast(pl.String) == out["side"]).mean()
    print(f"{name:6} classed right after the turn: {right:.3f}")
```

```text
forest classed right after the turn: 0.981
tree   classed right after the turn: 0.945
```

#### Notes

**At the cap.** The leaves of least promise give up their observers and stop splitting, and no background tree is started; the trees go on learning their class counts and detectors. Loading a saved forest under a smaller `max_state_bytes` sheds observers to fit; a forest whose structure alone is larger is refused.

**Against river.** Over 10 seeds of 2,000 rows whose classes swap halfway, tail error `0.050` against river 0.26.1's `0.051`.

### `knn_classifier` — nearest neighbors over a window

*API:* [`rheon.spec.knn_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.knn_classifier) — *Rust:* [`knn/classifier.rs`](../../crates/rheon-core/src/knn/classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#knn_classifier)

k nearest neighbors classification over a window of learned rows: each class's share of the weight of the `n_neighbors` nearest labeled rows.

| property | specification |
|---|---|
| **Use when** | Class boundaries are of any shape and move, and the probabilities should follow the last `W` rows; use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) for Gaussian classes under a decay, or [`arf_classifier`](#arf_classifier--adaptive-random-forest-classification) for a forest over every row. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>` (no `coef`). |
| **Cost & state** | As [`knn_regressor`](forecasting-and-trees.md#knn_regressor--nearest-neighbors-over-a-window)'s: an $O(W k)$ scan a row, and $8(k + 2)$ bytes a window row, with a 32-byte stamp each under `window_size`. |
| **Decay & window** | `window_rows` or `window_size` is required; a `half_life` multiplies each neighbor's weight by its decay. |
| **Warm-up & gates** | Default `min_weight=0`; fewer than `n_neighbors` labeled rows in the window withholds `below_warm_rows`. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.knn_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#knn_classifier). It takes `label` instead of `targets`, and its parameter names are scikit-learn's `KNeighborsClassifier`'s.

#### The update

With the neighbor weights $\omega_i v_i$ and the neighbors $N$ (the labeled rows of least scaled distance, ties to the earlier row) as `knn_regressor` defines them:

```math
p(c) = \frac{\sum_{i \in N,\, y_i = c} \omega_i v_i}{\sum_{i \in N} \omega_i v_i}, \qquad \text{class} = \arg\max_c p(c)
```

the first class in `classes` on a tie. A row with a null label takes its slot in the window and is no neighbor.

#### Notes

**Against scikit-learn.** Each row's probabilities match `KNeighborsClassifier` fitted on the window's rows, at three classes, to `1e-12` under either `weights`.

### `multinomial` — softmax logistic regression

*API:* [`rheon.spec.multinomial`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.multinomial) — *Rust:* [`multinomial.rs`](../../crates/rheon-core/src/multinomial.rs) — *Outputs:* [fields](../OUTPUTS.md#multinomial)

Multinomial (softmax) logistic regression: each class's log-odds linear in the features, fitted one row at a time by a Newton step on the decayed log-likelihood, after a start fitted to convergence on its first rows.

| property | specification |
|---|---|
| **Use when** | Class probabilities move with the features on the log-odds scale and you want the coefficients; use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) for Gaussian classes, or a tree or [`knn_classifier`](#knn_classifier--nearest-neighbors-over-a-window) for boundaries of any shape. |
| **Inputs & outputs** | `features`, `label`, `classes` → `class`, `p_<label>`, and `coef` named `<class>.intercept` and `<class>.<feature>`, centered over the classes as scikit-learn's `LogisticRegression` reports them. |
| **Cost & state** | With $\tilde k$ coefficients a class and $f = (C - 1)\tilde k$: $8(f(f + 1)/2 + 2C\tilde k + 2k + C)$ bytes ($8C$ more with offsets, $8k$ with a feature far from 0), the dense factor the gate reads and its solves beside it ($8(f^2 + f) + 24(C - 1)f$, plus Cholesky scratch above $f = 80$), and $f^3/6$ multiply-adds a row, the information's Cholesky factor. On 20 features: 2.9 KB at two classes, 8.6 KB at three, 147 KB at ten, each beside its factor. Until the start ends, its buffer of $k + 3$ numbers a row ($k + C + 3$ with offsets), up to `max_state_bytes` (256 KiB a group by default), which bounds the information too. |
| **Decay & window** | `half_life` weighs each row by $w \lambda^{\text{age}}$; `window_size` is refused. |
| **Warm-up & gates** | Default `min_weight=0`. `class` and every `p_<class>` are withheld together, as `not_identified`, until the start's first batch fit, then on each row whose probabilities' expected excess log loss is above `max_se`$^2/8$ nats (`max_se` default 1; `se_gate` picks what is held to it). `coef` waits until the rows place every class's share, so a row can carry probabilities and no `coef`, or the reverse. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.multinomial), and output fields in [OUTPUTS.md](../OUTPUTS.md#multinomial). It takes `label` instead of `targets`, and `offset`, one column a class, as a known part of each class's score.

#### The update

With $\tilde x = (1, x)$, $z_c = \beta_c^\top \tilde x + o_c$, $p = \mathop{\mathrm{softmax}}\nolimits(z)$ before the row, and the coordinates $\theta_c = \beta_c - \beta_0$ of the classes after the first, a row of class $y$ and weight $w$ under decay $\lambda$ takes

```math
G \leftarrow \lambda G + w\,(\mathop{\mathrm{diag}}\nolimits p_- - p_- p_-^\top) \otimes \tilde x \tilde x^\top, \qquad
\theta \leftarrow \theta + t\,(G + P)^{-1} \bigl(g_- - \tfrac12 w\,\mu''_-[V_{\text{pre}}] \otimes \tilde x\bigr)
```

where $p_-$ and $g_-$ are those classes' probabilities and score $w(1[c = y] - p_c)\tilde x$ plus the move of the prior's gradient, and $P$ is the prior's information. The shift $`\tfrac12 w\,\mu''_-[V_{\text{pre}}] \otimes \tilde x`$ removes the second-order attenuation from scoring a row at an uncertain fit with frozen curvature, using $`\mu''_c[V] = p_c(v_c - \sum_k p_k v_k)`$, $`v_c = V_{cc} - 2(Vp)_c + p^\top V p`$, and the pre-row score covariance $`V_{\text{pre}}`$. The scale $t \in (0, 1]$ is the point along the step at which the row's log-likelihood and the prior's pseudo-rows, read exactly, beside the past rows' quadratic, stop rising. The coefficients are then centered over the classes.

#### Notes

**The prior.** `ridge` is $R$, in rows of the weights' own size $m$. Each class is topped up to $R/C$ rows of its own at the features' mean, $\kappa_c = \max(Rm/C - m_c, 0)$ with $m_c$ the class's decayed weight. A class the rows hold gets none, and one no row has taken holds its share at what the top-up gives it rather than at zero. A ridge of $R m s_i$ on each class's slope $i$, $s_i$ the feature's spread, holds the slopes; it ages with the rows once the start has ended. Under a half-life both parts fade where the classes are present. A prior that did not fade stayed $R$ rows beside the $h/\ln 2$ a half-life $h$ holds: at half-lives of 100 and 300 rows it held the fit 0.5 and 0.3 of a standard error from the decayed likelihood's maximum.

**One pass, not the maximum.** The fit follows the decayed likelihood's maximum and is not at it under a short half-life. At 4 even classes and 10 features its excess log loss was 0.065 nats against a batch fit's 0.063 at a half-life of 100 rows, 0.30 against 0.24 at 20 and 0.72 against 0.41 at 5, and 0.0034 for both without one. Where the features nearly separate the classes (slopes five times as large, a half-life of 20) the one-pass fit was the better of the two, 0.14 against 0.29.

**The full information.** The recursion keeps the whole $(C - 1)\tilde k$-square information rather than a cheaper bound. A step whose gain is not the inverse information stays a fixed share of a standard error from the batch fit of the same rows however many rows come. Böhning's bound $\tfrac12(I - \mathbf{1}\mathbf{1}^\top/C)$, one Gram for every class, ended 8 to 65 standard errors from statsmodels' `MNLogit`. Each class's diagonal block alone held a mean gap of 0.12 to 0.18 of a standard error from 5,000 to 40,000 rows, where the full information's fell to 0.05.

**The start.** The first rows are kept and fitted to convergence, then tried again at each doubling (from twice the free parameters $f$) and at the room `max_state_bytes` leaves. A try hands its fit to the recursion where the data determine it. Every row's leverage is small, and the prior holds little of any coefficient. Every class's share is known to a quarter on the log-odds scale. The recursion since the last try ran within a quarter of a standard error of the batch fit. Under a half-life the start also ends once the rows of its last try have faded to 7.5% of their weight. At the room with the replay not passed it keeps the room and freezes its oldest rows into a quadratic centered at a Firth bias-reduced batch fit (`refit_status`'s `at_room`). Each slide frees a full quarter of the usable post-freeze room so wide fits slide cleanly. None of this decides what is served; the gate does.

**Serving.** From the start's first batch fit a row's probabilities and its class are served where the log loss they are expected to add over the true ones' is at most `max_se`$^2/8$ nats. Two classes at even odds lose that much when their log-odds have a standard error of `max_se`. Each contrast $z_a - z_b$ has at the row a variance $s_{ab}^2$, read from $(G + P)^{-1}$ as `glm` reads its index's. Take $\pi_c$ as the class's share of the learned weight, each class held to the prior's $Rm/C$ at least. With $m = p_a + p_b$, $d = |z_a - z_b|$ and $t = \max(d - s_{ab}, 0)$ for each pair of classes:

```math
r = \frac{m^2 e^{-t}}{(1 + e^{-t})^2}, \qquad c = \max\bigl(p_a p_b,\ \min(\pi_a, \pi_b)\, m\bigr)
```

```math
E_{\text{row}} = \tfrac12 \sum_{a<b} \bigl(\min(r, c)\, v_{ab} + r\,(s_{ab}^2 - v_{ab})\bigr), \qquad
E_{\text{share}} = \tfrac12 \sum_{a<b} \pi_a \pi_b\, s_{ab}^2
```

If the fitted probabilities were right, the weight of a pair would be $p_a p_b$. A thin fit's are overconfident exactly where its error is largest, so $r$ reads the weight one standard error nearer to even odds. A class known from its count to be rare would then read as a likely one. A count places a class's level, so $c$ holds the weight of $v_{ab}$, the part of $s_{ab}^2$ the intercepts have were the slopes known, to the class's share. It says nothing of the slopes, along which a rare class can be the likely one, so their part keeps $r$. `se_gate="link"` (the default) holds both sums to the limit, and `"probability"` holds $E_{\text{row}}$ alone. The default therefore withholds a row the features place sharply while its log-odds are unsure. `"probability"` serves it, and serves many such rows wrongly for about one half-life after a signal dies. At a half-life of 20 rows, with steep slopes that dropped to 0, it so served 25% of the next 20 rows at 2.7 nats (2 classes, 2 features) and 28% at 3.6 (10 features). A row that departs from a feature that has not moved over the learned rows is withheld.

The limit is one tolerance in nats whatever the number of classes, and the loss adds over them, so with more classes each must be surer: at 8 even classes a squared standard error of at most $4/7$ for each contrast. A larger `max_se` serves more. The gate reads sampling error, not a change of regime. A listed class that no row has taken is served at the share the prior gives it, and its first rows are then badly predicted.

`coef` has a stricter test. A coefficient is a log-odds, and a class the rows do not place has none, so it is null until the learned rows place every class's share to `max_se`. The rule is $1/(n - \tfrac12) + 1/(N - n - \tfrac12) \le$ `max_se`$^2$, with $n$ the rows in the class and $N$ all of them, in Kish's count of their decayed weights. It reads no feature, so a row can carry probabilities and no `coef`, and a row far from the learned ones `coef` and no probabilities.

A half-life of $h$ rows holds about $1.44h$ rows' weight, so a short one serves few rows. Share served and the excess log loss of those rows, at 3 even classes and 3 features (20 streams of 5,000 rows, scored against the probabilities they were drawn from, from row 1,000 on):

| half-life | `"link"` | `"probability"` | withheld by `"link"` |
|---|---|---|---|
| 5 | 1.2% at 0.123 | 1.7% at 0.172 | 0.223 |
| 10 | 22% at 0.072 | 27% at 0.084 | 0.143 |
| 20 | 62% at 0.052 | 75% at 0.056 | 0.094 |
| 50 | 97% at 0.027 | 99.6% at 0.028 | 0.046 |
| 100 | 99.9% at 0.014 | 100% at 0.014 | 0.017 |

**A rare class costs served rows under a short half-life.** The slopes' part of its uncertainty is not weighed at its share, and few rows place those slopes. Share of a stream's rows served and their excess log loss, at 4 classes (25 streams of 1,600 rows, from row 400 on). The last column is what weighing all of the uncertainty at the share would serve:

| the rare class | features | half-life | `max_se=1` | `max_se=1.5` | `max_se=2` | all at the share |
|---|---|---|---|---|---|---|
| 1% of the rows | 2 | 20 | 67% at 0.041 | 91% at 0.051 | 98% at 0.055 | 83% |
| 1% of the rows | 2 | 100 | 98% at 0.012 | 99.7% at 0.012 | 100% at 0.012 | 99.8% |
| 1% of the rows | 10 | 100 | 49% at 0.033 | 82% at 0.038 | 95% at 0.041 | 95% |
| 1% of the rows | 10 | none | 91% at 0.015 | 98% at 0.016 | 99.5% at 0.017 | 99% |
| 0.1% of the rows | 2 | 20 | 66% at 0.043 | 90% at 0.052 | 98% at 0.057 | 84% |
| 0.1% of the rows | 2 | 100 | 98% at 0.011 | 99.8% at 0.011 | 100% at 0.011 | 100% |
| 0.1% of the rows | 10 | 100 | 32% at 0.026 | 70% at 0.033 | 90% at 0.038 | 99% |
| stopped coming | 2 | 20 | 64% at 0.044 | 90% at 0.053 | 98% at 0.057 | 82% |

A larger `max_se` is the way to have these rows. `se_gate="probability"` is not: it lifts the other limit, and in these streams it serves the same share to a tenth of a percent. What the withheld rows guard against is rare in a stream and dear. At 2 classes and 2 features, one class 1% of the rows with a slope of 1.5, and a half-life of 100 rows, take the row where that class's true probability is 0.60. Weighed all at the share, 19% of its rows were served at 1.5 nats. The gate serves 1.0%.

**Where the reading is low.** The expected loss is read from the fit, so it can be under the true one, and then a row past the limit is served.

- A fit that has not yet seen a rare class's slope admits too little error along it. In the same stream, at the row where the class's true probability is 0.25, 30% of rows are served at 0.20 nats, against the limit's 0.125. On 10 features it is 19% at 0.27. Where the true probability is 0.41 it is 4.5% at 0.65 nats, and 2.4% at 0.78.
- Far out along a direction the rows barely place, the log-odds and their error grow together, and the expected loss reads near 0 while a wrong sign costs more the further out. Only `"probability"` serves such rows between common classes. At 2 even classes with slopes $(1, -0.8)$ and a half-life of 20 rows, take the rows 6, 10, 20 and 40 standard deviations out across the slope, where the truth is even odds. It serves 1.0%, 1.8%, 5.1% and 10.5% of them, at 1.9, 3.3, 6.2 and 11.4 nats. The default serves none.

The last column is what the withheld rows would have cost.

**Far from 0.** The part of $G$ that places a feature's slope is what is left of its diagonal once the intercept is taken out. For a feature whose mean is $r$ of its spreads from 0 that is a share $1/(1 + r^2)$, less than the sum's rounding past some $10^7$ spreads. The model therefore reads each feature less a reference $\rho_i$ near its rows, one for all the classes. Beside an intercept that changes the coordinates and not the fit:

```math
\beta_{c0} + \beta_c^\top x = (\beta_{c0} + \beta_c^\top \rho) + \beta_c^\top (x - \rho)
```

A reference is 0 until the feature's learned mean $m$ about it and its spread variance $s$ have $m^2 > 256 s$, 16 spreads. It then moves by $m$, and $G$, the intercepts and the start's sums are carried to the new coordinates exactly. Against `MNLogit` on 20,000 rows of three features the largest gap of a coefficient is 0.045 of a standard error at every level from 0 to $10^9$ spreads. The reported intercepts are at the features' own 0, so at a level of $L$ spreads they carry $L$ times a slope's error. With `fit_intercept=False` a level is part of the model and no reference is held: there the ridge reads at least $10^{-6}$ of a feature's mean square in place of its spread, which pulls a slope toward 0 past some $10^4$ spreads.

**A history of less than one row.** Where the learned rows, aged by a gap of the clock or a stretch of null labels, weigh less than one row of their own and less than the row about to be learned, the fit starts again as a new stream does. That row's prediction is the held fit's. A fit saturated against its next row would otherwise take steps of the inverse of an information that has decayed away.

### `ordinal` — ordered classes by a cumulative link

*API:* [`rheon.spec.ordinal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ordinal) — *Rust:* [`ordinal.rs`](../../crates/rheon-core/src/ordinal.rs) — *Outputs:* [fields](../OUTPUTS.md#ordinal)

Cumulative-link regression of ordered classes: one set of slopes moves a row along a latent scale, and ordered thresholds cut that scale into the classes, fitted by one Fisher-scoring step a row.

| property | specification |
|---|---|
| **Use when** | The classes have an order but no distance between them: a rating, a grade, a size band, a credit tier. Use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) or [`knn_classifier`](#knn_classifier--nearest-neighbors-over-a-window) for classes with no order, and [`glm`](regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) with `family="binomial"` for two classes. |
| **Inputs & outputs** | `features`, `label`, `classes` (lowest first), optional `offset` → `class`, `p_<class>`, and `coef`: the slopes, then the thresholds named `<lower>/<upper>`. |
| **Cost & state** | A Fisher step and the Cholesky factor of its $m = k + C - 1$ coordinates a row, $O(m^3)$; a packed Gram of $8 m (m + 1) / 2$ bytes, the classes' decayed weights, and $8k$ bytes with a feature far from 0. Until its start has run it holds its first rows, $8 (k + 3)$ bytes each (one more number under `offset`), within `max_state_bytes`; a start that fills that room keeps it, with $8 m (m + 3) / 2$ bytes of sums for the rows it frees. |
| **Decay & window** | `half_life` decays the rows' information, their weight in the fit's moments and, once the start has ended, the prior's ridge; each class's pseudo-rows follow its decayed weight. No `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`. `class` and every `p_<class>` are withheld together, as `not_identified`, until the start's first batch fit, then on each row whose probabilities' expected excess log loss is above `max_se`$^2/8$ nats (`max_se` default 1; `se_gate` picks what is held to it). `coef` waits until the rows place every class's share and every threshold's level, so a row can carry probabilities and no `coef`, or the reverse. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ordinal), and output fields in [OUTPUTS.md](../OUTPUTS.md#ordinal). It takes `label` instead of `targets`. Its model is statsmodels' `OrderedModel`'s, and so are the order and the names of its coefficients; its `link` is the latent distribution statsmodels calls `distr`.

#### The update

With thresholds $\theta_1 < \dots < \theta_{C-1}$ ($\theta_0 = -\infty$, $\theta_C = \infty$), slopes $\beta$, the latent distribution $F$ (logistic, standard normal, or $1 - e^{-e^u}$) and the row's linear index $\eta = x^\top \beta + o$:

```math
P(y \le c \mid x) = F(\theta_c - \eta), \qquad p_c = F(\theta_c - \eta) - F(\theta_{c-1} - \eta), \qquad \text{class} = \arg\max_c p_c
```

Each $p_c$ is formed in logarithms from the tail it lies in, so a class far in a tail keeps its digits. The thresholds are stored as $a_1 = \theta_1$ and $a_j = \ln(\theta_j - \theta_{j-1})$, so no step can cross them. With $G$ the decayed sum of the rows' expected information, $P$ the prior's, and $g$ the row's weighted score plus the prior's gradient:

```math
G \leftarrow \lambda G + w\, I_r(\phi), \qquad \phi \leftarrow \phi + t\,(G + P)^{-1} (g - w\, b_\gamma)
```

where $`b_\gamma = \sum_c \Delta p_c\, s_{\gamma, c}(\phi)`$ with $`\Delta p_c = \tfrac12\bigl(f'(u_c) v_c - f'(u_{c-1}) v_{c-1}\bigr)`$ removes the second-order attenuation from scoring each row at an uncertain fit. Each pre-row cut variance $`v_j`$ of $`u_j = \theta_j - \eta`$ is recovered in the gap-cut basis and clamped by a shared scale so narrow threshold gaps keep their digits. The step is solved in linear gap coordinates $\gamma = (\theta_1, \theta_2 - \theta_1, \dots, \theta_{C-1} - \theta_{C-2}, \beta)$. A gap between thresholds that it opens moves by the step itself, and one that it closes shrinks by $e^{\Delta / \text{gap}}$, so the thresholds stay ordered and a short half-life, whose steps are large, does not compound a gap's growth. The scale $t \in (0, 1]$ maximizes what the step can evaluate exactly along it, the row's own log-likelihood and the prior, beside the past rows' quadratic. It is 1 wherever the whole step does not overshoot. Under the probit and the complementary log-log a row's score grows without bound as its class lies further in a tail, and a class going quiet brings its pseudo-rows back. Read exactly, neither one far row nor the pseudo-rows can throw the fit. Nor does a step close a gap: the scale stops short of the point where the thresholds would cross, so a gap shrinks by at most a factor $e$ a row. Without that rule a rare class (1% of the rows under the complementary log-log at a half-life of 50 rows) lost its gap in one step, and no later step was finite.

**The prior** keeps the fit finite where a class is empty or the classes separate, and fades from a fit whose rows place it. It has two parts, each in rows of the weights' own size. Each class $c$ is topped up to `ridge`$/C$ rows at the features' mean: it gets $\kappa_c = \max(R m / C - m_c, 0)$ pseudo-rows, $m_c$ its decayed weight, $m$ the weights' own size. A class no row has taken gets $R/C$ of a row, and its share is theirs rather than a threshold at infinity; a class holding $R/C$ of a row of its own gets none. This is the additive smoothing of class counts in the form $\max(\text{count}, \text{floor})$. A ridge of `ridge` rows holds each slope in units of its feature's spread. It is whole through the start, as its batch fits hold it, and from the start's end ages with the rows, as a row learned then does. Without a half-life it fades beside the rows' weight. Under one, a fixed prior never becomes small, since the rows' weight is bounded at $1/(1 - \lambda)$. Either part alone, undecayed, held the fit 0.25 to 3.1 standard errors off the decayed likelihood's maximum at half-lives of 20 to 300 rows, most under the complementary log-log. With both fading, the fit's objective is the decayed likelihood's own, and the one-pass slopes come to 0.98 of its maximum at a half-life of 100 rows and 0.99 at 300. At shorter ones the one pass is further from it: at 4 classes and 10 features its excess log loss was 0.31 nats against a batch fit's 0.23 at a half-life of 5 rows, and 0.091 against 0.098 at 20.

The solve keeps the prior whole in its matrix, as `glm`'s does: $P = \sum_c \kappa_c O_c + (R m - \sum_c \kappa_c) I_0(\bar x) + \text{diag}(R m s_i)$. Here $O_c = -\nabla^2 \ln p_c(\bar x)$ is a pseudo-row's own curvature, $I_0(\bar x)$ is the expected information at uniform $1/C$ class shares ($`\theta_j = F^{-1}((j+1)/C)`$) so the damping does not vanish when the fit is extreme at $\bar x$, and the ridge stays whole. What fades is the gradient, which decides where the fit goes; the matrix decides how far one row moves it and what serving reads. Read by its expected information, a pseudo-row of an empty middle class carries almost none of its own curvature, and without decay that class's gap closed to decades under the objective's own optimum; by $O_c$ it stays within a decade.

**The start.** The recursion from no fit runs away: a class far from the fit scores the next row at a large $|\eta|$ and sticks there. So the first rows are kept and fitted in a batch by Newton's method on the objective's observed curvature with step halving (falling back for a pass to expected Fisher information if a narrow threshold gap fails Cholesky), at each doubling of their count. The start ends once the rows determine the fit. Every threshold's level must be placed to a quarter of a standard error, and no row may decide the fit: each row's leverage, and the prior's share of the information in the objective the batch fit maximized, are at most $1/16$. The one-row-at-a-time fit, replayed over the same rows, must also lie within a quarter of a standard error of the batch fit. Under a half-life the start ends too once the rows of its last try have faded to 7.5% of their weight: more rows then add nothing a later try could read. These rules decide when the one-pass fit runs on its own, not what is served.

**The slide.** A start that fills `max_state_bytes` before its replay passes keeps the room. Its oldest rows are frozen as the quadratic their log-likelihood has at the batch fit of their time, $\tfrac12 (\phi - \phi_b)^\top G_f (\phi - \phi_b)$ with its score at $\phi_b$, decayed as the rows would be, and freed. Each later try fits the rows held beside those sums, until its replay passes or the plateau ends it. It says so once in a notice, counted in `ModelBank.summary()`'s `refit_at_room`. On a stream where the one-pass fit never comes within that quarter of a standard error, and with no half-life, the room is held for the stream's life, within both caps.

**Serving.** From the start's first batch fit a row's probabilities and its class are served where the log loss they are expected to add over the true ones' is at most `max_se`$^2/8$ nats. Two classes at even odds lose that much when their log-odds have a standard error of `max_se`. The cut values $\theta_j - \eta$ have at the row a covariance $V$, read from $(G + P)^{-1}$ as `glm` reads its index's variance. Each pair of classes' log-odds then has the variance $s_{ab}^2 = (g_a - g_b)^\top V (g_a - g_b)$, with $g_c$ the gradient of $\ln p_c$ over the cut values. $\tilde s_{ab}^2$ is the same under the logit. Under the other links the factor $f / (F(1 - F))$ in $g_c$ grows without bound in a tail, so $\tilde s_{ab}^2$ reads it at the stream's cumulative shares and not at the row. Take $\pi_c$ as the class's share of the learned weight, each class held to the prior's $Rm/C$ at least. With $m = p_a + p_b$, $d = |\ln p_a - \ln p_b|$ and $t = \max(d - s_{ab}, 0)$ for each pair of classes:

```math
r = \frac{m^2 e^{-t}}{(1 + e^{-t})^2}, \qquad c = \max\bigl(p_a p_b,\ \min(\pi_a, \pi_b)\, m\bigr)
```

```math
E_{\text{row}} = \tfrac12 \sum_{a<b} \bigl(\min(r, c)\, v_{ab} + r\,(s_{ab}^2 - v_{ab})\bigr), \qquad
E_{\text{share}} = \tfrac12 \sum_{a<b} \pi_a \pi_b\, \tilde s_{ab}^2
```

If the fitted probabilities were right, the weight of a pair would be $p_a p_b$. A thin fit's are overconfident exactly where its error is largest, so $r$ reads the weight one standard error nearer to even odds. A class known from its count to be rare would then read as a likely one. A count places a class's level, so $c$ holds the weight of $v_{ab}$, the part of $s_{ab}^2$ the thresholds have were the slopes known, to the class's share. It says nothing of the slopes, along which a rare class can be the likely one, so their part keeps $r$. `se_gate="link"` (the default) holds both sums to the limit, and `"probability"` holds $E_{\text{row}}$ alone. The default therefore withholds a row the features place sharply while its log-odds are unsure. `"probability"` serves it, and serves many such rows wrongly for about one half-life after a signal dies. At 4 classes, 2 features and a half-life of 20 rows, with steep slopes that dropped to 0, it so served 31% of the next 20 rows at 2.2 nats. A row that departs from a feature that has not moved over the learned rows is withheld.

`"link"` holds the error on the link's own scale. Under the probit and the complementary log-log a class deep in a tail therefore has log-odds less sure than the gate reads. Under the latter, where a cut value is known to 0.03, a class at a probability of $10^{-16}$ is known to a factor of 3.

The limit is one tolerance in nats whatever the number of classes, and the loss adds over them, so with more classes each must be surer: at 8 even classes a squared standard error of at most $4/7$ for each contrast. A larger `max_se` serves more. The gate reads sampling error, not a change of regime. A listed class that no row has taken is served at the share the prior gives it, and its first rows are then badly predicted.

Beside such a class a small `ridge` can cost the other classes' rows. The ridge is all that places the empty class, so its threshold's error grows as `ridge` falls. Under `link="cloglog"`, where a log-odds far out moves with the threshold many times over, most rows are withheld beside an empty top class from a `ridge` of about 0.01 down. Under every link a `ridge` some nine decades below the default of 1 leaves the batch fit without a curvature it can factor, so it does not converge: the start waits, counted in `solve_failures`. Leave out a class the rows never take, or keep the default `ridge`.

The expected loss is read from the fit, so it can be under the true one, and then a row past the limit is served. There are two such places:

- At two classes a rare class alone places the slope, and a fit that has not yet seen it admits too little error. With one class 1% of the rows, a slope of 1.5 on one of 2 features and a half-life of 100 rows, take the row where that class's true probability is 0.18. There 48% of rows are served at 0.27 nats, against the limit's 0.125, and 44% at 0.31 on 10 features. Where it is 0.50, 1.2% are, at 2.2 nats. With more classes the common ones place the slope: at 4, the top one 0.5% of the rows, the same rows are served within the limit at that half-life.
- Far out along a direction the rows barely place, the log-odds and their error grow together, and the expected loss reads near 0 while a wrong sign costs more the further out. Only `"probability"` serves such rows between common classes. At 3 classes, slopes $(1, -0.8)$ and a half-life of 20 rows, 10 and 40 standard deviations out across the slope, it serves 0.5% and 7.1% of them, at 4.1 and 14.0 nats. The default serves none.

A larger `max_se` serves more of the rows a short half-life withholds; [`multinomial`'s entry](#multinomial--softmax-logistic-regression) has a table of them.

`coef` has a stricter test. A coefficient is a log-odds, and a class the rows do not place has none, so it is null until the learned rows place every class's share and every threshold's level to `max_se`. The rule is $1/(n - \tfrac12) + 1/(N - n - \tfrac12) \le$ `max_se`$^2$, with $n$ the rows in the class, or at or below the threshold, and $N$ all of them, in Kish's count of their decayed weights. It reads no feature, so a row can carry probabilities and no `coef`, and a row far from the learned ones `coef` and no probabilities.

On three features and four even classes with no half-life, rows are served from 17 to 27 rows in, and every row after the first 200. On 30 features they are served from 110 to 160 rows in, 99% of them after 200 and all after 500. A fit of 60 features under a half-life of 20 rows, whose rows hold about 29 rows of weight, is never served.

**Far from 0.** The part of the information that places a feature's slope is what is left of its diagonal once the thresholds are taken out. For a feature whose mean is $r$ of its spreads from 0 that is a share $1/(1 + r^2)$, less than the sum's rounding past some $10^7$ spreads. The model therefore reads each feature less a reference $\rho_i$ near its rows, which changes the coordinates and not the fit:

```math
\theta_c - \beta^\top x = (\theta_c - \beta^\top \rho) - \beta^\top (x - \rho)
```

A reference is 0 until the feature's learned mean $m$ about it and its spread variance $s$ have $m^2 > 256 s$, 16 spreads. It then moves by $m$, and the information, the first threshold and the start's sums are carried to the new coordinates exactly. Against `OrderedModel` on 20,000 rows of three features the largest gap of a coefficient is 0.020 of a standard error at every level from 0 to $10^9$ spreads. The reported thresholds are at the features' own 0, so at a level of $L$ spreads they carry $L$ times a slope's error.

**A history of less than one row.** Where the learned rows, decayed by a clock gap or a stretch of null labels, weigh less than one row of their own and less than the row about to be learned, the fit starts again as a new stream does, its start armed. That row's prediction is the held fit's, made before its class was known. A fit of less than one row is a fit of nothing: carried across a gap of 20 half-lives, a strong complementary log-log fit ran its slopes to $10^{14}$ on one stream in six. The second condition keeps a history of many light rows, whose weights are far under one, from reading as none. A fit that gives a listed class no probability at the features' mean in floating point starts again too: no row can move it. Under the complementary log-log an upper class's $\ln p$ is $-e^u$, which is not finite past $u = 709$, and a few rows of weight can throw the fit there at half-lives of 3 to 5 rows. Where the start ends with a listed class that no row has taken, a warning names it and the remedy, to drop it from `classes`.

#### Notes

**Against statsmodels.** At no decay the fit is held to `OrderedModel` on the same rows, for each link (the complementary log-log as scipy's `gumbel_l`), in statsmodels' standard errors. It is held too to the penalized batch fit of the same rows: the decayed, weighted log-likelihood and the prior written from their definitions in a `GenericLikelihoodModel`, under half-lives of 100, 300 and 2,000 rows and with none. Under a half-life the prior's objective is held to the decayed maximum likelihood fit too, to a millionth of a standard error. The second-order bias correction removes the systematic attenuation toward zero across all three links. Over ten seeds of three features and four classes at 20,000 rows, the worst gap to the penalized batch fit is 0.12, 0.06 and 0.11 standard errors (logit, probit, complementary log-log). With the slopes doubled at 8,000 rows, the complementary log-log's worst falls from 0.43 to 0.24 and the probit's from 0.33 to 0.18. On 30 features at 20,000 rows within the default `max_state_bytes`, the worst falls from 0.27 to 0.15.

**Two classes.** With two classes, `ordinal(link="logit")` is `glm(family="binomial")` of the upper class with its intercept negated as the threshold. `ordinal(link="cloglog")` gives $P(\text{upper}) = \exp(-e^{\theta - \eta})$, which is `glm`'s binomial `cloglog` of the *lower* class with $\eta$ negated: the convention of R's `polr` and `clm` and of scipy's `gumbel_l`.

**Cost.** On 20 features and three classes, a row costs about 3.2 µs through the bank, beside 3.9 µs for a binomial `glm` on the same features, timed together (a development build on an M-series Mac). Serving's gate is about 0.5 µs of it. The bank's state for one group is then 6.9 KB, about what the `glm`'s is.

### `online_bagging_classifier` — online bagging of a classifier

*API:* [`rheon.spec.online_bagging_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_bagging_classifier) — *Rust:* [`ensemble/bagging.rs`](../../crates/rheon-core/src/ensemble/bagging.rs) — *Outputs:* [fields](../OUTPUTS.md#online_bagging_classifier)

Online bagging (Oza and Russell, 2001) of a base classifier: `n_models` copies of the base, each learning every row a Poisson number of times, so that the copies differ as bootstrap resamples do. The emitted probabilities are the copies' mean, calibrated. Under `method="adwin"` (Bifet et al., 2009) each copy watches its own error with an ADWIN detector, and when one finds a rise, the copy with the highest error is replaced by a fresh copy of the base. `method="leveraging"` (Bifet et al., 2010) adds detectors and a heavier resample. `rheon.spec.online_bagging(spec)` builds the same spec from a base's finished spec.

| property | specification |
|---|---|
| **Use when** | A classifier you already use should be steadier, or should follow class boundaries that move; use [`arf_classifier`](#arf_classifier--adaptive-random-forest-classification) for a forest whose trees also split on random feature subsets, or [`online_boosting_classifier`](#online_boosting_classifier--online-boosting-of-a-classifier) when the base underfits. |
| **Inputs & outputs** | `features`, `label`, `classes`, `base` → `class`, `p_<label>`, optional `n_replaced` (`emit_n_replaced=True`; no `coef`). |
| **The base** | A model table, `{"type": "hoeffding_tree_classifier", "grace_period": 50}`: `ew_class`, `hoeffding_tree_classifier`, `hat_classifier`, `sgt_classifier`, or on two classes `sgd` or `ftrl` under the logistic loss or `glm` under `family="binomial"`. `glm` refits its first rows inside each copy's share of `max_state_bytes`, and takes no `offset` or `exposure` here. A base that draws random numbers of its own (`hat_classifier`'s `bootstrap_sampling`) draws from a separate stream in each copy, and a replacement takes a stream no copy has used; its `seed` is the wrapper's unless its table sets one. |
| **Cost & state** | A row reads and steps each copy `k` times for its draw `k`, steps a detector a copy, and reads the calibration's 105 maps once a class. The wrapper holds `64` bytes, the base once as the copy a replacement starts from, per copy `8` bytes and its detector's `1,040`, the lean `16` and the calibration `864`; the rest of `max_state_bytes` (default 256 KiB) is split equally among the copies. The default `min_weight` keeps `12` bytes more, outside that cap. |
| **Decay & window** | The spec's `half_life` or `lam` is the base's, and the wrapper's own sums take the same factor; `weight_sum` is the base's own to the bit, whatever the copies draw. Refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` is the base's, a count of rows: the wrapper holds it against Kish's $(\sum w)^2/\sum w^2$ of its labeled rows, and one you give against their weight. The copies hold none. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_bagging_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#online_bagging_classifier). Its parameter names are river's `ensemble.BaggingClassifier`'s, `ADWINBaggingClassifier`'s and `LeveragingBaggingClassifier`'s.

#### The update

A row of class $c$ and weight $w$, after its read, gives copy $i$ the error $e_i = 1$ if its pre-row class differs from $c$, else $0$, and its detector takes $e_i$. A rise in the mean of $e_i$ at `adwin_delta` replaces the copy with the highest error by a fresh copy of the base. Then copy $i$ learns the row at weight $w$, $k_i$ times, $k_i \sim \text{Poisson}(\lambda)$ with $\lambda$ = `lambda_value` (`1`, or `6` under leveraging bagging, whose `leveraging_rule` sets other draws). The pool is the mean of the copies' probabilities, and the emitted forecast maps it through a Bayes mixture over a grid of 105 maps

```math
q_k = (1 - g)\,\frac{p_k^{\,b}}{\sum_c p_c^{\,b}} + \frac{g}{K}
```

with temperatures $b$ from $1/4$ to $32$ and floors $g$ from $0$ to $1/2$, whose posterior returns a share to the uniform prior after each labeled row. Where the base decays nothing, the share falls as $1/(t + 1)$, and the calibration's log loss is at most $\ln 105 + \ln T$ above the best single map's over $T$ rows. Under a decay $\lambda_d$ a step, the share tends to $1 - \lambda_d$: the prior that the right map changes at the rate the decay declares. The class is decided on the pool, before the calibration, which keeps the order of the classes.

#### Example

**Bag a tree under ADWIN, and follow a boundary that turns over halfway.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Class "pos" where x0 + x1 is above 0, until the boundary turns over halfway;
# x2 and x3 are noise.
rng = np.random.default_rng(7)
n = 6_000
x = rng.uniform(-1.0, 1.0, (n, 4))
flip = np.arange(n) >= n // 2
lab = np.where((x[:, 0] + x[:, 1] > 0) ^ flip, "pos", "neg")
df = pl.DataFrame({f"x{j}": x[:, j] for j in range(4)} | {"lab": lab})

# One tree, and ten copies of it under ADWIN.
kw = dict(features=["x0", "x1", "x2", "x3"], label="lab", classes=["neg", "pos"])
tree = rp.spec.hoeffding_tree_classifier("tree", **kw)
bag = rp.spec.online_bagging(rp.spec.hoeffding_tree_classifier("bag", **kw), method="adwin")
out = rp.ModelBank([tree, bag]).fit_predict(df).tail(1_000)
for name in ("tree", "bag"):
    right = (out[name].struct.field("class").cast(pl.String) == out["lab"]).mean()
    print(f"{name:4} classed right after the turn: {right:.3f}")
```

```text
tree classed right after the turn: 0.966
bag  classed right after the turn: 0.976
```

#### Notes

**At the cap.** The copies give up what they can to fit their share (a tree's leaf observers), and a copy whose structure alone is larger than its share is refused at the start, naming the `n_models` that would fit. Loading a saved ensemble under a smaller `max_state_bytes` sheds what each copy can.

**Against river.** Over 50 streams of 2,000 rows, the log loss of the bag, the ADWIN bag and leveraging bagging over Hoeffding trees is river 0.26.1's within three paired standard errors, where both read the same leaves.

### `online_boosting_classifier` — online boosting of a classifier

*API:* [`rheon.spec.online_boosting_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_boosting_classifier) — *Rust:* [`ensemble/boosting.rs`](../../crates/rheon-core/src/ensemble/boosting.rs) — *Outputs:* [fields](../OUTPUTS.md#online_boosting_classifier)

Online boosting (Oza and Russell, 2001) of a base classifier: `n_models` copies of the base in a chain. Each row passes down the chain with a weight that grows where the copies before missed it, so each copy learns the rows the earlier ones got wrong. The copies vote by their accuracy, and the vote is calibrated as [`online_bagging_classifier`](#online_bagging_classifier--online-bagging-of-a-classifier)'s pool is. `method="adwin"` replaces the worst copy when a detector finds a rise in its error. `method="bole"` (de Barros et al., 2016) is boosting-like online learning ensembles: a looser error bound, and copies taken in a random order each row. `rheon.spec.online_boosting(spec)` builds the same spec from a classifier's finished spec.

| property | specification |
|---|---|
| **Use when** | A classifier you already use underfits: one tree too shallow for a curved boundary, or a linear classifier on a boundary that is not; use [`online_bagging_classifier`](#online_bagging_classifier--online-bagging-of-a-classifier) to steady a base that overfits. |
| **Inputs & outputs** | `features`, `label`, `classes`, `base` → `class`, `p_<label>`, optional `n_replaced` (`emit_n_replaced=True`; no `coef`). |
| **The base** | As [`online_bagging_classifier`](#online_bagging_classifier--online-bagging-of-a-classifier)'s. |
| **Cost & state** | A row reads each copy, steps each `k` times for its draw `k` and, under a detector, steps one a copy; the copies' right and wrong weights are `16` bytes a copy. State as [`online_bagging_classifier`](#online_bagging_classifier--online-bagging-of-a-classifier)'s. |
| **Decay & window** | The spec's `half_life` or `lam` is the base's; the wrapper's sums, the copies' right and wrong weights among them, take the same factor, so a copy's error rate is read over the rows its fit is. Refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` is the base's, a count of rows: the wrapper holds it against Kish's $(\sum w)^2/\sum w^2$ of its labeled rows, and one you give against their weight. The copies hold none. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_boosting_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#online_boosting_classifier). Its parameter names are river's `ensemble.AdaBoostClassifier`'s and `BOLEClassifier`'s.

#### The update

A row of class $c$ and weight $w$ starts down the chain at $\lambda = 1$. Copy $i$ learns the row at weight $w$, $k_i \sim \text{Poisson}(\lambda)$ times, and then reads it: if right, its right weight $C_i$ gains $\lambda w$ and $\lambda \leftarrow \lambda (C_i + E_i) / (2 C_i)$; if wrong, its wrong weight $E_i$ gains $\lambda w$ and $\lambda \leftarrow \lambda (C_i + E_i) / (2 E_i)$. With $e_i = E_i / (C_i + E_i)$, copy $i$ votes

```math
v_i = \ln\frac{1 - e_i}{e_i} + \ln(K - 1)
```

for $K$ classes, and not at all at $e_i \ge$ `error_bound`. The pool is the vote-weighted mean of the copies' probabilities, then calibrated.

#### Example

**Boost a tree on a curved boundary.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Class "up" above a sine curve.
rng = np.random.default_rng(11)
n = 6_000
x = rng.uniform(-1.0, 1.0, (n, 2))
lab = np.where(np.sin(3.0 * x[:, 0]) > x[:, 1], "up", "down")
df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "lab": lab})

# One tree, and ten copies of it boosted.
kw = dict(features=["x0", "x1"], label="lab", classes=["down", "up"])
tree = rp.spec.hoeffding_tree_classifier("tree", **kw)
boost = rp.spec.online_boosting(rp.spec.hoeffding_tree_classifier("boost", **kw))
out = rp.ModelBank([tree, boost]).fit_predict(df).tail(1_000)
for name in ("tree", "boost"):
    right = (out[name].struct.field("class").cast(pl.String) == out["lab"]).mean()
    print(f"{name:5} classed right: {right:.3f}")
```

```text
tree  classed right: 0.945
boost classed right: 0.974
```

#### Notes

**At the cap.** As [`online_bagging_classifier`](#online_bagging_classifier--online-bagging-of-a-classifier)'s.

**Against river.** Over 50 streams of 2,000 rows, the log loss of Oza and Russell's boosting and of BOLE over Hoeffding trees is river 0.26.1's within three paired standard errors, where both read the same leaves and treat a copy worse than chance alike.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Regression models](regression.md) — ridge, RLS, lasso, Kalman filters, Huber, quantile, expectile, SGD, PA, FTRL, factorization machines, GLMs, Tobit censored regression, and isotonic calibration.
- [Forecasting, kernels, and trees](forecasting-and-trees.md) — Holt-Winters, AR, SARIMA, VAR with Granger tests, dynamic factors, kernel ridge, nearest neighbors, incremental trees, forests, rules, and bagging.
- [Covariance, moments, and dependence](covariance-and-moments.md) — EW covariance, streaming PCA, higher-order moments, wide screening, equicorrelation, block and spot realized covariance, audits, spectra, and nonlinear dependence.
- [Volatility, distributions, and sketches](volatility-and-distributions.md) — GARCH, DCC, realized jump tests, power variation, parametric densities, t-digest, and DDSketch.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov and Markov-switching regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
