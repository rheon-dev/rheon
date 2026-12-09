<!-- kind: reference -->
# Clustering and classification

Five models assign each row to a cluster discovered from features alone or to a supervised class learned from a `label` column. Every assignment, distance, and class probability is computed strictly before learning the row so predictions remain out-of-sample. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

### `kmeans` — exponentially weighted k-means

*API:* [`rheon.spec.kmeans`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) — *Rust:* [`cluster/kmeans.rs`](../../crates/rheon-core/src/cluster/kmeans.rs) — *Outputs:* [fields](../OUTPUTS.md#kmeans)

Exponentially weighted k-means clustering over numeric feature columns.

Use `kmeans` when cluster count is known and clusters are roughly spherical: each row is assigned to the nearest of `n_clusters` centers before learning. Use [`micro`](#micro--density-based-clustering-any-shape) for arbitrary cluster shapes or unknown counts, and [`hmm`](regimes.md#hmm--which-regime-are-we-in) when cluster membership depends on the preceding row's regime.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans), and output fields in [OUTPUTS.md](../OUTPUTS.md#kmeans). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each center tracks the exponentially weighted mean of rows assigned to it (`ew_cov`'s mean recursion per cluster). For feature vector `x`, center `c_j`, and decayed cluster weight `n_j`:

```
j*    = argmin_j ‖x − c_j‖²          distances in units of each feature's EW sd (standardize=False: raw units)
n'_j  = λn_j                          every other center
n'_j* = λn_j* + w                     c'_j* = c_j* + (w/n'_j*)(x − c_j*)
```

Three maintenance rules keep centers tracking live data: initial seeding, split-merge moves to capture clusters born after seeding, and dead-center re-placement when a cluster vanishes. Extreme outliers leave `n_j` and `c_j` unchanged and wait for a split-merge move. See *Seeding*, *Far rows, split and merge*, and *Dead centers* in the docstring's Notes.

Pass `centers` to assign rows against fixed centers without learning (`learn=False`, defaulting `standardize=False` and `min_weight=0`). Set `emit_distances=True` to emit distances `dist_0..dist_{k-1}` to every center, and `emit_inertia=True` to emit pre-row exponentially weighted `inertia` (weighted sum of squared distances to the nearest center).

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

Before row `4,000`, clusters `1` and `3` split one blob (~`170` rows each). Once the fourth blob appears, split-merge moves cluster `3` onto it so all four clusters settle near a quarter of incoming rows.

#### See also

Guides and related models:

- Tune `init` and `dead_frac` in [Keep `kmeans` centers on the data](../how-to/keep-kmeans-centers-on-the-data.md).
- [`micro`](#micro--density-based-clustering-any-shape): arbitrary-shape density clustering with automatic cluster count and noise flags.
- [`hmm`](regimes.md#hmm--which-regime-are-we-in): temporal Gaussian regimes seeded with `kmeans`'s `init`.
- [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments): supervised Gaussian classes from a `label=` column.

#### Notes

**Buffered seeding and replay.** Seeding collects `warm_rows` rows, places starting centers, and replays the buffer. See [Seeding](../explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values) for why `10` starts are evaluated by default, Fränti benchmark results, and per-group overhead.

**Parity with scikit-learn.** `init="lloyd"` matches scikit-learn's `KMeans(n_init=10)` on identical weighted rows, and `init="k-means++"` matches scikit-learn's `kmeans_plusplus` in distribution. Across hundreds of thousands of rows, streaming assignments match both ground-truth clusters and scikit-learn's `KMeans`.

### `gmm` — a Gaussian mixture by online EM

*API:* [`rheon.spec.gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm) — *Rust:* [`cluster/gmm.rs`](../../crates/rheon-core/src/cluster/gmm.rs) — *Outputs:* [fields](../OUTPUTS.md#gmm)

Streaming Gaussian mixture model fitted row by row via online expectation-maximization.

Use `gmm` when observations come from a fixed number of Gaussian clusters differing in weight, spread, or covariance orientation. Before learning each row, `gmm` emits component responsibilities, mixture log-density, and the most probable component. Use [`kmeans`](#kmeans--exponentially-weighted-k-means) when distance to nearest spherical centers suffices.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm), and output fields in [OUTPUTS.md](../OUTPUTS.md#gmm). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each component maintains an exponentially weighted mean and covariance updated with weight `w r_j`, using pre-row responsibilities (Cappé and Moulines' online EM in mean form):

```
r_j   = π_j N(x; μ_j, Σ_j) / Σ_l π_l N(x; μ_l, Σ_l)      Σ_j = C_j + reg_covar · I
W'_j  = λW_j + w r_j                                    μ'_j = μ_j + (w r_j / W'_j)(x − μ_j)
C'_j  = (λW_j / W'_j)(C_j + (w r_j / W'_j)(x − μ_j)(x − μ_j)ᵀ)
```

Under `covariance_type="tied"`, all components share one pooled covariance matching the offline M-step `Σ_j W_j C_j / W` (`W = Σ_j W_j`). Because the scatter update is linear in `W_j C_j`, summing across components updates the shared covariance directly without storing per-component `C_j`:

```
C'_W = (λW / W')C_W + Σ_j (λW_j / W'_j)(w r_j / W')(x − μ_j)(x − μ_j)ᵀ     Σ = C_W + reg_covar · I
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

Use `micro` when clusters are non-convex (rings, moons, filaments), their count is unknown, or isolated points should be flagged as noise. Clusters emerge, merge, and expire automatically as the stream evolves. Use [`kmeans`](#kmeans--exponentially-weighted-k-means) when cluster count is fixed and shapes are roughly spherical.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro), and output fields in [OUTPUTS.md](../OUTPUTS.md#micro). See [Choose `micro`'s `eps`](../how-to/keep-kmeans-centers-on-the-data.md#choose-micros-eps) for setting `eps` and diagnosing poor values. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Extending DenStream's micro-clusters with periodic linking, each *summary* stores a decayed weight `n`, center `c`, and RMS radius `ν`. A summary becomes *established* once its weight reaches `beta_mu` times the stream's mean row weight `w̄`. Distances are measured in units of each feature's exponentially weighted standard deviation floored by `scale_floor` (as in [`kmeans`](#kmeans--exponentially-weighted-k-means)). For `p` features, a row merges into a summary only if the resulting radius stays within `eps·√p`:

```
r²(j, v) = a ν²_j + a b ‖x − c_j‖²      a = n_j/(n_j + v),  b = v/(n_j + v)
n_j  ← λ n_j                                             every summary
j*   = the nearest established summary, if r²(j, w̄) ≤ eps² p,
       else the nearest summary not yet established, if r²(j, w̄) ≤ eps² p,
       else a new summary at x
ν²_j* ← min(r²(j*, w), eps² p)     c_j* ← c_j* + (w/(n_j* + w))(x − c_j*)     n_j* ← n_j* + w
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

**Arbitrary shapes and outlier separation.** Over `20,000` rows (`half_life=3,000`), `micro` reaches ARI `1.000` on moons (`eps=0.07`), concentric rings (`0.1`), and five `20`-dimensional Gaussians (`0.3`), where `kmeans` fails on moons and rings. On four clusters with `5%` uniform noise in a `3×`-wide box (`40,000` rows, `half_life=2,000`, `eps=0.07`), `94%` of noise rows flagged `outlier` versus `0.3%` of cluster rows. (The `61%` rate above reflects noise landing directly on the rings.) On four clusters where one stops mid-stream and a fifth appears (`half_life=1,000`), the new cluster received its ID within `31` rows.

### Keeping a covariance invertible: four words

Covariance matrices estimated from few rows are singular, yet density and Mahalanobis computations require an invertible matrix. Each model retains the regularization parameter name of its reference library:

| word | in | what it adds | does it fade? |
|---|---|---|---|
| `precision_prior` | `ew_cov`, `ew_class`, `hmm` | `ω I`, `ω = precision_prior · s` with `s` falling as rows arrive, to the co-moments (`hmm`'s states forget toward a prior and use it only where a feature has no pooled variance, or under `"tied"` and `learn=False`) | yes |
| `reg_covar` | `gmm` | `reg_covar · I` to each component's covariance, as scikit-learn's `GaussianMixture(reg_covar=)` | no |
| `reg_param` | `ew_class` | the mix `(1 − reg_param) · C + reg_param · I`, as scikit-learn's `QuadraticDiscriminantAnalysis(reg_param=)` | no |
| `var_smoothing` | `ew_class` under `"diag"` | `var_smoothing · max_i (total variance)_i` to every class variance, as scikit-learn's `GaussianNB(var_smoothing=)` | no |
| `shrinkage` | `ew_cov`, `ew_class` | a pull toward a target, `(1 − s) C + s T`, `s` estimated (`"ledoit_wolf"`, `"oas"`) or given, `T = μ I` or `shrinkage_target` | `s` is read afresh on each row |

`precision_prior` is a fading diagonal ridge (in squared feature units) that enables prediction from row `1` and washes out as data accumulate. The remaining parameters apply persistent regularization or dynamic shrinkage. Models supporting multiple regularizers refuse conflicting combinations on the same matrix (such as `reg_param` alongside `var_smoothing` or `shrinkage`).

### `ew_class` — Gaussian classification on `ew_cov` moments

*API:* [`rheon.spec.ew_class`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class) — *Rust:* [`ewclass.rs`](../../crates/rheon-core/src/ewclass.rs) — *Outputs:* [fields](../OUTPUTS.md#ew_class)

Supervised Gaussian classifier (QDA, LDA, or Gaussian naive Bayes) built on per-class exponentially weighted moments.

Use `ew_class` to classify rows against a known `label` column with declared `classes`. `covariance_type` selects quadratic discriminant analysis (`"full"`), linear discriminant analysis (`"tied"`), or Gaussian naive Bayes (`"diag"`). Use [`hmm`](regimes.md#hmm--which-regime-are-we-in) when regimes are unlabeled and sequential, and [`kmeans`](#kmeans--exponentially-weighted-k-means) for unsupervised clustering.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class), and output fields in [OUTPUTS.md](../OUTPUTS.md#ew_class). It takes `label` instead of `targets`. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each class `c` maintains an [`ew_cov`](moments.md#ew_cov--exponentially-weighted-moments) state (`n_c`, mean `μ_c`, and population centered covariance `C_c` without a `ddof` correction, matching `ew_cov(bias=True)`). With class share `π_c` and fading ridge `ω_c = precision_prior · s_c`, each row is classified by Gaussian Bayes rule before updating its true class:

```
π_c = n_c / Σ n         ω_c = precision_prior · s_c
M_c = C_c + ω_c I  ("full")      M = Σ π_c M_c  ("tied")      diag(C_c) + ω_c I  ("diag")
ℓ_c = ln π_c − ½ ln det M_c − ½ (x − μ_c)ᵀ M_c⁻¹ (x − μ_c)
p_c = exp(ℓ_c − max ℓ) / Σ exp(ℓ − max ℓ)                  class = argmax ℓ
n_c ← λ n_c + w·[y = c]        μ_c, C_c ← weighted Welford on the row's own class
s_c ← s_c · λn_c / (λn_c + w)  on the row's own class, and 1 on its first row
```

Pass `priors` (a list aligned with `classes` or a dict keyed by class name) to override empirical class shares `π_c`. For persistent regularization, pass `reg_param` in `[0, 1]` for `(1 - reg_param) · C_c + reg_param · I`. Under `covariance_type="diag"`, pass `var_smoothing` to add `var_smoothing · max_i total_var_i` via the law of total variance. Setting either regularizer defaults `precision_prior` to `0.0`.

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
- [`ew_cov`](moments.md#ew_cov--exponentially-weighted-moments): single-population running moments backing each class.
- [`hmm`](regimes.md#hmm--which-regime-are-we-in): unsupervised Gaussian regimes with state transitions.
- [`kmeans`](#kmeans--exponentially-weighted-k-means): unsupervised spherical clustering.

#### Notes

**Bayes-rate convergence and calibration.** On `200,000` rows of three `6`-dimensional Gaussian classes (shares `0.5`, `0.3`, `0.2`, distinct covariances), second-half accuracy stays within `0.01` of the Bayes rate and every probability bin calibrates within `0.03` of observed class frequency.

### `hoeffding_tree_classifier` — incremental classification tree

*API:* [`rheon.spec.hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier) — *Rust:* [`hoeffding_tree_classifier.rs`](../../crates/rheon-core/src/hoeffding_tree_classifier.rs) — *Outputs:* [fields](../OUTPUTS.md#hoeffding_tree_classifier)

Incremental decision tree classifier (Domingos and Hulten's Very Fast Decision Tree, VFDT) growing axis-aligned splits from per-feature Gaussian observers under a fixed memory cap.

Use `hoeffding_tree_classifier` on a `label` column with declared `classes` when decision boundaries are nonlinear or piecewise. Use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) when classes are well modeled by Gaussian moments or require exponential forgetting.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier), and output fields in [OUTPUTS.md](../OUTPUTS.md#hoeffding_tree_classifier). It takes `label` instead of `targets`, refuses decay and hard windows, and interprets row weights as frequency weights.

#### The update

Each row routes from root (`x[f] <= threshold` left) to a leaf and predicts `class` and `p_<label>` strictly before learning. Each leaf tracks class weights `n_c` plus active Gaussian observers `(W, mean, S, min, max)` per `(feature, class)`. Leaf prediction uses class shares `n_c / Σ n` (`"majority"`), Gaussian naive Bayes once leaf weight reaches `nb_threshold` (`"naive_bayes"`), or whichever has higher prior leaf accuracy (`"adaptive"`, default). Every `grace_period` learned weight, each feature evaluates `n_splits` evenly spaced thresholds between observed min and max via Gaussian CDF splits under `"info_gain"`, `"gini"`, or `"hellinger"` (binary only):

```text
eps = sqrt(R^2 ln(1 / delta) / (2 W))        R = 1 ("gini"), log2(max(classes seen, 2)) (otherwise)
split when  G(best) - G(second) > eps   or   eps < tau
```

Setting `merit_preprune = True` includes a null split at merit `0.0`. All transcendentals (`erf`, `log`, `log2`, `exp`) route through pure-Rust `libm` for cross-platform bit-identical trees and saved states.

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
classed right, out-of-sample: 0.994
```

#### Notes

**Memory cap and leaf observer management.** `max_state_bytes` defaults to `256 KB` (ceiling `64 MiB`). Splits pause whenever the tree structure alone would exceed the cap. After every split—and every `ceil(grace_period) * max(1, active_leaves)` learned rows while capped—eligible leaves rank by majority-class error weight (`total - max(counts)`). Only the highest-promise leaves keep Gaussian observers within the remaining budget. Leaves stopped by `max_share_to_split` or a winning null split stay permanently inactive. Cap-deactivated leaves keep stepping class counts and reactivate with fresh observers if their promise rises back into budget.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Linear models](linear.md) — regression, robust fits, splines, autoregression, kernel ridge, and trees.
- [Moments and correlation](moments.md) — running covariances, volatility, distributions, quantiles, and dependence.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
