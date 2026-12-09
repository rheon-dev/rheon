<!-- kind: how-to -->
# Choose `micro`'s `eps`

Tune `eps`—the single required parameter of density-based streaming clustering with `micro`—to recover arbitrarily shaped clusters without fixing `n_clusters` upfront. `eps` bounds the radius of the small micro-cluster summaries linked into clusters. An overly tight or overly coarse value shows up immediately in `n_clusters`, `n_micro`, and `outlier`.

## Prerequisites

Prepare the environment, stream, and starting estimate before tuning `eps`:

- rheon installed with Polars, plus NumPy to generate the example data.
- A clock-ordered Parquet file of numeric [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns scanned with `pl.scan_parquet`.
- A [half-life](../GLOSSARY.md#time) controlling how quickly inactive summaries fade and prune along the clock ([Time and decay](../explanation/time-and-decay.md)).
- Familiarity with [`micro` in MODELS.md](../MODELS.md#micro--density-based-clustering-any-shape) for how micro-cluster summaries form and link into clusters. For spherical clusters with fixed `K`, see [Keep `kmeans` centers on the data](keep-kmeans-centers-on-the-data.md). For elliptical clusters with probabilities, see [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md).

## Choose `eps`

`micro` compresses incoming rows into micro-cluster summaries, each storing a decayed weight, center, and radius (bounded by `max_clusters` and `max_state_bytes`). A summary absorbs a row only while its radius stays within `eps·√p` for `p` features, so one `eps` value means the same thing across dimensions. Under the default `standardize=True`, `eps` is measured in units of each feature's exponentially weighted standard deviation. Summaries become established once their weight reaches `beta_mu` times the stream's mean row weight (default `3`), and only established summaries link into clusters.

1. **Start around `0.07` for 2D non-convex shapes and around `0.3` for well-separated clusters in 20 dimensions.** On 20,000-row benchmarks, two moons (`eps=0.07`), concentric rings (`eps=0.1`), and five 20D Gaussians (`eps=0.3`) each achieved an adjusted Rand index of `1.000`.
2. **Construct the spec with `rheon.spec.micro`,** passing `features`, `half_life`, and `eps`.
3. **Run it over a sample stretch with `pl.scan_parquet(...).rheon.fit_predict([mc])`** and expand `mc` with Polars' `unnest("mc")`.
4. **Inspect `n_clusters`, `n_micro`, and `outlier` on the trailing rows.** `n_clusters` counts active clusters, `n_micro` counts active summaries, and `outlier` flags rows that no established summary absorbed.
5. **Increase `eps` if nearly every row is an `outlier`.** Overly tiny summaries never reach `beta_mu` before pruning removes them.
6. **Lower `eps`—or set `macro_link=2`—if `n_micro` matches your expected cluster count while `n_clusters` is smaller.** With `macro_link` unset, link distance derives from inter-summary spacing, causing coarse summaries to bridge separate clusters. Setting `macro_link=2` links only summaries whose radii physically touch.

This example simulates three spherical clusters of spread `0.3` spaced `5` units apart. It compares an overly small `eps` (`0.002`), a well-tuned one (`0.07`), and a coarse one (`0.3`, with and without `macro_link=2`):

```python
import numpy as np
import polars as pl
from rheon import polars as rp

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

At `eps=0.002`, no summary reaches `beta_mu`, leaving every row flagged as an outlier. At `eps=0.07`, 23 fine summaries resolve all 3 clusters cleanly with a 1% outlier rate. At `eps=0.3`, each cluster collapses into a single summary and automatic spacing links all 3 into 1 cluster—until `macro_link=2` separates them cleanly.

## Check that it worked

Test on a known segment where the true cluster count is clear: `n_clusters` should match the planted count and in-cluster `outlier` flags should stay near zero. On a benchmark of four clusters plus 5% uniform background noise across a box three times their span, `micro` flagged 94% of scattered points and only `0.3%` of true cluster members.

| what you see | what it means | what to do |
|---|---|---|
| nearly every row flagged `outlier` with null `cluster` | `eps` is too small for summaries to reach `beta_mu` before pruning | increase `eps` |
| `n_micro` near expected clusters, but `n_clusters` is smaller | `eps` is too coarse, causing the derived link distance to bridge separate clusters | lower `eps`, or set `macro_link=2` |
| `TypeError` naming `eps` | required parameter `eps` was omitted | pass `eps`, starting from step 1's benchmarks |
| `ValueError` naming `eps` | `eps` is `0`, negative, or non-finite | pass a finite positive value |

See [OUTPUTS.md](../OUTPUTS.md#micro) for field definitions and [`rheon.spec.micro`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro) for every parameter, including `beta_mu`, `macro_link`, and clock-unit `prune_every`.
