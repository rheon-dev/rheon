<!-- kind: how-to -->
# Keep `kmeans` centers on the data

This how-to is for anyone who fits `kmeans` to a stream whose clusters
come and go, and wants every center to sit on a cluster that still has
rows. It sets `init`, which places the centers at the start, and
`dead_frac`, which moves a center whose cluster has vanished. It shows
how to tell when fixed centers no longer fit the rows, and says when to
fit `gmm`, a Gaussian mixture, in its place.

## Prerequisites

These steps need the library, a stream and a few choices:

- rheon installed with Polars, and numpy to make the example's data.
- A stream of numeric
  [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns,
  saved as a file in clock order, to read back with `pl.scan_parquet`.
- The number of clusters, `n_clusters`, and a
  [half-life](../GLOSSARY.md#time): how far back each center's mean
  reaches. [Time and decay](../explanation/time-and-decay.md) says how a
  model forgets along its clock.

## Re-place the center of a cluster that vanished

Use these steps when a cluster can stop and another start while the stream
runs. A center keeps the mean of the rows it was given, so once its
cluster stops, it holds less weight with each half-life. `dead_frac` sets
the weight at which the model gives up on it and moves it to the rows that
sit far from every center.

1. **Leave `init` at its default, `"lloyd"`.** It runs Lloyd's passes from
   ten k-means++ starts and keeps the best. One start can leave one center
   over two clusters, and nothing after seeding can split them, since
   their rows all sit within that center's radius. [Seeding: a model that
   places its starting
   values](../explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values)
   explains why, and measures it.
2. **Set `dead_frac` from how fast your clusters change.** A center is
   re-placed once it holds less than `dead_frac` of an equal share of the
   weight, `log2(1/dead_frac)` half-lives after its cluster vanished: 4.3
   half-lives at the default, 0.05, and 2 at 0.25. Increase it when
   regimes change faster than that. It must stay below 0.5.
3. **Build the spec with `rheon.spec.kmeans`,** giving `n_clusters`,
   `half_life` and `dead_frac`. Give `coef_every=0` too, to write every
   center on every row, as it stands after learning that row.
4. **Run it with `pl.scan_parquet(...).rheon.fit_predict([km])`.**
5. **Unnest the output with `.rheon.unnest([km])`.** Each row then has
   `cluster`, the index of the nearest center, read before the row is
   learned, and every center as `coef_cluster<j>_<feature>`.

This code makes three round clusters. At row 4,000 the one at (0, 6)
stops and a new one starts at (6, 6). It fits three centers at a
half-life of 500 rows, and prints the row at which the center that held
the vanished cluster reaches the new one, under three values of
`dead_frac`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Three clusters; at row 4,000 the one at (0, 6) stops and one at (6, 6) starts.
rng = np.random.default_rng(6)
n = 8_000
centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0], [6.0, 6.0]])
blob = rng.integers(0, 3, n)
blob[4_000:] = rng.choice([0, 1, 3], n - 4_000)               # cluster 2 vanishes, cluster 3 is born
xy = centers[blob] + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}).write_parquet("swap.parquet")


# How far center j sits from (x, y), on every row of the output.
def distance(j, x, y):
    return ((pl.col(f"coef_cluster{j}_x") - x) ** 2 + (pl.col(f"coef_cluster{j}_y") - y) ** 2).sqrt()


for dead_frac in (0.0, 0.05, 0.25):                           # 0 turns the rule off; 0.05 is the default
    # 2 and 3. The rule, and every center on every row.
    km = rp.spec.kmeans("km", features=["x", "y"], n_clusters=3, half_life=500.0,
                        dead_frac=dead_frac, coef_every=0)
    # 4 and 5. Run, and unnest the centers into columns.
    out = pl.scan_parquet("swap.parquet").rheon.fit_predict([km]).rheon.unnest([km]).collect()
    # The center nearest (0, 6) on the row before the cluster vanished, and the first row it sits within 0.5 of (6, 6).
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

At 0.25 the rule re-places the center in one jump, at row 5,199. That is
2.4 half-lives after its cluster vanished, a little later than the
formula's 2, which counts from a center that learns no rows: this one had
drifted toward the new rows, learning some of them. With the rule off, or at the default, the center
drifts the whole way instead, and reaches the new cluster at row 6,091,
before the default's 4.3 half-lives have passed. The new rows sit far
from every center at first, but each check counts them in their nearest
center's radius as if they sat at the cut. So that radius widens until
the center learns them and moves toward them. The Notes of `kmeans`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans)
give the rule, under *Far rows, split and merge*.

## Watch fixed centers leave the data

Centers fitted once, offline or on an earlier stream, can be given to
`kmeans` to label each row without learning. They stay where they were
put, so when a cluster moves, nothing in the labels says so. The inertia
does: the decayed sum of each row's squared distance to its nearest
center, over `weight_sum`, is the mean squared distance of recent rows.
It rises when the rows leave the centers.

1. **Give `centers=[[...], ...]`,** one list of coordinates a center, in
   the features' units. `n_clusters` is then `len(centers)`, and the
   centers are frozen (`learn=False`). The distances are in the
   features' own units, as scikit-learn's `KMeans.transform` gives them,
   unless you give `standardize=True`.
2. **Give `emit_inertia=True`,** and `emit_distances=True` for the
   distance to every center, as `dist_<j>`, beside the nearest's `dist`.
3. **Run the query, and divide `inertia` by `weight_sum` on each row.**
   Both are read before the row, so the ratio is the recent rows' mean
   squared distance to the centers as they stood.
4. **Compare the ratio with its level while the centers fit.** Where it
   climbs and stays up, let the centers learn: drop `centers`, and give
   `n_clusters` and `dead_frac`, as above.

This code gives the three centers of the stream above, as they stood
before row 4,000, to a frozen spec. Beside it a spec learns its centers at
`dead_frac=0.25`, in the features' units too:

```python
# 1 and 2. The first three clusters' centers, frozen, and centers that learn, each with its inertia.
specs = [
    rp.spec.kmeans("fixed", features=["x", "y"], centers=[[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]],
                   half_life=500.0, emit_distances=True, emit_inertia=True),
    rp.spec.kmeans("learned", features=["x", "y"], n_clusters=3, half_life=500.0, dead_frac=0.25,
                   standardize=False, emit_inertia=True),
]
out = pl.scan_parquet("swap.parquet").rheon.fit_predict(specs).collect()

# 3. Each spec's mean squared distance of recent rows, before and after the cluster at (0, 6) moves.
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

Before row 4,000 both read 2.04, the mean squared distance of a round
cluster of unit spread in two columns, about 2. From row 4,000 a third of
the rows sit at (6, 6), at least 6 from every fixed center, and the frozen spec's
ratio climbs to 11.8 and stays there. The learning spec's climbs too,
until a center reaches the new cluster, near row 6,100, and then falls
back to 2.10.

## Fit a mixture where the clusters differ in spread

`kmeans` puts a row in the cluster of its nearest center, so where one
cluster is much wider than another, the wide cluster's rows near the tight
one's center are put in the tight one. `gmm` fits a Gaussian mixture by
online EM, each component with its own spread and orientation, and puts a
row in the component most likely to have drawn it. It also writes each
component's probability, `p_<j>`, and the row's log-density, `loglik`,
which is an anomaly score read before the row is learned. [Cluster with a
Gaussian mixture](cluster-with-a-gaussian-mixture.md) chooses its
components and their covariance.

1. **Replace `kmeans(n_clusters=K)` with `gmm(n_components=K)`,** and give
   `seed` for the same start on every run. It starts from batch EM once
   its rows identify and separate the components.
2. **Read `cluster`, the most likely component, and `p_<j>` on each
   row.**

This code makes a tight cluster and one five times as wide, and labels the
rows with each model:

```python
# Two clusters: a tight one at (0, 0) and a wide one at (3, 0), five times its spread.
rng = np.random.default_rng(14)
n = 6_000
truth = rng.integers(0, 2, n)
spread = np.where(truth == 0, 0.4, 2.0)[:, None]
points = np.where(truth[:, None] == 0, [0.0, 0.0], [3.0, 0.0]) + spread * rng.standard_normal((n, 2))
pl.DataFrame({"a": points[:, 0], "b": points[:, 1], "truth": truth}).write_parquet("spreads.parquet")

# k-means, which reads the distance to each center, and a mixture, which reads each cluster's spread too.
inf = float("inf")
specs = [
    rp.spec.kmeans("kmeans", features=["a", "b"], n_clusters=2, half_life=inf),
    rp.spec.gmm("gmm", features=["a", "b"], n_components=2, half_life=inf, seed=0),
]
out = pl.scan_parquet("spreads.parquet").rheon.fit_predict(specs).collect().slice(1_000)
for name in ("kmeans", "gmm"):
    agree = (out[name].struct.field("cluster") == out["truth"]).mean()     # the labels are numbered as seeded
    print(f"{name}: {max(agree, 1 - agree):.1%} of the rows after the first 1,000 in their true cluster")
```

```text
kmeans: 82.7% of the rows after the first 1,000 in their true cluster
gmm: 96.9% of the rows after the first 1,000 in their true cluster
```

## Check that it worked

Give `coef_every=0` and plot or print each center's coordinates on the
rows after a cluster vanishes, as the recipe does. Every center should
come to sit on a cluster that still has rows.

| what you see | what it means | what to do |
|---|---|---|
| a center stays where a cluster used to be, many half-lives on | the weight it holds has not yet fallen below `dead_frac` of an equal share | increase `dead_frac` |
| a small cluster loses its center whenever a far row arrives | a cluster lighter than `dead_frac / n_clusters` of the stream counts as dead | lower `dead_frac` |
| one center over two clusters from the start | a single seeding start left it there, and the split-merge move cannot see it | leave `init` at `"lloyd"` |
| a `ValueError` naming `dead_frac` | it is below 0 or not finite, 0.5 or more, where the re-placed center starts at the floor itself, or above 0 beside `split_merge=0`, which runs no check for the rule to run at | keep it below 0.5, and leave `split_merge` above 0 |

The fields are defined in [OUTPUTS.md](../OUTPUTS.md#kmeans), and every
parameter in `kmeans`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans),
whose Notes give the measurements behind `dead_frac`'s limit under *Dead
centers*. [`kmeans` in
MODELS.md](../MODELS.md#kmeans--exponentially-weighted-k-means) shows the
split-merge move, which gives a center to a cluster born after seeding,
when no center has died.
