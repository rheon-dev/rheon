<!-- kind: how-to -->
# Cluster rows with a Gaussian mixture

This how-to is for anyone who clusters the rows of a stream, such as
sensor readings or trades, where the clusters differ in size, spread or
orientation. It fits `gmm`, a Gaussian mixture learned one row at a time,
chooses its number of components and their shape from the stream's own
log-densities, and flags the rows that no component describes.

## Prerequisites

These steps need the library and the stream:

- rheon installed with Polars, and numpy for the recipes. Each recipe
  builds its own data and saves it to a parquet file.
- The columns to cluster, in [clock](../GLOSSARY.md#time) order, in units
  whose variance is well above `reg_covar`'s 1e-6. Scale returns or other
  small columns first.
- The parameters of
  [`rheon.spec.gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#gmm--a-gaussian-mixture-by-online-em) gives the
  update equations.

## Fit the mixture and choose its shape

`gmm` writes, on each row, the component most likely to have drawn it
(`cluster`), each component's probability (`p_<j>`) and the row's
log-density under the mixture (`loglik`), all read before the row is
learned. A mean `loglik` is then an out-of-sample score, so it compares
mixtures of different sizes and shapes fairly: the higher, the better the
mixture describes rows it had not seen.

1. **Give `features` the columns to cluster, and `n_components` the
   number of clusters.**
2. **Give `covariance_type`:** `"full"` (the default) for clusters of any
   orientation, `"diag"` for clusters along the axes, `"spherical"` for
   round ones, or `"tied"` for clusters of one shared shape.
3. **Give `half_life`:** `float("inf")` for clusters that hold still, or a
   number of rows for clusters that move.
4. **Give `seed`,** so that every run starts from the same seeds.
5. **Run one spec per choice, and compare their mean `loglik` on the same
   rows.** Each spec's fields are null until its start, which waits until
   batch EM on the rows so far identifies and separates every component.

This code draws 6,000 rows from three clusters: a round tight one, a long
one on a diagonal, and a flat one. From row 5,000, 2% of the rows are
scattered anywhere:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Three clusters, half, 30% and 20% of the rows, with their own centers and covariances.
rng = np.random.default_rng(31)
n = 6_000
which = rng.choice(3, n, p=[0.5, 0.3, 0.2])
centers = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 4.0]])
covs = np.array([[[0.3, 0.0], [0.0, 0.3]], [[2.0, 1.8], [1.8, 2.0]], [[1.0, 0.0], [0.0, 0.1]]])
points = centers[which] + np.einsum("nij,nj->ni", np.linalg.cholesky(covs)[which], rng.standard_normal((n, 2)))
# From row 5,000, 2% of the rows land anywhere in the square from -6 to 10.
odd = (np.arange(n) >= 5_000) & (rng.random(n) < 0.02)
points[odd] = rng.uniform(-6.0, 10.0, (odd.sum(), 2))
pl.DataFrame({"a": points[:, 0], "b": points[:, 1], "odd": odd}).write_parquet("mix.parquet")

# 1 to 5. Two, three and four full components, and three of the simpler shapes.
inf = float("inf")
shapes = [("full", 2), ("full", 3), ("full", 4), ("diag", 3), ("spherical", 3)]
specs = [
    rp.spec.gmm(f"{kind} {k}", features=["a", "b"], n_components=k, covariance_type=kind, half_life=inf, seed=0)
    for kind, k in shapes
]
out = pl.scan_parquet("mix.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# The first row each fit reads, and its mean log-density on rows 1,000 to 4,999.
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
diag 3: first fit at row 64, mean log-density -3.223
spherical 3: first fit at row 128, mean log-density -3.323
```

Three full components score highest. Two components cannot describe
three clusters, and the diagonal and spherical shapes cannot follow the
long cluster's tilt. Four components never start: the start needs the
fit with four to beat the fit with three by `delta_bic`, and a stream of
three clusters never gives it that evidence. From row 128 on, its rows
read `withheld_reason` `"not_separated"`.

**Read the components with `bank.coef()`.** Each component's weight,
mean and covariance are its terms, one row each:

```python
bank = rp.ModelBank([specs[1]])
bank.fit(pl.scan_parquet("mix.parquet"))
found = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
for r in found.iter_rows(named=True):
    a, b = round(r["a"], 2) + 0.0, round(r["b"], 2) + 0.0  # + 0.0: no "-0.0"
    print(f"{r['cluster']}: weight {r['weight']:.2f}, mean ({a:.2f}, {b:.2f}), "
          f"variances {r['cov_a_a']:.2f} and {r['cov_b_b']:.2f}, covariance {r['cov_a_b']:.2f}")
```

```text
0: weight 0.49, mean (-0.02, 0.00), variances 0.30 and 0.31, covariance 0.01
1: weight 0.30, mean (3.95, -0.04), variances 2.00 and 2.04, covariance 1.81
2: weight 0.21, mean (2.02, 4.02), variances 1.01 and 0.17, covariance -0.06
```

The weights and means are the planted ones, and the long cluster's
covariance of 1.81 is its planted 1.8. The components are numbered by
weight at the start, largest first, and each keeps its number for the
rest of the run.

## Flag the rows that no component describes

A row far from every component has a low `loglik`, read before the row
is learned. That makes `loglik` an anomaly score.

1. **Choose a threshold from `loglik` on a stretch you know was
   healthy,** such as its 0.1% quantile there.
2. **Flag the rows below it** with a Polars condition, and filter or
   inspect them.

This code sets the threshold on rows 1,000 to 4,999 and flags the rows
from 5,000 on, where the scattered rows begin:

```python
# 1. The threshold: the 0.1% quantile of the log-density on rows 1,000 to 4,999.
loglik = out["full 3"].struct.field("loglik")
threshold = loglik.slice(1_000, 4_000).quantile(0.001)

# 2. The rows from 5,000 on below it, against the rows planted there.
late = out.slice(5_000).with_columns(flag=loglik.slice(5_000) < threshold)
caught = late.filter(pl.col("flag") & pl.col("odd")).height
print(f"threshold {threshold:.2f}: {late['flag'].sum()} rows flagged, {caught} of the {late['odd'].sum()} scattered rows")
```

```text
threshold -8.56: 14 rows flagged, 12 of the 15 scattered rows
```

Twelve of the 15 scattered rows are flagged, beside two rows of the
clusters. The three missed have a log-density above the threshold: they
landed where the clusters' own rows land, so no score of the row alone
tells them apart.

## Check the result

**Print the first row each spec fits, its mean `loglik`, and its
components.** A mixture that describes the stream starts within a few
hundred rows, scores higher than its rivals on the same rows, and has
components whose weights and means you can name.

| what you see | what it means | what to do |
|---|---|---|
| `withheld_reason` `"not_separated"` on every row | the stream holds fewer clusters than `n_components`, or they overlap too much to tell apart | lower `n_components`, or lower `delta_bic` to ask for less evidence |
| `withheld_reason` `"not_identified"` on every row | a feature's variance is below `reg_covar`, or the buffer cannot hold the rows the start needs | scale the features, or increase `max_state_bytes` |
| `withheld_reason` `"above_max_state_bytes"` | the buffer is full and the start has not passed | increase `max_state_bytes`, or use fewer components or features |
| one component's weight falls toward 0 under a finite `half_life` | its cluster stopped getting rows | nothing: it takes rows again if they return near it |
| a component spread over two clusters | the start fitted fewer clusters than there are, as one | increase `n_init` for more starts, and compare `loglik` |

Every parameter is in `gmm`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm),
whose Notes give the start's three conditions and the rows each needs.
The fields are in [OUTPUTS.md](../OUTPUTS.md#gmm). [Keep `kmeans` centers
on the data](keep-kmeans-centers-on-the-data.md) clusters by the distance
to each center alone.
