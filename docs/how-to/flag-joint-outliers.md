<!-- kind: how-to -->
# Flag joint outliers

This how-to is for anyone who watches several columns of a stream and
wants to flag the rows that are far from the rest once the columns'
correlations are allowed for. Such a row can have every column in range,
with only the combination odd. It uses `ew_cov`'s Mahalanobis distance and
a threshold from the distances seen before each row, and two tree
detectors for rows whose columns no mean and covariance describe.

## Prerequisites

These steps need the library and a few columns that move together:

- rheon installed with Polars, and numpy to make the example's data.
- A stream with two or more numeric columns, read as the
  [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) of an
  [`ew_cov`](../MODELS.md#ew_cov--exponentially-weighted-moments) spec.
  The distance reads an inverse of their covariance on every row, which
  takes O(k³) time for `k` columns.
- A [half-life](../GLOSSARY.md#time): how far back the mean and the
  correlations reach. [Time and decay](../explanation/time-and-decay.md)
  says how a model forgets along its clock.

## Flag the rows far from the mean

`mahal` is the row's distance from the mean in standard deviations, with
the correlations allowed for: with one column and a negligible
`precision_prior`, it is `|z|`. Use a quantile of the distances seen
before each row as the threshold: it assumes no distribution.

1. **Add `"mahal"` to the spec's `stats`.** Each row gains `mahal`, read
   before the row is learned, so it is
   [out-of-sample](../explanation/out-of-sample.md).
2. **Give `precision_prior=1e-6`.** `mahal` needs it: a ridge on the
   co-moments, in the features' squared units, that makes their inverse
   solvable on the first rows. It fades as rows arrive, so a small value
   serves.
3. **Give `mahal_quantiles=[0.99]`.** Each row gains `mahal_q0.99`, the
   exponentially weighted 99th percentile of the distances before it, at
   the model's half-life. The row's own distance joins after it is read.
4. **Add the spec to the query with `rheon.fit_predict([mv])`.** The
   rows gain the spec's output column, `mv`, which holds its fields.
5. **Unnest `mv` with Polars' `unnest("mv")`.** Its fields become columns.
6. **Run the query with `collect()`.** Each row then has `mahal` and
   `mahal_q0.99` as columns.
7. **Keep the rows where `mahal > mahal_q0.99`.** About one row in a
   hundred passes: the rows far from the mean once the correlations are
   allowed for.

This code makes two columns that correlate at 0.9 and a third on its own.
At four rows it sets `x0` to 1.5 and `x1` to −1.5: each is in range, but
two columns that move together seldom move apart that far. It flags the
rows and prints the planted four:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two columns that correlate at 0.9, a third on its own, and four rows where only the combination is odd.
rng = np.random.default_rng(7)
n = 5_000
a, b, c = rng.standard_normal((3, n))
x0, x1 = a, 0.9 * a + np.sqrt(1 - 0.9**2) * b
planted = [1_500, 2_500, 3_500, 4_500]
x0[planted], x1[planted] = 1.5, -1.5
pl.DataFrame({"x0": x0, "x1": x1, "x2": c}).write_parquet("joint.parquet")

# Fit the distances, and keep the rows past the threshold.
mv = rp.spec.ew_cov(
    "mv", features=["x0", "x1", "x2"], half_life=1_000.0,
    stats=["mean", "std", "mahal"],      # 1. the distance, and each column's own spread to compare
    precision_prior=1e-6,                # 2. needed by mahal; fades as rows arrive
    mahal_quantiles=[0.99],              # 3. adds mahal_q0.99
)
out = pl.scan_parquet("joint.parquet").with_row_index("row").rheon.fit_predict([mv]).unnest("mv").collect()   # 4 to 6. add the spec, unnest the fields, run
flagged = out.filter(pl.col("mahal") > pl.col("mahal_q0.99"))   # 7. the rows far from the mean
print(f"flagged {flagged.height} of {out.height} rows")
# Each planted row: its columns in their own standard deviations, and its distance against the threshold.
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

Each planted column sits about 1.5 of its standard deviations from its mean,
which a check of one column at a time passes. Its distance is about twice
the threshold, because `x0` and `x1` moved apart where they almost always
move together.

## Choose the half-life by the log-density

The threshold flags about one row in a hundred at any half-life, so the
share flagged cannot choose it. A half-life too long keeps a correlation
that has moved, and one too short reads a noisy covariance. `loglik` is
the row's Gaussian log-density under the mean and covariance read before
it, `−(k ln 2π + ln|S| + mahal²) / 2`. Its mean over the rows is higher
for the covariance that predicted them better.

1. **Add `"loglik"` to `stats`,** beside `"mahal"`. It needs
   `precision_prior`, as `mahal` does.
2. **Give the bank one spec per half-life to try,** each with its own
   name.
3. **Run the query, and average each spec's `loglik` over the rows after
   the first few half-lives.**
4. **Flag the rows with the half-life whose mean is highest.**

This code makes two columns whose correlation moves from 0.9 to −0.5 at row
5,000, and tries five half-lives:

```python
# Two columns that correlate at 0.9 until row 5,000, and at -0.5 after it.
rng = np.random.default_rng(8)
n = 10_000
rho = np.where(np.arange(n) < 5_000, 0.9, -0.5)
a, b = rng.standard_normal((2, n))
pl.DataFrame({"x0": a, "x1": rho * a + np.sqrt(1 - rho**2) * b}).write_parquet("drift.parquet")

# 1 and 2. One spec per half-life, each with the log-density beside the distance.
specs = [
    rp.spec.ew_cov(f"hl{h:.0f}", features=["x0", "x1"], half_life=h, stats=["mahal", "loglik"],
                   precision_prior=1e-6, mahal_quantiles=[0.99])
    for h in (10.0, 30.0, 100.0, 300.0, 3_000.0)
]
out = pl.scan_parquet("drift.parquet").rheon.fit_predict(specs).slice(1_000).collect()

# 3. Each half-life's mean log-density, and the share of rows its threshold flags.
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

The half-life of 100 rows predicts the rows best. At 3,000 rows the
covariance still holds much of the correlation of 0.9 long after it moved,
and at 10 rows it reads a noisy covariance from too few rows. The share
flagged stays between 1% and 3% at every half-life, so only the
log-density tells them apart.

## Flag rows that no mean and covariance describe

A distance from the mean flags a row far from the center of the data. Where
the rows lie on a curve or in clusters, the odd row can sit at the center,
and its distance is the smallest of all. `half_space_trees` and
`random_cut_forest` score each row by how isolated it is among the rows
before it, with no model of their shape. Each writes `score`, read before
the row is learned, higher for a row more isolated.

1. **Choose the detector.** `half_space_trees` is the faster, in fixed
   memory, and scores in `[0, 1]`. It needs each feature's range in
   `limits`, `{"u": (-5.0, 5.0)}`; a feature left out is taken to lie in
   `(0, 1)`. `random_cut_forest` needs no range, and `shingle_size=k`
   scores each run of `k` rows together, for a pattern in time.
2. **Name the columns in `features`,** and give `seed` for the same trees
   on every run.
3. **Run the query, and flag the rows whose `score` is high,** such as
   above a quantile of the scores before them. `half_space_trees` scores no
   row of its first window, `window_rows` (250 by default).

This code puts points on a ring of radius 3, and four at its center, where
no point of the ring lies:

```python
# Points on a ring of radius 3, and four planted at its center, where no point of the ring lies.
rng = np.random.default_rng(4)
n = 5_000
angle = rng.uniform(0, 2 * np.pi, n)
u = 3 * np.cos(angle) + 0.2 * rng.standard_normal(n)
v = 3 * np.sin(angle) + 0.2 * rng.standard_normal(n)
center = [1_500, 2_500, 3_500, 4_500]
u[center], v[center] = 0.0, 0.0
pl.DataFrame({"u": u, "v": v}).write_parquet("ring.parquet")

# Two tree detectors and the distance from the mean, on the same rows.
specs = [
    rp.spec.half_space_trees("hst", features=["u", "v"], limits={"u": (-5.0, 5.0), "v": (-5.0, 5.0)}, seed=1),
    rp.spec.random_cut_forest("rcf", features=["u", "v"], seed=1),
    rp.spec.ew_cov("mv", features=["u", "v"], half_life=1_000.0, stats=["mahal"], precision_prior=1e-6),
]
scored = pl.scan_parquet("ring.parquet").with_row_index("row").rheon.fit_predict(specs).collect().select(
    "row", hst=pl.col("hst").struct.field("score"), rcf=pl.col("rcf").struct.field("score"),
    mahal=pl.col("mv").struct.field("mahal"),
)
# For each planted row, the share of the rows that score higher on each detector.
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

Both tree detectors put each planted row among the top 5% of scores, and
the forest among the top 0.5%. The distance from the mean puts each among
the lowest: the ring's center is its mean.

## Check that it worked

**Plant a row whose columns are each in range but whose combination is
odd, and confirm it is flagged, as the recipe does.** Print its columns
in their own standard deviations beside its `mahal`. The count of rows
flagged, near one in a hundred at `mahal_quantiles=[0.99]`, is only a
sanity check. The threshold is a quantile of the stream's own distances,
so that share holds whatever the columns' distribution, and holds even
when the distance is wrong.

| what you see | what it means | what to do |
|---|---|---|
| `mahal` and `mahal_q0.99` null on a group's first rows | the model is in its [warm-up](../GLOSSARY.md#warm-up-and-readiness): its statistics are null until `weight_sum` reaches `min_weight`, the number of features plus one by default | read the rows after it; a filter on `>` drops the nulls |
| a `ValueError` naming `mahal_quantiles` and `window_size` | the quantile runs over the whole history, which a [hard window](../GLOSSARY.md#fitting-a-model) does not cut | drop `window_size`, or set the threshold yourself |
| a `ValueError` naming `precision_prior` | `mahal` reads the inverse of the co-moments, which the prior makes solvable | give `precision_prior`, finite and above 0 |

The fields and every parameter are defined in `ew_cov`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov).
