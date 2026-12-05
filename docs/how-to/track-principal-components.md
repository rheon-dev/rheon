<!-- kind: how-to -->
# Track principal components

This how-to is for anyone who wants the main direction several columns of
a stream move in together, as it stands at each row. It reads the
direction's loadings, its share of the variance and each row's coordinate
along it. It uses
`ew_cov`'s principal components, refreshed on a schedule. For more columns
than a `k x k` covariance can be kept for, [`pca`](../MODELS.md#pca--streaming-principal-components)
learns the components a row at a time in state of the components times the
columns.

## Prerequisites

These steps need the library and a few columns that share a common move:

- rheon installed with Polars, and numpy to make the example's data.
- A stream with two or more numeric columns, read as the
  [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) of an
  [`ew_cov`](../MODELS.md#ew_cov--exponentially-weighted-moments) spec.
- A [half-life](../GLOSSARY.md#time): how far back the covariance the
  components are read from reaches. [Time and
  decay](../explanation/time-and-decay.md) says how a model forgets along
  its clock.
- Optionally a [clock](../GLOSSARY.md#time) column, as the recipe's `t`,
  which needs a `gap_cap`: the largest clock step the model decays by.

## Read the components as the stream runs

The components are the eigenvectors of the covariance the model keeps.
Each eigendecomposition takes O(k³) time for `k` columns, so the model
refreshes them on a schedule, and the rows between refreshes read their
scores from the last loadings.

1. **Give `pca=1` for the top component,** or a larger count, at most the
   number of features. Each row gains, per component `j`, `pc<j>_var` (its
   eigenvalue), `pc<j>_share` (its share of the total variance),
   `pc<j>_loading_<feature>` (its unit loading on each column) and
   `pc<j>_score` (the row's coordinate along it).
2. **Give `pca_every` to refresh the components every so many
   [clock units](../GLOSSARY.md#time).** Without a clock, a clock unit is a
   row. On a clock of times it takes a duration, such as `"5m"`, and `0`
   refreshes on every row. With neither `pca_every` nor
   `max_rows_between_pcas`, the components refresh on every row.
3. **Give `max_rows_between_pcas` to cap the rows between refreshes,**
   where a burst of rows can arrive within one `pca_every`. Whichever of the
   two comes first refreshes.
4. **Add the spec to the query with `rheon.fit_predict([mv])`.** The
   rows gain the spec's output column, `mv`, which holds its fields.
5. **Unnest `mv` with Polars' `unnest("mv")`.** Its fields become columns.
6. **Run the query with `collect()`.** Each row then has the `pc0_*`
   fields as columns. The first refresh makes each component's largest loading in magnitude positive, and each
   later refresh keeps a component within 90° of its previous loadings.
   So a component and its score never flip sign from one refresh to the next.

This code plants one factor that moves four columns with known loadings,
and adds noise of its own to each column, on a clock `t` that advances
about one unit a row. It tracks the top component, refreshed every 50
units of `t`, and prints the planted loadings and share beside
the ones read before the last row:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Four columns moved by one factor with known loadings, each with noise of its own.
rng = np.random.default_rng(8)
n = 6_000
names = ["s0", "s1", "s2", "s3"]
loading = np.array([0.6, 0.5, 0.5, 0.37]) / np.linalg.norm([0.6, 0.5, 0.5, 0.37])   # the truth, of unit length
factor = 3.0 * rng.standard_normal(n)                       # the factor's variance, 9, against each column's noise of 1
x = factor[:, None] * loading + rng.standard_normal((n, 4))
t = np.cumsum(rng.exponential(1.0, n))                     # a clock: about one unit a row, at uneven steps
pl.DataFrame(dict(zip(names, x.T))).with_columns(factor=factor, t=t).write_parquet("factor.parquet")

# Track the top component, and read it before the last row.
mv = rp.spec.ew_cov(
    "mv", features=names, clock="t", gap_cap=10.0, half_life=2_000.0,
    stats=[],                    # no moments on each row: only the component
    pca=1,                       # 1. the top component
    pca_every=50.0,              # 2. refreshed every 50 units of t
    max_rows_between_pcas=100,   # 3. and at least every 100 rows, should rows bunch on the clock
)
out = pl.scan_parquet("factor.parquet").rheon.fit_predict([mv]).unnest("mv").collect()   # 4 to 6. add the spec, unnest pc0_*, run
last = out.row(-1, named=True)
print("planted loadings " + " ".join(f"{v:.2f}" for v in loading) + f", share {10 / 13:.2f}")
print("found loadings   " + " ".join(f"{last[f'pc0_loading_{s}']:.2f}" for s in names) + f", share {last['pc0_share']:.2f}")
print(f"the scores correlate with the factor at {out.select(pl.corr('pc0_score', 'factor')).item():.2f}")
```

```text
planted loadings 0.60 0.50 0.50 0.37, share 0.77
found loadings   0.61 0.49 0.50 0.37, share 0.77
the scores correlate with the factor at 0.95
```

The planted share is the factor's variance and one unit of noise along it,
10, over the total, 13. The scores miss the factor by the noise each
column adds along the loadings.

## Track the components of many columns

`ew_cov` keeps the `k × k` covariance, and each refresh decomposes it in
O(k³) time. `rheon.spec.pca` keeps only the components, so its state grows
with the components times the columns, and it updates them on every row.
Use it where the columns are too many for the covariance to be kept per
group, such as hundreds of columns in each of many groups.

1. **Build `rheon.spec.pca(name, features=[...])` with `n_components`,**
   the components to write. Each row gains the same `pc<j>_*` fields as
   `ew_cov`'s, read before the row is learned.
2. **Keep the default `method="svd"`,** the incremental singular value
   decomposition. `"ccipca"` and `"oja"` are stochastic approximations
   that converge toward the components. The docstring of
   [`rheon.spec.pca`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca)
   gives each update.
3. **Read `withheld_reason`** where a component's fields are null.
   `"not_separated"` means the rows do not yet tell that component's
   variance from a neighbor's, so its direction is not identified.

This code plants two factors that move 200 columns, and reads the
components with `pca` and with `ew_cov`, beside the state each keeps:

```python
# 200 columns moved by two factors, of variance 16 and 4, along known directions, with noise of 1 in each column.
rng = np.random.default_rng(9)
n, k = 5_000, 200
wide = [f"c{i}" for i in range(k)]
directions = np.linalg.qr(rng.standard_normal((k, 2)))[0].T
x = (rng.standard_normal((n, 2)) * [4.0, 2.0]) @ directions + rng.standard_normal((n, k))
pl.DataFrame(x, schema=wide).write_parquet("wide.parquet")

# 1 and 2. The two components learned a row at a time, and the same from ew_cov's covariance.
pc = rp.spec.pca("pc", features=wide, half_life=2_000.0, n_components=2)
cov = rp.spec.ew_cov("cov", features=wide, half_life=2_000.0, stats=[], pca=2, pca_every=500.0)
for spec in (pc, cov):
    bank = rp.ModelBank([spec])
    last = pl.concat(bank.fit_predict_batches(pl.scan_parquet("wide.parquet"))).row(-1, named=True)[spec["name"]]
    found = [
        abs(np.array([last[f"pc{j}_loading_{c}"] for c in wide]) @ directions[j])   # 1 where it is the planted direction
        for j in range(2)
    ]
    print(f"{spec['name']:>3}: variances {last['pc0_var']:.1f} {last['pc1_var']:.1f}, "
          f"|cos| to the planted {found[0]:.3f} {found[1]:.3f}, state {bank.total_bytes():,} bytes")
```

```text
 pc: variances 17.5 5.0, |cos| to the planted 0.999 0.994, state 26,160 bytes
cov: variances 17.6 5.0, |cos| to the planted 0.999 0.993, state 378,965 bytes
```

The planted variances along the two directions are 17 and 5, each
factor's and one unit of noise. Both specs find them, and each component
lies within a few degrees of its planted direction. `pca`'s state is a
fourteenth of `ew_cov`'s, and the gap grows with the columns, since one
grows as `k` and the other as `k²`.

## Check that it worked

**On data with a planted factor, compare the loadings, the share and the
scores with the truth, as the recipe does.** On your own data, compare
the loadings across refreshes: a component read from the covariance of
the last few half-lives changes as that covariance does, and no faster.
Their sign checks nothing, since the refresh rule keeps it. The scores between two
refreshes use the same loadings, so a row's score does not depend on how
the rows were chunked.

| what you see | what it means | what to do |
|---|---|---|
| the `pc0_*` fields null on a group's first rows | the model is in its [warm-up](../GLOSSARY.md#warm-up-and-readiness): its statistics are null until `weight_sum` reaches `min_weight`, the number of features plus one by default | read the rows after it |
| the run slows as the columns grow | each refresh takes O(k³) time | increase `pca_every`, and `max_rows_between_pcas` too if you gave it: whichever comes first refreshes |
| a `ValueError` naming `pca_every` or `max_rows_between_pcas` | either was given without `pca` | give `pca` |

The fields, in the table under `pca`, and every parameter are defined in
`ew_cov`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov).
