<!-- kind: how-to -->
# Repair and score a correlation matrix

This how-to is for anyone with a correlation matrix, estimated by a model
bank or pieced together pair by pair, who wants to make it a valid
correlation matrix, shrink it, tell its signal from noise, or score a
predicted correlation matrix.

`rheon.corr` repairs, shrinks, summarizes and scores a correlation matrix.
Each function needs only numpy, and follows the paper it names. `rheon.corr`
is unstable: its form may change in a minor release ([What is
stable](../VERSIONS.md#what-is-stable)).

## Prerequisites

These steps need the library, numpy and a matrix:

- rheon installed with Polars and numpy, an optional extra, which
  `pip install "rheon[polars,numpy]"` adds. The example builds its own
  matrix.
- A correlation matrix, given as a numpy array, a dict that
  `bank.gram()` returns, or a [closed
  group](../GLOSSARY.md#saving-and-serving)'s row ([Close groups and read
  each one's row](close-groups.md)). `rheon.gram.correlation` turns a
  [Gram](../GLOSSARY.md#fitting-a-model) into one.
- To shrink a covariance as it is estimated, a stream of columns for an
  [`ew_cov`](../MODELS.md#ew_cov--exponentially-weighted-moments) spec.

## Repair a matrix, then shrink it and tell it from noise

A matrix pieced together pair by pair, each pair on its own rows, need not
be a correlation matrix at all. Its smallest eigenvalue can be negative,
which no single set of rows gives.

1. **Check the smallest eigenvalue** with numpy's `np.linalg.eigvalsh`.
2. **Repair the matrix with `rheon.corr.nearest`,** which returns the nearest
   correlation matrix, how far it moved, and the iterations it took.
3. **Shrink it with `rheon.corr.shrink`,** toward a constant-correlation
   target.
4. **Find the noise edges with `rheon.corr.mp_edge`,** for your matrix's
   rows and series; the code shows 50 series over 2,000 rows. An eigenvalue outside them is more than pure noise gives.
5. **Read a correlation's standard error with `rheon.corr.fisher_se`,** for
   the rows it was estimated on.

This code repairs a matrix of three correlations whose smallest
eigenvalue is negative:

```python
import numpy as np

r = np.array([[1.0, 0.9, 0.7],          # three correlations estimated pair by pair, each on its own rows:
              [0.9, 1.0, 0.1],          # x0 follows both x1 and x2 closely, yet x1 and x2 barely move together,
              [0.7, 0.1, 1.0]])         # which no single set of rows can give
print(f"smallest eigenvalue {np.linalg.eigvalsh(r).min():+.3f}")   # 1. below zero: not a correlation matrix
# 2. The repair, and how far it moved the matrix.
fixed, dist, iters = rp.corr.nearest(r)    # Higham (2002): the nearest correlation matrix, by alternating projections
print(f"repaired: smallest eigenvalue within 1e-8 of 0: {abs(np.linalg.eigvalsh(fixed).min()) < 1e-8}, moved by {dist:.3f}")
print(np.round(fixed, 3).tolist())
# 3. Shrinkage.
shrunk, alpha = rp.corr.shrink(fixed, alpha=0.2)   # Ledoit-Wolf shrinkage toward a constant-correlation target
print(np.round(shrunk, 3).tolist())
# 4 and 5. The noise edges, and a correlation's standard error.
lo, hi = rp.corr.mp_edge(n=2000, m=50)     # the Marchenko-Pastur edges: eigenvalues inside them are what pure noise gives
print(f"noise edges for 50 series over 2,000 rows: {lo:.3f} to {hi:.3f}")
print(f"standard error of a correlation of 0.3 over 2,000 rows: {rp.corr.fisher_se(n=2000, rho=0.3):.4f}")
```

```text
smallest eigenvalue -0.093
repaired: smallest eigenvalue within 1e-8 of 0: True, moved by 0.120
[[1.0, 0.837, 0.655], [0.837, 1.0, 0.135], [0.655, 0.135, 1.0]]
[[1.0, 0.778, 0.632], [0.778, 1.0, 0.216], [0.632, 0.216, 1.0]]
noise edges for 50 series over 2,000 rows: 0.709 to 1.341
standard error of a correlation of 0.3 over 2,000 rows: 0.0204
```

## Shrink a covariance as the stream runs

An `ew_cov` spec with a short half-life over many columns reads its
covariance from few effective rows, so its smallest eigenvalues are too
small and its largest too large. `ew_cov` can shrink the covariance on
every row, `(1 − s) S + s T`, before it writes any second moment. The
target `T` is `μ I`, with `μ` the mean variance, and `s` is the intensity.
`var`, `std`, `cov`, `corr`, `partial_corr`, `mahal` and the components all
read the shrunk matrix, and `mean` is unchanged.

1. **Give the spec `shrinkage=`.** `"ledoit_wolf"` and `"oas"` estimate
   `s` on each row from the moments, by the formulas of scikit-learn's
   `LedoitWolf` and `OAS`. A number from 0 to 1 fixes `s`, and `shrinkage_target=`, a
   `k × k` matrix in the features' units, replaces `μ I` for a fixed `s`.
2. **Add `"shrinkage"` to `stats`** to write `s` on each row.
3. **Score each setting's matrix with `rheon.corr.loss`,** against the
   matrix the rows realized, or a known one.

This code makes 20 columns that each pair correlate at 0.3, fits them at a
half-life of 30 rows with no shrinkage and three kinds, and scores each
setting's correlation matrix on every hundredth row against the true one:

```python
import polars as pl
from rheon import polars as rp

# 20 columns, each pair correlated at 0.3.
rng = np.random.default_rng(5)
n, k = 4_000, 20
true = np.full((k, k), 0.3) + 0.7 * np.eye(k)
cols = [f"x{i}" for i in range(k)]
pl.DataFrame(rng.standard_normal((n, k)) @ np.linalg.cholesky(true).T, schema=cols).write_parquet("wide.parquet")

# 1 and 2. A short half-life, with no shrinkage and with three kinds.
settings = {"none": None, "ledoit_wolf": "ledoit_wolf", "oas": "oas", "fixed_0_2": 0.2}
specs = [
    rp.spec.ew_cov(name, features=cols, half_life=30.0, stats=["corr"])
    if s is None
    else rp.spec.ew_cov(name, features=cols, half_life=30.0, stats=["corr", "shrinkage"], shrinkage=s)
    for name, s in settings.items()
]
rows = pl.scan_parquet("wide.parquet").rheon.fit_predict(specs).collect().gather_every(100, offset=1_000).to_dicts()

# 3. Each setting's mean intensity, and its matrix's mean loss against the true one.
def corr_matrix(fields):
    r = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            r[i, j] = r[j, i] = fields[f"corr_x{i}_x{j}"]
    return r

# Each setting's mean intensity and mean loss.
for name in settings:
    s = np.mean([row[name].get("shrinkage", 0.0) for row in rows])
    loss = np.mean([rp.corr.loss(corr_matrix(row[name]), true) for row in rows])
    print(f"{name:>11}: mean s {s:.2f}, mean qlike {loss:.4f}")
```

```text
       none: mean s 0.00, mean qlike 2.9644
ledoit_wolf: mean s 0.15, mean qlike 1.5858
        oas: mean s 0.15, mean qlike 1.5822
  fixed_0_2: mean s 0.20, mean qlike 1.2892
```

A half-life of 30 rows gives a covariance of about 87 effective rows for
190 correlations, and unshrunk it loses 2.96 a row. Ledoit-Wolf and OAS
each shrink by about 0.15 and halve that loss. A fixed intensity of 0.2
does better still on this stream, but it is a choice made knowing the
answer. The estimated intensities need no tuning, and move with the
effective rows.

## Score a predicted correlation matrix

Use this to compare predictions of a correlation matrix, such as two specs'
`ew_cov` matrices, with the matrix the next period realized.

1. **Score each predicted matrix against the realized matrix with
   `rheon.corr.loss`.** Its default, `kind="qlike"`, is 0 for a prediction
   equal to the realized matrix and above 0 elsewhere, so the lower loss
   is the better prediction.

This code scores a prediction near the realized matrix and one of no
correlation:

```python
import numpy as np

real = np.array([[1.0, 0.5], [0.5, 1.0]])    # the matrix the period realized
good = np.array([[1.0, 0.4], [0.4, 1.0]])    # a prediction near it
flat = np.eye(2)                              # a prediction of no correlation
print(round(rp.corr.loss(good, real), 4), round(rp.corr.loss(flat, real), 4))   # the lower, the better
```

```text
0.0181 0.2877
```

## Check that it worked

**The repaired matrix's smallest eigenvalue is 0 to the iteration's
tolerance,** as the example prints. The repair lands on the edge of the
valid matrices, so it is not above 0. It moves each correlation a little,
0.120 in all as a Frobenius distance.

**`rheon.corr.loss(real, real)` is 0,** since a prediction equal to the
realized matrix scores 0. A loss above 0 on your own prediction is
expected, and of two predictions, the one with the lower loss is better.

## Choose another function

The rest, by kind, each with its arguments in the [API
reference](https://rheon-dev.github.io/rheon/corr.html):

| kind | function | what it gives |
|---|---|---|
| shrinkage | `shrink` | Ledoit-Wolf shrinkage toward a constant-correlation (or identity) target, and its weight |
| transform | `to_z`, `from_z` | Fisher's transform and its inverse, clipped so a degenerate ±1 is finite |
| spectrum | `spectral`, `from_spectral` | the top eigenpairs, and the completion back to a correlation matrix |
| spectrum | `absorption` | the absorption ratio: how much of the variance the top `k` eigenpairs carry |
| spectrum | `mp_edge`, `mp_density` | the Marchenko–Pastur edges and density: what pure noise gives |
| spectrum | `absorption_shift` | the standardized absorption shift, `(fast − slow) / scale` |
| one number | `equicorr` | [`deco`](../MODELS.md#deco--one-correlation-for-the-whole-matrix)'s one number for the whole matrix, offline |
| one number | `equicorr_row` | the equicorrelation estimate of one standardized row, the `u` `deco` computes per row |
| one number | `equicorr_loglik` | the Gaussian log-density of a standardized row under an equicorrelation matrix |
| sampling error | `fisher_se` | the standard error of a correlation; `phi_a=` and `phi_b=` add the AR(1) inflation, with its caveats |
| sampling error | `signal_share` | how much of a correlation's movement between blocks is not sampling noise, at Kish's sample size |
| blocks | `block_means`, `from_blocks` | the mean correlation within and between labeled blocks, and the block matrix back from those means |
| scale | `epps_invert` | the correlation at a coarser scale, from `ew_cov`'s lagged co-moments |
| scoring | `loss` | how wrong a predicted correlation matrix was: `qlike`, `z_mse` or Engle–Colacito `minvar` |
