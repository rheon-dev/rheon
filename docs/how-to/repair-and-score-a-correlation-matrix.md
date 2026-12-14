<!-- kind: how-to -->
# Repair and score a correlation matrix

Project an invalid pairwise correlation matrix onto the nearest valid one (`rheon.corr.nearest`), and shrink noisy matrices offline (`rheon.corr.shrink`) or online inside `ew_cov`. You can also separate true-factor eigenvalues from Marchenko–Pastur noise (`rheon.corr.mp_edge`) and score predicted matrices against realized ones (`rheon.corr.loss`).

Every function in `rheon.corr` depends only on NumPy and implements the paper cited in its docstring. `rheon.corr` is marked unstable, so its signatures may change in a minor release ([What is stable](../VERSIONS.md#what-is-stable)). To inspect correlation matrices exported from a model bank's Grams, see [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) and [Find the columns that leave a fit undetermined](fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined).

## Prerequisites

You need rheon with Polars and NumPy, plus a correlation matrix or a streaming covariance spec:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). Each example generates its own data.
- A correlation matrix from a NumPy array, from `bank.gram()` via `rheon.gram.correlation` on a [Gram](../GLOSSARY.md#fitting-a-model), or from a [closed group](../GLOSSARY.md#saving-and-serving)'s row ([Close groups and read each one's row](close-groups.md)).
- To apply online shrinkage during streaming estimation, an [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) spec over your feature columns.

## Repair a matrix, then shrink it and tell it from noise

Correlations estimated pair by pair on mismatched row subsets can fail to form a positive semidefinite matrix, producing negative eigenvalues impossible on any single sample.

1. **Check the smallest eigenvalue** with `np.linalg.eigvalsh`.
2. **Project to the nearest correlation matrix with `rheon.corr.nearest`,** which returns the repaired matrix, Frobenius distance moved, and iteration count.
3. **Shrink toward constant correlation with `rheon.corr.shrink`.**
4. **Compute Marchenko–Pastur noise edges with `rheon.corr.mp_edge`** for your sample size and series count (50 series over 2,000 rows in the example). Eigenvalues outside those bounds exceed pure-noise expectations.
5. **Compute Fisher sampling uncertainty with `rheon.corr.fisher_se`** for a correlation estimated on `n` rows.

This example repairs a 3 × 3 pairwise matrix with a negative eigenvalue, applies shrinkage, and evaluates noise edges and standard error:

```python
import numpy as np

# Build an impossible pairwise correlation matrix (x0 tracks x1 and x2 closely, yet x1 and x2 barely move together).
r = np.array([[1.0, 0.9, 0.7],
              [0.9, 1.0, 0.1],
              [0.7, 0.1, 1.0]])
print(f"smallest eigenvalue {np.linalg.eigvalsh(r).min():+.3f}")   # 1. negative: invalid correlation matrix

# 2. Project onto the nearest valid correlation matrix via Higham (2002) alternating projections.
fixed, dist, iters = rp.corr.nearest(r)
print(f"repaired: smallest eigenvalue within 1e-8 of 0: {abs(np.linalg.eigvalsh(fixed).min()) < 1e-8}, moved by {dist:.3f}")
print(np.round(fixed, 3).tolist())

# 3. Shrink toward a constant-correlation target (alpha = 0.2).
shrunk, alpha = rp.corr.shrink(fixed, alpha=0.2)
print(np.round(shrunk, 3).tolist())

# 4 and 5. Compute Marchenko-Pastur noise edges (50 series, 2,000 rows) and Fisher SE at rho = 0.3.
lo, hi = rp.corr.mp_edge(n=2000, m=50)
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

When `ew_cov` fits many columns with a short half-life, few effective rows back each covariance entry, inflating the largest eigenvalues and crushing the smallest. Online shrinkage blends the sample covariance `S` with target `T` as `(1 − s) S + s T`. By default (`shrinkage_target="diagonal"`), `T = diag(S)` and `s` is estimated on the correlation matrix, leaving every feature's variance untouched and keeping correlations invariant when columns use different units. When every column shares one unit and you want eigenvalues shrunk together toward their mean variance `μ = tr(S)/p`, pass `shrinkage_target="identity"` (`T = μ I`). Every second-moment output (`var`, `std`, `cov`, `corr`, `partial_corr`, `mahal`, and components) reads the shrunk matrix, while `mean` stays unchanged.

1. **Set `shrinkage=` on `ew_cov`.** `"ledoit_wolf"` and `"oas"` estimate intensity `s` dynamically on every row (matching scikit-learn's `LedoitWolf` and Chen et al.'s `OAS` on standardized columns under `"diagonal"`, or in raw units under `"identity"`). Passing a float in `[0, 1]` fixes `s`, and `shrinkage_target=` also accepts a custom symmetric positive semidefinite `k × k` matrix in feature units.
2. **Include `"shrinkage"` in `stats`** to emit each row's intensity `s`.
3. **Evaluate predicted matrices with `rheon.corr.loss`** against a known or realized correlation matrix.

This example simulates 20 equicorrelated columns (`ρ = 0.3`), fits `ew_cov` at a 30-row half-life with four shrinkage settings, and scores every hundredth row against the true matrix:

```python
import polars as pl
from rheon import polars as rp

# Generate 4,000 rows of 20 columns with uniform true pairwise correlation 0.3.
rng = np.random.default_rng(5)
n, k = 4_000, 20
true = np.full((k, k), 0.3) + 0.7 * np.eye(k)
cols = [f"x{i}" for i in range(k)]
pl.DataFrame(rng.standard_normal((n, k)) @ np.linalg.cholesky(true).T, schema=cols).write_parquet("wide.parquet")

# 1 and 2. Fit short-half-life ew_cov with no shrinkage, Ledoit-Wolf, OAS, and fixed s = 0.2.
settings = {"none": None, "ledoit_wolf": "ledoit_wolf", "oas": "oas", "fixed_0_2": 0.2}
specs = [
    rp.spec.ew_cov(name, features=cols, half_life=30.0, stats=["corr"])
    if s is None
    else rp.spec.ew_cov(name, features=cols, half_life=30.0, stats=["corr", "shrinkage"], shrinkage=s)
    for name, s in settings.items()
]
rows = pl.scan_parquet("wide.parquet").rheon.fit_predict(specs).collect().gather_every(100, offset=1_000).to_dicts()

# 3. Reconstruct each sampled correlation matrix and compute mean shrinkage and QLIKE loss.
def corr_matrix(fields):
    r = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            r[i, j] = r[j, i] = fields[f"corr_x{i}_x{j}"]
    return r

# Print mean shrinkage intensity and mean QLIKE loss against the true matrix.
for name in settings:
    s = np.mean([row[name].get("shrinkage", 0.0) for row in rows])
    loss = np.mean([rp.corr.loss(corr_matrix(row[name]), true) for row in rows])
    print(f"{name:>11}: mean s {s:.2f}, mean qlike {loss:.4f}")
```

```text
       none: mean s 0.00, mean qlike 2.9644
ledoit_wolf: mean s 0.14, mean qlike 1.6416
        oas: mean s 0.14, mean qlike 1.6295
  fixed_0_2: mean s 0.20, mean qlike 1.2841
```

At a 30-row half-life (~87 effective rows across 190 pairs), unshrunk correlations suffer a QLIKE loss of 2.96 per row. Both `"ledoit_wolf"` and `"oas"` automatically pick `s ≈ 0.14` and cut that loss nearly in half without hand-tuning, adapting automatically as the effective row count shifts. Fixed `s = 0.2` scores lower here only because the true structure is known in advance.

## Score a predicted correlation matrix

Compare competing correlation predictions (such as two `ew_cov` specs) against the realized next-period correlation matrix using proper matrix losses.

1. **Call `rheon.corr.loss(predicted, realized)`.** Its default `kind="qlike"` is 0 when predicted and realized matrices match and strictly positive otherwise — lower values indicate better predictions.

This snippet compares a near-true prediction (`0.4`) against an identity prediction (`0.0`) on a `0.5` realized correlation:

```python
import numpy as np

# Score a close correlation prediction vs. an uncorrelated identity matrix against realized rho = 0.5.
real = np.array([[1.0, 0.5], [0.5, 1.0]])    # realized correlation matrix
good = np.array([[1.0, 0.4], [0.4, 1.0]])    # close prediction
flat = np.eye(2)                              # uncorrelated prediction
print(round(rp.corr.loss(good, real), 4), round(rp.corr.loss(flat, real), 4))   # lower loss is better
```

```text
0.0181 0.2877
```

## Key parameters

Control matrix projection, offline and online shrinkage, matrix loss scoring, and sampling error across `rheon.corr` and `ew_cov` with these six parameter groups:

| parameter | default | effect |
|---|---|---|
| `tol`, `max_iter` (`corr.nearest`) | `1e-8`, `None` (`max(100, 4 * k)`) | Convergence tolerance and iteration limit for Higham's alternating projection onto valid correlation matrices (warns if stopped unconverged). |
| `target`, `alpha` (`corr.shrink`) | `"constant"`, `None` | Shrinkage target (`"constant"` correlation or `"identity"`) and blending weight (`None` estimates Ledoit-Wolf intensity when `x` is passed). |
| `shrinkage`, `shrinkage_target` (`ew_cov`) | `None`, `"diagonal"` | Online covariance shrinkage: `"ledoit_wolf"`, `"oas"`, or a float in `[0, 1]` toward `diag(S)` (`"diagonal"`, per-feature scale-free), `μ I` (`"identity"`, same-unit eigenvalue shrinkage), or a custom `k × k` positive semidefinite target (fixed float only). |
| `stats` (`ew_cov`) | `["mean", "std", "corr"]` | Include `"shrinkage"` in `stats` alongside `"corr"` or `"cov"` to emit each row's active shrinkage intensity `s`. |
| `kind` (`corr.loss`) | `"qlike"` | Proper matrix scoring loss: `"qlike"`, Fisher-z `"z_mse"`, or Engle-Colacito `"minvar"`. |
| `phi_a`, `phi_b` (`corr.fisher_se`) | `None`, `None` | Optional AR(1) autocorrelations adjusting Fisher's correlation standard error for serially dependent series. |

## Check that it worked

**Verify that the repaired matrix's smallest eigenvalue reaches 0 within tolerance** (moving 0.120 in Frobenius norm here). Because projection lands on the boundary of positive semidefinite matrices, the minimum eigenvalue sits at 0 rather than strictly above it.

**Verify that `rheon.corr.loss(real, real)` equals 0.** Any imperfect prediction scores above 0, and smaller losses identify more accurate correlation matrices.

| what you see | what it means | what to do |
|---|---|---|
| smallest eigenvalue of a pairwise matrix is negative | correlations came from mismatched row subsets or missing pairs | project onto the nearest valid matrix with `rheon.corr.nearest` |
| `ew_cov` QLIKE loss spikes at short half-lives with many columns | effective sample size is small relative to `k (k − 1) / 2` pairs | set `shrinkage="ledoit_wolf"` or `"oas"` on `ew_cov` |
| `ValueError` adding `"shrinkage"` to `ew_cov`'s `stats` | `shrinkage=` was omitted on the spec | pass `shrinkage="ledoit_wolf"`, `"oas"`, or a float in `[0, 1]` |
| `ValueError` pairing `shrinkage="ledoit_wolf"` with `window_size` | online Ledoit-Wolf requires exponential decay without a hard window | use `shrinkage="oas"` or a fixed float alongside `window_size` |
| `rheon.corr.loss` returns `nan` or refuses a predicted matrix | the predicted matrix is not strictly positive definite | repair or shrink the matrix before scoring |

To summarize a large correlation matrix with one equicorrelation parameter instead of every pair, switch to `deco` ([Track the average correlation](track-the-average-correlation.md)); to forecast time-varying dynamic correlations between returns, switch to `dcc` ([Forecast the correlation between returns](forecast-the-correlation-between-returns.md)).

## Choose another function

Additional helpers in `rheon.corr`, grouped by task (full signatures live in the [API reference](https://rheon-dev.github.io/rheon/corr.html)):

| kind | function | what it gives |
|---|---|---|
| shrinkage | `shrink` | Ledoit–Wolf shrinkage toward a constant-correlation (or identity) target, plus its weight |
| transform | `to_z`, `from_z` | Fisher z-transform and inverse, clipped so degenerate `±1` values remain finite |
| spectrum | `spectral`, `from_spectral` | top eigenpairs and the correlation matrix rebuilt from them |
| spectrum | `absorption` | absorption ratio: fraction of total variance carried by the top `k` eigenpairs |
| spectrum | `mp_edge`, `mp_density` | Marchenko–Pastur noise bounds and eigenvalue density |
| spectrum | `absorption_shift` | standardized absorption shift, `(fast − slow) / scale` |
| one number | `equicorr` | offline equicorrelation matching [`deco`](../models/covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix) |
| one number | `equicorr_row` | single-row equicorrelation estimate on standardized data (the `u` computed by `deco`) |
| one number | `equicorr_loglik` | Gaussian log-density of a standardized row under an equicorrelation matrix |
| sampling error | `fisher_se` | standard error of a correlation (`phi_a=` and `phi_b=` add AR(1) inflation with caveats) |
| sampling error | `signal_share` | share of between-block correlation movement beyond sampling noise at Kish sample size |
| blocks | `block_means`, `from_blocks` | mean correlations within and between labeled blocks, and matrix reconstruction from block means |
| scale | `epps_invert` | coarser-scale correlation estimated from `ew_cov`'s lagged co-moments |
| scoring | `loss` | matrix loss (`qlike`, `z_mse`, or Engle–Colacito `minvar`) for predicted correlation matrices |

## Next steps

Extend this workflow with related guides and references:

- [Track the average correlation](track-the-average-correlation.md) — track one equicorrelation across wide panels online with `deco`.
- [Forecast the correlation between returns](forecast-the-correlation-between-returns.md) — model dynamic conditional correlations with `dcc`.
- [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) — export block Grams and extract correlation matrices with `rheon.gram.correlation`.
- [`ew_cov` reference](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) — online Ledoit-Wolf and OAS shrinkage formulas and `stats` options.
