<!-- kind: how-to -->
# Track principal components

Track the dominant directions along which multiple stream columns co-move, reading component variances, variance shares, unit loadings, and per-row factor scores online. Use `ew_cov` with scheduled eigendecompositions when the feature count `k` is modest, or switch to [`pca`](../models/covariance-and-moments.md#pca--streaming-principal-components) when `k` is too large to keep a `k x k` covariance matrix per group.

## Prerequisites

Prepare the environment and inputs before tracking components:

- rheon installed with Polars, plus NumPy to generate the example streams.
- Two or more numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) passed to [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) or [`pca`](../models/covariance-and-moments.md#pca--streaming-principal-components).
- A [half-life](../GLOSSARY.md#time) setting how far back the covariance or subspace reaches ([Time and decay](../explanation/time-and-decay.md)).
- Optionally a [clock](../GLOSSARY.md#time) column (such as `t`) paired with `gap_cap`, capping the maximum clock step used for decay.

## Read the components as the stream runs

`ew_cov` computes principal components directly from its running covariance matrix. Because each eigendecomposition takes `O(k³)` time for `k` columns, refreshing on a schedule avoids recomputing eigenvectors on every row. Rows between refreshes project onto the most recent loadings.

1. **Set `pca=1` for the top component** (or up to the feature count). Each component `j` adds `pc<j>_var` (eigenvalue), `pc<j>_share` (share of total variance), `pc<j>_loading_<feature>` (unit loading per column), and `pc<j>_score` (the row's projection along the component).
2. **Set `pca_every` to control refresh spacing in [clock units](../GLOSSARY.md#time).** Without a clock, units are rows. With a timestamp clock, pass a duration such as `"5m"`. Passing `0`—or omitting both `pca_every` and `max_rows_between_pcas`—refreshes on every row.
3. **Set `max_rows_between_pcas` to cap rows between refreshes** during bursts that arrive within a single `pca_every` interval. Whichever limit hits first triggers a refresh.
4. **Chain `rheon.fit_predict([mv])` onto the query** to attach the spec's output column `mv`.
5. **Expand the fields with Polars' `unnest("mv")`.**
6. **Execute the query with `collect()`.** On the first refresh, each component aligns so its largest-magnitude loading is positive. Every subsequent refresh keeps each component within 90° of its previous vector, preventing arbitrary sign flips in loadings or scores.

This example drives four columns with one planted factor plus unit noise on an irregular clock `t`. It refreshes the top component every 50 clock units and compares recovered loadings and variance share against ground truth:

<details>
<summary>Generate synthetic input data (<code>factor.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Drive four columns with a single planted factor (variance 9) plus independent unit noise.
rng = np.random.default_rng(8)
n = 6_000
names = ["s0", "s1", "s2", "s3"]
loading = np.array([0.6, 0.5, 0.5, 0.37]) / np.linalg.norm([0.6, 0.5, 0.5, 0.37])   # unit-norm ground-truth loadings
factor = 3.0 * rng.standard_normal(n)                       # latent factor (variance 9 vs. noise variance 1 per column)
x = factor[:, None] * loading + rng.standard_normal((n, 4))
t = np.cumsum(rng.exponential(1.0, n))                     # irregular clock (~1 clock unit per row)
pl.DataFrame(dict(zip(names, x.T))).with_columns(factor=factor, t=t).write_parquet("factor.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Track the top principal component on a schedule and inspect the final row.
names = ["s0", "s1", "s2", "s3"]
mv = rp.spec.ew_cov(
    "mv", features=names, clock="t", gap_cap=10.0, half_life=2_000.0,
    stats=[],                    # omit moment columns; emit only PCA fields
    pca=1,                       # 1. track the top component
    pca_every=50.0,              # 2. refresh eigenvectors every 50 units of t
    max_rows_between_pcas=100,   # 3. also refresh after at most 100 rows during bursts
)
out = pl.scan_parquet("factor.parquet").rheon.fit_predict([mv]).unnest("mv").collect()   # 4 to 6. run spec and unnest pc0_*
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

The true variance share is 10 / 13 (`0.77`): the factor's variance (9) plus one unit of noise projected along the loading, divided by the total variance (13). The recovered loadings match the planted vector within 0.01, and `pc0_score` correlates with the latent factor at `0.95` (limited only by per-column observation noise).

## Track the components of many columns

Keeping a full `k × k` covariance matrix in `ew_cov` grows quadratically in memory and cubically per eigendecomposition. `rheon.spec.pca` maintains only the requested subspace, so memory scales linearly with `n_components × k` and refreshes on every row. Choose `pca` when you have hundreds of columns or many groups.

1. **Build `rheon.spec.pca(name, features=[...])` with `n_components`.** Each row emits the same `pc<j>_*` output fields as `ew_cov`, read strictly before learning the row.
2. **Keep the default `method="svd"`** for exact incremental singular value decomposition. `"ccipca"` and `"oja"` provide lighter stochastic approximations that converge toward the true components (see [`rheon.spec.pca`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca) for details). Both `"ccipca"` and the gap test scale internally to remain accurate even at extreme feature magnitudes up to `1e100`.
3. **Read `pc<j>_var` and `pc<j>_share` from the first rows, and check `withheld_reason` where the loadings and score are null.** `"not_separated"` means the gap between adjacent eigenvalues is not yet past its sampling error, so the component's direction is not identified. The variances are sound either way. Heavy-tailed columns wait longer, because their gaps have a larger error.

This example embeds two factors across 200 columns and compares `pca` against `ew_cov` on accuracy and state size:

```python
# Generate 200 columns driven by two orthogonal factors (variances 16 and 4) plus unit noise.
rng = np.random.default_rng(9)
n, k = 5_000, 200
wide = [f"c{i}" for i in range(k)]
directions = np.linalg.qr(rng.standard_normal((k, 2)))[0].T
x = (rng.standard_normal((n, 2)) * [4.0, 2.0]) @ directions + rng.standard_normal((n, k))
pl.DataFrame(x, schema=wide).write_parquet("wide.parquet")

# 1 and 2. Compare row-by-row incremental pca against full-covariance ew_cov.
pc = rp.spec.pca("pc", features=wide, half_life=2_000.0, n_components=2)
cov = rp.spec.ew_cov("cov", features=wide, half_life=2_000.0, stats=[], pca=2, pca_every=500.0)
for spec in (pc, cov):
    bank = rp.ModelBank([spec])
    last = pl.concat(bank.fit_predict_batches(pl.scan_parquet("wide.parquet"))).row(-1, named=True)[spec["name"]]
    found = [
        abs(np.array([last[f"pc{j}_loading_{c}"] for c in wide]) @ directions[j])   # 1.0 indicates exact alignment
        for j in range(2)
    ]
    print(f"{spec['name']:>3}: variances {last['pc0_var']:.1f} {last['pc1_var']:.1f}, "
          f"|cos| to the planted {found[0]:.3f} {found[1]:.3f}, state {bank.total_bytes():,} bytes")
```

```text
 pc: variances 17.5 5.0, |cos| to the planted 0.999 0.994, state 26,160 bytes
cov: variances 17.6 5.0, |cos| to the planted 0.999 0.993, state 378,965 bytes
```

Both models recover the planted variances (17 and 5, including one unit of noise along each factor) and align within a few degrees of the true directions (`|cos|` of `0.999` and `0.994`). `pca` uses roughly one-fourteenth the state of `ew_cov` at 200 columns, and the savings widen as `k` grows because `pca` scales as `k` rather than `k²`.

## Key parameters

Control component count, refresh scheduling, and incremental PCA algorithms with these core `ew_cov` and `pca` parameters:

| parameter | default | effect |
|---|---|---|
| `pca` (on `ew_cov`) | `None` | Number of top eigenvectors tracked from `ew_cov`'s running covariance matrix. |
| `pca_every` / `max_rows_between_pcas` (on `ew_cov`) | `None` (every row when both unset) | Clock interval and row cap between `O(k³)` eigendecomposition refreshes; whichever hits first refreshes loadings. |
| `stats` (on `ew_cov`) | `["mean", "std", "corr"]` | Set `[]` to emit only `pc<j>_*` columns without writing pairwise moment columns. |
| `n_components` (on `pca`) | `2` (`1` for a single feature) | Number of leading subspace directions kept in `O(n_components × k)` state. |
| `method` (on `pca`) | `"svd"` | Subspace algorithm: `"svd"` (exact incremental SVD), `"ccipca"`, or `"oja"`. |
| `learning_rate` (on `pca` with `"oja"`) | `4.0` | Step-size gain for `"oja"` (refused under `"svd"` and `"ccipca"`). |

## Check that it worked

**Verify loadings, variance shares, and scores against a planted factor, as in the recipes.** On real streams, check that loadings drift smoothly across refreshes at the pace set by `half_life`. Sign consistency across refreshes is guaranteed by the alignment rule, and because rows between refreshes reuse the same loadings, scores remain chunk-invariant.

| what you see | what it means | what to do |
|---|---|---|
| `pc0_*` fields null on a group's first rows | `ew_cov` is in [warm-up](../GLOSSARY.md#warm-up-and-readiness) until `weight_sum` reaches `min_weight` (number of features plus one by default) | evaluate rows after warm-up |
| `pca` loadings and score null with `withheld_reason` `"not_separated"` | the gap between adjacent eigenvalues is not yet past its sampling error, two factors have tied variance, or a row far outside the others is still remembered | feed more rows, lengthen `half_life`, clip far rows, or request fewer components (`n_components`) |
| `ew_cov` slows down as columns grow | each eigendecomposition takes `O(k³)` time | increase `pca_every` (and `max_rows_between_pcas` if set), or switch to `rheon.spec.pca` |
| `ValueError` naming `pca_every` or `max_rows_between_pcas` | refresh scheduling was set without enabling `pca` on `ew_cov` | set `pca` to the number of components |

When you want Mahalanobis anomaly distances or pairwise correlations alongside a few components on modest column counts, keep `ew_cov` with `stats` enabled in [Flag joint outliers](flag-joint-outliers.md). To regress a target on factor residuals instead of tracking unsupervised directions alone, see [Fit on factor residuals](fit-on-factor-residuals.md).

## Next steps

Extend this workflow with related guides and references:

- [`pca` in MODELS.md](../models/covariance-and-moments.md#pca--streaming-principal-components) — incremental SVD, CCIPCA, Oja updates, and when a direction is written.
- [`ew_cov` in MODELS.md](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) — full-covariance PCA, hard-window support, and shrinkage options.
- [`pca` in OUTPUTS.md](../OUTPUTS.md#pca) — exact `pc<j>_*` output fields, dtypes, and withholding codes.
- [Fit on factor residuals](fit-on-factor-residuals.md) — remove shared factor exposure before fitting downstream regressions.
