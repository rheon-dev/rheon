<!-- kind: how-to -->
# Forecast the correlation between returns

Predict next-period pairwise correlations across two or more return series for hedging or portfolio risk management, rather than relying on a fixed-window moving average. Use `dcc` to standardize each series with its own online GARCH margin and learn dynamic conditional correlation (DCC or asymmetric ADCC) parameters one row at a time.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which builds and writes its own Parquet input).
- Two or more return columns aligned on the same rows in [clock](../GLOSSARY.md#time) order. Rows with any null target are still read for predictions but skipped for learning.
- Familiarity with [`rp.spec.dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) parameters and its equations in [MODELS.md](../MODELS.md#dcc--how-do-the-correlations-move-from-row-to-row).

## Forecast each pair's correlation

`dcc` fits a GARCH variance margin to each target, standardizes every return by its margin volatility, and runs a dynamic recursion on the outer products of standardized shocks. It learns two persistence parameters online—`alpha` (how strongly a single shock shifts correlation) and `beta` (how much of the previous correlation persists)—or takes fixed values you supply.

1. **List the return columns in `targets`.** Each pair emits `corr_<a>_<b>` following the order of `targets`.
2. **Set `half_life=float("inf")`, or pass a finite half-life** when long-run correlation targets drift over time (`dcc` requires `half_life` or `lam`).
3. **Pass `asymmetric=True` for ADCC** when joint downward moves elevate correlation more strongly than joint upward moves, adding a third learned parameter `gamma`.
4. **Omit `alpha` and `beta` to estimate them online**, or supply fixed numbers to hold them constant while filtering correlations.
5. **Run the query and read `corr_<a>_<b>`.** Opening rows stay null while each margin finishes its startup and the correlation stage waits as `not_identified` until data separates dynamic correlation from constant correlation.

This recipe simulates `20,000` paired returns with GARCH(1,1) margins and true DCC correlation (`alpha=0.04`, `beta=0.93`, long-run level `0.4`, moving roughly between `-0.25` and `0.75`), comparing `dcc` against `ew_cov` at a 20-row half-life:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two GARCH(1,1) return series with DCC correlation (0.04 shock, 0.93 persistence, level 0.4).
rng = np.random.default_rng(11)
n = 20_000
qbar = np.array([[1.0, 0.4], [0.4, 1.0]])
q, s = qbar.copy(), np.full(2, 2.5)
r, true_corr = np.zeros((n, 2)), np.zeros(n)
# Draw correlated shocks using each row's pre-row conditional correlation matrix.
for i in range(n):
    d = np.sqrt(np.diag(q))
    corr = q / np.outer(d, d)
    true_corr[i] = corr[0, 1]                              # true pre-row correlation
    z = np.linalg.cholesky(corr) @ rng.standard_normal(2)
    r[i] = np.sqrt(s) * z
    # Advance marginal variances and the DCC Q matrix for the next row.
    s = 0.05 + 0.08 * r[i] ** 2 + 0.9 * s
    q = 0.03 * qbar + 0.04 * np.outer(z, z) + 0.93 * q
pl.DataFrame({"a": r[:, 0], "b": r[:, 1], "true_corr": true_corr}).write_parquet("pair.parquet")

# Fit online DCC alongside a 20-row half-life EW correlation on raw returns.
specs = [
    rp.spec.dcc("dcc", targets=["a", "b"], half_life=float("inf")),
    rp.spec.ew_cov("ew", features=["a", "b"], half_life=20.0),
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(specs).collect().with_row_index("row")
print(out.select(pl.col("dcc").struct.field("withheld_reason")).group_by("withheld_reason").len().sort("len"))

# Compare mean absolute correlation error over the final 10,000 rows.
late = out.filter(pl.col("row") >= 10_000)
for name in ("dcc", "ew"):
    corr = late[name].struct.field("corr_a_b")
    print(f"{name}: mean |corr - true correlation| {(corr - late['true_corr']).abs().mean():.3f}")
```

```text
shape: (3, 2)
┌─────────────────┬───────┐
│ withheld_reason ┆ len   │
│ ---             ┆ ---   │
│ cat             ┆ u32   │
╞═════════════════╪═══════╡
│ below_warm_rows ┆ 128   │
│ not_identified  ┆ 2944  │
│ null            ┆ 16928 │
└─────────────────┴───────┘
dcc: mean |corr - true correlation| 0.012
ew: mean |corr - true correlation| 0.065
```

After `3,072` startup rows, `dcc` stays within about `0.01` of the true correlation (`0.012` mean absolute error). The fixed-decay `ew_cov` correlation is over `5×` noisier (`0.065`) because a half-life short enough to follow rapid shifts keeps too few rows of weight to estimate correlation cleanly.

## Read the parameters

**Inspect fitted correlation dynamics with `bank.coef()`.** The sum `alpha + beta` controls shock persistence—at `0.98`, a correlation shock decays halfway after roughly `35` rows:

```python
# Fit the DCC spec in a ModelBank and print learned correlation parameters.
bank = rp.ModelBank(specs[:1])
bank.fit(pl.scan_parquet("pair.parquet"))
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term}: {coef:.3f}")
```

```text
alpha: 0.041
beta: 0.935
```

Both estimates closely match the planted `0.04` and `0.93`.

## Check the result

**Compare mean `loglik` against a constant-correlation baseline.** Each row's `loglik` evaluates the out-of-sample Gaussian log-density under the predicted correlation matrix. Setting `alpha=0.0` and `beta=0.0` holds correlation fixed at its running mean using the exact same GARCH margins:

```python
# Benchmark dynamic DCC against constant correlation (fixed 0.0 parameters) using out-of-sample log-likelihood.
check = [
    rp.spec.dcc("constant", targets=["a", "b"], half_life=float("inf"), alpha=0.0, beta=0.0),
    rp.spec.dcc("dcc", targets=["a", "b"], half_life=float("inf")),
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(check).collect().with_row_index("row")
late = out.filter(pl.col("row") >= 10_000)
for name in ("constant", "dcc"):
    print(f"{name}: mean loglik {late[name].struct.field('loglik').mean():.4f}")
```

```text
constant: mean loglik -2.7623
dcc: mean loglik -2.7449
```

Dynamic correlation improves out-of-sample log-likelihood by `0.017` nats per row over the constant baseline.

| what you see | what it means | what to do |
|---|---|---|
| `corr_<a>_<b>` stays null for thousands of rows with `not_identified` | startup rows have not separated moving correlation from constant correlation | wait for more rows; if correlation is constant, use `ew_cov` with `half_life=float("inf")` |
| `var_<t>` is null on one asset while `corr_<a>_<b>` still reports | that asset's margin has not identified a GARCH process, so `dcc` standardizes it by its running mean square | nothing; if the margin identifies GARCH later, the correlation stage resets cleanly on the new standardization |
| `TypeError` or `ValueError` rejecting `features` | `dcc` takes return targets only | fit exogenous variance drivers per asset with `garch` first, then pass standardized residuals to `dcc` with `margins="none"` |
| `ValueError` saying `half_life` is required | `dcc` needs an explicit decay rule for its long-run correlation target | pass `half_life=float("inf")` for no decay |

Pass `margins="none"` whenever your inputs are already standardized residuals from external variance models. See `dcc`'s [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) for all parameters (including `vol`, `dist`, `margin_warm_rows`, and `warm_rows`) and [OUTPUTS.md](../OUTPUTS.md#dcc) for output fields. For univariate variance modeling, see [Forecast a return's variance](forecast-a-returns-variance.md). For equicorrelation across many assets, see [Track the average correlation](track-the-average-correlation.md).
