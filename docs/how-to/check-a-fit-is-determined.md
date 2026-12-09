<!-- kind: how-to -->
# Check that a fit is determined

Diagnose near-collinearity directly from a [Gram](../GLOSSARY.md#fitting-a-model) using Belsley's condition indexes (`rheon.gram.condition`) and variance inflation factors (`rheon.gram.vif`), pinpoint the collinear features, and refit cleanly on a reduced subset (`rheon.gram.subset`).

Run this check before interpreting slopes from [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md) or [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) whenever features might nearly repeat each other.

## Prerequisites

You need rheon with Polars and NumPy, plus a Gram to inspect:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipe generates its own synthetic data.
- A Gram from `bank.gram(name)` on an `ewridge`, `lasso`, or `ew_cov` spec, or a pooled Gram ([Pool Grams](pool-grams.md)).
- [Is the fit determined?](../GRAM.md#is-the-fit-determined) defines variance inflation factors and Belsley's condition indexes and explains how to interpret them.

## Find the columns that leave a fit undetermined

Run these diagnostics whenever correlated or derived columns could split a true effect unpredictably across coefficients.

1. **Compute Belsley's diagnostics with `rheon.gram.condition(g)`.** It returns `condition_indexes` and `proportions` (each column's share of coefficient variance per singular component, including `"intercept"` in `columns`).
2. **Flag any index above 30 where two or more columns have variance shares above 0.5.** Those columns form the near-dependency.
3. **Inspect variance inflation factors with `rheon.gram.vif(g)`.** A VIF of 10 widens a standard error by `3.2×` relative to an orthogonal feature. Treat a VIF above `1e10` as an exact linear dependency, and call `rheon.gram.correlation(g)` to view the underlying correlation matrix.
4. **Drop one collinear column and refit via `rheon.gram.subset(g, ["intercept", ...])` and `rheon.gram.solve`.** Keep `"intercept"` in the subset list, or the refit passes through the origin.
5. **Compare t statistics before and after dropping the column** with `rheon.gram.coef_stats`.

This recipe generates five independent features plus a sixth column `x5 = x1 + x2` with small noise, then detects and removes the dependency directly from the Gram:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Build five independent features plus a near-linear combination: x5 = x1 + x2 + small noise.
rng = np.random.default_rng(11)
n = 5_000
x = rng.standard_normal((n, 5))
x5 = x[:, 1] + x[:, 2] + 0.05 * rng.standard_normal(n)
y = x @ [0.5, 0.4, 0.3, 0.2, 0.1] + rng.standard_normal(n)
features = ["x0", "x1", "x2", "x3", "x4", "x5"]
pl.DataFrame({**dict(zip(features, [*x.T, x5])), "y": y}).write_parquet("near.parquet")

# Accumulate one unweighted Gram across all 5,000 rows.
spec = rp.spec.ewridge(
    "fit", targets=["y"], features=features, half_life=float("inf"), solve_every=float("inf")
)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("near.parquet"))
g = bank.gram("fit")[0]

# 1 to 3. Read Belsley's condition indexes, last-component variance shares, and VIFs.
cond = rp.gram.condition(g)  # includes "intercept" alongside all features
print("condition indexes: " + ", ".join(f"{v:.1f}" for v in cond["condition_indexes"]))
last = cond["proportions"][-1]  # variance shares on the largest condition index
print("shares of the last: " + ", ".join(f"{c} {p:.2f}" for c, p in zip(cond["columns"], last)))
print("VIF: " + ", ".join(f"{c} {v:.0f}" for c, v in zip(features, rp.gram.vif(g))))

# 4 and 5. Compare feature t statistics with x5 included vs. dropped.
for cols in (features, features[:5]):
    part = rp.gram.subset(g, ["intercept", *cols])  # keep "intercept" to avoid forcing fit through origin
    t = rp.gram.coef_stats(part, rp.gram.solve(part))["t"]
    print(f"t with {len(cols)} features: " + ", ".join(f"{c} {v:.1f}" for c, v in zip(cols, t[1:])))
```

```text
condition indexes: 1.0, 1.4, 1.4, 1.4, 1.4, 1.5, 57.1
shares of the last: intercept 0.00, x0 0.00, x1 1.00, x2 1.00, x3 0.00, x4 0.00, x5 1.00
VIF: x0 1, x1 411, x2 399, x3 1, x4 1, x5 816
t with 6 features: x0 35.7, x1 0.3, x2 0.0, x3 14.8, x4 8.2, x5 1.1
t with 5 features: x0 35.7, x1 29.1, x2 22.2, x3 14.8, x4 8.2
```

One condition index (57.1) stands far above the rest, and its component accounts for 100% of the variance of `x1`, `x2`, and `x5` (VIFs 399 to 816). Including `x5` collapses the t statistics of `x1` and `x2` from 29.1 and 22.2 down to 0.3 and 0.0, while leaving orthogonal columns (`x0`, `x3`, `x4`) untouched.

## Check the result

**Re-run `rheon.gram.condition` on the reduced Gram and verify that no index exceeds 30 with two or more columns sharing over 0.5 of its variance.**

| symptom | cause | fix |
|---|---|---|
| index above 30 with two or more columns sharing over 0.5 | those columns are nearly collinear, so only their combined effect is identified | drop one column, merge them via Polars' `with_columns` before the bank ([Data quality](../DATA-QUALITY.md#collinear)), or add ridge shrinkage with `rheon.gram.solve(g, ridge=..., standardize=True)` ([Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md)) |
| VIF past `1e10` | exact linear dependency kept finite only by floating-point rounding ([`vif` API reference](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.vif)) | drop one column participating in the dependency |
| `"intercept"` share exceeds 0.5 on a high index | a feature's mean level is huge relative to its spread, making it collinear with the constant column | inspect the features sharing that component and center or drop them |
