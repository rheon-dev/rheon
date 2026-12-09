<!-- kind: how-to -->
# Fit a Huber regression on a Gram

Compute a converged Huber robust regression over a Parquet file on disk while factoring its feature [Gram](../GLOSSARY.md#fitting-a-model) only once. Huber's algorithm H runs two lazy Polars queries per pass and solves against that single cached Cholesky factor.

Use this guide when you want an iteratively converged offline Huber fit rather than single-pass online `huber` or squared-loss `rheon.gram.solve` ([Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md)). To accumulate per-block Grams across periods, see [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md).

## Prerequisites

You need rheon with Polars and NumPy, plus your dataset stored in a scannable file:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipe creates its own synthetic file.
- Input rows stored on disk (such as Parquet) for repeated lazy Polars queries. Each iteration reads the file twice: once for the residual scale and once for pseudo-response cross-moments.
- An `ewridge` spec with `half_life=float("inf")` to accumulate the unweighted feature Gram once.

[Huber regression on a Gram](../GRAM.md#huber-regression-on-a-gram) explains why algorithm H reuses one Gram across passes, why starting from the target's level matters, and why each pass re-estimates the residual scale.

## Run algorithm H over one Gram

Algorithm H adjusts the target (the pseudo-response) instead of reweighting `X'X`, allowing every iteration and every target to share one Cholesky factorization instead of rebuilding a weighted Gram per pass.

1. **Accumulate the unweighted Gram once** via `bank.fit` and read `bank.gram(name)[0]`.
2. **Factor the centered feature co-moments once** with `np.linalg.cholesky(g["comoments"][1:, 1:])`. They stay constant across passes.
3. **Initialize from `rheon.gram.solve(g)` (least squares)** or from the target's median as an intercept-only fit. Never start from all zeros — if the target has a nonzero level, every initial residual reflects that level and wastes passes.
4. **In each pass, compute the residual scale via a Polars query:** the MAD of `|r|` about 0, `s = median(|r|) / 0.6745`, from the current residuals.
5. **Form the pseudo-response as a Polars expression:** `y* = x'b + s·clip(r/s, −c, c)` with `c = 1.345`.
6. **Compute `y*`'s mean and centered cross-moments in a second Polars query,** centered at the Gram's `means`.
7. **Solve against the cached Cholesky factor** to obtain the next slopes, and recover the intercept from the means.
8. **Repeat until coefficients converge** (ten passes stabilize the fourth decimal place here).

Note that an exact median holds one residual per row in memory during step 4's query, so peak RAM in step 4 scales with row count.

Steps 1 and 2 build 20,000 rows of `y = 1000 + 2x` plus noise, adding 50 to 10% of rows where `x > 0`. They then accumulate and factor the Gram once:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 20,000 rows of y = 1000 + 2x + noise, adding 50 to 10% of rows where x > 0 (5% overall).
rng = np.random.default_rng(3)
n = 20_000
x = rng.standard_normal(n)
y = 1000.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
y[(rng.random(n) < 0.10) & (x > 0)] += 50.0
pl.DataFrame({"x": x, "y": y}).write_parquet("level.parquet")

# 1. Stream once to accumulate the unweighted feature Gram.
features = ["x"]
spec = rp.spec.ewridge(
    "g", targets=["y"], features=features, half_life=float("inf"), solve_every=float("inf")
)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("level.parquet"))
g = bank.gram("g")[0]

# 2. Factor the centered feature co-moments once; every iteration reuses this Cholesky factor.
means = np.asarray(g["means"])[1:]  # feature means (entry 0 is the intercept)
factor = np.linalg.cholesky(np.asarray(g["comoments"])[1:, 1:])
```

Steps 4 through 7 define one iteration of algorithm H (reusing `features`, `means`, and `factor`):

```python
def refit(coef: np.ndarray, c: float = 1.345) -> np.ndarray:
    """One pass of algorithm H: this fit's scale, then its pseudo-response's mean and
    centered cross-moments, each read in a query over the file, then its least squares."""
    # 4. Compute current residuals and their MAD scale in one lazy query.
    fit = coef[0] + sum(b * pl.col(f) for b, f in zip(coef[1:], features))
    r = pl.col("y") - fit
    s = pl.scan_parquet("level.parquet").select(r.abs().median()).collect().item() / 0.6745
    # 5. Clip standardized residuals at +/-c to form the pseudo-response.
    target = fit + s * (r / s).clip(-c, c)
    # 6. Compute the pseudo-response mean and centered cross-moments in a second lazy query.
    moments = (
        pl.scan_parquet("level.parquet")
        .select(
            mean=target.mean(),
            **{f: ((pl.col(f) - m) * target).mean() for f, m in zip(features, means)},
        )
        .collect()
    )
    # 7. Solve for the next slopes using the cached Cholesky factor and recover the intercept.
    cross = np.asarray(moments.select(features).row(0))
    slopes = np.linalg.solve(factor.T, np.linalg.solve(factor, cross))
    return np.r_[moments["mean"][0] - means @ slopes, slopes]
```

Steps 3 and 8 run ten passes starting from both least squares and the target median:

```python
# 3. Initialize from Gram least squares and from the target's median alone.
least_squares = rp.gram.solve(g)
median = pl.scan_parquet("level.parquet").select(pl.col("y").median()).collect().item()
print(f"least squares: slope {least_squares[1]:.4f}, where the planted slope is 2")

# 8. Run 10 iterations of algorithm H from each starting point.
for name, coef in [("least squares", least_squares), ("the median", np.r_[median, 0.0])]:
    slopes = []
    for k in range(1, 11):
        coef = refit(coef)
        if k in (1, 2, 5, 10):
            slopes.append(f"{coef[1]:.4f}")
    print(f"from {name}: slope after 1, 2, 5, 10 passes {', '.join(slopes)}; intercept {coef[0]:.3f}")
```

```text
least squares: slope 4.0626, where the planted slope is 2
from least squares: slope after 1, 2, 5, 10 passes 2.6203, 2.1988, 2.0415, 2.0393; intercept 1000.049
from the median: slope after 1, 2, 5, 10 passes 1.7377, 1.9865, 2.0388, 2.0393; intercept 1000.049
```

Outliers pull ordinary least squares to a 4.06 slope. Algorithm H moves from 2.620 (pass 1) to 2.199 (pass 2), 2.042 (pass 5), and 2.0393 (pass 10) starting from least squares, and from 1.738 to 1.987, 2.039, and 2.0393 starting from the median. Both reach the same intercept (1000.049).

## Check the result

**Cross-check the converged coefficients against a reference Huber implementation** such as statsmodels (an optional external library): `sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT(1.345)).fit(scale_est="mad", tol=1e-12)` (after `import statsmodels.api as sm`). On these rows, statsmodels reports slope 2.0392520 and intercept 1000.049. Algorithm H lands within `1.2e-6` after 10 passes and within `3e-7` from pass 20 onward — replacing the rounded 0.6745 with full-precision Φ⁻¹(3/4) reaches `1e-12`. By comparison, single-pass streaming `huber` reaches 2.0394 ([Huber regression on a Gram](../GRAM.md#huber-regression-on-a-gram)).

| symptom | cause | fix |
|---|---|---|
| intercept inches by `c·s` per pass (about `level / (c·s)` passes from 0: 1,500 at level 1,000 and `s = 0.5`) | scale came from an external estimate (such as noise or `huber_scale_<t>`), clipping every residual | re-estimate MAD from each pass's residuals and start from least squares or the target median |
| slope diverges away from truth | Huber weights were applied only to cross-moments, shrinking down-weighted targets toward 0 ([Weighting only the targets' cross-moments is not weighted least squares](../GRAM.md#huber-regression-on-a-gram)) | use the clipped pseudo-response `y*` as in `refit` |
| fit breaks down under heavy outlier fractions | sum-based scales (such as Huber's Proposal 2) break down sooner than MAD (which resists up to half outliers) | retain the MAD scale ([Huber regression on a Gram](../GRAM.md#huber-regression-on-a-gram)) |
| fit plateaus `3e-7` short of statsmodels | the constant 0.6745 is rounded to four digits | substitute full-precision Φ⁻¹(3/4) |
