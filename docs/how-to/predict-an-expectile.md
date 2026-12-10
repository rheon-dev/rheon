<!-- kind: how-to -->
# Predict an expectile

Estimate an asymmetric conditional level of a target—such as tail loss, high-percentile latency, or safety-stock demand—that reacts to how far extreme values reach rather than only how often they occur. Use `expectile` to fit asymmetric reweighted least squares online, compare its tail sensitivity against `quantile`, and verify calibration through its exact first-order balance condition.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which builds and writes its own Parquet input).
- A target column and feature columns ordered by [clock](../GLOSSARY.md#time).
- Familiarity with [`rp.spec.expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile) parameters and its equations in [MODELS.md](../models/regression.md#expectile--expectile-regression).

## Fit the expectile

The `tau` expectile minimizes asymmetric squared error, weighting observations above the fit by `tau` and observations at or below it by `1 − tau`. At `0.5`, it reduces to ordinary least squares. At `0.9`, points above the fit weigh nine times as heavily as points below it, so extreme spikes pull the level upward. By contrast, a `0.9` `quantile` tracks only the 10% exceedance share regardless of spike magnitude.

By default, `expectile` scales its `ridge` penalty (`1e-6`) using each feature's raw-weighted spread rather than asymmetric side weights so one-pass steps match the exact penalized problem. On opening rows, an adaptive doubling refit holds early observations until row leverages and Kish sample size stabilize before handing over to one-pass sums.

1. **Specify the target in `targets` and input columns in `features`.**
2. **Set the asymmetry level in `expectile`**, such as `0.9`. Because each level assigns rows to different sides, multiple levels share no running sums and take one spec per level.
3. **Choose `half_life`** (`float("inf")` for equal weighting across all rows, or a finite half-life for drifting relationships). Pass `window_rows` or `window_size` instead for an exact sliding-window refit on every row.
4. **Run the bank and inspect outputs.** Read out-of-sample predictions from `pred_<t>` and fitted slopes from `ModelBank.coef()`.

This recipe simulates `40,000` rows of skewed demand (`10 + 2x` plus exponential noise) with spikes on one row in `200` (`0.5%`)—first of size `20`, then of size `100`—comparing `expectile=0.9` against `quantile=0.9`:

<details>
<summary>Generate synthetic input data (<code>demand_20.parquet</code>, <code>demand_100.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 40,000 rows of skewed demand (10 + 2*x + Exp(1)) with spikes on 1 in 200 rows (size 20 or 100).
rng = np.random.default_rng(13)
n = 40_000
x = rng.standard_normal(n)
base = 10.0 + 2.0 * x + rng.exponential(1.0, n)
spike = rng.random(n) < 0.005
for size in (20.0, 100.0):
    pl.DataFrame({"x": x, "demand": base + spike * size}).write_parquet(f"demand_{size:.0f}.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit 0.9 expectile and 0.9 quantile specs together with equal row weights.
common = dict(targets=["demand"], features=["x"], half_life=float("inf"))
specs = [rp.spec.expectile("e90", expectile=0.9, **common), rp.spec.quantile("q90", quantile=0.9, **common)]

# Compare fitted intercepts and slopes under moderate (20) vs. extreme (100) spikes.
for size in (20, 100):
    bank = rp.ModelBank(specs)
    bank.fit(pl.scan_parquet(f"demand_{size}.parquet"))
    coef = {(r["spec"], r["term"]): r["coef"] for r in bank.coef().iter_rows(named=True)}
    print(f"spikes of {size}: expectile {coef[('e90', 'intercept')]:.2f} + {coef[('e90', 'x')]:.2f}x, "
          f"quantile {coef[('q90', 'intercept')]:.2f} + {coef[('q90', 'x')]:.2f}x")
```

```text
spikes of 20: expectile 12.53 + 1.97x, quantile 12.39 + 1.99x
spikes of 100: expectile 15.62 + 1.92x, quantile 12.39 + 1.99x
```

Both models recover the true slope near `2` and sit close together under size-20 spikes. Increasing the same spikes from `20` to `100` lifts the expectile intercept by `3.1` while leaving the quantile untouched—confirming that expectiles account for tail severity whereas quantiles ignore how far exceedances reach.

## Key parameters

Configure the asymmetry level, regularization, startup refit behavior, and sliding-window options with these core `expectile` parameters:

| parameter | default | effect |
|---|---|---|
| `expectile` | required | Asymmetry level `tau` in `(0, 1)`; rows above the fit weigh `tau` and rows at or below weigh `1 - tau`. |
| `ridge` | `1e-6` | Scale-invariant slope penalty keeping early solves defined from row 1 (`0` waits for one row per coefficient). |
| `half_life` | required | Exponential decay span in clock units (or rows without a clock); pass `float("inf")` for equal row weights. |
| `refit_rows` / `refit_span` | adaptive doubling | Explicit startup refit count or clock span rebuilding running sums from an exact fit (`0` turns refits off). |
| `window_rows` / `window_size` | `None` | Exact sliding-window refit on every row (pair with `half_life=float("inf")`). |
| `closed` | `"right"` | Boundary rule for `window_size` (`"right"` excludes rows aged exactly `window_size`; `"both"` keeps them). |

## Check the result

**Verify the expectile's first-order balance condition on out-of-sample residuals.** At level `tau`, `tau` times the sum of positive residuals should match `1 − tau` times the sum of negative residual magnitudes, giving a ratio near `1`:

```python
# Check out-of-sample first-order balance (0.9 * sum(resid > 0) / (0.1 * sum(-resid <= 0))) after warm-up.
out = pl.scan_parquet("demand_100.parquet").rheon.fit_predict([specs[0]]).collect().slice(2_000)
resid = out["e90"].struct.field("resid_demand").to_numpy()
above, below = resid[resid > 0].sum(), -resid[resid <= 0].sum()
print(f"0.9 x above / (0.1 x below): {0.9 * above / (0.1 * below):.3f}")
```

```text
0.9 x above / (0.1 x below): 1.033
```

The out-of-sample balance ratio sits within `4%` of `1`.

| what you see | what it means | what to do |
|---|---|---|
| the expectile sits far above the bulk of the data | extreme upper rows pull the fit upward by design | switch to `quantile` if you want a strict exceedance share insensitive to spike magnitude |
| the balance ratio drifts far from `1` | the underlying relationship is shifting over time | set a finite `half_life`, or switch to `window_rows` / `window_size` |
| `pred_<t>` is null on the opening rows | `ridge=0` was set, so the model waits for at least one row per coefficient | keep the default `ridge` (`1e-6`) |
| `expectile=0.5` matches `ewridge` | the `0.5` expectile is ordinary least squares | use `ewridge` when you want mean predictions plus its full diagnostic suite |

When you want a strict exceedance share unaffected by outlier magnitude, switch to [`quantile`](../models/regression.md#quantile--robust-regression); for mean regression with full standard-error and break diagnostics, use `ewridge` in [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md).

## Next steps

Extend this workflow with related guides and references:

- [`expectile` in MODELS.md](../models/regression.md#expectile--expectile-regression) — asymmetric reweighted least-squares equations and adaptive refit rules.
- [`expectile` in OUTPUTS.md](../OUTPUTS.md#expectile) — exact prediction, residual, and withholding fields.
- [`quantile` in MODELS.md](../models/regression.md#quantile--robust-regression) — compare conditional quantiles when tail severity should not move the level.
- [Put an interval on a prediction](put-an-interval-on-a-prediction.md) — build calibrated prediction intervals with `conformal` or `quantile`.
