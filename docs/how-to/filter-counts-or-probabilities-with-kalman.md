<!-- kind: how-to -->
# Track a count's or a probability's drifting coefficients

Fit `kalman` to non-Gaussian targets with drifting slopes — `"poisson"` counts, `"binomial"` probabilities, `"gamma"` amounts, or `"tweedie"` targets — using an extended (`filter="ekf"`) or unscented (`filter="ukf"`) Kalman filter. Choose the process-noise variance `q` directly from out-of-sample errors.

## Prerequisites

Prepare the following before running a nonlinear Kalman filter:

- rheon installed with Polars, plus NumPy for the synthetic Parquet examples.
- A target column of non-negative counts (`y >= 0`) or values in `[0, 1]`, plus feature columns in [clock](../GLOSSARY.md#time) order.
- The family, link, and filter options in [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) and the nonlinear update equations in [MODELS.md](../models/regression.md#nonlinear-observations-ekf-and-ukf).
- For unconstrained real-valued targets using the exact linear filter, see [Choose a Kalman filter's drift speed](choose-a-kalman-drift-speed.md).

## Track a count's rate

With `family="poisson"`, `kalman` models expected counts as `exp(c + b x)` (log link) and lets every coefficient follow a random walk. `q` sets the process-noise variance added per clock unit on the log-rate scale, with slopes measured per feature standard deviation under `standardize=True`. Larger `q` adapts faster to drift while averaging fewer rows. Both EKF and UKF initialize the level directly from the first observation and apply an iterated filter step.

1. **Set `family="poisson"` and `filter="ekf"` (or `filter="ukf"`).** The default link is `"log"`. By default, `filter="ukf"` uses `ukf_rule="scalar_index"`, evaluating a 3-point Gauss-Hermite quadrature along the scalar linear index in `O(k²)` time with feature-order invariance.
2. **Pass one non-negative value per coefficient in `q`, intercept leading.** Non-Gaussian families require `q` and refuse `coef_half_life`.
3. **Set `half_life` for feature standardization.** Pass `float("inf")` to weight every row's feature moments equally. `half_life` never decays the coefficients.
4. **Fit several `q` values beside a fixed-coefficient `glm`** in one model bank and compare out-of-sample errors on identical rows.

Simulate 4,000 hourly order counts whose promotion slope ramps linearly from `0.2` to `1.2`:

<details>
<summary>Generate synthetic input data (<code>orders.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 4,000 hourly Poisson counts with rate exp(1.5 + b * x) as b ramps from 0.2 to 1.2.
rng = np.random.default_rng(23)
n = 4_000
x = rng.uniform(-1.0, 1.0, n)
slope = np.linspace(0.2, 1.2, n)
orders = rng.poisson(np.exp(1.5 + slope * x)).astype(float)
pl.DataFrame({"x": x, "orders": orders}).write_parquet("orders.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 4. Compare a fixed Poisson GLM against EKF Kalman filters at three drift variances.
inf = float("inf")
specs = [rp.spec.glm("fixed", targets=["orders"], features=["x"], family="poisson", half_life=inf, coef_every=0)]
for q in (1e-6, 1e-5, 1e-4):
    specs.append(rp.spec.kalman(f"q={q:g}", targets=["orders"], features=["x"], family="poisson",
                                filter="ekf", q=[q, q], half_life=inf, coef_every=0))
out = pl.scan_parquet("orders.parquet").rheon.fit_predict(specs).collect()

# Compare post-warm-up MSE (after row 200) and tracked slopes at rows 1,000 and 3,999.
for spec in specs:
    name = spec["name"]
    mse = (out[name].struct.field("resid_orders").slice(200) ** 2).mean()
    coef = out[name].struct.field("coef")
    slopes = ", ".join(f"{coef[i][1]:.2f} (true {slope[i]:.2f})" for i in (1_000, 3_999))
    print(f"{name}: error {mse:.2f}, slope at rows 1,000 and 3,999: {slopes}")
```

```text
fixed: error 5.75, slope at rows 1,000 and 3,999: 0.30 (true 0.45), 0.70 (true 1.20)
q=1e-06: error 5.00, slope at rows 1,000 and 3,999: 0.33 (true 0.45), 1.07 (true 1.20)
q=1e-05: error 4.94, slope at rows 1,000 and 3,999: 0.36 (true 0.45), 1.17 (true 1.20)
q=0.0001: error 5.02, slope at rows 1,000 and 3,999: 0.37 (true 0.45), 1.21 (true 1.20)
```

`q=1e-5` achieves the lowest error (`4.94`) and tracks the final slope to `1.17` against the planted `1.20`. Because the fixed GLM averages all historical rows equally, its slope stalls at `0.70`. Smaller `q=1e-6` lags behind the ramp, while larger `q=1e-4` adds variance by averaging fewer rows. Because Poisson variance equals the mean (about `5` here), irreducible count noise accounts for most of each MSE.

## Track a probability

With `family="binomial"`, `kalman` predicts event probability through the logit link `1 / (1 + exp(-(c + b x)))`. Setup matches the count filter: choose the family, pick `"ekf"` or `"ukf"`, and tune `q`.

If you select `ukf_rule="merwe"` instead of the default `"scalar_index"`, `ukf_beta` must be `0` or greater (default `2.0`). On any row where negative sigma-point weights produce an out-of-range mean, negative variance, or indefinite covariance, `kalman` falls back to the EKF step automatically to keep the posterior valid.

1. **Set `family="binomial"` with `filter="ukf"` or `"ekf"`.** Targets must be `0`, `1`, or proportions in `[0, 1]`.
2. **Tune `q` around known regime shifts** when available: smaller `q` smooths quiet stretches, while larger `q` tracks sudden flips sooner.

Simulate 6,000 clicks where `x`'s log-odds slope flips from `1.0` to `−0.5` at row 3,000:

```python
# Simulate 6,000 clicks where x's slope switches from 1.0 to -0.5 at row 3,000.
rng = np.random.default_rng(24)
n = 6_000
x = rng.standard_normal(n)
effect = np.where(np.arange(n) < 3_000, 1.0, -0.5)
clicked = (rng.random(n) < 1 / (1 + np.exp(1.0 - effect * x))).astype(float)
pl.DataFrame({"x": x, "clicked": clicked}).write_parquet("clicks.parquet")

# 1 and 2. Compare slow UKF, fast UKF, and fast EKF in one model bank.
specs = [
    rp.spec.kalman(f"{flt} q={q:g}", targets=["clicked"], features=["x"], family="binomial",
                   filter=flt, q=[q, q], half_life=inf, coef_every=0)
    for flt, q in (("ukf", 1e-6), ("ukf", 1e-4), ("ekf", 1e-4))
]
out = pl.scan_parquet("clicks.parquet").rheon.fit_predict(specs).collect()

# Evaluate post-shift log loss (rows 3,000-3,500) and tracked slopes 200 and 3,000 rows after the flip.
y = out["clicked"].slice(3_000, 500)
for spec in specs:
    name = spec["name"]
    p = out[name].struct.field("pred_clicked").slice(3_000, 500)
    loss = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
    coef = out[name].struct.field("coef")
    print(f"{name}: log loss {loss:.3f}, slope {coef[3_200][1]:.2f} then {coef[5_999][1]:.2f}")
```

```text
ukf q=1e-06: log loss 0.731, slope 0.88 then -0.22
ukf q=0.0001: log loss 0.616, slope 0.27 then -0.68
ekf q=0.0001: log loss 0.616, slope 0.26 then -0.67
```

Two hundred rows after the flip, the faster filters have moved from `1.0` to `0.27`, while the slow filter sits at `0.88`. By row 5,999, the slow filter still lags at `−0.22` (short of `−0.5`), whereas the faster filters sit at `−0.68` with slightly more variance from averaging fewer rows. On this stream, UKF and EKF agree within `0.01`.

## Key parameters

Select the observation distribution, nonlinear filter update, and per-coefficient drift speed with these `kalman` parameters:

| parameter | default | effect |
|---|---|---|
| `family` | `"gaussian"` | Observation distribution: `"poisson"` (`y >= 0`), `"binomial"` (`0 <= y <= 1`), `"gamma"` (`y > 0`), or `"tweedie"` (with `var_power`, default `1.5`). |
| `link` | family default | Mean link: `"log"` for Poisson, Gamma, and Tweedie; `"logit"` for binomial; `"identity"` for Gaussian. |
| `filter` | `"linear"` | Nonlinear update rule: `"ekf"` (iterated extended Kalman) or `"ukf"` (unscented Kalman); `"linear"` is refused for non-Gaussian families. |
| `q` | `None` (required here) | Per-coefficient process-noise variance per clock unit, intercept leading; non-Gaussian families refuse `coef_half_life`. |
| `half_life` | required (or `lam`) | Decay half-life for feature standardization moments only (`float("inf")` weights feature moments equally); never decays coefficients. |
| `ukf_rule` | `"scalar_index"` (under `"ukf"`) | Quadrature rule: `"scalar_index"` (3-point Gauss-Hermite in `O(k²)`) or `"merwe"` (tuned with `ukf_alpha`, `ukf_beta=2.0`, `ukf_kappa`). |

## Check the result

**Benchmark each filter against a static `glm` on identical rows.** If the filter fails to beat the fixed fit, either `q` is overly noisy or the true coefficients are stationary. **Inspect `coef` with `coef_every=0`** against known events such as promotions or price changes.

| what you see | what it means | what to do |
|---|---|---|
| error naming missing `q` | non-Gaussian families have no default process noise | pass `q` with one value per coefficient, intercept leading |
| error refusing `coef_half_life` | half-life gains assume constant per-row information, which fails for count and binary variance | pass `q` instead |
| error naming a row and invalid target value | count is negative, or binomial target lies outside `[0, 1]` | set invalid entries to null, or pick a matching `family` |
| error saying `filter="linear"` requires `family="gaussian"` | the linear Kalman recursion is exact only for Gaussian identity observations | set `filter="ekf"` or `"ukf"` |
| slope wanders during stable stretches | `q` is too large | divide `q` by 10 and re-compare out-of-sample error |
| slope catches up thousands of rows after a shift | `q` is too small | multiply `q` by 10 |

When coefficients are stationary rather than drifting, switch to `glm` in [Fit a count target](fit-a-count-target.md) or [Fit a generalized linear model](fit-a-generalized-linear-model.md); for unconstrained real-valued targets, use the exact linear filter in [Choose a Kalman filter's drift speed](choose-a-kalman-drift-speed.md).

## Next steps

Extend this workflow with these related guides and references:

- [Choose a Kalman filter's drift speed](choose-a-kalman-drift-speed.md) — tune `coef_half_life` and `q` for linear Gaussian `kalman` filters.
- [Fit a generalized linear model](fit-a-generalized-linear-model.md) — exponentially weighted Poisson, binomial, Gamma, and Tweedie GLMs when random-walk drift is unnecessary.
- [Nonlinear observations (EKF and UKF)](../models/regression.md#nonlinear-observations-ekf-and-ukf) — update equations, quadrature rules, and posterior benchmarks.
- [Output fields for `kalman`](../OUTPUTS.md#kalman) and [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) — exact output field schemas and every family, link, and dispersion option.
