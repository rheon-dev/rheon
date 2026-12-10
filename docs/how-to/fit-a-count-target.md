<!-- kind: how-to -->
# Fit a count target

Predict non-negative event counts (such as arrivals per minute or trades per hour) as an expected rate using a log link. Choose between two online Poisson models depending on your feature width and accuracy needs:

| model | step per row | tuning required | best used for |
|---|---|---|---|
| [`glm(family="poisson")`](fit-a-generalized-linear-model.md) | exact Fisher-scoring Newton step (`O(k²)` per row, `O(k³)` solve for `k` coefficients) | none (no learning rate) | most count targets with tens to hundreds of features where fast, exact convergence matters |
| `sgd(loss="poisson")` | single gradient step (`O(k)` per row) | `learning_rate` and `schedule` | wide feature sets or ultra-low-latency linear steps |

Use this guide to fit `sgd(loss="poisson")` safely with gradient clipping and missing-count handling. For exact Newton steps on Poisson, Gamma, binomial, or Tweedie targets, see [Fit a generalized linear model](fit-a-generalized-linear-model.md).

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which writes its own Parquet input).
- A non-negative count target (`0` or greater on every non-[null](../GLOSSARY.md#the-model-bank-and-what-it-reads) row).
- Familiarity with [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd) parameters and the Poisson link and gradient equations in [MODELS.md](../models/regression.md#sgd--stochastic-gradient-descent) (and [`glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) for the Newton-step alternative).

## Fit the counts under the Poisson loss

With `loss="poisson"`, `sgd` predicts the expected rate `p = exp(zᵀβ)`, where `z` combines the row's features with an intercept of `1` and `β` holds log-rate coefficients. Each row takes a single gradient step, making [predictions](../GLOSSARY.md#fitting-a-model) directly on the count scale while [coefficients](../GLOSSARY.md#fitting-a-model) remain on the log-rate scale.

**Keep the default `clip_gradient=1e3` (`1e3`) under `loss="poisson"`.** Through the exponential link, one extreme spike can otherwise blow up subsequent gradients. Every Poisson step is safeguarded against overshooting the row's own count, so moderate streams stay bounded without the cap, while other losses rarely hit the cap at ordinary scales.

1. **Pass `loss="poisson"` to `rp.spec.sgd`.** `pred_<target>` outputs the expected count rate, and `bank.coef()` reports coefficients on the log-rate scale.
2. **Keep `clip_gradient=1e3`** (the default), clamping each gradient coordinate to `±1,000`.
3. **Set `learning_rate` and `schedule`** following [Choose a learning rate](choose-a-learning-rate.md#choose-sgds-learning-rate).
4. **Replace any negative placeholder value with null** on rows you want predicted without learning, because the bank refuses negative counts.

This recipe simulates `40,000` Poisson counts with log-rate `1 + 0.4·busy` (average count around `3`) and injects a single `2,000`-count outlier at row `20,000`. It compares default `clip_gradient`, uncapped `clip_gradient=inf`, and the clean stream at `learning_rate=0.003`:

<details>
<summary>Generate synthetic input data (<code>arrivals.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 40,000 Poisson counts (log-rate 1 + 0.4*busy) plus a single outlier of 2,000 at row 20,000.
rng = np.random.default_rng(21)
n = 40_000
busy = rng.standard_normal(n)
arrivals = rng.poisson(np.exp(1.0 + 0.4 * busy)).astype(float)
clean = arrivals.copy()                            # clean control stream without the 2,000 spike
arrivals[20_000] = 2_000.0
pl.DataFrame({"busy": busy, "arrivals": arrivals, "clean": clean}).write_parquet("arrivals.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit Poisson SGD with default clipping, without clipping, and on the clean control stream.
common = dict(targets=["arrivals"], features=["busy"], half_life=float("inf"), loss="poisson", learning_rate=0.003)
specs = [rp.spec.sgd("capped", **common), rp.spec.sgd("uncapped", clip_gradient=float("inf"), **common),
         rp.spec.sgd("no_large", **{**common, "targets": ["clean"]})]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("arrivals.parquet"))

# Compare learned log-rate coefficients against the planted values (1.000 and 0.400).
print("planted:  intercept 1.000, busy 0.400")
for spec in ("capped", "uncapped", "no_large"):
    intercept, slope = bank.coef().filter(spec=spec)["coef"]
    print(f"{spec + ':':<9} intercept {intercept:.3f}, busy {slope:.3f}")
```

```text
planted:  intercept 1.000, busy 0.400
capped:   intercept 1.022, busy 0.448
uncapped: intercept 1.022, busy 0.448
no_large: intercept 1.022, busy 0.448
```

All three specs match to three decimal places (`1.022` and `0.448`), staying close to the planted log-rate. Even without `clip_gradient`, the built-in per-row step safeguard prevents the `2,000`-count spike from overshooting, allowing subsequent rows to restore the fit.

## Set a null target in place of a negative count

**Any call reading a negative Poisson target refuses the entire chunk before learning, naming the offending row**, matching scikit-learn's `PoissonRegressor`. This applies to learning calls and to `predict` whenever the target column is present. Allowing a negative target would make `p − y` push predictions down to the link's floor (`e^−30`) and trap them there. Replace sentinel negatives with null using Polars' `when` / `otherwise` before the bank.

This snippet demonstrates the refusal on a chunk whose row `1` holds `−1`:

```python
# Confirm that a negative count raises ValueError naming the offending spec, column, and row.
counts = rp.spec.sgd("counts", targets=["arrivals"], features=["busy"], half_life=float("inf"), loss="poisson")
bad = pl.DataFrame({"busy": [0.1, 0.2, 0.3], "arrivals": [2.0, -1.0, 3.0]})
try:
    rp.ModelBank([counts]).fit(bad)
except ValueError as refused:
    print(refused)
```

```text
spec "counts": target column "arrivals" has the value -1 at row 1 (counting from 0), but loss="poisson" takes a count, which is never negative. Set the target to null on rows the model should predict without learning, or choose another loss.
```

## Key parameters

Control rate stability, step sizes, and feature scaling on `rp.spec.sgd(..., loss="poisson")` with these core parameters:

| parameter | default | effect |
|---|---|---|
| `loss` | `"squared"` | Set `"poisson"` to model non-negative counts under a log link (`pred = exp(zᵀβ)`). |
| `learning_rate` | `0.01` | Step size per standardized gradient coordinate; lower it if predicted rates oscillate on wide or high-count streams. |
| `schedule` | `"constant"` | Learning-rate schedule (`"constant"`, `"invscaling"`, `"optimal"`, `"adagrad"`, or `"adam"`). |
| `clip_gradient` | `1e3` | Clamps each gradient coordinate to `±clip_gradient`, guarding the exponential link against extreme count spikes. |
| `standardize` | `True` | Standardizes features internally before taking steps so features on different scales share one learning rate. |
| `half_life` / `lam` | required | Decay memory for standardization and regularization; set `half_life=float("inf")` for stationary counts. |

## Check the result

**Verify that mean predicted rates match mean observed counts and inspect log-rate slopes via `bank.coef()`.** Because `pred_<target>` is an out-of-sample rate prediction, its post-warm-up average should closely track the observed count mean.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` naming a negative count row | `loss="poisson"` refuses negative counts to protect the log link | replace negative sentinels with null in Polars before the bank, or choose another loss |
| predicted rates explode or oscillate wildly | `learning_rate` is too large for the stream's count scale or `clip_gradient` was disabled | keep `clip_gradient=1e3`, lower `learning_rate`, or switch to `"adagrad"` |
| slopes converge slowly on correlated features | first-order gradient steps zig-zag across collinear features | switch to exact Newton steps in `glm(family="poisson")` |
| `pred_<target>` differs from `bank.coef()` magnitude | predictions are on the count scale (`exp(zᵀβ)`), while `coef()` reports log-rate slopes `β` | exponentiate `coef` (`exp(β)`) to read multiplicative rate ratios per unit of feature |

For most count streams with tens to hundreds of features where fast, tuning-free convergence matters, switch to exact Newton steps in [Fit a generalized linear model](fit-a-generalized-linear-model.md); when latent log-rates follow a random walk, use `kalman(family="poisson")` in [Filter counts or probabilities with Kalman](filter-counts-or-probabilities-with-kalman.md).

## Next steps

Extend this workflow with related guides and references:

- [Fit a generalized linear model](fit-a-generalized-linear-model.md) — fit exact Fisher-scoring Poisson, Gamma, binomial, or Tweedie models without tuning a learning rate.
- [Choose a learning rate](choose-a-learning-rate.md) — tune `learning_rate` and `schedule` across `sgd` losses.
- [Filter counts or probabilities with Kalman](filter-counts-or-probabilities-with-kalman.md) — track drifting log-rates with a state-space Poisson filter.
- [`sgd` model reference](../models/regression.md#sgd--stochastic-gradient-descent) — exact Poisson link, gradient safeguard, and clipping equations.
