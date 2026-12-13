<!-- kind: how-to -->
# Check the scale of a model's predictions

Use this guide when fitting a linear or logistic model on a stream and you want to verify that its predictions are scaled accurately. You will turn on online calibration, read its slope or Spiegelhalter z-score, and rescale or refit a miscalibrated model.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) for a linear model that supports `emit_calibration` (such as `ewridge`, `rls`, or `kalman`). See [What each costs, and which models take it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it) for the full list. For predicted probabilities, use a logistic model (`ftrl`, `sgd(loss="logistic")`, or `glm(family="binomial")`), which takes `emit_spiegelhalter`.
- For a forward-looking [target](../GLOSSARY.md#the-model-bank-and-what-it-reads), pass `horizon_rows=` on a clocked spec or `embargo=` on an unclocked spec so calibration tests account for overlapping residuals ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)). On a clocked spec with `embargo` and no `horizon_rows`, the horizon is a span of the clock, `horizon_span`, which defaults to `embargo`, and the tests weigh their residuals by a Bartlett kernel in time over `2 × horizon_span`.

## Read the calibration

A model can rank rows accurately while producing predictions that are systematically too small or too large — for example, when heavy ridge regularization shrinks every coefficient. Online calibration regresses the target on the prediction as rows arrive, so a slope of 1 and an intercept of 0 indicate well-scaled predictions. See [Is it scaled right?](../DIAGNOSTICS.md#is-it-scaled-right) for exact field definitions and test thresholds.

1. **Enable `emit_calibration=True` in the spec.** Each row adds `calibration_slope_<t>`, `calibration_intercept_<t>`, and `calibration_wald_<t>` per target `<t>`, evaluated before the row is learned so every field stays [out-of-sample](../explanation/out-of-sample.md). On `quantile`, or `sgd` with `loss="quantile"`, calibration emits `calibration_coverage_<t>` (empirical share below the prediction, targeting quantile `q`) and `calibration_wald_<t>` instead of a slope. Steps 3 and 4 apply only to mean models. For quantile fits, compare coverage against `q` as described in [Is it scaled right?](../DIAGNOSTICS.md#is-it-scaled-right).
2. **Run the query and slice past the calibration start.** Calibration fields remain null until the fit reaches 95% of steady state (about 4.3 of the fit's half-lives).
3. **Check the median slope and how often `calibration_wald_<t>` exceeds 5.99.** A slope above 1 means predictions are too small. A slope below 1 means predictions are too large. Under a calibrated fit, the Wald statistic rarely crosses its 5% critical value of 5.99.
4. **Rescale predictions online using each row's own calibration:** `calibration_intercept_<t> + calibration_slope_<t> · pred_<t>`. Because both calibration terms come from strictly prior rows, the rescaled prediction remains out-of-sample and ready to serve.

At a half-life of 2,000 rows (`half_life=2_000.0`), 4.3 half-lives puts the first non-null calibration row at 8,647 (governed by the fit's half-life, not `calibration_half_life`). The script below slices from row 9,000 so all three fits are evaluated over identical rows: one over-regularized (`ridge=1.0`), one overfit (`half_life=30.0` for 21 coefficients), and one well-configured (`steady`):

<details>
<summary>Generate synthetic input data (<code>wide.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 20,000 rows with 20 features where only x0 (1.0) and x1 (0.5) drive y.
rng = np.random.default_rng(1)
n, k = 20_000, 20
x = rng.standard_normal((n, k))
y = 1.0 * x[:, 0] + 0.5 * x[:, 1] + rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]
pl.DataFrame({"t": np.arange(n, dtype=float), "y": y} | {f: x[:, j] for j, f in enumerate(features)}).write_parquet("wide.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

wide = pl.scan_parquet("wide.parquet")

# 1. Fit three ridge specs with calibration: over-shrunk, overfit, and well-scaled.
common = dict(targets=["y"], features=features, clock="t", gap_cap=5.0, emit_calibration=True)
specs = [
    rp.spec.ewridge("shrunk", half_life=2_000.0, ridge=1.0, **common),  # ridge matches feature variance
    rp.spec.ewridge("overfit", half_life=30.0, **common),  # 21 coefficients on ~87 effective rows
    rp.spec.ewridge("steady", half_life=2_000.0, **common),
]
# 2. Stream through the bank and slice from row 9,000 where all calibrations are active.
out = wide.rheon.fit_predict(specs).slice(9_000).collect()

# 3 and 4. Compare calibration slope, Wald flag rate, and MSE before vs. after rescaling.
print(f"{'spec':8} {'slope':>6} {'wald > 5.99':>12} {'mse':>6} {'mse rescaled':>13}")
for spec in specs:
    rows = out.select("y", pl.col(spec["name"]).struct.unnest())
    # Apply each row's prior calibration slope and intercept out-of-sample.
    rescaled = pl.col("calibration_intercept_y") + pl.col("calibration_slope_y") * pl.col("pred_y")
    slope, flagged, mse, mse_rescaled = rows.select(
        slope=pl.col("calibration_slope_y").median(),
        flagged=(pl.col("calibration_wald_y") > 5.99).mean(),
        mse=(pl.col("y") - pl.col("pred_y")).pow(2).mean(),
        mse_rescaled=(pl.col("y") - rescaled).pow(2).mean(),
    ).row(0)
    print(f"{spec['name']:8} {slope:>6.2f} {flagged:>12.0%} {mse:>6.3f} {mse_rescaled:>13.3f}")
```

```text
spec      slope  wald > 5.99    mse  mse rescaled
shrunk     2.00         100%  1.326         1.020
overfit    0.82          99%  1.277         1.239
steady     1.00           0%  1.017         1.017
```

`shrunk` produces a median slope of `2.00` because `ridge=1.0` halves every coefficient. Its Wald test flags 100% of rows, and online rescaling drops its MSE from `1.326` to `1.020`, matching `steady`. `overfit` reads a slope of `0.82` (flagged on 99% of rows), meaning its predictions are roughly 22% too large. Estimating 21 coefficients on ~87 rows' worth of weight injects estimation noise into every prediction. Rescaling helps only slightly (`1.277` to `1.239`) because no scalar multiplier can remove row-varying estimation noise. `steady` holds a slope of `1.00`, triggers zero flags, and keeps its `1.017` MSE unchanged under rescaling.

## Read a probability's calibration

Predicted probabilities from a logistic model are calibrated when rows predicted at probability `p` realize `1` on a share `p` of rows. Slow learning leaves probabilities clustered near `0.5`, whereas an overly aggressive step pushes them toward `0` and `1`. Spiegelhalter's z-test standardizes the sum of `(y − p)(1 − 2p)`, reading near `0` when calibrated, positive when probabilities are overconfident, and negative when they are underconfident ([Is it scaled right?](../DIAGNOSTICS.md#is-it-scaled-right)).

1. **Enable `emit_spiegelhalter=True` on the logistic spec.** Each row gains `spiegelhalter_<t>`, evaluated before learning at `calibration_half_life`.
2. **Run the query and slice past the diagnostic start,** just as for `emit_calibration`.
3. **Inspect the median z-score and how often `|z|` exceeds `1.96`** (the 5% two-sided threshold).

This script fits `ftrl` to a binary target at three `alpha` values (`0.01`, `0.5`, and `5.0`) and compares median Spiegelhalter z-score, flag rate, and log loss:

```python
# Generate 20,000 binary outcomes with P(y = 1) = sigmoid(1.5 x0 - x1).
rng = np.random.default_rng(2)
n = 20_000
x0, x1 = rng.standard_normal((2, n))
p = 1 / (1 + np.exp(-(1.5 * x0 - x1)))
pl.DataFrame({"x0": x0, "x1": x1, "y": (rng.random(n) < p).astype(float)}).write_parquet("coin.parquet")

# 1 and 2. Fit three logistic FTRL models (timid, steady, jumpy) with Spiegelhalter's test.
common = dict(targets=["y"], features=["x0", "x1"], half_life=2_000.0, emit_spiegelhalter=True)
specs = [
    rp.spec.ftrl("timid", alpha=0.01, **common),
    rp.spec.ftrl("steady", alpha=0.5, **common),
    rp.spec.ftrl("jumpy", alpha=5.0, **common),
]
out = pl.scan_parquet("coin.parquet").rheon.fit_predict(specs).slice(10_000).collect()

# 3. Compare median z-score, 5% flag rate, and log loss over the second half.
print(f"{'spec':7} {'z':>6} {'|z| > 1.96':>11} {'log loss':>9}")
for spec in specs:
    rows = out.select("y", pl.col(spec["name"]).struct.unnest())
    z, flagged, log_loss = rows.select(
        z=pl.col("spiegelhalter_y").median(),
        flagged=(pl.col("spiegelhalter_y").abs() > 1.96).mean(),
        log_loss=-(pl.col("y") * pl.col("pred_y").log() + (1 - pl.col("y")) * (1 - pl.col("pred_y")).log()).mean(),
    ).row(0)
    print(f"{spec['name']:7} {z:>+6.1f} {flagged:>11.0%} {log_loss:>9.3f}")
```

```text
spec         z  |z| > 1.96  log loss
timid    -12.4        100%     0.501
steady    +1.0          2%     0.494
jumpy    +11.2        100%     0.529
```

`timid` (`alpha=0.01`) reads `z = −12.4` because its coefficients stay too small, leaving probabilities clustered near `0.5`. `jumpy` (`alpha=5.0`) reads `z = +11.2` because large steps push probabilities toward `0` and `1`. Both flag 100% of rows and suffer worse log loss than `steady` (`z = +1.0`, 2% flagged, log loss `0.494`).

## Fix a fit that is the wrong size

Pick the remedy that matches what calibration reports over several half-lives:

| what you see | what it means | what to do |
|---|---|---|
| slope above 1 | predictions are too small because regularization shrinks coefficients or step sizes are too conservative | rescale online as in step 4, lower `ridge`, or increase step size (`sgd`'s `learning_rate` or `ftrl`'s `alpha`) |
| slope below 1 | predictions are too large because too many coefficients are fitted on too short a memory | lengthen `half_life` or drop weak features; rescaling recovers little |
| probability z-score well above 0 | probabilities are overconfident because each row moves coefficients too far | lower the learning rate (`ftrl`'s `alpha` or `sgd`'s `learning_rate`) |
| probability z-score well below 0 | probabilities are underconfident because coefficients lag behind the true relationship | increase the learning rate |
| slope near 1, yet high MSE | predictions are properly scaled, but key features or nonlinearities are missing | run residual diagnostic tests ([Find what a model misses](find-what-the-model-misses.md)) |

## Key parameters

Control online calibration tracking, probability z-tests, and forward-horizon overlap corrections with these spec parameters:

| parameter | default | effect |
|---|---|---|
| `emit_calibration` | `False` | Emit `calibration_slope_<t>`, `calibration_intercept_<t>`, and `calibration_wald_<t>` (or `calibration_coverage_<t>` on quantile specs) before each row is learned. |
| `emit_spiegelhalter` | `False` | Emit Spiegelhalter's probability calibration z-score `spiegelhalter_<t>` on logistic specs (`ftrl`, logistic `sgd`, binomial `glm`). |
| `calibration_half_life` | `4 × half_life` | Decay memory for calibration and Spiegelhalter statistics; pass `float("inf")` to accumulate across the full stream. |
| `horizon_rows` | `None` | Overlap horizon in rows on clocked specs so calibration tests adjust variance for overlapping forward targets. |
| `embargo` | `None` | Delay before learning in clock units or rows; on clocked specs without `horizon_rows` it is the default `horizon_span`, the diagnostics' horizon on the clock. |

## Check that it worked

After refitting, repeat steps 1 through 3. A well-scaled fit keeps its slope near 1 and crosses `5.99` on few rows (0% to 0.3% of rows at the default calibration memory). If you rescaled predictions online, compare rescaled MSE against raw MSE over identical rows. Rescaling an already calibrated fit leaves MSE unchanged (`1.017` vs. `1.017` for `steady`). By default, `calibration_half_life` equals four times the model's half-life ([One memory per diagnostic: run once or windowed](../DIAGNOSTICS.md#one-memory-per-diagnostic-run-once-or-windowed)). If the slope stays far from 1 across several calibration half-lives, revisit [Fix a fit that is the wrong size](#fix-a-fit-that-is-the-wrong-size).

When a score needs nonlinear monotone recalibration rather than a linear rescaling, add a second-stage `isotonic` model ([Calibrate a score with isotonic regression](calibrate-a-score-with-isotonic-regression.md)); when predictions are scaled accurately yet residuals stay structured, switch to [Find what a model misses](find-what-the-model-misses.md).

## Next steps

Extend this workflow with related guides and references:

- [Calibrate a score with isotonic regression](calibrate-a-score-with-isotonic-regression.md) — map uncalibrated scores to monotone probabilities in a second stage.
- [Find what a model misses](find-what-the-model-misses.md) — diagnose omitted lags, curvature, and heteroskedasticity once scale looks healthy.
- [Put an interval on a prediction](put-an-interval-on-a-prediction.md) — pair calibrated predictions with adaptive conformal intervals.
- [Is it scaled right?](../DIAGNOSTICS.md#is-it-scaled-right) — exact calibration formulas, quantile coverage tests, and Spiegelhalter thresholds.
