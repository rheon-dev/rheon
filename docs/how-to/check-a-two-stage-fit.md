<!-- kind: how-to -->
# Check a two-stage fit

Verify a second-stage coefficient — such as mean-reversion speed to fair value — fitted on a first stage's out-of-sample residual. Attach calibration and overlap-robust HAC diagnostics, run two single-stage comparison specs beside the two-stage fit, and check estimates against planted truth.

## Prerequisites

Because the example generates its own data, you need only:

- rheon installed with Polars, plus NumPy to simulate the quote stream.
- For your own pipeline, a two-stage setup: a first-stage [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) whose residual `resid_<target>` enters a second stage as a feature, as built in [Fit on factor residuals](fit-on-factor-residuals.md).
- The second stage's target horizon in rows whenever its target looks ahead.

See [Checking a fit stage by stage](../explanation/how-diagnostics-work.md#checking-a-fit-stage-by-stage) for why each stage needs these checks: first-stage estimation error attenuates second-stage slopes, and forward-looking targets induce serial correlation across overlapping residuals.

## Check each stage with the diagnostics it asks for

Follow these steps whenever a second-stage coefficient is your final output and you need to confirm both its magnitude and its statistical significance.

1. **Turn on `emit_calibration=True` in the second stage.** `calibration_slope_<target>` checks whether predictions — and thus the underlying coefficient — are scaled accurately (a slope near 1 requires no rescaling). Under `half_life=float("inf")`, calibration runs once over the whole stream from [readiness](../GLOSSARY.md#warm-up-and-readiness) onward, including early warm-up predictions. Pass `calibration_half_life` (such as `"4h"`) to forget early rows.
2. **Turn on `emit_se_coef=True` and `emit_robust_se=True`, setting `horizon_rows` to the target window in rows.** `se_coef_hac` computes [overlap-robust HAC](check-standard-errors.md) standard errors across forward-looking targets by reading every lag below `horizon_rows` at full weight (`hac_kernel="truncated"`), floored by Newey-West over `2 × horizon_rows` lags. Setting `horizon_rows` switches `calibration_wald` to the same long-run variance, falling back to Newey-West where the truncated estimate is not positive definite. (On a clocked spec with `embargo` and no `horizon_rows`, every diagnostic reads `horizon_span`, which defaults to `embargo`.)
3. **Fit two comparison specs alongside the two-stage model:** `joint` regresses the target directly on the first-stage target plus its features in a single stage, and `both` includes `resid_<target>` together with the first-stage features. `joint` checks whether two stages change the slope, and `both` checks whether raw features add anything beyond the residual.
4. **Read the final row holding standard errors for each spec** and compare t-statistics computed with `se_coef_hac` against plain `se_coef`.
5. **Compare the estimated coefficient against planted ground truth.**

This script estimates price mean reversion to fair value. Stage 1 removes each series' trailing 10-minute exponentially weighted mean and regresses the mid-price distance `A` on reference distances `x1` through `x3`, producing out-of-sample fair-value residual `resid_A`. Stage 2 regresses the forward 150-second return `B` (30-second reverse EWMA minus current mid) on `resid_A`. Here, the mid equals an efficient random walk plus a transient `u` with a 30-second half-life unseen by the reference series. Over a 150-second window at a 30-second half-life, `u`'s expected reversion fraction is `0.490`, giving a planted slope of `−0.490` on `u`:

<details>
<summary>Generate synthetic input data (<code>quotes.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# Simulate 17 hours of 1-second quotes: mid = efficient random walk p + 30 s transient u.
# Reference series s1-s3 track p with independent noise and never observe u.
rng = np.random.default_rng(12)
n = 60_000
p = 100 + np.cumsum(rng.normal(0, 0.01, n))
# Generate transient u with a 30-second half-life.
phi = 0.5 ** (1 / 30)
u = np.zeros(n)
shocks = rng.normal(0, 0.05 * np.sqrt(1 - phi**2), n)
for i in range(1, n):
    u[i] = phi * u[i - 1] + shocks[i]
# Generate three noisy reference series tracking p on a 1-second timestamp grid.
s = np.array([1.0, 0.8, 1.2])[:, None] * p + np.cumsum(rng.normal(0, 0.002, (3, n)), axis=1)
ts = [datetime(2026, 1, 5) + timedelta(seconds=i) for i in range(n)]
pl.DataFrame({"ts": ts, "mid": p + u, "s1": s[0], "s2": s[1], "s3": s[2]}).write_parquet("quotes.parquet")
```

</details>

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Stage 1: demean each series with a bounded 10-minute EWMA, then regress A on x1..x3 for resid_A.
clock = dict(clock="ts", gap_cap="5m")
back = dict(half_life="10m", window_size="60m")
windows = pl.scan_parquet("quotes.parquet").rheon.with_windows(
    A=pl.col("mid") - rp.ops.ewm_mean("mid", **back),
    x1=pl.col("s1") - rp.ops.ewm_mean("s1", **back),
    x2=pl.col("s2") - rp.ops.ewm_mean("s2", **back),
    x3=pl.col("s3") - rp.ops.ewm_mean("s3", **back),
    **clock,
)
fair = rp.spec.ewridge("fair", targets=["A"], features=["x1", "x2", "x3"], half_life="2h", **clock)

# Stage 2: predict forward 150-second reversion B under a 150-second embargo with HAC diagnostics.
fwd = (rp.ops.ewm_mean("mid", half_life="30s", window_size="150s", reverse=True) - pl.col("mid")).alias("B")
settings = dict(
    targets=[fwd], half_life=float("inf"), embargo="150s", min_weight=1_000.0,
    emit_se_coef=True, emit_robust_se=True,                # 2. plain and HAC standard errors
    horizon_rows=150,  # target overlap in rows: lags below 150 at full weight
    emit_calibration=True,  # 1. check whether stage-2 predictions need rescaling
    **clock,
)
revert = rp.spec.ewridge("revert", features=["resid_A"], **settings)
joint = rp.spec.ewridge("joint", features=["A", "x1", "x2", "x3"], **settings)  # 3. single-stage benchmark
both = rp.spec.ewridge("both", features=["resid_A", "x1", "x2", "x3"], **settings)  # 3. residual plus raw references

# Execute both stages lazily in one streaming query.
out = (
    windows.rheon.fit_predict([fair])
    .rheon.unnest([fair])  # expose pred_A and resid_A for stage 2
    .rheon.fit_predict([revert, joint, both])
    .collect()
)

# 4. Print calibration slope, Wald statistic, and t-stats under se_coef vs. se_coef_hac.
for spec in [revert, joint, both]:
    name = spec["name"]
    last = out.select(pl.col(name).struct.unnest()).filter(pl.col("se_coef").is_not_null()).tail(1)
    coef, se, hac = (last[f].item().to_list() for f in ["coef", "se_coef", "se_coef_hac"])
    slope, wald = last.select("calibration_slope_B", "calibration_wald_B").row(0)
    print(f"{name}: calibration slope {slope:.2f}, wald {wald:.1f}")
    for term, b, s_, h in zip(spec["features"], coef[1:], se[1:], hac[1:]):
        print(f"  {term:8} coef {b:+.3f}, t {b / s_:+7.1f} by se_coef and {b / h:+6.1f} by se_coef_hac")

# 5. Compute exact planted reversion coefficient on the true transient u.
j = np.arange(1, 151)
w = 0.5 ** (j / 30)
print(f"planted coefficient on u itself: {(w * phi**j).sum() / w.sum() - 1:.3f}")
```

```text
revert: calibration slope 0.99, wald 1.0
  resid_A  coef -0.450, t  -107.8 by se_coef and  -15.3 by se_coef_hac
joint: calibration slope 0.80, wald 7.7
  A        coef -0.444, t  -105.2 by se_coef and  -15.0 by se_coef_hac
  x1       coef +0.124, t   +27.7 by se_coef and   +2.9 by se_coef_hac
  x2       coef -0.011, t    -2.0 by se_coef and   -0.2 by se_coef_hac
  x3       coef +0.258, t   +57.2 by se_coef and   +5.9 by se_coef_hac
both: calibration slope 0.84, wald 4.8
  resid_A  coef -0.446, t  -104.3 by se_coef and  -15.0 by se_coef_hac
  x1       coef +0.029, t    +6.7 by se_coef and   +0.7 by se_coef_hac
  x2       coef -0.083, t   -15.6 by se_coef and   -1.6 by se_coef_hac
  x3       coef +0.021, t    +5.1 by se_coef and   +0.5 by se_coef_hac
planted coefficient on u itself: -0.490
```

Each diagnostic answers a distinct question about the fit:

| check | measured result | interpretation |
|---|---|---|
| slope estimate | `revert` estimates `−0.450` on `resid_A` | close to the planted `−0.490` on `u`, attenuated slightly toward zero by first-stage estimation error in `resid_A` |
| calibration slope | `revert` reads `0.99` | predictions `−0.450 · resid_A` are scaled right and need no rescaling |
| calibration Wald | `revert` reads `1.0` | with `horizon_rows=150`, the long-run variance over the 150-row overlap keeps it from inflating the test |
| HAC t-statistic | `−107.8` via `se_coef` vs. `−15.3` via `se_coef_hac` | the effect is real either way, but plain `se_coef` inflates t by 7.0× because each target overlaps 149 neighbors |
| `joint` comparison | single stage on `A` and `x1`–`x3` yields `−0.444` on `A` and calibration slope `0.80` | `A` matches `resid_A` because `x1`–`x3` absorb fair value; estimating five coefficients degrades early hours, and run-once calibration retains those early rows (`0.99` from eight hours after first prediction onward) |
| `both` comparison | adding `x1`–`x3` beside `resid_A` yields plain t of `+6.7`, `−15.6`, `+5.1` vs. HAC t of `+0.7`, `−1.6`, `+0.5` | once `resid_A` is included, `x1`–`x3` add nothing significant under `se_coef_hac`; plain `se_coef` would falsely keep all three |

**Early-row calibration drift explains `joint`'s lower full-stream slope.** Regressing realized targets on stage-2 predictions across consecutive two-hour slices showed `joint`'s slope at `0.54`, `0.57`, and `0.75` during the first six hours, versus `0.65`, `0.92`, and `1.10` for `revert`. From hour six onward, the two stayed within `0.14` of each other. Across all predicted rows, `joint`'s slope reads `0.80`, climbing to `0.99` starting eight hours after its first prediction. Individual two-hour windows remain noisy (`revert` ranged from `0.65` to `1.41`), so evaluate calibration across many hours.

See [Checking a fit stage by stage](../explanation/how-diagnostics-work.md#checking-a-fit-stage-by-stage) for why residual features attenuate slopes and why run-once calibration retains early rows.

## Key parameters

Enable calibration, autocorrelation-robust standard errors, and leakage protection on the second stage with these core parameters:

| parameter | default | effect |
|---|---|---|
| `emit_calibration` | `False` | Emit `calibration_slope_<t>` and `calibration_wald_<t>` to verify whether stage-2 predictions need rescaling. |
| `calibration_half_life` | `None` (spec `half_life`) | Decay span for calibration statistics; set a finite duration (such as `"4h"`) under `half_life=float("inf")` to forget early warm-up rows. |
| `emit_se_coef` | `False` | Emit plain OLS/ridge coefficient standard errors (`se_coef`) assuming independent residuals. |
| `emit_robust_se` | `False` | Emit heteroskedasticity- and autocorrelation-consistent standard errors (`se_coef_hac` when `horizon_rows` or `robust_se_lags` is set). |
| `horizon_rows` | `None` | Target overlap horizon in rows; `se_coef_hac` and `calibration_wald` read every lag below it at full weight (`hac_kernel="truncated"`), floored by Newey-West at `2 × horizon_rows` lags. |
| `embargo` | `None` | Minimum clock delay before learning a row, preventing forward-looking targets from leaking into stage-2 fits. |

## Check that it worked

**Verify that the two-stage slope sits close to truth (here within `1.5` `se_coef_hac`), calibration reads near `1`, and every forward-looking t-statistic uses `se_coef_hac`.** Relying on plain `se_coef` in `both` would have kept three zero-effect features.

| what you see | what it means | what to do |
|---|---|---|
| calibration slope far from 1 under `half_life=float("inf")` | run-once calibration still weights early warm-up rows | set `calibration_half_life` (such as `"4h"`); if slope stays far from 1 after warm-up, rescale ([Check the scale of a model's predictions](check-the-scale.md)) |
| t-statistic via `se_coef` much larger than via `se_coef_hac` | forward-looking targets create overlapping residuals | rely on `se_coef_hac` with `horizon_rows` set to the target window in rows ([Check a coefficient's standard error](check-standard-errors.md)) |
| `se_coef` and `se_coef_hac` null on early rows | the model has not cleared readiness (`min_weight`), or a decaying fit has not reached 95% of steady state | filter for non-null `se_coef` rows and read the tail, as in step 4 |

When every feature is available at once and you want predictive accuracy rather than an isolated residual slope, skip the two-stage split and fit one single-stage `ewridge` spec (like `joint`) directly. See [Fit on factor residuals](fit-on-factor-residuals.md) for how two-stage pipelines wire together.

## Next steps

Extend this workflow with these related guides and explanations:

- [Fit on factor residuals](fit-on-factor-residuals.md) — build two-stage residual pipelines with `.rheon.unnest`.
- [Check a coefficient's standard error](check-standard-errors.md) — choose between plain `se_coef`, HC0/HC2, clustered, and Newey-West HAC standard errors.
- [Check the scale of a model's predictions](check-the-scale.md) — diagnose and rescale miscalibrated predictions using `calibration_slope_<t>`.
- [Checking a fit stage by stage](../explanation/how-diagnostics-work.md#checking-a-fit-stage-by-stage) — why first-stage estimation error attenuates slopes and why overlapping targets inflate plain t-statistics.
