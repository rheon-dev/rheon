<!-- kind: how-to -->
# Measure heavy tails

Measure tail heaviness in model residuals or raw series and calibrate `drift_threshold` so false-alarm rates stay under control. Audit residual kurtosis on a stable stretch, pick tail-aware drift and volatility monitors, and track higher moments with `ewm_moments`.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A linear [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) such as `ewridge` that supports `emit_tails`, `emit_sigma`, and `emit_drift` ([Which models take each diagnostic](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).
- A known-stable stretch long enough to average noisy kurtosis readings (the example uses 19,000 rows).

## Set a threshold from the tails

Thresholds calibrated for Gaussian residuals trigger excess false alarms on heavy-tailed streams because extreme draws occur naturally without any structural break. Measure tail kurtosis first, then select `drift_threshold` from the empirical table in [Are its tails heavy?](../DIAGNOSTICS.md#are-its-tails-heavy).

1. **Enable `emit_tails=True` and `emit_sigma=True` on the spec.** Each row adds `skew_<t>`, `kurtosis_<t>` (excess kurtosis: `0` for Gaussian), `jarque_bera_<t>`, and `sigma_<t>` per target `<t>`.
2. **Fit the stable stretch and compute the mean of `kurtosis_<t>` after diagnostics start.** Diagnostics begin roughly 4.3 half-lives in (row 1,000 at a half-life of 200 rows). Because per-row kurtosis fluctuates wildly under heavy tails, always average over a long stable window rather than inspecting a single row.
3. **Look up `drift_threshold` from mean kurtosis in [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy).** By default, Page-Hinkley caps standardized residual increments at `cap=4.0` with `drift_threshold=8.0` (which stays quiet even on Student's t(3)). When increasing `drift_threshold` or disabling `cap`, use `20` below kurtosis `4`, `30` below `10`, `50` below `30`, and `80` at `30` or above. Those values apply without a clock column (one unit per row). With a clock column, `drift_threshold` is required in `sigma × clock units`, so multiply the table value by the typical clock step between rows.
4. **Record median `sigma_<t>` over the stable stretch as a volatility baseline.** Crossing `2×` that baseline detects volatility jumps reliably even under heavy tails.
5. **Re-run with `emit_drift=True` at the chosen `drift_threshold`** and compare false-alarm counts and detection speed across detectors.

This script generates 200,000 stable rows with Student's t(3) noise followed by 20,000 rows where noise triples, calibrates `drift_threshold` on the first 20,000 rows, and compares all monitors:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 200,000 stable t(3) rows followed by 20,000 rows with 3x noise spread.
rng = np.random.default_rng(6)
n, at = 220_000, 200_000
x0, x1 = rng.standard_normal((2, n))
noise = rng.standard_t(3, n) * np.where(np.arange(n) >= at, 3.0, 1.0)
pl.DataFrame({"x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + noise}).write_parquet("tails.parquet")
tails_stream = pl.scan_parquet("tails.parquet").with_row_index("row")

# 1 and 2. Measure mean excess kurtosis on a known-stable stretch (rows 1,000-19,999).
stable = rp.spec.ewridge(
    "m", targets=["y"], features=["x0", "x1"], half_life=200.0, emit_tails=True, emit_sigma=True,
)
tails = tails_stream.head(20_000).rheon.fit_predict([stable]).rheon.unnest([stable]).collect()
kurtosis = tails.filter(pl.col("row") >= 1_000)["kurtosis_y"].mean()
print(f"excess kurtosis of the residuals: {kurtosis:.1f}")

# 3 and 4. Map mean kurtosis to drift_threshold and record baseline median sigma.
threshold = 20.0 if kurtosis < 4 else 30.0 if kurtosis < 10 else 50.0 if kurtosis < 30 else 80.0
level = tails.filter(pl.col("row") >= 1_000)["sigma_y"].median()
print(f"drift_threshold {threshold:.0f}; sigma over the stretch {level:.2f}")


# 5. Helper to count pre-break false alarms and latency to first post-break detection.
def report(name, out, flag):
    false = out.filter(pl.col("row") < at).select(flag.sum()).item()
    found = out.filter((pl.col("row") >= at) & flag)["row"].min()
    print(f"{name:18} {false:>6} flags before the break, first after it {'never' if found is None else f'{found - at} rows in'}")


# Compare default drift_threshold=20 against kurtosis-adjusted threshold, cusum_sq, and 2x sigma.
for value in [20.0, threshold]:
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x0", "x1"], half_life=200.0,
        emit_drift=True, drift_threshold=value, emit_breaks=True, emit_sigma=True,
    )
    out = tails_stream.rheon.fit_predict([spec]).rheon.unnest([spec]).collect()
    report(f"drift at {value:.0f}", out, pl.col("drift_y"))
# Evaluate cusum_sq and the 2x sigma threshold on the same output frame.
report("|cusum_sq| > 3", out, pl.col("cusum_sq_y").abs() > 3)
report("sigma past 2x", out, pl.col("sigma_y") > 2.0 * level)
```

```text
excess kurtosis of the residuals: 16.6
drift_threshold 50; sigma over the stretch 1.63
drift at 20             0 flags before the break, first after it never
drift at 50             0 flags before the break, first after it never
|cusum_sq| > 3       1956 flags before the break, first after it 4717 rows in
sigma past 2x        1270 flags before the break, first after it 126 rows in
```

Mean excess kurtosis reads `16.6`, selecting `drift_threshold=50`. Page-Hinkley's default increment cap (`cap=4.0`) suppresses single-row outlier spikes so both `drift_threshold=20` and `50` stay at 0 false alarms across all 200,000 stable Student's t(3) rows. Neither `drift` setting detects the variance jump because `drift` normalizes residuals by `sigma`, which scales up with the noise. `|cusum_sq| > 3` flags `1,956` stable rows (`1.0%`, against `0.27%` on Gaussian noise) and reacts slowly to the jump under Student's t(3) (`4,717` rows in). Its chi-square degrees of freedom read the residuals' kurtosis at four times the diagnostics' memory, shrunk toward a Gaussian's by that estimate's own sampling noise. Student's t(3) has an infinite fourth moment, so that estimate keeps jumping, and the flag rate stays above the Gaussian one. Using a Gaussian's variance of `2` for `z²` instead of rheon's empirical variance would flag `31%` of stable rows on this noise ([Are its tails heavy?](../DIAGNOSTICS.md#are-its-tails-heavy)). Watching `sigma` cross `2×` baseline catches the jump in `126` rows at a `0.6%` pre-break flag rate.

## Choose the detector for heavy tails

Select your monitors based on mean excess kurtosis across the stable stretch:

| stable mean `kurtosis` | monitor for level shifts | monitor for spread shifts |
|---|---|---|
| below 4 | `drift` at default `cap=4.0`, `drift_threshold=8.0` (or `20` uncapped without a clock) | `\|cusum_sq\| > 3` |
| 4 or above | `drift` at default `cap=4.0`, or increase `drift_threshold` per [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy) | `sigma` against its stable baseline (`cusum_sq` holds false alarms near `1%` vs. `0.28%` on Gaussian noise — avoiding the `31%` rate of Gaussian scaling — but reacts slowly) |

If extreme residuals also pull regression slopes off course, switch from least squares to `huber` or `quantile` to cap each row's pull.

## Measure a series' own tails

To quantify tail risk directly on a raw series (such as returns), fit a parametric distribution with `dist_fit` or maintain a nonparametric `tdigest` sketch. For deeper details and diagnostics, see [Fit a distribution to a target](fit-a-distribution-to-a-target.md) and [Track a column's quantiles](track-a-columns-quantiles.md).

1. **Choose `dist_fit` or `tdigest`.** `dist_fit` estimates weighted maximum likelihood for `family="t"` (reporting tail degrees of freedom `df_<t>`), `"skewt"`, `"ged"`, `"johnsonsu"`, or `"nig"`. `tdigest` assumes no parametric form and bounds memory via `compression`.
2. **Request tail levels.** Pass `quantiles=[0.01]` for `q0.01_<t>` and `es_levels=[0.01]` on `dist_fit` for expected shortfall `es0.01_<t>`. `tdigest` emits both quantile and expected shortfall for every level in `quantiles`.
3. **Set `half_life`** for an adapting estimate, or `float("inf")` for equal weights.

This quick comparison runs both on 50,000 Student's t(3) draws:

```python
# Generate 50,000 Student's t(3) draws (true 1% quantile -4.54, expected shortfall -7.00).
rng = np.random.default_rng(8)
pl.DataFrame({"r": rng.standard_t(3, 50_000)}).write_parquet("returns.parquet")

# 1. Fit an equal-weighted Student's t model alongside a nonparametric t-digest.
fit = rp.spec.dist_fit("fit", targets=["r"], family="t", quantiles=[0.01], es_levels=[0.01],
                       half_life=float("inf"))
sketch = rp.spec.tdigest("sketch", targets=["r"], quantiles=[0.01])
out = pl.scan_parquet("returns.parquet").rheon.fit_predict([fit, sketch]).collect()

# 2. Print both models' final out-of-sample tail estimates.
f = out["fit"].struct.unnest().row(-1, named=True)
s = out["sketch"].struct.unnest().row(-1, named=True)
print(f"t fit: df {f['df_r']:.2f}, 1% quantile {f['q0.01_r']:.2f}, mean below it {f['es0.01_r']:.2f}")
print(f"t-digest: 1% quantile {s['q0.01_r']:.2f}, mean below it {s['es0.01_r']:.2f}")
```

```text
t fit: df 2.92, 1% quantile -4.61, mean below it -7.20
t-digest: 1% quantile -4.69, mean below it -7.41
```

`dist_fit` recovers `df = 2.92` (truth `3`), and both models land within `0.15` of the true `−4.54` 1% quantile. `dist_fit` estimates expected shortfall (`−7.20`) closer to `−7.00` than `tdigest` (`−7.41`), which relies strictly on the ~500 tail observations. When the true family is unknown, check `pit_<t>` and `log_score_<t>` on `dist_fit` or fall back to `tdigest`.

## Forecast a return's variance, its jumps and its correlation

Heavy tails in financial returns often stem from time-varying volatility and discrete jumps rather than static i.i.d. tails. Three dedicated models cover these dynamics in full: [Forecast a return's variance](forecast-a-returns-variance.md) (`garch`), [Measure realized variance and jumps](measure-realized-variance-and-jumps.md) (`realized`), and [Forecast the correlation between returns](forecast-the-correlation-between-returns.md) (`dcc`).

| question | model | key output fields |
|---|---|---|
| next-step and multi-step variance | `garch` | `var_<t>`, plus `var_h<h>_<t>` and `var_sum_h<h>_<t>` via `forecast_rows=[h]` |
| realized variance and jump tests | `realized` | `rv_<t>`, jump-robust bipower variation `bv_<t>`, and Lee-Mykland jump flag `lm_jump_<t>` |
| conditional correlation between returns | `dcc` | `corr_<a>_<b>` on GARCH-standardized returns |

1. **Pass the return columns in `targets`.** `garch` and `dcc` buffer initial rows for likelihood warm-up, leaving opening predictions null.
2. **Give `realized` a window** (`window_rows` or `window_size`) with `half_life=float("inf")`.
3. **Pass fixed `alpha` and `beta` to `dcc`, or omit them to estimate online** (withheld as `not_identified` until data distinguishes time-varying correlation from constant correlation).

This quick single-pass example runs all three models together on a correlated GARCH(1,1) pair with a planted jump of `20` at row 15,000:

<details>
<summary>Generate synthetic input data (<code>pair.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate two GARCH(1,1) return series (0.05, 0.08, 0.9; shock corr 0.5) plus a jump at row 15,000.
rng = np.random.default_rng(3)
n = 20_000
# Draw bivariate Gaussian shocks with correlation 0.5.
z = rng.standard_normal((n, 2)) @ np.linalg.cholesky([[1.0, 0.5], [0.5, 1.0]]).T
# Step both GARCH variance recursions forward.
s, r, var = np.full(2, 2.5), np.zeros((n, 2)), np.zeros(n)
for i in range(n):
    var[i] = s[0]                                       # true conditional variance for r1
    r[i] = np.sqrt(s) * z[i]
    s = 0.05 + 0.08 * r[i] ** 2 + 0.9 * s
# Inject a +20 jump in r1 at row 15,000 and write to Parquet.
r[15_000, 0] += 20.0
pl.DataFrame({"r1": r[:, 0], "r2": r[:, 1], "true_var": var}).write_parquet("pair.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit GARCH variance forecasts, 100-row realized jump detection, and DCC correlation in one pass.
specs = [
    rp.spec.garch("garch", targets=["r1"], forecast_rows=[5]),                    # 1-step and 5-step forecasts
    rp.spec.realized("realized", targets=["r1"], window_rows=100, half_life=float("inf")),
    rp.spec.dcc("dcc", targets=["r1", "r2"], alpha=0.02, beta=0.95, half_life=float("inf")),   # fixed DCC parameters
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(specs).collect().with_row_index("row")
# Check variance accuracy, jump detection, and late-stream correlation against truth.
g = out.select("row", "true_var", pl.col("garch").struct.unnest()).filter(pl.col("row").is_between(5_000, 14_000))
print(f"garch: mean |var - true variance| / true variance {((g['var_r1'] - g['true_var']).abs() / g['true_var']).mean():.3f}")
jumps = out.filter(pl.col("realized").struct.field("lm_jump_r1"))["row"]
print(f"realized: {jumps.len()} rows flagged as a jump, row 15,000 among them: {15_000 in jumps}")
corr = out["dcc"].struct.field("corr_r1_r2")
print(f"dcc: correlation over the last 5,000 rows {corr[-5_000:].mean():.2f}; null on {corr.null_count()} rows")
```

```text
garch: mean |var - true variance| / true variance 0.012
realized: 6 rows flagged as a jump, row 15,000 among them: True
dcc: correlation over the last 5,000 rows 0.49; null on 2112 rows
```

`garch` tracks true conditional variance within `1.2%`, `realized` catches row 15,000 with five chance flags across the other 19,999 rows (controlled by `lm_alpha`), and `dcc` recovers `0.49` correlation after marginal and DCC warm-up.

## Track a column's skew and kurtosis

Use `ewm_moments` when you want arbitrary streaming higher-order or lagged moments on any column without fitting a regression. Each entry in `terms` maps an output field name to a `{column: power}` dictionary. Under `kind="standardized"`, `{"wait": 3}` computes skewness and `{"wait": 4}` computes raw kurtosis (`3` for a normal rather than excess). A leg written `"x@k"` references column `x` `k` rows back (`{"x": 1, "x@1": 1}` yields lag-1 autocorrelation).

1. **Define each moment in `terms` and set `kind="standardized"`** for skewness, kurtosis, or autocorrelation (the default `"central"` emits unscaled central moments).
2. **Choose memory via `half_life`, `window_rows`, or `window_size`,** then read each named out-of-sample moment on every row.

This script tracks skewness and kurtosis on 50,000 gamma(2, 1) waiting times (true skew `1.41`, kurtosis `6`):

```python
# Generate 50,000 gamma(shape=2, scale=1) waiting times (true skew 1.41, kurtosis 6).
rng = np.random.default_rng(15)
pl.DataFrame({"wait": rng.gamma(2.0, 1.0, 50_000)}).write_parquet("waits.parquet")

# Track equal-weighted standardized third (skew) and fourth (kurtosis) moments.
shape = rp.spec.ewm_moments(
    "shape", terms={"skew": {"wait": 3}, "kurtosis": {"wait": 4}},   # {output_name: {column: power}}
    kind="standardized", half_life=float("inf"),
)
last = pl.scan_parquet("waits.parquet").rheon.fit_predict([shape]).collect()["shape"].struct.unnest().row(-1, named=True)
print(f"skew {last['skew']:.2f}, kurtosis {last['kurtosis']:.2f}")
```

```text
skew 1.39, kurtosis 5.81
```

Both estimates land within `0.2` of the theoretical gamma moments.

## Key parameters

Enable residual tail diagnostics, calibrate drift alarms, and configure dedicated tail specs with these parameters:

| parameter | default | effect |
|---|---|---|
| `emit_tails` (spec) | `False` | Adds `skew_<t>`, excess `kurtosis_<t>` (`0` for Gaussian), and `jarque_bera_<t>` on out-of-sample residuals. |
| `emit_sigma` (spec) | `False` | Adds exponentially weighted residual spread `sigma_<t>` for monitoring volatility jumps under heavy tails. |
| `emit_drift` / `drift_threshold` (spec) | `False` / `8.0` (unclocked, with `cap=4.0`) | Enables Page-Hinkley level-shift flags (`drift_<t>`); increase `drift_threshold` or adjust `cap` in `drift_options` for heavy tails (required in `sigma × clock units` with a clock). |
| `emit_breaks` (spec) | `False` | Adds `cusum_sq_<t>` for spread shifts (use `sigma_<t>` against baseline once mean kurtosis reaches `4` or higher). |
| `family` / `quantiles` / `es_levels` (`dist_fit`) | `"normal"` / `None` / `None` | Parametric distribution (`"t"`, `"skewt"`, `"ged"`, `"johnsonsu"`, `"nig"`, `"lognormal"`, `"gamma"`, `"weibull"`) emitting tail quantiles and expected shortfall. |
| `terms` / `kind` (`ewm_moments`) | required / `"central"` | Tracks arbitrary higher-order or lagged moments on any column; set `kind="standardized"` for skewness and raw kurtosis. |

## Check that it worked

Re-count flags over a known-stable stretch as in step 5. With default `cap=4.0`, both `drift_threshold=20` and `drift_threshold=50` produced zero false alarms across all `200,000` stable Student's t(3) rows (see [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy) for uncapped calibration baselines).

| what you see | what it means | what to do |
|---|---|---|
| `drift` still flags on stable rows | `drift_threshold` is still too low for your tail heaviness | re-estimate mean kurtosis over a longer stable stretch and increase `drift_threshold` from [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy) |
| `kurtosis_<t>` jumps wildly row to row | windowed kurtosis is noisy under heavy tails and never stabilizes when the fourth moment is infinite | average `kurtosis_<t>` across a long stretch rather than reading one row |
| `jarque_bera_<t>` past `5.99` on most rows | residuals are non-Gaussian | treat tails as heavy and calibrate thresholds using this workflow |
| no break flag fires on a planted variance jump | `drift` divides by `sigma`, which rises alongside the noise | monitor `sigma` directly against its stable baseline |

When extreme rows pull regression slopes off course, switch from `ewridge` to `huber` or `quantile` ([Weight rows by a robust scale](weight-rows-by-a-robust-scale.md)). For unbiased higher moments, co-moments, and standard errors, see [Track exponentially weighted moments](track-exponentially-weighted-moments.md).

## Next steps

Extend this workflow with these related guides and references:

- [Track exponentially weighted moments](track-exponentially-weighted-moments.md) — compute unbiased higher-order, cross-column, and lagged moments with `ewm_moments`.
- [Fit a distribution to a target](fit-a-distribution-to-a-target.md) — estimate parametric tails, expected shortfall, and `pit_<t>` with `dist_fit`.
- [Detect a break](detect-a-break.md) — combine `emit_drift`, `emit_breaks`, and `bocpd` for structural shift detection.
- [Are its tails heavy?](../DIAGNOSTICS.md#are-its-tails-heavy) — full `drift_threshold` calibration tables across Student-t noise degrees of freedom.
