<!-- kind: reference -->
# Is the model working?

This reference maps every diagnostic question about a fitted model to the switch, output fields, thresholds, and limitations that answer it. Each online diagnostic is a spec switch that appends fields to every output row; post-run evaluation lives in `rp.eval`.

Where [Data quality](DATA-QUALITY.md) checks whether your input stream is fit to learn from, this page checks whether the model actually learned well from it.

To see diagnostics in action, consider a 6,000-row stream where the true slope on `x1` flips from `0.5` to `−0.5` at row 3,000. This example fits an exponentially weighted ridge regression (`half_life=200`) with three diagnostic groups enabled — running accuracy (`emit_metrics`), calibration (`emit_calibration`), and structural breaks (`emit_breaks`):

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = 1.0 * x0 + b * x1 + noise, flipping b from 0.5 to -0.5 at row 3,000.
rng = np.random.default_rng(0)
n, at = 6_000, 3_000
x0, x1 = rng.standard_normal((2, n))
y = 1.0 * x0 + np.where(np.arange(n) < at, 0.5, -0.5) * x1 + rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": y}).write_parquet("flip.parquet")
lf = pl.scan_parquet("flip.parquet")

# Enable running accuracy, calibration, and break diagnostics on one ridge spec.
model = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=200.0,
    emit_metrics=True,  # running accuracy: ic_y, r2_y, hit_rate_y
    emit_calibration=True,  # prediction scaling: calibration_slope_y, _intercept_y, _wald_y
    emit_breaks=True,  # break tests: studentized_y, cusum_y, cusum_sq_y, break_wald_y
)
out = lf.rheon.fit_predict([model]).rheon.unnest([model]).collect()

# Compare each flag's trigger rate before and after the slope flip, plus its first trigger row.
before, after = pl.col("t").is_between(1_000, at - 1), pl.col("t") >= at
flags = {
    "calibration_wald > 5.99": pl.col("calibration_wald_y") > 5.99,
    "|cusum| > 3": pl.col("cusum_y").abs() > 3,
    "|cusum_sq| > 3": pl.col("cusum_sq_y").abs() > 3,
    "break_wald > 21.1": pl.col("break_wald_y") > 21.1,
}
print(f"{'flag':24} {'rows 1,000-2,999':>17} {'rows 3,000-5,999':>17} {'first row after':>16}")
for name, flag in flags.items():
    share_before = out.filter(before).select(flag.mean()).item()
    share_after = out.filter(after).select(flag.mean()).item()
    first = out.filter(after & flag)["t"].min()
    print(f"{name:24} {share_before:>17.1%} {share_after:>17.1%} {'-' if first is None else f'{first:.0f}':>16}")
# Print running R² right before the flip and as the fit relearns afterward.
r2 = out.filter(pl.col("t").is_in([2_999.0, 3_100.0, 3_300.0, 5_999.0]))["r2_y"]
print("r2_y at rows 2,999, 3,100, 3,300 and 5,999: " + ", ".join(f"{v:.2f}" for v in r2))
```

```text
flag                      rows 1,000-2,999  rows 3,000-5,999  first row after
calibration_wald > 5.99               0.0%              0.0%                -
|cusum| > 3                           0.0%              1.8%             3052
|cusum_sq| > 3                        0.0%              3.0%             3051
break_wald > 21.1                     0.0%             76.8%             3059
r2_y at rows 2,999, 3,100, 3,300 and 5,999: 0.51, 0.43, 0.44, 0.55
```

`break_wald` catches the slope flip 59 rows after row 3,000 and stays above threshold on 76.8% (nearly 77%) of subsequent rows. It computes the Wald distance between two internal regressions — one at the diagnostic's memory and one at four times that memory — so it reacts directly when any coefficient shifts.

By contrast, `cusum` and `cusum_sq` track residual mean and variance. After the flip, they exceed 3 on only 1.8% and 3.0% of rows (above their 0.27% baseline, yet far below `break_wald`'s 76.8%). Because `x1` has mean zero, flipping its slope leaves the mean residual at zero and keeps `cusum` largely blind. Residual variance spikes only briefly while the model adapts, so `cusum_sq` fires early and then subsides. `calibration_wald` stays quiet because exponential decay relearns the new slope within a few half-lives, and running `r2_y` dips from 0.51 to 0.43 before recovering to 0.55.

**Every recipe on this page and its linked how-tos is verified automatically.** Each script generates synthetic data with known ground truth, writes Parquet, and scans it lazily with `pl.scan_parquet`. `tests/test_diagnostics_page.py` checks this page's recipes and `tests/test_kind_pages.py` checks the linked how-tos against their shown outputs. Warnings written to stderr (such as `ReadinessWarning`) are omitted from output blocks, and blown-up outputs above one million are verified by magnitude alone because trailing digits depend on platform rounding.

Core terms used throughout this reference:

| term | meaning |
|---|---|
| spec | a model's definition — model kind, input columns, and clock policy — created via builders like `rheon.spec.ewridge(...)` ([all models](MODELS.md#the-models-at-a-glance)) |
| bank | `rp.ModelBank`: a collection of models (one per spec and group) fitted in parallel over the same stream |
| EW | exponentially weighted: each learned row's weight halves every half-life along the configured clock |
| slot | one target prediction at one grid point (for example, one ridge value in a list); per-slot diagnostics suffix their fields by target, as in `cusum_y` |
| out-of-sample | predicted strictly before the model learns the row, so `resid = y − pred` reflects unseen data |
| `half_life` | clock distance (or row count without a clock) over which a row's weight halves; `inf` disables decay |
| memory | a diagnostic's own half-life (`*_half_life`); `inf` accumulates once across the entire stream |
| Kish size | $`n_{\text{kish}} = (\sum w)^2 / \sum w^2`$: effective count of equal-weight rows represented by decayed weights ($`2.885 \times \text{half\_life}`$ rows in steady state) |
| `weight_sum` | accumulated decayed weight before learning the current row (equals a row count only without decay) |

Use this decision table to jump straight to the right diagnostic for your question:

| question | switch or call | output fields (per slot `<t>`) | section |
|---|---|---|---|
| is it scaled right? | `emit_calibration`, `emit_spiegelhalter` | `calibration_slope_<t>`, `calibration_intercept_<t>`, `calibration_wald_<t>`, `spiegelhalter_<t>` | [Is it scaled right?](#is-it-scaled-right) |
| has it broken? | `emit_breaks`, `emit_drift` | `studentized_<t>`, `cusum_<t>`, `cusum_sq_<t>`, `break_wald_<t>`, `drift_<t>` | [Has it broken?](#has-it-broken) |
| can its t be trusted? | `emit_se_coef`, `emit_robust_se` | `se_coef`, `se_coef_hc0`, `se_coef_hac`, alongside `coef` | [Can its t be trusted?](#can-its-t-be-trusted) |
| what is it missing? | `emit_specification`, `emit_arch_lm`, `emit_white`, `emit_autocorr` | `ljung_box_<t>`, `breusch_pagan_<t>`, `ramsey_reset_<t>`, `arch_lm_<t>`, `white_<t>`, `autocorr_<t>` | [What is it missing?](#what-is-it-missing) |
| are its tails heavy? | `emit_tails` | `skew_<t>`, `kurtosis_<t>`, `jarque_bera_<t>` | [Are its tails heavy?](#are-its-tails-heavy) |
| which row moved it? | `emit_influence`, `emit_cooks_distance`, `emit_dfbetas` | `influence_<t>`, `cooks_distance_<t>`, `dfbetas` | [Which row moved it?](#which-row-moved-it) |
| are its features healthy? | `emit_feature_health` | `spread_ratio_<feature>`, `mean_shift_<feature>` | [Are its features healthy?](#are-its-features-healthy) |
| has a feature's distribution shifted? | `feature_ks_window_rows`, `feature_ks_recent_rows` (or `feature_ks_window_size`, `feature_ks_recent_span`) | `ks_stat_<feature>`, `ks_p_<feature>` (and `ks_n_ref`, `ks_n_recent`) | [Are its features healthy?](#are-its-features-healthy) |
| is another model better? | `emit_metrics`, `metric_quantiles`, `emit_selected`, `emit_averaged`; `rp.eval` | `ic_<t>`, `r2_<t>`, `hit_rate_<t>`, `mae_<t>`, `pinball_<t>`, `pinball_q<τ>_<t>`, `log_loss_<t>`, `width_<t>`, `winkler_<t>`, `selected_<t>`, `pred_<t>__selected`, `pred_<t>__averaged` | [Is another model better?](#is-another-model-better) |
| is it ready? | `min_weight`, `min_settled_frac`, `max_error_inflation`, `emit_error_inflation`, `emit_target_weight` | `weight_sum`, `settled_frac`, `withheld_reason`, `error_inflation_<t>`, `weight_sum_<t>` | [Is it ready?](#is-it-ready) |
| how wide is its error? | `emit_sigma`, `emit_zscore`, `resid_quantiles`, `conformal`, `conformal_symmetric`, `emit_conformal_p` | `sigma_<t>`, `zscore_<t>`, `abs_resid_q<p>_<t>`, `lo_<t>`, `hi_<t>`, `coverage_<t>`, `lo_c<lvl>_<t>`, `hi_c<lvl>_<t>`, `coverage_c<lvl>_<t>`, `conformal_p_<t>` | [How wide is its error?](#how-wide-is-its-error) |

For end-to-end diagnostic workflows, see [Check a two-stage fit](how-to/check-a-two-stage-fit.md) and [Test a detector on known truth](how-to/test-a-detector-on-known-truth.md).

## How the diagnostics work

Every online diagnostic runs inside the bank's single forward pass using strictly out-of-sample residuals and its own bounded state. For the conceptual design — why diagnostics keep separate memories, when they begin folding rows, and how to interpret per-row test streams — see [How the diagnostics work](explanation/how-diagnostics-work.md).

### Out-of-sample, by construction

**Every residual fed to a diagnostic comes from a prediction made before the model learns that row.** The bank predicts row `t`, records the residual, and only then learns row `t`. Every diagnostic therefore evaluates real production predictions in arrival order without holding out data or refitting, matching Dawid's (1984) sequential evaluation framework.

**Without decay (`inf`), standardized out-of-sample residuals are exact Brown, Durbin, and Evans (1975) recursive residuals, so classical tests apply with zero refitting.** For least squares fitted on rows before $t$ with coefficients $b_{t-1}$ and Gram $X^\top X$:

```math
v_t = \frac{y_t - x_t^\top b_{t-1}}{\sqrt{1 + x_t^\top (X^\top X)^{-1} x_t}}
```

Under a constant linear model with independent Gaussian noise of variance $\sigma^2$, the recursive residuals $v_t$ are independent $\mathcal{N}(0, \sigma^2)$ — unlike in-sample residuals, which are correlated and shrunk toward zero. The denominator is the model's `error_inflation`, so `resid / error_inflation` equals $v_t$ on `ewridge`, `rls`, and `kalman` (and defaults to 1 on models that do not track leverage). CUSUM, CUSUM of squares and Jarque-Bera consume $v_t$. Ljung-Box, Breusch-Pagan and RESET consume the raw out-of-sample residual `resid` instead, which is what statsmodels' `acorr_ljungbox`, `het_breuschpagan` and `compare_lm_test` also take. Run without decay or ridge, every test matches statsmodels on the exact same rows (`tests/test_second_opinion_diagnostics.py`).

The raw residual is not independent when the fit has a short memory and the features are persistent: the fit follows the recent rows, so a residual is correlated with the one before it, and `ljung_box` reads that as a defect of the model. On a correct model with an AR(1) feature of `0.95`, `ljung_box` at a 5% level triggered on `9.3%` of streams at `half_life=20` and `11.5%` at `half_life=50`; with independent features it held `4.7%` and `3.3%`. A trigger of `ljung_box` on persistent features under a short memory is therefore weaker evidence than its level says.

### One memory per diagnostic: run once or windowed

**Each diagnostic maintains its own running sums per slot with a dedicated `*_half_life` keyword** (such as `calibration_half_life`). By default, every diagnostic inherits the fit's own memory except calibration, which uses four times that memory. Setting `inf` runs the diagnostic once across the entire stream.

**A fit's memory equals `half_life`, with two special cases:**

- **Under a hard window (`window_size`):** memory equals the exponential half-life with the same Kish size as the window. A row window of width `W` carries Kish size `W`, whereas exponential weights `λ^i` carry Kish size `(1 + λ)/(1 − λ)`. Equating the two gives `λ = (W − 1)/(W + 1)` and half-life `ln 2 / ln((W + 1)/(W − 1))` (about `W / 2.885` rows). On a clocked window, the equivalent half-life is `W ln 2 / 2` clock units; combining `window_size` with `half_life` uses the truncated decayed Kish size.
- **On `kalman`:** coefficients forget at `coef_half_life`, so diagnostics adopt `coef_half_life` (or the shortest finite entry when given a per-coefficient list). One subtlety: CUSUM's null-variance adjustment reads the intercept's entry alone because the intercept absorbs level shifts, while under `window_size` it uses the exact hard-window adjustment ([Has it broken?](#has-it-broken)).

| mode | memory | behavior | pair with |
|---|---|---|---|
| run once | `inf` | exact classical test with standard critical values at `n` rows | non-decaying fit (`half_life=inf`) |
| finite memory | finite | same statistic over EW moments using Kish size `n_kish` instead of `n` | decaying fit |

See [Run once or windowed](explanation/how-diagnostics-work.md#run-once-or-windowed) for why non-decaying tests require non-decaying fits, why calibration uses four times the fit's memory, and how shorter diagnostic memories trade speed for variance.

**Most diagnostics read only the rows the bank served.** A row withheld by `min_weight`, `max_error_inflation`, or `min_settled_frac` has no `resid`, so they skip it. Three read its error all the same: `sigma`, `drift`, and the scores that rank a grid's slots ([How wide is its error?](#how-wide-is-its-error)). On any decaying fit, residual diagnostics also wait until the stream reaches 95% of steady state (`4.3` half-lives) on the model's longest finite memory (about `1.5 W` rows under `window_size` without decay). Six models track an additional finite memory alongside `half_life`:

| model | additional memory counted alongside `half_life` |
|---|---|
| `holt` | `trend_half_life` (defaults to 4× level half-life) |
| `kalman` | `coef_half_life` |
| `ewridge` | `long_half_life` (when set) |
| `lasso` | `select_half_life` (when set) |
| `huber`, `sgd` | `huber_scale_half_life` (when set) |

Under `standardize=True`, `sgd` and `pa` begin folding once their scaler switches into original units — when every feature's variance reaches a relative standard error of `0.3` (row 24 at the earliest). Diagnostics that read only raw features and targets (`break_wald`'s twin fits and `emit_feature_health`) fold every row immediately.

**Readiness warnings track the model's own `half_life`, not the longest auxiliary memory.** `settled_frac`, `min_settled_frac`, `summary()`, and unmet-gate warnings all read `half_life` directly so they report problems well before auxiliary diagnostics activate. Under `window_size` without decay, `settled_frac` is null and no readiness warning evaluates steady state, though diagnostics still wait `4.3` equivalent Kish half-lives.

**For non-decaying (`inf`) fits, set `min_weight` to a few rows per coefficient** so warm-up gates hold back noisy initial residuals; without decay, no steady-state wait applies. See [When a diagnostic starts to read](explanation/how-diagnostics-work.md#when-a-diagnostic-starts-to-read) for warm-up effects and [Reading a statistic that is read on every row](explanation/how-diagnostics-work.md#reading-a-statistic-that-is-read-on-every-row) for interpreting sequential per-row test streams.

### Every switch at once

Every diagnostic switch appends its fields to the spec's output column, and all switches can be enabled together on one spec. This recipe enables every diagnostic switch alongside its default tuning keywords and prints all resulting output columns:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 2,000 rows of y = x0 + 0.5 * x1 + noise.
rng = np.random.default_rng(16)
n = 2_000
x0, x1 = rng.standard_normal((2, n))
pl.DataFrame(
    {"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": x0 + 0.5 * x1 + rng.standard_normal(n)}
).write_parquet("every.parquet")
lf = pl.scan_parquet("every.parquet")

# Enable every diagnostic switch on a single ewridge spec with default tuning values.
every = rp.spec.ewridge(
    "every", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=200.0,
    emit_sigma=True,              # sigma_y: EW standard deviation of out-of-sample residuals
    emit_zscore=True,             # zscore_y: resid / sigma standardized surprise
    resid_quantiles=[0.5, 0.9],   # abs_resid_q0.5_y, abs_resid_q0.9_y: EW quantiles of |resid|
    conformal=0.9,                # lo_y, hi_y, coverage_y: adaptive 90% prediction interval
    conformal_rate=0.05,          #   conformal width adaptation rate
    emit_metrics=True,            # ic_y, r2_y, hit_rate_y: running accuracy metrics
    emit_autocorr=True,           # autocorr_y: lag correlation of residuals
    resid_autocorr_lag=1,         #   lag in predicted rows
    emit_drift=True,              # drift_y: Page-Hinkley detector on min(|resid| / sigma, cap)
    drift_delta=0.5,              #   allowance in sigma units
    drift_threshold=8.0,          #   alarm threshold in sigma * clock units (default cap=4.0)
    emit_calibration=True,        # calibration_slope_y, _intercept_y, _wald_y
    calibration_half_life=800.0,  #   default: 4x fit memory (here 4 * 200)
    emit_breaks=True,             # studentized_y, cusum_y, cusum_sq_y, break_wald_y
    breaks_half_life=200.0,       #   default: matches fit memory (same for switches below)
    emit_specification=True,      # ljung_box_y, breusch_pagan_y, ramsey_reset_y
    ljung_box_lags=10,            #   default lag count
    emit_tails=True,              # skew_y, kurtosis_y, jarque_bera_y
    emit_influence=True,          # influence_y (ewridge, rls, kalman)
    emit_feature_health=True,     # spread_ratio_<f>, mean_shift_<f> for x0 and x1
    emit_error_inflation=True,    # error_inflation_y (ewridge, rls, kalman, glm, tobit)
    emit_se_coef=True,            # se_coef alongside coef (ewridge, rls, kalman)
    emit_robust_se=True,          # se_coef_hc0, se_coef_hac alongside coef
    robust_se_lags=10,            #   Newey-West lags (default: twice horizon)
    emit_clocks=True,             # scored_clock, learned_clock (supported by all models)
)
# Run the bank, unnest all output fields, and print them six per line.
out = lf.rheon.fit_predict([every]).rheon.unnest([every]).collect()
fields = [c for c in out.columns if c not in ("t", "x0", "x1", "y")]
for i in range(0, len(fields), 6):
    print(" ".join(fields[i : i + 6]))
```

```text
pred_y resid_y error_inflation_y sigma_y zscore_y lo_y
hi_y coverage_y ic_y r2_y hit_rate_y abs_resid_q0.5_y
abs_resid_q0.9_y autocorr_y drift_y calibration_slope_y calibration_intercept_y calibration_wald_y
studentized_y cusum_y cusum_sq_y break_wald_y ljung_box_y breusch_pagan_y
ramsey_reset_y skew_y kurtosis_y jarque_bera_y influence_y spread_ratio_x0
spread_ratio_x1 mean_shift_x0 mean_shift_x1 weight_sum settled_frac withheld_reason
coef_y_intercept coef_y_x0 coef_y_x1 support_coef_y_intercept support_coef_y_x0 support_coef_y_x1
se_coef_y_intercept se_coef_y_x0 se_coef_y_x1 se_coef_hc0_y_intercept se_coef_hc0_y_x0 se_coef_hc0_y_x1
se_coef_hac_y_intercept se_coef_hac_y_x0 se_coef_hac_y_x1 scored_clock learned_clock known_clock
```

### What each costs, and which models take it

**Scalar residual diagnostics add nanoseconds per row, whereas matrix-based diagnostics (`emit_robust_se`, `emit_specification`, `emit_breaks`) add microseconds.** Each switch was benchmarked individually on a single-slot `ewridge` over 200,000 rows (5 features) and 100,000 rows (20 features) in one chunk (best of five runs, 2026-10-09, load ~3.3, ±10 ns measurement noise). The baseline fit, `emit_feature_health`, and `emit_specification` were re-measured on 2026-10-24 for 1.3.0 (load 1.9 to 3.4), with the baseline fit taking 191 ns per row at 5 features and 326 ns at 20 features:

| switch | added per row (5 features) | 20 features | scaling | supported models |
|---|---:|---:|---|---|
| `emit_sigma`, `emit_zscore`, `emit_autocorr`, `conformal`, `emit_drift` | under 10 ns | under 10 ns | constant | all linear models |
| `emit_metrics` | 8 ns | 15 ns | constant | all linear models |
| `resid_quantiles` (two levels) | 14 ns | 24 ns | constant | all linear models |
| `emit_se_coef` | 10 ns | 19 ns | `k²` (on `coef` rows only) | `ewridge`, `rls`, `kalman` |
| `emit_calibration` | 20 ns | 26 ns | constant | all linear models |
| `emit_feature_health` | 31 ns | 75 ns | `k` | linear models with features |
| `emit_error_inflation` | 125 ns | 334 ns | `k²` (triangular solve) | `ewridge`, `rls`, `kalman`, `glm`, `tobit` |
| `emit_influence` | 145 ns | 349 ns | `k²` (same triangular solve) | `ewridge`, `rls`, `kalman` |
| `emit_tails` | 157 ns | 355 ns | `k²` (same triangular solve) | all linear models |
| `emit_robust_se` (10 lags) | 350 ns | 3,266 ns | `L × k²` for `L` lags | `ewridge`, `rls`, `huber` (Huber norm), `quantile` |
| `emit_specification` | 737 ns | 1,898 ns | `k²` plus lags | all linear models |
| `emit_breaks` | 903 ns | 4,567 ns | `k²` (twin fits + Wald distance) | all linear models |

The linear models are those in [Regression models](models/regression.md) and [Forecasting, kernels, and trees](models/forecasting-and-trees.md): `ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `sgd`, `pa`, `ftrl`, `fm`, `glm`, `tobit`, `expectile`, `holt`, and `ar`, then `vector_ar`, `isotonic`, `krls`, `knn_regressor`, `sarima`, `hoeffding_tree_regressor`, `amf_regressor`, `hat_regressor`, `sgt_regressor`, `amrules`, `arf_regressor`, `online_bagging_regressor`, and `dynamic_factor`. All of them accept the residual switches, but `tobit` refuses the tests of a constant, normal residual (`emit_calibration`, `emit_breaks`, `emit_specification`, `emit_tails`, `emit_white`, `emit_arch_lm`). Its residual about the censored mean is a point mass at a limit beside a cut normal, whose spread and shape move with the chance of censoring. Every model in that group except `holt` and `dynamic_factor` (and `ar` when given no features) accepts `emit_feature_health`. Unsupported models refuse any disallowed switch by name and list the models that accept it.

**`glm` and `expectile` refuse switches whose statistical null is violated by design.** A `glm`'s residual variance scales with its mean and follows a non-Gaussian family distribution. Even on an exact Poisson fit, Breusch-Pagan and Jarque-Bera reject on every row and constant-variance RESET rejects on 25% of rows, so `glm` refuses `emit_specification` and `emit_tails`. Likewise, an `expectile` at any level other than `0.5` does not target the conditional mean, leaving nonzero mean residuals. Tested at `0.9` on unit Gaussian noise, Mincer-Zarnowitz Wald and CUSUM reject on every row, so `expectile` off `0.5` refuses `emit_calibration` and `emit_breaks`.

## Is it scaled right?

**A prediction can correlate strongly with the target while still having the wrong scale or offset, and calibration measures both.** Mincer and Zarnowitz (1969) regress the target on the prediction: `y = a + b · pred`. Well-calibrated predictions satisfy `b = 1` and `a = 0`. A slope above `1` means predictions are under-scaled (for example, from heavy ridge shrinkage or a slow learning rate). A slope below `1` means predictions are over-scaled (for example, from too many coefficients chasing noise over a short memory).

| property | `emit_calibration` |
|---|---|
| fields | `calibration_slope_<t>`, `calibration_intercept_<t>`, `calibration_wald_<t>` (computed before learning each row) |
| tracking | EW means of `pred`, `y`, $\text{pred}^2$, and $\text{pred} \cdot y$ at `calibration_half_life`; $b = \mathop{\mathrm{cov}}\nolimits(\text{pred}, y) / \mathop{\mathrm{var}}\nolimits(\text{pred})$, $a = \bar{y} - b \bar{p}$ |
| statistic | $\text{wald} = (n_{\text{kish}} - 2)\bigl((\bar{y} - \bar{p})^2 + (b - 1)^2 \mathop{\mathrm{var}}\nolimits(\text{pred})\bigr) / s^2$, where $s^2$ is the regression residual mean square ($\chi^2(2)$ under $a = 0$ and $b = 1$) |
| memory | four times the fit's memory by default; `inf` runs once over the full stream, where `wald / 2` equals the OLS `F(2, n − 2)` statistic |
| threshold | `wald > 5.99` (`chi2(2)` 5% level); run once on calibrated fits it exceeded 5.99 on 5.0% to 7.0% of 400 streams, and at default finite memory on 0% to 0.3% of rows |
| cost & models | 20 ns per row; all linear models |

See [Check the scale of a model's predictions](how-to/check-the-scale.md) to read calibration output, rescale predictions, and correct mis-scaled fits.

**Under forward-looking targets, `calibration_wald` applies a horizon-aware long-run variance.** Overlapping targets create serially correlated residuals ([Can its t be trusted?](#can-its-t-be-trusted)). Under an `h`-row horizon (`horizon_rows`), the joint test of `a = 0, b = 1` reads the long-run variance of the null residual `y − pred`. By default, `hac_kernel="truncated"` weighs lags inside `h` at `1` and floors against Bartlett weights at `2h` ([The window under a horizon](#the-window-under-a-horizon)). When a clocked spec sets `embargo` without `horizon_rows`, `emit_calibration` automatically infers a clock-duration kernel over bandwidth `B = 2 * embargo`. Prior residuals inside `horizon_span` receive weight `1` under `"truncated"`, floored by Bartlett weight `1 - dt / B`, and stay bounded per group by `max_state_bytes` (256 KiB default, at most `max_total_bytes`). Exceeding half the cap triggers a one-time warning, and reaching the cap refuses atomically. Passing `horizon_rows` explicitly selects the discrete row-lag sandwich instead. On the two-stage look-ahead example, a slope of `0.99` produced `wald = 1.1` under `horizon_rows=150`, consistent with `a = 0, b = 1` ([Check each stage with the diagnostics it asks for](how-to/check-a-two-stage-fit.md#check-each-stage-with-the-diagnostics-it-asks-for)).

**On quantile models, calibration measures empirical coverage instead of linear slope.** A `q`-th quantile prediction is calibrated when the target falls below it on fraction `q` of rows. Mincer-Zarnowitz tests conditional mean calibration and rejects every row on a stable `q = 0.9` quantile fit. On `quantile` and `sgd` with `loss="quantile"`, `emit_calibration` therefore emits two coverage-based fields:

| field | meaning |
|---|---|
| `calibration_coverage_<t>` | EW share of rows where `y < pred` |
| `calibration_wald_<t>` | binomial Wald test at Kish size, $`(\sum \omega d)^2 / \bigl(q(1 - q)\sum \omega^2\bigr)`$ with $`d = \mathbf{1}\{y < \text{pred}\} - q`$ ($`\chi^2(1)`$ when calibrated, with Newey-West lag products under a horizon) |

Across 30 clean streams, median coverage sat between `0.499` and `0.500` at `q = 0.5` and between `0.895` and `0.900` at `q = 0.9`. At default memory, `calibration_wald` exceeded the `chi2(1)` 5% threshold (`3.84`) on 0% to 1.7% of rows — conservative because the fit absorbs part of any drift. On these quantile models, `cusum` sums $d / \sqrt{q(1 - q)}$ instead of studentized residuals. Raw quantile residuals do not have mean zero and would flag every row at `q = 0.9`.

**For binary probability models, `emit_spiegelhalter` adds Spiegelhalter's (1986) calibration z-statistic (`spiegelhalter_<t>`).** Sharing `calibration_half_life`, it divides the weighted sum of $(y - p)(1 - 2p)$ by its null standard deviation $\sqrt{\sum (1 - 2p)^2 p(1 - p)}$, which follows $\mathcal{N}(0, 1)$ under calibrated probabilities. Run once (`inf`), it matches MAPIE's `spiegelhalter_statistic`. Only logistic probability models (`ftrl`, `sgd(loss="logistic")`, `fm(loss="logistic")`, and `glm(family="binomial")`) accept `emit_spiegelhalter`. All other models refuse it.

**Calibration cannot detect missing features.** A model omitting important features still predicts `E[y | its features]`, which has calibration slope `1`. Low R² paired with slope `1` indicates missing information rather than mis-scaling, and rescaling will not improve accuracy.

## Has it broken?

**A stream relationship breaks in three distinct ways, and no single test sees all three.** An intercept shift pushes residual mean away from zero, and a noise shift changes residual spread. By contrast, a slope flip on a zero-mean feature leaves residual mean at zero and widens spread only while the fit adapts. Choose your detector accordingly:

| field | definition | detects | null distribution |
|---|---|---|---|
| `studentized_<t>` | normal score (quantile residual) of the recursive residual over the prior scale, read through Student's t at the scale's Kish size $`\nu`$: $`z = \Phi^{-1}(F_\nu(v / s))`$, $`v = \text{resid} / \text{error\_inflation}`$ (emitted from the first row with a prior scale) | per-row surprise | $`\mathcal{N}(0, 1)`$ |
| `cusum_<t>` | standardized weighted sum of prior studentized residuals: $\sum \omega z / \sqrt{r \sum \omega^2}$ | nonzero residual mean (intercept shifts) | $\mathcal{N}(0, 1)$ |
| `cusum_sq_<t>` | chi-square normal score of $`Z_2 / S_1 = \sum \omega z^2 / \sum \omega`$: $`\Phi^{-1}\!\bigl(G_{K'}(K' Z_2 / S_1)\bigr)`$ with Satterthwaite degrees of freedom $`K' = 2 S_1^2 / \bigl(r_2 (\beta^* - 1) S_2\bigr)`$, where $`\beta^*`$ is the kurtosis of $`z`$ at 4× memory, shrunk toward 3 | changes in residual spread (volatility rises and drops) | $`\mathcal{N}(0, 1)`$ for Gaussian residuals at equal row weights; heavier upper tail under uneven weights or heavy tails |
| `break_wald_<t>` | Wald distance between two internal regressions at `breaks_half_life` and 4× `breaks_half_life`, using the exact variance of their difference (null when run once) | any shifted coefficient (slopes or intercept) | `chi2(k)` for `k` coefficients |
| `drift_<t>` | `True` when Page-Hinkley (Page 1954; Hinkley 1971) on `min(\|resid\| / sigma, cap)` rises `drift_threshold` above its running minimum; or, via `drift_kind` and `drift_options`, two-sided CUSUM on `resid / sigma`, ADWIN (Bifet and Gavaldà 2007) or KSWIN (Raab et al. 2020) on `\|resid\|`, or DDM (Gama et al. 2004) / EDDM (Baena-García et al. 2006) on error rates above `error_above` | sustained rise in error magnitude past `drift_delta` sigmas (or two-sided shift, mean/distribution shift, or error-rate jump depending on `drift_kind`) | `False` |

Here `ω` is each row's weight decayed at `breaks_half_life` (defaulting to the fit's memory). The null variance factors `r` and `r₂` equal `1` when run once (`inf`) and adjust for fit absorption under finite memory.

**`studentized` is evidence on the normal scale, not a multiple of the spread.** Against a spread estimated from `ν` effective rows, the ratio `v / s` follows Student's t, so comparing it with `1.96` fires too often: on `5.5%` of null rows at `ν = 58`, `6.3%` at `21`, and `10.7%` at `5`. Its normal score is the increasing map of `v / s` that is `N(0, 1)` under the null. Rows keep their surprise order, and a threshold on `|z|` holds its size at every age at the default memory. Under a short memory the transform is conservative, because unequal decay weights make Student's t at Kish size match only the first two moments. On Gaussian rows from row 300 onward, `|z| > 1.96` triggered on `4.45%` at `breaks_half_life=2`, `4.92%` at `5`, and `5.02%` at `50`. Up to about `3` it matches `v / s` within `1.3%` at default memory (`ν` near 577). Further into the tail it compresses extreme ratios, especially at short memories:

| `v / s` | `ν = 5` | `21` | `58` | `144` | `577` |
|---|---:|---:|---:|---:|---:|
| 3 | 2.17 | 2.71 | 2.88 | 2.95 | 2.99 |
| 10 | 3.76 | 6.00 | 7.59 | 8.70 | 9.60 |
| 1,000 | 7.66 | 15.0 | 23.7 | 35.7 | 65.6 |

So one far outlier still reads far out on its own row, but its weight in `cusum` is bounded by how well the spread is known. A single row at 1,000 spreads no longer holds the CUSUM past its boundary for many half-lives, while a sustained shift reads as before.

**Run once (`inf`), `cusum` is the exact Brown-Durbin-Evans recursive CUSUM test.** At unit weights, `Σω²` equals row count `r`, so `cusum · sqrt(r)` matches their CUSUM path against the 5% boundary `±0.948 (sqrt(T) + 2r / sqrt(T))` over a pre-specified monitoring length `T`. Across 1,000 streams of 3,000 rows with a `0.5`-sigma intercept jump at row 1,500, both rheon and statsmodels crossed on 100% of streams (median delay 238 rows for rheon vs. 241 for statsmodels). On 1,000 clean streams, both crossed on 6.0% (`1.3` standard errors of `0.75` points above nominal 5%, measured by `scripts/diagnostics_rates.py run_once`).

**`cusum_sq` maps the weighted mean square $Z_2 / S_1$ onto the standard normal scale through its matched chi-square distribution, using an estimate of `z²`'s variance, `β* − 1`, rather than the Gaussian value 2.** Unlike Brown, Durbin, and Evans' cumulative ratio `s_r`, `cusum_sq` tracks the running weighted mean square $Z_2 / S_1 = \sum \omega z^2 / \sum \omega$, whose mean is `1` and null variance is $r_2 (\beta^* - 1) S_2 / S_1^2$. Matching its first two moments to $\chi^2(K') / K'$ gives Satterthwaite degrees of freedom $K' = 2 S_1^2 / (r_2 (\beta^* - 1) S_2)$. Applying the probability integral transform $\Phi^{-1}(G_{K'}(K' Z_2 / S_1))$ then yields a standard normal score on both sides. Standardizing $Z_2 - S_1$ linearly instead leaves a heavy upper tail and an unreachable lower tail while $K'$ is small. On young streams or short memories (`breaks_half_life=5`), linear standardization fired `> +3` on 1–2% of clean rows while a 4× spread drop barely crossed `−3`, and at `breaks_half_life=2`, `−3` was unreachable. Under the chi-square transform, both `> +3` and `< −3` hold near the normal's `0.135%` per tail from the first row for Gaussian residuals under equal row weights (slightly conservative under `breaks_half_life <= 5`, where `z` itself is conservative). Because the chi-square fit matches only the first two moments of the weighted sum of squares, uneven row weights or heavy-tailed residuals leave the third cumulant unmatched. That mismatch lifts the upper tail above `0.135%` and narrows the lower tail below it. In simulation from row 300 on (2,000 clean streams), the `> +3` rate runs about 2–4× nominal under uneven row weights (0.20%–0.54%, with `< −3` at 0.006%–0.23%). Under heavy-tailed residuals, it runs 3–12× nominal: Student-t (5 df) reads 0.49%–0.89% above `+3` and 0.015%–0.046% below `−3`, and Laplace reads 0.35%–1.09% above `+3`. A 4× spread drop at `breaks_half_life=5` now crosses `−3` on ~88% of streams (vs. ~3% linearly). As $K' \to \infty$, the transform converges smoothly to $(Z_2 - S_1) / \sqrt{r_2 (\beta^* - 1) S_2}$.

Here `β*` is the kurtosis of `z` read at 4× memory, so that a variance jump does not hide inside its own denominator. The kurtosis is scale-free, `b₂ = m₄ / m₂²` from the weighted second and fourth moments of `z`, so a change of scale does not move it. Under Gaussian residuals `b₂` is independent of the size of `z` (Basu's theorem). Over `K` rows of Kish size it has mean `3K / (K + 2)` and variance `24K(K − 1) / ((K + 2)²(K + 4)(K + 6))`. The corrected `β̂ = b₂ (K + 2) / K` has mean exactly 3 and variance `V = 24(K − 1) / ((K + 4)(K + 6))`. `cusum_sq` shrinks it toward 3 by `δ = min(1, V / (β̂ − 3)²)`: `β* = 3 + (1 − δ)(β̂ − 3)`. A kurtosis within one null standard error of 3 is read as 3, and a measured one enters wholly as `K` grows. At one row `β̂` is exactly 3, and `β* − 1` is never below `min(2, 2/K)`, so the statistic is never withheld for its kurtosis.

No estimate learns a kurtosis of 9 (Student-t with 5 df) from a few dozen rows, so heavy tails still cost false alarms while the 4× memory is young. On 8,000 simulated streams under a half-life of 200, the share past `1.96` read (young: the 150 rows after the first `z`; late: rows 300 to 400):

| noise | young | late |
|---|---:|---:|
| Gaussian | 5.0% | 5.1% |
| Student-t (5 df) | 7.7% | 6.0% |

Dividing by the raw fourth moment `E[z⁴] − 1` instead read 6.1% and 4.7% on Gaussian streams. However, it caught a noise doubled 30 rows into a stream past `+3` twenty rows later in none of 10,000 streams, whereas `β*` finds it in 25% at the exact 0.135% upper-tail level.

**Under finite memory, `cusum` acts as an exponentially weighted moving sum** — the exponential analog of Chu, Hornik, and Kuan's (1995) rectangular MOSUM.

**Finite-memory CUSUM adjusts its denominator for level absorption by the underlying fit.** A decaying fit behaves like an EW mean of past shocks, so subtracting it makes consecutive residuals negatively correlated and shrinks the variance of their sum. In continuous time, the residual sum carries variance share `r = h_fit / (h_fit + h)` relative to independent shocks (`0.5` when `h = h_fit`, giving standard deviation `0.71`), independent of arrival rate. Here `h_fit` is the fit's memory, or for `kalman` with per-coefficient `coef_half_life`, the intercept's entry (since only the intercept absorbs levels; `inf` pins the intercept and yields `r = 1`). Reading the shortest entry instead inflated clean spreads on `[inf, 30, 30]` to `1.40` and `[30, 10, 10]` to `1.29` (vs. `1.03` on `[30, 30, 30]`), whereas using the intercept entry brings all three to ~`1.03`. `cusum_sq` undergoes the same `0.5` absorption from its scale tracker. Measured across 30 clean streams on `ewridge`, `rls`, `lasso`, and `kalman` (`half_life=200`, diagnostic memories 50 to 800, via `scripts/diagnostics_rates.py memories`):

| statistic | unadjusted spread | adjusted by variance share |
|---|---:|---:|
| `cusum` | 0.48 to 0.94 | 1.03 to 1.06 |
| `cusum_sq` | 0.72 to 0.79 | 0.96 to 1.09 |

The widest `cusum_sq` readings occur right after activation while its kurtosis still rests on only a handful of rows.

**Early in a diagnostic's life, its variance share starts near 1 and decays smoothly toward its steady-state limit.** When diagnostics start at 95% of steady state, the fit's residuals are already stationary, but a fresh sum of just a few residuals experiences little cancellation yet. After elapsed time $T$ ($x = T \ln 2 / h$), the exact finite-time variance share for `cusum` next to an exponential fit is:

```math
r(x) = \frac{h_{\text{fit}}}{h_{\text{fit}} + h} + \frac{2 h}{h_{\text{fit}} + h} \cdot \frac{x\, e^{-(1 + \min(1, \beta)) x}\, F(\lvert 1 - \beta \rvert x)}{1 - e^{-2x}}
```

where $\beta = h / h_{\text{fit}}$ and $F(a) = (1 - e^{-a}) / a$. It moves smoothly from `1` on row 1 to $h_{\text{fit}} / (h_{\text{fit}} + h)$ in the limit (using the matching integral under a hard window). For `cusum_sq`, whose scale starts one row before its sums, the share transitions from `1` to `1/2` as:

```math
r_2 = \frac{1}{2} + \frac{q - D}{1 + q} + \frac{D^2 \ln(N / D)}{1 - q^2}
```

where `q = e^(−x)`, `D` is the scale's lead ahead of the sum, and `N = D + 1 − q`. The ratio of the sum's `Σω` to the fourth moment's `Σω` (decayed at 4× memory) runs from `1` to `1/4` as `(1 + p)(1 + p²) / 4` (`p = e^(−x/4)`). That ratio tracks fill fraction regardless of arrival rate or weight scale. Applying the steady-state denominator from row 1 inflated early false alarms dramatically (especially at long memories and on `sgd`, where `cusum_sq` hit 15% early). Comparing shares past `1.96` on `ewridge` (`half_life=200`, memories 50 to 800; 3 sets of 100 streams for steady-state denominator vs. 300 streams for fill-adjusted denominator):

| statistic & denominator | first 150 rows after readiness | rows 300 to 600 | rows 4,700 onward |
|---|---:|---:|---:|
| `cusum`, steady-state share | 6.5% to 34% | 4.8% to 23% | 5.3% |
| `cusum`, fill-adjusted share | 6.1% to 6.4% | 5.4% to 5.9% | 5.0% to 5.4% |
| `cusum_sq`, steady-state share | 11% to 16% | 5.0% to 15% | 4.9% to 5.2% |
| `cusum_sq`, fill-adjusted share | 6.2% to 6.7% | 5.0% to 5.2% | 4.8% to 5.0% |

The slight residual excess above 5% during the first 150 rows reflects sampling noise in the young studentizing scale. These figures were measured before `z` was read through Student's t. Under it, simulated Gaussian streams put `cusum_sq` at 4.8% young and 5.0% late. On 200 clean `ewridge` streams in the bank (half-life 50, breaks memory 200), the first 150 rows read 5.6% for `cusum` and 5.1% for `cusum_sq`. Because `huber`, `holt`, and gradient models (`sgd`, `pa`, `ftrl`) absorb levels at model-specific paces, they use the unadjusted sum.

**On `quantile`, the share is this one once the fit's level is read from its rows.** The CUSUM sums the indicators of falling below the prediction. The [level the prediction adds](models/regression.md#quantile--robust-regression) is the one with a share `q` of the residuals under it, so it absorbs the indicators' own mean, as the formula above takes a fit to do. While the rows of the first refit are held (the first 500 by default), the level is only partly added and the fit absorbs less. A row inside its band moves it by where in the band it fell, not by which side it fell on. With $`p`$ the share of the rows' weight in the band, the variance share $`r`$ is then

```math
r_q = r + (1 - r)\, \min\left(1,\; \frac{p}{12\, q\,(1 - q)}\right)
```

At the median a fit on least-squares rows, all of which are in the band, leaves `1/3`. In a tail `p` is read as at most twice the shorter side of `q` for such a fit. Spread of `cusum` on three sets of 300 clean streams (`half_life=200`, rows 4,800 to 6,400):

| `q`, `quantile_eps` | memory 50 | memory 200 | memory 800 |
|---|---:|---:|---:|
| 0.5, default | 1.01 | 1.02 to 1.03 | 1.06 to 1.08 |
| 0.5, `1.0` | 1.01 to 1.02 | 1.02 to 1.03 | 1.06 to 1.08 |
| 0.5, `3.0` | 1.01 | 1.02 to 1.03 | 1.07 to 1.08 |
| 0.9, default | 1.01 | 1.02 to 1.03 | 1.08 to 1.12 |
| 0.9, `1.0` | 1.01 to 1.02 | 1.01 to 1.03 | 1.07 to 1.11 |
| 0.9, `3.0` | 1.01 to 1.02 | 1.02 to 1.03 | 1.08 to 1.11 |

**In a tail, a long memory also sees the fit's own shortfall in coverage.** At `q = 0.9` and a half-life of 200 rows, `0.899` of targets fall at or below the prediction, and at `q = 0.98`, `0.979`. That difference is real, and a CUSUM four times as long as the fit reads it. Its mean there is `-0.19` to `-0.29` at 0.9 and `-0.65` to `-0.70` at 0.98, and `|cusum|` passes `1.96` on 7% to 9% and 15% to 16% of rows. At a memory of 200 those are 5% to 6% and 7%. In a tail keep `breaks_half_life` near the fit's own half-life.

**Under a hard window (`window_size`), `cusum` uses the exact window-absorption formula.** A hard-window fit cancels less residual variance than an exponential fit of the same Kish size. For fit weights $g(y)$ over past lags and $\kappa = \ln 2 / h$:

```math
r = 1 - 2 \int g(y)\, e^{-\kappa y}\, dy + \iint g(y)\, g(y')\, e^{-\kappa \lvert y - y' \rvert}\, dy\, dy'
```

With an unweighted window of width $`W`$ and $`u = W \ln 2 / h`$, this simplifies to $`r = 1 + 2 e^{-u} / u - 2(1 - e^{-u}) / u^2`$. At default memory that equals `0.703`, compared with `0.5` for an exponential fit. When combined with exponential decay, $`r`$ interpolates smoothly between the window formula ($`W \ll \text{half\_life}`$) and $`h_{\text{fit}} / (h_{\text{fit}} + h)`$ ($`W \gg \text{half\_life}`$). Measured over rows 3,000 onward across 20 sets of 20 clean 6,000-row streams on `ewridge`:

| window, half-life | `cusum` spread (exact window share) | `cusum` spread (exponential Kish approximation) |
|---|---:|---:|
| 100 rows, none | 1.01 | 1.20 |
| 400 rows, none | 1.00 | 1.19 |
| 100 rows, 200 | 1.02 | 1.17 |
| 400 rows, 200 | 1.01 | 1.08 |
| 100 rows, 50 | 1.02 | 1.10 |

**On models using the unadjusted sum (`huber`, `holt`, `ftrl`, `sgd`, `pa`), `|cusum| > 3` is conservative and misses more breaks — use `break_wald` instead.** Gradient models absorb level shifts via their learning rate, shrinking residual CUSUM spread well below `1`. Across 30 clean 6,000-row streams and 60 break streams (3,000 rows, `0.5`-sigma intercept shift at row 1,500; for `holt`, 12,000 and 9,000 rows with the break at 6,000; `half_life=200` via `scripts/diagnostics_rates.py memories`):

| model | clean `cusum` spread (memory 50 / 200 / 800) | breaks caught by `\|cusum\| > 3` | breaks caught by `break_wald` |
|---|---|---|---|
| `ewridge`, `rls`, `lasso`, `kalman` | 1.03 / 1.05-1.06 / 1.05-1.06 | 100% / 100% / 100% | 93% / 100% / 100% |
| `quantile` | 1.02 / 1.02 / 1.01 | 100% / 100% / 100% | 93% / 100% / 100% |
| `huber` | 0.95 / 0.81 / 0.62 | 100% / 100% / 100% | 93% / 100% / 100% |
| `holt` | 0.91 / 0.74 / 0.51 | 78% / 53% / 5% | 20% / 100% / 100% |
| `ftrl` | 0.77 / 0.53 / 0.39 | 93% / 92% / 50% | 93% / 100% / 100% |
| `sgd` | 0.78 / 0.55 / 0.37 | 87% / 47% / 0% | 93% / 100% / 100% |
| `pa` | 0.50 / 0.48 / 0.47 | 0% / 0% / 0% | 93% / 100% / 100% |

Because `break_wald` fits directly on raw features and targets (or level alone on `holt`), its detection power is identical across model families. By contrast, `|cusum| > 3` catches 0% of breaks on `pa` and drops to 0% at memory 800 on `sgd`. On clean streams, `|cusum| > 3` stayed at or below `0.6%` across all models and `break_wald` stayed at or below `0.01%`. (`calibration_wald` at `chi2(2)`'s 0.01% cutoff caught zero breaks on `sgd` and `ftrl`, while firing on every clean row of uncalibrated `pa`.)

**Detection speed and baseline false-alarm rates.** At `half_life=200`, each flag caught 100% of breaks of its target type across 200 streams of 3,000 rows (break at row 1,500, generated by `scripts/diagnostics_rates.py breaks` matching [Detect a break](how-to/detect-a-break.md#test-a-fit-that-forgets-for-a-break)). Clean false-alarm rates come from 200 Gaussian streams of 25,000 rows ([Are its tails heavy?](#are-its-tails-heavy), `scripts/diagnostics_rates.py windowed`):

| flag | target breaks caught | median delay | false-alarm rate (no break) |
|---|---|---:|---:|
| `\|cusum\| > 3` | 100% of intercept breaks | 67 rows | 0.27% |
| `\|cusum_sq\| > 3` | 100% of variance breaks | 17 rows | 0.28% |
| `break_wald > 21.1` (`chi2(3)` 0.01% cutoff) | 100% of slope breaks | 55 rows | 0.011% |

A standard normal exceeds `3` on `0.27%` of draws. Without the null-share adjustment, `cusum` and `cusum_sq` fired on only `0.002%` and `0.011%` of clean rows, delaying intercept detection to 96 rows (while variance stayed at 20 rows).

**`break_wald` computes the exact covariance of the difference between its fast and slow regressions.** Writing each regression as $\beta = G^{-1} \sum \omega z y$ over $z = (1, x)$ under noise variance $\sigma^2$, the exact covariance of $\beta_f - \beta_s$ is:

```math
\sigma^2 \bigl(A_f H_{ff} A_f + A_s H_{ss} A_s - A_f H_{fs} A_s - A_s H_{fs} A_f\bigr)
```

where $A = G^{-1}$ and $H$ tracks the squared and cross-decayed design sums ($\omega_f^2 z z^\top$, $\omega_s^2 z z^\top$, and $\omega_f \omega_s z z^\top$). Right after warm-up, those four terms can be 500× larger than their sum and suffer catastrophic cancellation. To prevent cancellation, rheon rewrites the sum as $D H_{ff} D + A_s E_2 A_s + C + C^\top$ so every term sits at the final scale. Here $D = A_f - A_s$, $E_2 = H_{ff} + H_{ss} - H_{fs} - H_{fs}^\top$, and $C = D(H_{ff} - H_{fs}) A_s$.

The variance sums outer products of `(A_f ω_f − A_s ω_s) z`, which sum against `z'` to `A_f G_f − A_s G_s` (zero). Over `n` rows its rank is therefore at most `n − k` for `k` coefficients, so `break_wald` waits for `2k` rows (regardless of weight magnitude) to prevent rounding from breaking scale invariance. A gap that pushes past history's squared weight share below `2^-53` — about `26.5 + log₂ W` half-lives for weight `W` before a unit-weight row — resets that `2k`-row wait. Without resetting the wait, uniform weight rescaling shifted `break_wald` by `8.6e-4` relatively after a `2^-60` gap, by over 100% after `2^-80`, and toggled output availability after a history-zeroing gap.

Using the exact variance also avoids false alarms when feature volatility changes without any coefficient break. A shortcut reusing the slow Gram alone triggered `break_wald > 21.1` on 85% of 100 clean streams after a 10× drop in feature spread, whereas the exact variance triggered on 0%. On clean streams, `break_wald` crossed `chi2(3)`'s 5% threshold on `4.5%` to `5.0%` of rows. On persistent AR(1) features at `0.99` and `0.999`, it crossed on `3.4%` and `3.1%` (means `2.9` and `2.7` vs. `3`). With 20 features at `half_life=20`, its mean was `20.7` (vs. `chi2(21)`'s `21`).

**CUSUM cannot see a slope break on a zero-mean feature.** Under a new slope, old-model residuals equal `(b_new − b_old) · x + noise`, which still has mean zero whenever `x` is centered. On 1,000 run-once streams where `x0`'s slope jumped by `0.5` at row 1,500, CUSUM crossed on `6.4%` of streams — within one standard error of its `6.0%` clean rate. Use `break_wald` for slope shifts on decaying fits (it is null when run once).

**`drift` (Page-Hinkley) detects sustained increases in residual magnitude while bounding isolated outliers.** Each standardized error is censored to `min(|resid| / sigma, cap)`, using Huber's capped increment with default `cap=4.0` in `drift_options` (pass `cap=float("inf")` for the uncapped detector). Capping prevents a single extreme spike from tripping the detector. That lets the default threshold drop to `drift_threshold=8.0` at `drift_delta=0.5`, catching sustained variance and level breaks far more reliably than an uncapped threshold of `20` while keeping heavy-tailed streams quiet ([Are its tails heavy?](#are-its-tails-heavy)). Under `label_clock`, a row learned after newer rows enters the running mean at its age, `0.5 ** (age / half_life)` of a row, and adds no excess: the excess is summed over the clock's steps, and that row brings none. Each row learned in order then stands for the whole step since the last one that was, so labels that come after uneven waits cause false alarms. With waits averaging 15 rows, 6,000 rows of a steady stream set 9 flags, against none where every wait was 15. `drift_kind="cusum"` at `drift_threshold=8.0` set 71 against 0.5 (`ewridge` at a half-life of 50, means over 20 streams). Like `sigma`, `drift` folds residuals even on rows withheld by readiness gates so that `drift_action="reset"` never hides a break immediately after a reset.

**One `false_alarm_rate` knob calibrates detectors to a shared Gaussian null rate (`1e-4` per row).** Without a clock column, `drift_options={"false_alarm_rate": r}` sets the per-row Gaussian target directly across detectors that carry a rate parameter (and is refused alongside the concrete threshold, `alpha`, or `delta` it replaces):

| `drift_kind` | default settings | `false_alarm_rate` mapping | Gaussian null (flags / 100k rows) | Student-t(3) null (flags / 100k rows) | AR(1) `rho=0.3` null (flags / 100k rows) |
|---|---|---|---|---|---|
| `"page_hinkley"` | `cap=4.0`, `drift_delta=0.5`, `drift_threshold=8.0` | Wald exponent inversion for capped half-normal (`3.93` at `1e-4`, `5.14` at `1e-5`, `6.34` at `1e-6`) | `~0.004` (`~4e-8` / row; 0 in 200k) | `0.1–1.2` (`~1e-5` / row) | `~0.02–0.3` |
| `"cusum"` | `drift_delta=0.5`, `drift_threshold ≈ 8.05` (`1e-4`), `autocorr_adjust=True` | Siegmund two-sided Gaussian ARL inversion, with EW lag-1 AR(1) long-run SD scaling | `~4–10` (`≤ 1e-4` / row) | `~100` | `~3` (`~170–185` if `autocorr_adjust=False`) |
| `"kswin"` | `alpha=1e-4`, `min_effect_size=0.32` → `stat_size=97`, `window_rows=291` | sets `alpha` and scales `stat_size = ceil(ln(2 / alpha) / min_effect_size^2)` (`window_rows = 3 * stat_size`) | `~4–8` (rank-based) | `~4–8` (distribution-free) | `~5–12` |
| `"adwin"` | `delta=0.002`, `range="window"` | sets `delta` directly | `~0` | `~0` | `~0` |
| `"ddm"` / `"eddm"` | `drift_sigmas=3.0` / `beta=0.9` | not applicable (refused; tune `drift_sigmas` or `beta`) | depends on `error_above` | depends on `error_above` | depends on `error_above` |

Siegmund's CUSUM calibration assumes white Gaussian residuals. Under positive lag-1 autocorrelation `rho`, long-run variance scales by `(1 + rho) / (1 - rho)`. That inflates unadjusted CUSUM (`autocorr_adjust=False`) to roughly 17× its target at `rho = 0.3` and nearly 100× at `rho = 0.6`. The default `autocorr_adjust=True` estimates each slot's exponentially weighted lag-1 autocorrelation `rho`, clipped to `[0, 0.99]` so negative correlation never loosens the test. Standardized residuals are then divided by `sqrt((1 + rho_pos) / (1 - rho_pos))`, holding serially correlated streams near or below the target false-alarm rate.

Page-Hinkley keeps `cap=4.0` and `drift_threshold=8.0` as its default at `drift_delta=0.5` rather than `3.93` so heavy-tailed `t(3)` streams stay near `1e-5` per row rather than spiking under fat tails. Because Page-Hinkley subtracts `drift_delta` from `|z|` rather than signed `z`, the tolerance sets the minimum shift that accumulates upward. At `drift_delta=0.5`, detection requires at least a `1.18`-sigma mean shift or a `1.63×` spread jump. Lowering `drift_delta` to `0.25` drops that floor to `0.81` sigma (`1.31×`), and `0.1` drops it to `0.51` sigma (`1.13×`). When `drift_delta` or `cap` is overridden without `drift_threshold` or `false_alarm_rate`, the default threshold scales via the capped half-normal Wald exponent to match that Gaussian null rate. Use `drift_kind="cusum"` when smaller signed level shifts are the primary target. Uncapped `cap=float("inf")` has no finite-variance heavy-tail bound, so set `drift_threshold` explicitly when heavy tails are expected. Pass `drift_options={"false_alarm_rate": 1e-4}` when Gaussian residuals are guaranteed and faster detection is preferred. Lowering `false_alarm_rate` or `cap`, or increasing `drift_threshold`, trades slower detection for fewer false alarms.

**On irregular clocks, `drift_kind="cusum"` triggers false alarms much faster.** Its increments `d (z − k)` scale by clock step `d`, inflating noise variance alongside drift. Across 2,000 standard-normal runs (`h = 5`, `k = 0.5`, mean step `1`), average rows to false alarm dropped from `469` at constant unit steps to `79` under `Exp(1)` steps. When steps were `0.1` (90%) and `9.1` (10%), average rows dropped to `30`. Use a regular or row-count clock whenever `drift_kind="cusum"` requires a predictable false-alarm rate.

**Alternative drift detectors (`ADWIN`, `DDM`, `EDDM`, `KSWIN`) configure via `drift_options` and count rows rather than clock time.** Each test statistic is defined directly on observation counts (ADWIN subwindow bounds, DDM binomial error rate, EDDM inter-error distance, KSWIN exact Kolmogorov-Smirnov test on `stat_size` rows), so any positive weight counts as one row. Three river parameter names clash with rheon spec keywords and are renamed (river's spellings are refused with helpful guidance):

- ADWIN's `clock` → `scan_every_rows`
- KSWIN's `window_size` → `window_rows`
- DDM's `drift_threshold` → `drift_sigmas`

DDM and EDDM require `error_above` (the `|resid|` cutoff defining an error, in target units) or `error_above_sigma` (in multiples of `sigma`). Unused keys in `drift_options` — as well as `drift_delta` or `drift_threshold` on detectors that do not read them — are refused upfront. See [`rheon.spec`](https://rheon-dev.github.io/rheon/spec.html) under `emit_drift` for every key and default.

**Reading break flags together tells the three break types apart.** See [Detect a break](how-to/detect-a-break.md) for runnable examples and remedies. In short: `cusum` flags intercept shifts, `cusum_sq` flags noise shifts fastest, and `break_wald` flags any shifted coefficient (slopes or intercept). (`cusum_sq` also fires temporarily after a slope flip while the fit adapts.) Across 200 streams per break type (`scripts/diagnostics_rates.py breaks`):

| planted break | flag | streams flagged | median delay |
|---|---|---:|---:|
| noise doubled | `\|cusum_sq\| > 3` | 100% | 17 rows |
| noise doubled | `\|cusum\| > 3` | 49% | 169 rows |
| noise doubled | `break_wald > 21.1` | 17% | 205 rows |
| slope moved | `break_wald > 21.1` | 100% | 55 rows |
| slope moved | `\|cusum\| > 3` | 24% | 207 rows |
| slope moved | `\|cusum_sq\| > 3` | 95% | 63 rows |

## Can its t be trusted?

**Classical standard errors assume independent, constant-variance residuals — an assumption that forward-looking targets break by construction.** A target summing the next `h` rows' changes shares `h − 1` shocks with its immediate neighbor, producing `MA(h − 1)` residual autocorrelation. Against a persistent feature, true coefficient variance scales up by roughly `1 + 2 Σ ρ_x(l) ρ_e(l)` (near `h`), inflating naive t-statistics by `sqrt(h)`. Newey and West (1987) restore valid inference by adding lagged score cross-products weighted with Bartlett weights so the covariance matrix stays positive semi-definite. Where the horizon is declared, the overlap's reach is known, and the lags inside it are read whole ([The window under a horizon](#the-window-under-a-horizon)).

| field | estimator | robust to |
|---|---|---|
| `se_coef` (`emit_se_coef`) | $s \sqrt{\mathop{\mathrm{diag}}\nolimits(M)}$ ($M$ = inverse Gram over $n_{\text{kish}}$; on `ewridge` and `ar` under default `error_inflation_form="bound"`, $s = \sqrt{S}$ is the deflated noise standard deviation without the next-row predictive factor $\varepsilon$; on `rls` and under `"in_sample"`, $s$ is `sigma`); direct posterior or least-squares SE on `kalman` and unpenalized `vector_ar` | homoskedastic, independent residuals only |
| `se_coef_hc0` (`emit_robust_se`) | sandwich $(B + P)^{-1} M (B + P)^{-1}$ ($B$ = weighted Gram of $(1, x)$, $P$ the fit's penalty, $M$ from raw out-of-sample residual $e^2$, matching $e_{\text{in}} / (1 - h)$ — White's 1980 sandwich with HC3 meat) | heteroskedasticity (spread varying with features) |
| `se_coef_hc2` (`robust_se_types` holding `"hc2"`) | sandwich dividing each residual by its row's `error_inflation`, $M = \sum w^2 (e / \varepsilon)^2 z z^\top$ (`ewridge`, `rls` only) | heteroskedasticity without out-of-sample estimation-error inflation |
| `se_coef_hac` (`emit_robust_se`) | primary sandwich plus Newey-West lag products up to `robust_se_lags` weighted by $1 - l / (L + 1)$; under a declared horizon, the lags in `hac_kernel`'s window | heteroskedasticity and serial correlation up to $L$ rows |
| `se_coef_cluster` (`robust_se_types` holding `"cluster"`) | session-clustered sandwich $M = \sum_g s_g s_g^\top$, where $s_g$ sums scores $w e z$ within each session | arbitrary within-session error correlation (independent across sessions) |

All standard-error fields appear on `coef` rows in the same layout (intercept first). `se_coef_hc0` always keeps its 2.0.0 definition regardless of `robust_se_types`, while `se_coef_hac` appears whenever `robust_se_lags` or a horizon sets a positive lag count, or `robust_se_span` or a horizon on the clock sets a bandwidth.

**Why `robust_se_types` offers `"hc0"` and `"hc2"` rather than classical in-sample HC0–HC2.** Each out-of-sample residual `e` carries estimation variance `ε² = 1 + h` under the active fit (including decay, ridge, hard window, and solve schedule). As a result, `"hc0"` slightly overestimates variance, whereas `hc2` (`"hc2"`) divides `ε` out. Across 2,000 streams of every-row unpenalized fits (`half_life=20`), `hc2` matched `0.97` to `1.01` of true coefficient variance (vs. `1.07` to `1.09` for `"hc0"`). Classical in-sample HC0–HC2 leverage corrections assume inverse-variance weights rather than decay weights and underestimated variance (`0.77` to `0.92`), so rheon exposes only `"hc0"`, `"hc2"`, and `"cluster"`.

**Model-specific sandwiches and `constraints`.** `emit_robust_se` is supported by unconstrained `ewridge`, unconstrained `rls`, `huber` (default Huber norm), and `quantile` (350 ns/row at 5 features and 10 lags, using `robust_se_half_life`, which defaults to the fit's memory):

- **`huber` (Huber norm):** writes the M-estimator sandwich in `se_coef_hc0`, using clamped scores `clamp(e, ±c)` over the bread `Σ w 1{|e| ≤ c} z z'` (with `c` each row's cut).
- **`quantile`:** writes the `QuantReg` `vcov="robust"` sandwich in `se_coef_hc0`, dividing scores `τ − 1{e ≤ 0}` over the Gram by `f(0)²`. The density `f(0)` uses an online Epanechnikov kernel at Hall-Sheather bandwidth `min(sd(y), IQR(e)/1.34) · (Φ⁻¹(τ + h_n) − Φ⁻¹(τ − h_n))` with `h_n` of order `n^(−1/3)`. Online, `n` is Kish count and quartiles come from two one-sided sketches of `|e|` at `τ`. Over 5,000 rows of t(3) noise (`τ` = `0.25`, `0.5`, `0.8`), it matched statsmodels within `3.4%`. (Neither `huber` nor `quantile` accepts `"hc2"`.)
- **Clustered (`"cluster"`):** treats each contiguous `session` run as one cluster. It keeps the active cluster sum alongside closed clusters' `Σ s s'`, storing `(k + 1)² + k + 1` numbers per slot regardless of session count. Without small-sample correction, it matches statsmodels' `cov_type="cluster"` (`use_correction=False`) within `1.6%` over 4,000 rows.
- **Constraints and memory caps:** specs with `constraints` refuse `emit_robust_se` because the sandwich reflects the unconstrained fit (whereas `se_coef` reflects constraints). Each type and lag stores `(k + 1)²` sums per slot, so setting `robust_se_types` or `max_state_bytes` enforces the per-group cap (256 KB default, at most `max_total_bytes`). Specs past the cap fail at build time, and specs past half issue a `ReadinessWarning`.

Because `e` is out-of-sample, the sandwich includes estimation error omitted by in-sample sandwiches and typically sits slightly above statsmodels' `cov_type="HC0"` and `"HAC"`. Run once on 1,500 rows across 50 seeds, ratios to statsmodels ranged from `0.990` to `1.034` (HC0) and `0.985` to `1.059` (HAC), dipping below `1` for some coefficient on 5 and 8 seeds. Lags default to twice the target horizon in rows.

**The bread carries the fit's penalty.** A ridge or a prior is part of the estimator: the coefficients are $(B + P)^{-1} \sum \omega z y$, so their spread is $(B + P)^{-1} M (B + P)^{-1}$, with $P$ at the sandwich's own weight $W$. On `ewridge`, $P$ is the ridge times $W$ on the slopes about their means and 0 on the intercept. Under `standardize` each slope's entry is scaled by its feature's variance, under `ridge_scale="sum"` the ridge is as given on every coefficient, and `prior_weight` adds beside it. On `rls`, $P$ is `delta` times every decay since its first row, and 0 at its default. `huber` adds the same $P$ to its own bread. `quantile` adds it over its band's width $2h$: its fit solves the check loss smoothed over a band of half-width $h$ times $2h$, so its ridge is $P / (2h)$ in the loss's own units and its errors scale with the target. Two things follow. A heavy ridge reads the smaller spread it buys: the errors match statsmodels' sandwich about scikit-learn's `Ridge(alpha=ridge · W)`, where an unpenalized bread read 1.3 to 13 times that spread at ridges of 0.03 to 3. A direction the rows leave unidentified, such as a duplicate feature, stays bounded by the penalty and yields finite errors instead of a singular bread. `rls` at its default has no penalty, so there the bread is singular and the errors are null. At the default ridge of `1e-6`, the shift sits in the sixth significant figure.

**Bread folds every learned row, while meat waits for readiness.** Because estimation error equals `B⁻¹ Σ ω z ε` across every learned row, the bread `B` folds all learned rows. Pre-readiness residuals carry massive warm-up bias — on `rls` with a target near `5,000`, early prior shrinkage inflated meat variance `87×` 12 rows after readiness. The meat `M` therefore folds rows only after readiness and emits null until then. It scales by total bread `Σ ω²` over meat `Σ ω²`, projecting post-readiness variance per unit squared weight cleanly onto the full fit. Across 1,000 streams (`half_life=50`), `se_coef_hc0²` stayed within `0.96` to `1.10` of true slope variance from 3 to 182 rows after readiness (vs. `1.07` to `1.20` for statsmodels weighted HC0, and `39×` then `1.12×` if bread waited for readiness too). Readiness is the decay's settling, so under `half_life=inf` the meat folds from the first served row, and its first residuals carry the young fit's estimation error at face value. Across 1,000 one-feature streams, `se_coef_hc0²` read `1.99`, `1.61`, `1.36` and `1.15` of the slope's variance 3, 12, 42 and 182 rows after the first served row, and `1.00` at row 400. On unequal-variance noise it read `1.53` to `1.02`, erring slightly wide. On `huber`, rows enter the bread once evaluated with a cut (`ψ'` from residual). On `quantile`, density estimation folds every residual including warm-up.

**All horizon-aware diagnostics share one horizon.** Without a clock column, the horizon is `embargo` rounded up to a count of rows, and `horizon_rows` sets it outright. With a clock column, the horizon is a span of the clock, `horizon_span`, which defaults to `embargo`: a target that looks `H` ahead on the clock overlaps every row less than `H` away, however many rows that is. Each horizon-aware diagnostic then weighs two rows `dt` apart by a window in time over `B = 2 · horizon_span`, in place of a weight per lag ([The horizon on a clock](#the-horizon-on-a-clock)). By default the weight is 1 while `dt < H` and 0 past it ([The window under a horizon](#the-window-under-a-horizon)). Pairs are weighed on the clock as it ran. A gap that `gap_cap` shortens, or a session change, cuts the models' memory rather than the overlap: two residuals across a weekend still share their shocks, so only a reset empties a long-run variance. Give `horizon_rows` on a clocked spec where the target looks ahead a count of rows rather than a span, or `horizon_span=0` where it does not look ahead. A clocked spec with `label_clock` and no `embargo` has no horizon of its own, since each label comes when it comes: it warns once, and `horizon_span` sets one.

| diagnostic | adjustment under horizon `h` |
|---|---|
| `se_coef_hac` | reads the lags inside the horizon whole, each coefficient's error at least Bartlett's at `2h` lags |
| `calibration_wald` | Wald test of `a = 0, b = 1` at the long-run variance inside the horizon (Bartlett's at `2h` lags where that is not positive definite), using null residual `y − pred` |
| `cusum`, `cusum_sq` | scales each sum's variance by its terms' long-run factor `f` over `2h` lags (`cusum_sq` carries `f` in its chi-square degrees of freedom `K'`) and reads the normal score through Student's t at the factor's degrees of freedom `ν` |
| `break_wald` | scales noise variance by the studentized residuals' long-run factor and reads it through `F(k, ν)`, mapped onto `chi2(k)`. One factor scales every coefficient, so for a slope whose feature has little memory (a return, a surprise) the test is conservative by up to the factor: do not declare a horizon for a test of a slope break alone on such a feature |
| `ljung_box` | shifts tested lags to `h` through `h + L − 1` against Bartlett covariance past `MA(h − 1)` |
| `breusch_pagan`, `ramsey_reset` | the same Wald test, using each test's null residual |

**Auto-derived `embargo` lags cap at 64 to protect memory.** Each lag allocates per-slot state across enabled diagnostics:

| diagnostic | floats stored per slot per lag |
|---|---:|
| `se_coef_hac` sandwich | `(k + 1)²` |
| `breusch_pagan` | `(k + 1)²` |
| `ramsey_reset` | 16 |
| `calibration_wald` | 4 |
| `cusum`, `cusum_sq`, `break_wald` | 3, and 30 sums whatever the lags (5 and 53 on a `quantile` fit) |

At 10 features, an un-capped 5,000-row embargo (10,000 lags) would consume ~21 MB per slot (9.7 MB each for `se_coef_hac` and `breusch_pagan`). The 64-lag automatic cap covers up to a 32-row horizon and emits a `ReadinessWarning` above that. Explicit `horizon_rows` applies the full `2h` lags without capping, and `robust_se_lags` overrides `se_coef_hac` lags independently.

**How the breaks read their long-run factor.** Under a horizon the CUSUM's terms are correlated, so its sum's variance is `f` times what independent terms would give. `f` is estimated as the ratio of a Bartlett kernel's lag products to the same terms' own lag 0, `f = (1 + 2 B / G) / φ`. It stays strictly positive, and with the centering factor `φ` divided out it is at most `(L + 1) / φ`. Three choices make it right in size:

- **The terms are centered first**, by their weighted least squares on a level and the CUSUM's own weights, `e = t − b0 − b1 ω` at the weights `ω`. That removes the part of the terms the CUSUM tests, so a level shift does not inflate its own denominator. Without centering, a shift lifted `f` as fast as the sum and the CUSUM never passed its boundary. The level matters once a shift has stood a while. Centered on the weights alone, a 1 sd shift at a memory of 20 rows under 20 lags read as autocorrelation: its factor climbed to about 7 and stayed, and no row 100 to 300 rows after it held the CUSUM past 3. Centered on the level as well, the factor falls back to about 1, and 68% of those rows hold it. Where every weight is equal (no decay and unit weights), the two columns coincide and projecting on the weights alone suffices. Centering biases the ratio down by a known amount `φ` (its exact mean on independent terms, from the weights alone), which is divided out.
- **The lag sums are kept at four times the breaks' memory**, as `cusum_sq`'s scale is, so the factor's own noise is a quarter of what the memory would give. Each pair is aged at the breaks' memory, so the kernel still reads the correlations the CUSUM's weights see.
- **The statistic is read through the factor's own uncertainty**: `cusum` and `cusum_sq` through Student's t, `break_wald` through `F(k, ν)` mapped onto `chi2(k)`'s scale, at `ν = φ N² / (2Q)`, the Kish size of the kernel's pairs. A young factor, or one over many lags at a short memory, has few degrees of freedom and reads as little evidence. As it fills, the reading converges to the normal scale. There is no count of rows below which the fields are null, but at `L` lags the factor needs a few bandwidths of rows before it has the degrees of freedom to pass anything. On quiet streams at a memory of 20 under 20 lags, `|cusum| > 1.96` passed on `0.00%` of rows up to row 40, `0.72%` at rows 40 to 60, `3.04%` at rows 60 to 120 and `4.21%` at rows 120 to 240. Under 4 lags it passed on `0.91%` at rows 10 to 20, `4.04%` at rows 20 to 40 and `4.92%` at rows 40 to 60. So the `cusum` of the first `2L` rows of a stream or a group, and of the `2L` rows after a reset, is present but reads as no evidence.

The fields are null only where `φ`, the centered lag 0 or `ν` is not above 0: on the first rows of a stream, or after a reset. On quiet simulated streams, 1,000 to 2,000 at each setting, read 24 to 26 half-lives in, `|cusum| > 1.96` held 4.6% to 5.5% with no overlap (half-lives 9 to 200, 4 to 20 lags). Under overlaps whose true factor is 2 to 10 it held 4.7% to 6.9%. On a clock at exponential gaps and uneven weights the same two figures were 4.5% to 4.9% and 4.8% to 6.7%. Raw lag products at the breaks' own memory held 0.3% to 6.8% on the same settings, and a level shift lifted the factor as fast as the sum. With centered 4×-memory lag sums, a 1 sd shift passes 3 within 100 rows in 83% (half-life 20 under 20 lags) to 100% (half-life 20 under 4) of streams, compared with 0% to 99% uncentered. What remains above 5% under an overlap is Bartlett's: its triangle reaches 0 at `2h`, so it reads a little under a long-run variance that decays to 0 at `h`. Under the default window the factor is that ratio inverted. The overlap that would give Bartlett's ratio `f̂` is solved for in closed form, and its own long-run factor is read: the truncated window's, without its noise. A ratio at or below 1 is read as it is. On the same overlap cells `|cusum| > 1.96` then held 4.5% to 4.9% on rows and 4.7% to 5.0% on a clock, where Bartlett's held 4.6% to 6.9% and 5.4% to 6.8% (1,000 to 2,000 streams a cell, three seeds).

### The window under a horizon

`hac_kernel` sets the window every long-run variance reads under a declared horizon `h`, from `horizon_rows`, `horizon_span` or `embargo`. `"truncated"`, the default, weighs lags below `h` at 1 and none from `h` on. `"bartlett"` reads Newey and West's triangle at `2h`, while `"trapezoid"` weighs lags below `h` at 1 and tapers linearly to 0 at `2h`. A target `h` ahead overlaps for `h` rows and no further. The truncated window, Hansen and Hodrick's (1980), reads that overlap's long-run variance whole. The triangle shrinks every lag inside it, and reads the lags' part about a sixth short however long the stream (the closed form in [The horizon on a clock](#the-horizon-on-a-clock)). The truncated window can read a variance that is not positive definite in a short sample, so Bartlett's at `2h` stays beside it as the floor. Each coefficient's `se_coef_hac` is the larger of the two, a Wald test reads Bartlett's variance where the window's is not positive definite, and the CUSUMs invert Bartlett's ratio onto the truncated window. A bandwidth written outright, `robust_se_lags` or `robust_se_span`, declares no overlap and stays Bartlett's.

Take 800 streams of 3,000 rows, a target summing the next 10 rows' shocks against an AR(0.98) feature, run once with every weekend capped. The slope's `|t| > 1.96` through `se_coef_hac` read 5.1% under the truncated window and 6.4% under Bartlett's. `calibration_wald` past its 5% point read 3.8% and 6.5%.

### The horizon on a clock

A count of lags reads a span of the clock only while rows come at one rate. Where they come ten times as fast in one hour as in the next, `2h` lags reach `20h` of the clock in the first and `0.2h` in the second, so fixed lag counts read the wrong stretch in both. On a clock each reads `B = 2 · horizon_span` instead, in clock units:

| diagnostic | on a clock under `horizon_span = H` | state per slot |
|---|---|---|
| `cusum`, `cusum_sq`, `break_wald` | `Σ_{s<t} K((p_t − p_s)/B) u_s u_t`, exactly, from a ring of the rows inside `B` | `32 + 8 · 3` bytes a row inside `B` (`32 + 8 · 5` on a `quantile` fit) |
| `ramsey_reset` | the same sum of the score's outer products, exactly | `32 + 8 · 4` bytes a row inside `B` |
| `se_coef_hac`, `breusch_pagan` | the scores summed in `M = 64` buckets of `B / M` from the first scored row; two buckets `j` apart weigh `1 − j / M` | `8 · (M (k + 1) + (k + 1)²)` bytes, whatever the rate |
| `arch_lm`, `white`, `spiegelhalter` | refused: each reads its residuals as independent in the order scored, which overlapping targets are not | |
| `ljung_box` | null, with one notice: its skip of the lags inside the overlap has no form when the overlap is a span, and skipping the pairs closer than `H` leaves the rest still correlated through it | |

The exact rings grow with the rows inside `B`, so they count against `max_state_bytes` beside the calibration's ring: past half of it the bank warns once, and a chunk whose row would pass it is refused whole, before any row is learned. The buckets are bounded by `M` alone. Two rows in buckets `j` apart are `j ± 1` widths apart, so each pair's weight is off from the exact triangle by under `1 / M`. Under Bartlett's triangle the weights are those of Newey and West over the bucket sums, so the variance stays positive semi-definite. Under the default truncated window it is floored by Bartlett's ([The window under a horizon](#the-window-under-a-horizon)). `robust_se_span` gives `se_coef_hac`'s bandwidth `B` outright, beside `robust_se_lags`, its count of rows.

On a unit clock `horizon_span = H` reads lag `l` at `1 − l / (2H)`: Newey and West's weight at `2H − 1` lags. That is one fewer than the `2H` that `horizon_rows = H` reads, since the triangle in time reaches 0 at `B` itself. `resid_autocorr_lag`, `ljung_box_lags` and `arch_lm_lags` stay counts of rows on a clock: each test's null is about the order scored, which holds on any clock.

On 1,600 clean streams of an Ornstein-Uhlenbeck feature and a target summing the next 5 of the clock, with rows at rate 1 for 400 and then at rate 10 for 400 (`half_life=50`), the share of streams rejecting at 5% at each regime's end:

| test | kernel in time, rate 1 / rate 10 | `horizon_rows=28`, rate 1 / rate 10 |
|---|---|---|
| `t` of `se_coef_hac` | 7.8% / 5.7% | 10.4% / 8.3% |
| `cusum` | 5.2% / 6.4% | 3.4% / 6.5% |
| `cusum_sq` | 6.2% / 5.8% | 3.5% / 6.4% |
| `breusch_pagan` | 3.9% / 3.7% | 4.3% / 4.5% |
| `ramsey_reset` | 5.6% / 4.3% | 7.3% / 7.4% |

Under `hac_kernel="bartlett"` the same streams read `cusum` at 6.8% / 8.6% in time and 3.6% / 11.9% under `horizon_rows=28`, and `cusum_sq` at 7.1% / 7.0% and 3.7% / 8.9%: the triangle's taper shortfall adds to the misreach.

The rows form's reach is right on average and wrong in each regime. The kernel in time holds across the change. What remains above 5% is the HAC's few effective blocks of `B` inside a half-life of 50, the same in both regimes. Under Bartlett's triangle a second part does not shrink with the memory. A residual that sums the next `H` of the clock has autocovariance `σ² (1 − τ / H)` up to `H`. Bartlett's triangle that reaches 0 at `B = c H` reads the part of the variance that lags carry as `1 − 1 / (3c)` of itself, which is `5/6` at the default `c = 2`. On a dense clock that reads the standard deviation at about `0.92` of its size, so a nominal 5% two-sided test rejects near `7%` however long the memory, where a window that is 1 up to `H` has no such shortfall. Take steady Poisson rows at rate `r = 2` with `H = 5` and `half_life=400`, over 400 streams. The intercept's `se_coef_hac` read `0.916` of its true spread, where the closed form `sqrt((1 + (1 − 1 / (3c)) r H) / (1 + r H))` gives `0.921`. `|t| > 1.96` on `6.8%` of streams.

Across 30 clean 4,000-row streams of a 5-row forward target against two AR(1) features (rows 1,500–3,999, `half_life=200`), horizon adjustments brought 5% false-alarm rates back near nominal (`plain → horizon-adjusted`):

| AR(1) persistence | `breusch_pagan` | `ramsey_reset` | `calibration_wald` | `cusum` | `cusum_sq` | `break_wald` |
|---|---:|---:|---:|---:|---:|---:|
| AR 0.5 | 20.6% → 4.0% | 10.1% → 3.1% | 7.9% → 0.0% | 38.8% → 8.2% | 32.8% → 7.9% | 42.8% → 2.5% |
| AR 0.8 | 28.0% → 4.3% | 22.4% → 3.9% | 11.7% → 0.1% | 38.4% → 8.1% | 32.7% → 7.9% | 56.9% → 4.1% |
| AR 0.95 | 37.9% → 4.7% | 39.2% → 5.2% | 18.6% → 0.0% | 39.1% → 8.5% | 32.7% → 7.8% | 65.1% → 6.2% |

Run once (`inf`), plain forms rejected on 5% to 68% versus 2.1% to 13.2% with horizon adjustment (Newey-West slightly underestimates variance over a few thousand persistent rows). At a 10-row horizon, finite-memory forms ranged from `0.0%` to `8.5%`. `break_wald`'s factor is near exact for persistent features and conservative for independent ones. `cusum` and `cusum_sq` sit at `8%` for two reasons. Bartlett's weights at `2h` lags read a little under the long-run variance of a 5-row overlap: the triangle reaches 0 at `2h`, the overlap's correlation at `h`. And their factor is young here, a quarter of the way into its memory's four half-lives. On independent features and longer streams they sit at 5% to 7% under overlaps of 2 to 10 rows. Finite-memory calibration stays low due to fit absorption ([Is it scaled right?](#is-it-scaled-right)).

On an `h`-row forward target against a persistent feature, true coefficient spread reached `2.1` to `2.3×` naive `se_coef` at `h = 5` and `3.1` to `4.2×` at `h = 20`. `se_coef_hac` captured `83%` to `97%` of true spread at `L = h` and `90%` to `104%` at the default `L = 2h`. See [Check a coefficient's standard error](how-to/check-standard-errors.md) for a side-by-side benchmark across 100 null streams.

**Offline Gram and `marginal` t-statistics.** `rheon.gram.coef_stats` and `marginal`'s `t_stat` both scale by Kish size (`n = target_n_kish` on Grams; [A ridge and its t](GRAM.md#a-ridge-and-its-t)) without adjusting for forward-target overlap, so treat raw t-statistics as relative scales. On `marginal`, use `t_stat_serial` (with `lags=` and `serial_rule=`) for Bartlett's (1935) autocorrelation correction: across 1,000 independent AR(1) pairs, raw `|t|` exceeded `1.96` on `45%` of pairs, whereas `|t_stat_serial|` dropped to `5.4%` ([`marginal`](models/covariance-and-moments.md#marginal--every-pairs-moments-kept-in-the-state)).

## What is it missing?

**Well-specified residuals behave like white noise — no autocorrelation, no feature-driven variance, and no unmodeled curvature.** Six residual-check fields test what structure remains in residuals:

| field | statistic | null distribution | detects |
|---|---|---|---|
| `ljung_box_<t>` | Box-Pierce (1970) $`Q = n \sum_{l=1}^{L} \hat{\rho}_l^2`$ over `ljung_box_lags` lags (default 10) at Kish $`n`$; run once, Ljung-Box (1978) $`n(n + 2)\sum_{l=1}^{L} \hat{\rho}_l^2 / (n - l)`$ | $`\chi^2(L)`$ (`18.3` at 5% for 10 lags) | missing lags or overly long `half_life` |
| `breusch_pagan_<t>` | Koenker's (1981) Breusch-Pagan (1979) LM test: `n R²` of `resid²` on slot features | `chi2(k)` for `k` features | variance varying linearly with features |
| `ramsey_reset_<t>` | Ramsey (1969) RESET LM test: `n R²` of `resid` on `pred²` and `pred³` alongside `pred` | `chi2(2)` (`5.99` at 5%) | unmodeled nonlinearity along `pred` |
| `arch_lm_<t>` (`emit_arch_lm`) | Engle (1982) ARCH LM test: `n R²` of `resid²` on `arch_lm_lags` lags (default 10), sharing `specification_half_life`; capped at 256 KB per group across slots | `chi2(L)` (`18.3` at 5% for 10 lags) | volatility clustering in residuals |
| `white_<t>` (`emit_white`) | White (1980) test: `n R²` of `resid²` on constant, features, squares, and cross-products (`white_interaction_terms=True`, default) or constant and squares alone (`False`), sharing `specification_half_life`; capped at 256 KB per group (up to 21 features with interactions, 253 without) | `chi2(d − 1)` | general heteroskedasticity, including symmetric or interaction variance |
| `autocorr_<t>` (`emit_autocorr`) | EW correlation between each residual and the residual `resid_autocorr_lag` predicted rows earlier (default 1) | near `0` | signed single-lag autocorrelation |

`emit_specification` emits the first three fields at `specification_half_life` (defaulting to the model's `half_life`). Run once (`inf`), they match statsmodels' `acorr_ljungbox`, `het_breuschpagan`, and `compare_lm_test` on out-of-sample residuals. Across 200 streams of 3,000 rows, each triggered its 5% cutoff on `2.0%` to `7.0%` of clean rows (run once or finite memory). When its target defect was planted (AR(1) `0.3`, linear spread, or quadratic feature), each triggered on `98%` to `100%` of rows. `emit_autocorr` uses the model's `half_life` and resets its lag buffer at `gap_cap` breaks and session changes.

**Why finite-memory `ljung_box` uses Box-Pierce without Ljung-Box's small-sample factor.** The `(n + 2)/(n − l)` multiplier adjusts for the `l` edge rows lacking lag partners in a fixed sample. Under exponential decay, every row except the oldest has partners, so that factor inflates `Q` at small Kish `n`. On iid residuals with 10 lags, Ljung-Box's factor rejected at 5% on `15.8%` of streams at `half_life=10` and `9.7%` at `half_life=20`. Box-Pierce stayed at `4.8%` and `5.7%`, and both agreed at `4.6%` to `6.7%` for half-lives 50 to 200. Run once, Ljung-Box held `5.3%` to `7.7%` from 30 to 1,000 rows where Box-Pierce dropped to `2.7%` at 30 rows, so the run-once form retains `(n + 2)/(n − l)`.

**Under an `h`-row forward horizon, `ljung_box` shifts to lags `h` through `h + L − 1`.** Lags `1` to `h − 1` reflect overlap by construction: unshifted `Q` triggered on `61%` of clean 5-row look-ahead streams versus `6.0%` to `6.7%` shifted. The horizon comes from `embargo` (unclocked) or `horizon_rows` (clocked, see [Can its t be trusted?](#can-its-t-be-trusted)). Under a horizon on the clock, `ljung_box` is null ([The horizon on a clock](#the-horizon-on-a-clock)). Under a declared horizon, `breusch_pagan` and `ramsey_reset` switch to horizon-aware HAC Wald tests (`hac_kernel="truncated"` floored by Bartlett at `2h`, see [The window under a horizon](#the-window-under-a-horizon)). That cuts false alarms alongside an AR(1) `0.95` feature from `38%` and `39%` down to `4.7%` and `5.2%`.

**Know each test's blind spots.** Breusch-Pagan tests linear dependence of `resid²` on features and misses symmetric variance such as `|x0|`. In [Find what a model misses](how-to/find-what-the-model-misses.md), replacing `exp(0.5 x0)` with `0.5 + |x0|` left Breusch-Pagan at median `3.0` (below `chi2(2)`'s `5.99`). By contrast, `ramsey_reset` — whose `pred²` carries `x0²` — caught it at `7.7`, and `emit_white` tests squared terms directly. Ljung-Box detects autocorrelation only within its configured lag window, and RESET misses nonlinearity in features carrying near-zero weight in `pred`. See [Find what a model misses](how-to/find-what-the-model-misses.md) for runnable recipes planting and fixing each defect.

## Are its tails heavy?

**Heavy tails shift the false-alarm rate of every residual threshold, so measure residual kurtosis before tuning detectors.** A detector calibrated on Gaussian errors fires frequently on fat-tailed noise even when nothing has broken.

| property | `emit_tails` |
|---|---|
| fields | `skew_<t>`, `kurtosis_<t>` (excess: `0` for Gaussian), `jarque_bera_<t>` |
| input | recursive residuals `resid / error_inflation` (or `resid` where leverage is unavailable) |
| statistic | Jarque-Bera (1980) $\frac{n}{6}\bigl(\text{skew}^2 + \text{kurtosis}^2 / 4\bigr)$ at Kish $n$ ($\chi^2(2)$ under Gaussian residuals) |
| memory | `tails_half_life` (defaults to the model's `half_life`); run once (`inf`), matches `scipy.stats`' `skew` and `kurtosis` and statsmodels' `jarque_bera` |
| threshold | `jarque_bera > 5.99` (triggered on `4.7%` to `5.0%` of Gaussian rows across 200 streams, and 100% of Student-t(5) rows) |
| cost & models | 157 ns per row at 5 features; all linear models |

**Choosing `drift_threshold` from residual kurtosis (uncapped vs. capped Page-Hinkley).** With the default Huber cap (`drift_options={"cap": 4.0}`, `drift_threshold=8.0`), isolated extreme residuals cannot exceed `4` sigmas, holding Gaussian null rates near `0` and Student-t(3) rates to `0.1–1.2` per 100,000 rows across half-lives 50 to 200. When running uncapped (`drift_options={"cap": float("inf")}`), average `kurtosis` across 200 clean streams of 25,000 rows (`half_life=200`, `y = 0.5 + x0 − x1` plus noise, via `scripts/diagnostics_rates.py windowed`) maps directly to `drift` false alarms per 100,000 rows:

| noise | mean `kurtosis` | flags / 100,000 rows at 20 | at 30 | at 50 | at 80 |
|---|---:|---:|---:|---:|---:|
| Gaussian or Student-t (10 or 6 df) | under 3 | 0 | 0 | 0 | 0 |
| Student-t (5 df) | 3.9 | 0.1 | 0 | 0 | 0 |
| Student-t (4 df) | 8.8 | 0.8 | 0.1 | 0 | 0 |
| Student-t (3 df) | 30 | 5.6 | 1.6 | 0.3 | 0.1 |

**`cusum_sq` adapts to tail weight, though not fully.** Instead of assuming the Gaussian variance `2` for `z²`, it feeds `β* − 1`, the shrunk kurtosis less one (`2 + κ` under excess kurtosis `κ`, once measured), into its chi-square degrees of freedom `K' = 2 S₁² / (r (β* − 1) S₂)`. Across the same 200 streams, comparing rheon's output against a manual rebuild using `2` (verified against `studentized` within `1e-11`) shows the false-alarm share for `|cusum_sq| > 3`:

| noise | dividing by `β* − 1` | dividing by 2 |
|---|---:|---:|
| Gaussian | 0.28% | 0.28% |
| Student-t (5 df) | 0.65% | 7.5% |
| Student-t (4 df) | 0.99% | 14% |
| Student-t (3 df) | 1.75% | 30% |

On those same streams, `|cusum| > 3` stayed between `0.27%` and `0.49%`, and `break_wald > 21.1` stayed at or below `0.11%` even at 3 degrees of freedom. The trade-off is power: because squared heavy-tailed residuals are noisy, genuine variance jumps take longer to stand out.

**Average finite-memory kurtosis over a long stable period before reading the table.** For distributions with infinite fourth moment (such as Student-t(3)), point-in-time kurtosis fluctuates heavily — across those 200 streams its median was `11.5` while its mean was `30`. See [Measure heavy tails](how-to/measure-heavy-tails.md) to measure baseline kurtosis, pick `drift_threshold`, and benchmark detectors across a 3× variance jump.

## Which row moved it?

**A single extreme observation can shift regression coefficients more than a thousand normal rows — `influence` isolates it.** Influence combines residual surprise with feature leverage, implementing an online version of Belsley, Kuh, and Welsch's (1980) DFFITS relative to the pre-row fit:

```math
\text{influence} = \frac{v}{s}\sqrt{h}, \qquad h = \text{error\_inflation}^2 - 1
```

Here $h$ is leverage against the prior fit, $v$ is the recursive residual, and $s$ is the prior scale at `influence_half_life`. Squaring `influence` equals the scaled coefficient shift $\Delta b^\top A \Delta b / s^2$ times $1 + h$. Run once without ridge, it matches statsmodels' `OLSInfluence.dffits` on the final row of each prefix to `7e-11` (unlike retrospective in-sample DFFITS, which peeks at future rows). It adds 145 ns per row at 5 features and is supported by `ewridge`, `rls`, and `kalman`. Under `embargo`, a row folds upon release using its original prediction residual and error inflation, measuring its impact on the fit that predicted it. See [Find an influential row](how-to/find-an-influential-row.md) for a complete detection and cleanup workflow.

**Two opt-in companions share `influence_half_life` on `ewridge`, `rls`, and `kalman`:**

- **`emit_cooks_distance` (`cooks_distance_<t>`):** online Cook's (1977) distance $`w e^2 h / \bigl((1 + h)\, p\, s^2\bigr)`$. Written in recursive residual $`v = e / \sqrt{1 + h}`$ and free parameter count $`p`$ (reduced by one per equality constraint), this equals $`v^2 h / (p s^2)`$. Here $`s^2 = \sum \omega v^2 / \sum \omega`$ — the unit-weight error variance under importance weights (differing from statsmodels WLS's $`n - k`$ divisor by mean weight and decay). It adds 16 bytes (two floats) per slot, evaluates zero-weight rows as unit-weight predictions without learning them, and matches statsmodels' `OLSInfluence.cooks_distance` at each prefix's final row when run once without ridge.
- **`emit_dfbetas` (`dfbetas`):** a `List(Float64)` matching `coef`'s layout (unnested as `dfbetas_<t>_<term>`) showing each coefficient's standardized shift caused by that row, always reported in original feature units even under `standardize=True`. Run once without ridge, it matches statsmodels' `OLSInfluence.dfbetas` at each prefix's final row.

**Use the adaptive cutoff `4 · sqrt((k + 1) / weight_sum)` for `k` features rather than a fixed number.** Because average leverage scales as `(k + 1) / weight_sum`, fits with more features or shorter memories produce larger baseline influence. Across half-lives 20 to 1,000 and 2 to 10 features, the 99.9th percentile of clean `|influence|` sat at `2.5` to `3.2` times `sqrt((k + 1) / weight_sum)`. Using `4×` flagged only `0.001%` to `0.014%` of clean rows while catching 100% of planted 6-sigma outliers (1 in 200 rows; cutoff `0.41` at `half_life=200`, `k=2`). By contrast, a fixed `0.5` cutoff falsely flagged `7.3%` of clean rows at `half_life=20`, `k=3`.

## Are its features healthy?

**A frozen or shifted feature feed can silently corrupt a model before residuals show anything wrong.** When an upstream feed stalls and forward-fills a constant value, forgetting models lose information on that slope, and `rls` with a prior (`delta` above 0) lets the coefficient wind up (Åström and Wittenmark 1995; see [Constant and frozen features](DATA-QUALITY.md#constant-and-frozen-features)). `emit_feature_health` monitors input feature moments directly so you catch stalled or drifting feeds early.

| property | `emit_feature_health` |
|---|---|
| fields | `spread_ratio_<feature>`, `mean_shift_<feature>` (one pair per half-life instance and feature, computed before learning each row) |
| tracking | each feature's EW mean and standard deviation at `feature_health_half_life` and 4× that memory |
| statistic | `spread_ratio` = fast std / slow std (steady ~`1`); `mean_shift` = (fast mean − slow mean) / slow std (steady ~`0`) |
| memory | defaults to the fit's memory; refused under `half_life=inf` with no hard window because both memories would equal the full stream |
| thresholds | `spread_ratio` outside `0.5` to `2` flagged 0% of clean rows at `half_life=200` (even AR(1) `0.95`); `\|mean_shift\| > 0.3` caught 100% of 1-sigma shifts within 190 rows (6% of clean AR(1) `0.95` rows; `0.03%` above `0.5`) |
| cost & models | 31 ns per row at 5 features; all linear models with features |

Under `embargo`, feature moments fold upon row release alongside the target, so alerts lag the feed by the embargo duration. On a feed frozen at row 1,500 (`half_life=20`), `spread_ratio` crossed `0.5` at row 1,547 without embargo and row 1,646 under `embargo=100`. See [Check the health of a model's features](how-to/check-feature-health.md) for a worked example catching a freeze ~1,000 rows before `rls` diverges.

**Nonparametric distribution-shift detection (`feature_ks_window_rows`, `feature_ks_recent_rows`).** Independent of `emit_feature_health` — and supported even under `half_life=inf` — these parameters maintain a fixed-size ring buffer of `feature_ks_window_rows` positive-weight observations per feature (capped at 256 KiB per group). Before each row is learned, they emit the exact two-sample Kolmogorov–Smirnov statistic `ks_stat_<feature>` and two-sided p-value `ks_p_<feature>`, comparing the older `feature_ks_window_rows - feature_ks_recent_rows` values against the newest `feature_ks_recent_rows`.

**On the clock (`feature_ks_window_size`, `feature_ks_recent_span`).** The same test over spans of the clock, in clock units or as a duration on a temporal clock. Each row tests the learned rows of age under `feature_ks_recent_span` against the rest of age under `feature_ks_window_size`, read off the rows' exact stamps. A row exactly a span old has left the span, so on the row clock a span of `R` holds the `R − 1` rows before this one. The counts change row by row, so there is no fullness guard: the p-value is exact at every pair of sizes for independent rows, and the smallest a pair can reach is `2 / C(n1 + n2, n1)`. `ks_stat_<feature>` and `ks_p_<feature>` are null only where a sample is empty. `ks_n_ref` and `ks_n_recent` report the two sizes, which `ks_stat` needs to be read: 0.5 at four rows a sample is nothing, at four hundred it is decisive. The rows they hold are checked against `max_state_bytes` as they come, with a warning past half and a refusal at it. In either form, a p-value read on every row of overlapping windows is not a level-alpha test of the stream.

**The test's null is two independent samples, and a persistent feature is not.** The statistic matches scipy's `ks_2samp` to `2e-15` on the same two samples, but serial dependence leaves fewer independent values in each sample than it holds, so the p-value is too small. Take a window of 500 rows, 100 of them recent, and one test per stream on a Gaussian AR(1) feature. `p < 0.05` on `4.3%` of streams when its autocorrelation was `0`, `12%` at `0.3`, `28%` at `0.6`, `70%` at `0.9` and `95%` at `0.98`. For a persistent feature, read `ks_stat` for the size of the shift and treat `ks_p` as a ranking, not as a level.

## Is another model better?

**Valid model comparison uses strictly out-of-sample residuals that neither model has learned from.** rheon supports online accuracy tracking, online grid selection/averaging, formal two-model hypothesis tests, and post-run streaming evaluation:

| purpose | switches or functions | outputs | how-to |
|---|---|---|---|
| running accuracy | `emit_metrics`, `metric_quantiles` | `emit_metrics=True` emits `ic_<t>`, `r2_<t>`, and `hit_rate_<t>`; pass a list to choose any subset of `ic`, `r2`, `hit_rate`, `mae`, `pinball`, `log_loss`, `coverage`, `width`, and `winkler` | |
| online grid selection | `emit_selected`, `emit_averaged` | best-so-far grid point and exponentially weighted ensemble prediction across slots | [Choose among a grid's settings as the stream runs](how-to/choose-among-a-grid-online.md) |
| two-model tests | `rp.eval.diebold_mariano`, `rp.eval.clark_west`, `rp.eval.giacomini_white`, `rp.eval.seqtest`, `rp.eval.mean_seqtest`, `seqtest` spec | unconditional/conditional equal-accuracy tests and anytime-valid sequential evidence | [Compare two models](how-to/compare-two-models.md) |
| post-run evaluation | `rp.eval.metrics`, `window_metrics`, `interval_metrics`, `classification_metrics`, `reliability_bins`, `compare_specs`, `rp.eval.sums` | R², IC, hit rate, MSE, opt-in MAE/pinball/`D²` pinball; interval coverage, mean width, Winkler score, and size-stratified coverage (SSC); binary ROC-AUC, PR-AUC (Average Precision), exact ECE, MCE, Brier, and reliability bins | [Evaluate an output frame](how-to/evaluate-an-output-frame.md) |

**How `hit_rate` handles sign and non-regression targets.** `hit_rate` measures how often prediction and target share the same sign, excluding rows where either equals zero. On strictly positive targets (such as raw price ratios), `hit_rate` stays near `1` and carries no information — center ratios around zero first ([Write a ratio target to sit about zero](how-to/make-a-target-that-looks-ahead.md#write-a-ratio-target-to-sit-about-zero)). On `sgd` with `loss="poisson"`, `hit_rate` is null because positive rates against counts have no sign.

On binary probability models (`sgd`/`ftrl` with `loss="logistic"`, or `glm(family="binomial")`), `pred` is a probability against a `0`/`1` target, so the metric fields take probability definitions:

| field | meaning on binary probability models (`sgd`/`ftrl` with `loss="logistic"`, `glm(family="binomial")`) |
|---|---|
| `hit_rate` | classification accuracy at a `0.5` probability threshold |
| `r2` | Brier skill score relative to the running base rate |
| `ic` | point-biserial correlation between predicted probability and `0`/`1` target |
| `log_loss` | EW binary cross-entropy via `emit_metrics=["log_loss"]` (clipping probabilities at machine epsilon, and a label past 0 or 1 to that end, as the fit learns it); computed post-run via `rp.eval.metrics(..., binary=True)`, which refuses a label that is not `0` or `1` |

**Selecting individual metrics by name.** Passing a list to `emit_metrics` enables any subset of `ic`, `r2`, `hit_rate`, `mae`, `pinball`, `log_loss`, `coverage`, `width`, and `winkler`. `mae` tracks EW mean `|y − pred|`. `pinball` evaluates the model's quantile on `quantile` / `sgd(loss="quantile")` as `pinball_<t>`, or any custom levels in `metric_quantiles` as `pinball_q<τ>_<t>`. `log_loss` is accepted only on binary probability models. `coverage`, `width`, and `winkler` (Winkler 1972) require `conformal`, un-cross inverted bounds with `min`/`max`, and reuse conformal's `coverage*` fields without duplication. Metrics needing full-window distributions — size-stratified coverage (SSC) and `D²` pinball — live exclusively in `rp.eval`.

### Choosing among a grid's settings

`emit_selected` and `emit_averaged` combine multiple slots online using each slot's score — the EW mean of its raw squared out-of-sample errors evaluated at one shared memory, `selection_half_life`. `emit_selected` picks the single leader, while `emit_averaged` blends all slots. Specs with only one slot per target refuse both switches:

| switch | fields (per target) | behavior |
|---|---|---|
| `emit_selected` | `selected_<t>`, `pred_<t>__selected` | picks the ridge, feature set, or half-life with the lowest score among the slots that predict on the row |
| `emit_averaged` | `pred_<t>__averaged` | blends the predicting slots with weights `exp(-eta * (S / S_best - 1))` using each slot's score `S`, the best `S_best`, and `average_eta` (`eta`, default `"auto"`, half the score's weight in rows; `inf` matches `emit_selected`) |

The score folds `S ← (λWS + w e²) / (λW + w)` and `W ← λW + w`, read before the row. A row with no error ages `W` alone. Under `label_clock`, a row learned after newer rows enters at `w * 0.5 ** (age / selection_half_life)`, so the score is the same whatever order the labels came in. **One memory for every slot** cancels the noise two slots' errors share on a row from their difference. At each slot's own half-life that cancellation fails, so the shortest half-life — ranked on the fewest rows — won by noise on 41% of a stationary stream's rows in a five-point grid. The default `selection_half_life` is the geometric mean of the grid's finite half-lives, the grid's center on the log scale (infinite when every half-life is infinite). On a `ridge` or `feature_sets` grid, that equals the model's half-life. Across 10 seeds of 40,000 rows on a half-life grid from 25 to 6,400, geometric-mean selection had an excess squared error over the best fixed slot of `2.8e-4` on steady drift. Each slot's own memory read `153e-4`, the shortest common memory `122e-4`, and the longest `2.9e-4`. When the best half-life alternated every 5,000 rows, geometric-mean selection read `-93e-4`, whereas the longest read `+8.7e-4`.

**`average_eta` defaults to `"auto"` (`R / 2`), where `R ← λR + 1` counts the rows scored by the least-counted slot.** Under forgetting, a slot's log-likelihood is `-(R / 2σ²)` times its mean squared error, so `R / 2` is the posterior weight's natural sharpness. It starts small and stays bounded near `h / (2 ln 2)` at a memory of `h` rows. On the same streams, `R / 4` to `R` sat in a flat optimum. Passing a number overrides `"auto"`. Setting `selection_half_life="own"` ranks each slot on its own `sigma²` at its own half-life with `eta = 1.0` unless given (and `lasso`'s `select_half_life` ranks its path at one common memory). See [Choose among a grid's settings as the stream runs](how-to/choose-among-a-grid-online.md) for when to adapt online versus fixing one setting with `rp.eval.grid_search`.

### Comparing two models

**Diebold-Mariano (1995) tests whether two models have equal average loss.** `rp.eval.diebold_mariano(out, a=, b=)` divides the mean loss differential `d = resid_b² − resid_a²` by its Newey-West standard error. Its default `lags=0` is valid only when differentials are serially uncorrelated. If both models omit a persistent factor, differentials become autocorrelated even when accuracy is identical — at `lags=0`, equally accurate models falsely rejected at 5% on `24%` to `32%` of 200-row and 2,000-row streams. For an `h`-row forward target over `n` rows, choose `lags = min(max(2 h, ceil(1.3 * sqrt(n))), (n - 1) // 4 - 1)`. That bandwidth shrinks Bartlett truncation bias as `n` grows while staying inside the `n > 4 (lags + 1)` gate, below which keys return null to prevent variance collapse. When `lags > 0`, `reference=None` (the default) evaluates p-values against the Kiefer-Vogelsang (2005) fixed-b Bartlett limit law (`reference="fixed-b"`). Under `"fixed-b"`, simulated 5% null rejections stay near `5%` to `8%` across `n = 250` to `2,000` and `h = 5` to `20` (where `reference="normal"` at `2 h` lags rejected `7%` to `15%`). When `lags == 0`, `reference=None` resolves to `"normal"`.

**For nested models, use Clark-West (2007) to remove small-model bias.** When a larger model's extra features have zero true weight, estimating their noisy slopes adds $`(\text{pred}_{\text{small}} - \text{pred}_{\text{big}})^2`$ to its expected squared error, biasing standard Diebold-Mariano toward the smaller model (Clark and McCracken 2001). `rp.eval.clark_west(out, big=, small=)` restores that term and follows the same `reference` default (`"fixed-b"` when `lags > 0`, `"normal"` when `lags == 0`):

```math
\begin{aligned}
f &= \text{resid}_{\text{small}}^2 - \text{resid}_{\text{big}}^2 + (\text{resid}_{\text{big}} - \text{resid}_{\text{small}})^2 \\
\text{cw} &= \frac{\bar{f}\, n}{\sqrt{S}} \qquad \text{(one-sided: } \text{cw} > 1.645 \text{ under normal limit at 5\%)}
\end{aligned}
```

Here `n` counts rows where both models carry residuals, `f̄` is the mean of `f`, and `S` is the Newey-West long-run sum of squares of `f` around `f̄` at `lags`.

**Online tracking via `half_life` vs. sequential betting (`seqtest`).** Passing `half_life` to `diebold_mariano` or `clark_west` emits EW per-row statistics from `min_samples` onward, backed by ~`2.9 · half_life` effective rows. Keep `half_life` much larger than `lags` (at `half_life=5`, `lags=4`, noise crossed `1.96` on `17%` of rows), and remember that peeking at every row inflates fixed-sample 5% rates.

For anytime-valid monitoring you can inspect on every row, use `rp.eval.seqtest` or the `seqtest` model. It bets on the sign of `|resid_b| − |resid_a|` and rejects at 5% the first time `log_e_a ≥ ln 20` ([`seqtest`](models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting)). Note that sign betting tests *which model is closer more often*, not lower MSE — a model with occasional huge errors can win most rows while still having higher MSE. Its 5% guarantee requires conditional sign symmetry given past rows. On 5,000-row streams with AR(1) `0.9` correlated errors, sign streaks pushed `ln 20` false rejections to `61%`–`62%` (vs. `3.6%` on independent errors), so subsample one row per block longer than error memory. See [Compare two models](how-to/compare-two-models.md) for worked nested and sequential comparisons across 200 streams.

**Additional model-comparison tools in `rp.eval`:**

- **`rp.eval.diebold_mariano` options:** supports `loss="squared"|"absolute"|"pinball"|"linex"` (with `quantile` or `linex_a`) and one-sided tests (`alternative="greater"|"less"`, default `"two-sided"`). `reference` defaults to `None` (`"fixed-b"` when `lags > 0`, `"normal"` when `lags == 0`, or explicit `"fixed-b"`, `"normal"`, or `"t"`). Harvey-Leybourne-Newbold (1997) adjustment (`harvey_correction=True`, default `False`) is refused beside `reference="fixed-b"` because fixed-b already accounts for Bartlett's finite-sample bias — pass `reference="t"` or `"normal"` when enabling it.
- **`rp.eval.giacomini_white`:** tests equal *conditional* predictive ability (Giacomini and White 2006) via `E[h_t · d_t] = 0` against instruments `h_t` known at prediction time. Instruments include a constant, `d_{t-horizon}` plus `instrument_lags - 1` prior lags, and optional `instruments` columns. Set `horizon=h` for `h`-row look-ahead targets, since lag-1 differentials share `h - 1` shocks and otherwise trigger 100% false rejection on long streams. `lags` defaults to `None`, resolving to `0` at `horizon=1` and `2 * horizon` when `horizon > 1` (explicit `lags < horizon - 1` emits a warning). At `lags=0` the Wald statistic is read against `χ²(q)`; at positive `lags` its variance is centered and it is read against a scaled `F(q, K)` that widens with `(lags + 1) / n`. It streams statistics and p-values in one pass within `max_state_bytes` (default `256 KiB` per group per target), with optional `half_life` for EW tracking.
- **`rp.eval.mean_seqtest`:** anytime-valid sequential test and confidence sequence for bounded loss differentials (`|d_t| <= bound`) using conjugate-mixture empirical Bernstein bounds (`method="cm_eb"`, Howard et al. 2021) or predictable plug-in betting (`method="betting"`, Waudby-Smith and Ramdas 2024). Because both assume martingale differences, serially correlated or look-ahead differentials reject nearly every true null (`99.8%` on zero-mean AR(1) `0.9` streams) — test one row per block longer than error memory.

### Evaluating an output frame

`rp.eval` summarizes completed runs lazily or in memory: `metrics` (per spec and group), `window_metrics` (per clock window), `interval_metrics` (conformal intervals), `classification_metrics` and `reliability_bins` (binary probabilities), `compare_specs` (multi-spec comparison), and `unpack` (long format).

- **Regression & quantile metrics:** passing `mae=True` or `quantiles=[...]` to `metrics` or `window_metrics` adds `mae`, `pinball_q<τ>`, and `d2_pinball_q<τ>`.
- **Interval metrics:** `rp.eval.interval_metrics` reports `n`, `coverage`, `mean_width`, `winkler` (Winkler 1972), and `ssc` (size-stratified coverage over `ssc_bins` equal-count width bins, Angelopoulos and Bates 2021) for single- or multi-level conformal outputs, supporting `group`, `weight`, and `window_rows`.
- **Binary probability metrics:** `rp.eval.classification_metrics` streams binary probabilities through per-class merging t-digests and exact uniform `[0, 1]` reliability bins to compute `roc_auc`, `pr_auc` (Average Precision), exact `ece`, `mce`, and `brier` in bounded memory per key. It accepts either a bank spec or plain `pred`/`target` columns on a `DataFrame` or `LazyFrame` with bit-for-bit chunk invariance. `rp.eval.reliability_bins` returns the per-bin table alone without building t-digests.
- **Large outputs & combining runs:** pass a lazy query instead of an in-memory frame to evaluate chunk by chunk in bounded memory. Only `interval_metrics` and the `quantiles` option of `metrics`/`window_metrics` materialize target slots. Running sums are centered so high-level targets preserve variance. `merge_sums` combines separate runs identically regardless of split, and `from_sums` turns combined sums into metrics. See [Evaluate an output frame](how-to/evaluate-an-output-frame.md) for runnable examples and when to pass a spec dict instead of its string name.

## Is it ready?

**A model withholds predictions until it has learned enough data to produce reliable numbers, governed by three shared gates plus model-specific seeding and stability checks.** Gates withhold predictions only — models still learn from every valid row during warm-up. See [Warm-up gates](MODELS.md#warm-up-gates) for defaults and [Warm-up and readiness](explanation/warm-up-and-readiness.md) for what each gate measures. Whenever a prediction is withheld, `withheld_reason` (a Polars `Categorical` column sharing one twenty-code list across every spec) records the highest-precedence cause:

| gate or cause | `withheld_reason` |
|---|---|
| `min_settled_frac` | `below_min_settled_frac` |
| `min_weight` | `below_min_weight` |
| `max_error_inflation` (`ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, `kalman`, `lasso`, `glm`, `tobit`) | `above_max_error_inflation` |
| `warm_rows` (`kmeans`, `hmm`, `bocpd`, `half_space_trees` learned bounds, Hoeffding trees, Mondrian forests; `kalman` initial target prior sizing; `garch`, `dcc`, and `dist_fit` startup buffers; `deco` standardizer before exceeding 5 effective rows; `holt` heuristic start) | `below_warm_rows` |
| numerical conditioning (`ewridge` normal equations past the conditioning limit whose fit the running sums show to be over a tenth of a standard error from least squares, or that no added share makes solvable, see [`ewridge`](models/regression.md#ewridge--exponentially-weighted-ridge-regression); `huber`, `quantile`, and `expectile` systems the same way; `krls` kernel system; `gmm` covariance failing Cholesky even with `reg_covar`, which resets from that row) | `ill_conditioned` |
| legacy learning-rate divergence (`sgd` states saved before per-step rate capping, where mean squared step gain exceeded twice mean gain) | `unstable_rate` |
| unidentifiable fit (`garch` or `dcc` likelihood ratio against constant variance/correlation below 0.999 χ², see [`garch`](models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be) and [`dcc`](models/volatility-and-distributions.md#dcc--how-do-the-correlations-move-from-row-to-row); `vector_ar` non-PD moments; `quantile` with too few rows for its least-squares warm-up to predict to within the noise; `isotonic` out-of-bounds with `"nan"`; `krls`, Hoeffding tree, or Mondrian forest before first row or empty window; `hawkes` unexcited terms; `glm` level or linear index past SE ceiling; `gmm` start) | `not_identified` |
| scale-ratio shift (`corrchange`, `kind="monitor"` span where both the correlation statistic and `x̃² − ỹ²` CUSUM crossed critical value, leaving `flag` null) | `scale_ratio_moved` |
| insufficient component separation (`pca` loadings and score, while the gap to a neighbor's variance is not past its sampling error; `gmm` BIC below separation threshold) | `not_separated` |
| extreme tail query (`tdigest` or `ddsketch` quantile outside expected sample range `1/(n + 1)` to `n/(n + 1)`, see [`tdigest`](models/volatility-and-distributions.md#tdigest--where-do-this-columns-quantiles-stand)) | `level_beyond_sample` |
| negative input under variance positivity (`garch` with GARCH/GJR and input below `0`, where `π'x` could turn variance negative; row is treated as weight `0`), or a negative count under `ew_class`'s `likelihood="multinomial"` or `"complement"` (treated the same way) | `feature_negative` |
| a feature that is not a category under `ew_class`'s `likelihood="categorical"` (not a whole number from `0` to its `n_categories` less `1`; row is treated as weight `0`) | `feature_not_a_category` |
| a series the factors fit exactly (`dynamic_factor` start on a total beside its parts, a copy of a series, or more factors than the panel has) | `series_fitted_exactly` |
| non-positive multiplicative target (`holt` with multiplicative seasonality when target, level, or seasonal factor falls to `0` or below — prediction stands, row is not learned) | `target_not_positive` |
| unconverged initialization (`gmm` buffer refit shifting log-likelihood by more than `3 p / n` for `p` parameters and effective size `n`; `garch`, `dcc`, or `dist_fit` start above Newton-decrement tolerance) | `not_converged` |
| initialization buffer cap (`gmm` buffer hitting `max_state_bytes` before starting, never forced) | `above_max_state_bytes` |
| link-domain overflow or crossed limits (`glm` prediction outside its inverse-link range, or `tobit` lower limit at or above upper limit) | `outside_link_range` |
| boundary or unstable start (`sarima` boundary parameter, or unstable `dynamic_factor` start VAR) | `on_bound` |
| collapsed quantile bucket (`ddsketch` quantile query landing inside a collapsed tail or center bucket) | `level_collapsed` |
| inherited label-time window (a windowed model under `label_clock` loaded from an earlier release's state whose window still holds rows kept by label time) | `inherited_label_window` |

Reasons are checked and reported in this precedence order. `max_error_inflation` defaults to `sqrt(2)` on `ewridge`, `ar`, `vector_ar`, `hawkes`, `tobit`, `rls`, and linear-Gaussian `kalman` (off elsewhere). `emit_error_inflation` outputs each row's own `error_inflation_<t>`, which grows whenever a row projects onto an under-explored feature direction. On `rls` and `kalman` the default gate counts the rows since the fit started and stays open once passed, so a row can be served while that field, or the summary's `error_inflation`, is above the limit.

**Unreachable `min_weight` triggers a `ReadinessWarning`.** Under exponential decay, accumulated weight approaches a steady-state ceiling where each new row only offsets prior decay. For weight-`w` rows spaced `d` clock units apart, that ceiling equals `w / (1 − 2^(−d / half_life))` — roughly `7.7` for unit weights one clock unit apart at `half_life=5`. Because denser or heavier future rows can lift the ceiling, warnings project from rows seen so far rather than guaranteeing permanence. If a target stops arriving on rows (all nulls), its weight decays toward `0`: comparing target weight against overall `weight_sum` identifies whether rows have stopped carrying that target. Once the model reaches 95% of steady state and the gate still withholds every row for one additional half-life, the bank emits a `ReadinessWarning` naming the gate and affected target:

| condition detected | warning details | action |
|---|---|---|
| target present on every row with projectable ceiling | projected ceiling (rounded down) and minimum `half_life` (or `lam`) needed to clear the floor (`min_weight`, or `2` for `ew_cov`) | lower `min_weight` below ceiling, or increase `half_life` (or `lam`) above the quoted threshold |
| sparse target where full-coverage rows would clear the floor | no numeric ceiling (target weight decays on every row missing it) | verify target values are reaching the model (`rls` learns a row only when all targets are non-null) |
| sparse target where even full-coverage rows fall short | projected full-coverage ceiling (rounded down) and required `half_life` (or `lam`) | lower `min_weight` or increase `half_life`/`lam`, and verify target availability |
| zero learned rows with non-null target and positive weight | no numeric ceiling (no weight to project from) | verify non-null targets and positive weights reach the model |
| highly uneven row weights preventing projection | no numeric ceiling | lower `min_weight`, or increase `half_life` (or `lam`) |
| hard window (`window_size`) capping weight alongside decay | no numeric ceiling | lower `min_weight`, or increase `half_life` (`lam`) or `window_size` |

Because `ew_cov` requires weight at least `2` to estimate covariance, it lifts any lower `min_weight` to `2` and does not suggest lowering `min_weight` below `2`.

**`bank.last_row(at=now)` and `bank.groups(at=now)` ask the question of a group between rows.** They add `ready`, whether a row of the group at clock `now` would clear every gate above that reads no feature, and `age`, `now` less the group's `clock_last`. `ready` reads the weight the group holds, which is the weight the next row's own gate reads. It does not decay to `now`, so a decayed model is as ready after a long gap as before it. A hard window in clock units (`window_size`) is cut at `now`. The gates that read the row's own features are left to `bank.predict`. See [Inspect a bank](how-to/inspect-a-bank.md).

**`max_error_inflation` warns similarly if the model never reaches enough rows to fit.** On `ewridge`, `ar`, `vector_ar` and `hawkes` the statistic is `sqrt(1 + p / (n_kish − p − 1))` for `p` coefficients, infinite until Kish's size `n_kish = (Σw)² / Σw²` passes `p + 1`. It is at or under the gate `g` once Kish's size reaches `p + 1 + p / (g² − 1)` (23 for 11 coefficients at `sqrt(2)`). Under decay `n_kish` tops out near `(1 + λ) / (1 − λ)` for a per-row factor `λ`. At the same 95% + 1 half-life mark, the bank reports both figures, the ceiling at the decay (on a clock, at the row rate seen so far) and the `half_life` (or `lam`) that lifts it past the size needed (rounded up). Kish's size is a count whatever the weights' scale, so weights of `1e-3` read as rows do. A stream too uneven to project omits the figures. Under `error_inflation_form="in_sample"` the statistic is `sqrt(1 + edf / n_kish)`, infinite until `weight_sum` reaches one row per coefficient (or `min_weight`), and the notice reports the projected `weight_sum` ceiling (rounded down) and the `half_life` (or `lam`) needed, omitting both on uneven weights. Zero-weight rows neither advance the clock nor trigger warnings, and target nulls do not affect `weight_sum`. Without a clock column, rows at distinct whole ages never pass that ceiling, and a hard window of `W` rows holds at most `W`. A spec whose ceiling is at or below the size needed is then told at its first learning call, before any row: ten features at `half_life=5` reach at most 14.5 of the 23 they need. That warning gives each setting that would open the gate with its figure. With a clock column many rows can share a clock value, so nothing bounds the size before the rows arrive, and only the notice above speaks. See [Decide when a model is ready](how-to/decide-when-a-model-is-ready.md) for runnable warm-up examples. `rls` and `kalman` give neither notice: their gate counts rows without aging them, so no `half_life` keeps it shut. Weights that grow by more than about $1/e$ a row without end do, for $e$ coefficients and no decay, and by less under one ([the noise gate](explanation/warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise)).

## How wide is its error?

**Four online diagnostics quantify prediction uncertainty before each row is learned**, letting you serve error bands alongside every prediction ([Put an interval on a prediction](how-to/put-an-interval-on-a-prediction.md)):

| field | meaning | distributional assumption |
|---|---|---|
| `sigma_<t>` (`emit_sigma`) | EW standard deviation of out-of-sample residuals at the model's `half_life`; on `ewridge`, `ar` and `vector_ar`, `eps · sqrt(S)` with `S` the EW mean of each squared residual over its row's `eps² = 1 + p / (n_kish − p − 1)` and `eps` the row's own | none for `sigma`; `pred ± z · sigma` assumes Gaussian residuals |
| `zscore_<t>` (`emit_zscore`) | `resid / sigma` (standardized surprise in recent error units) | same as `sigma` |
| `abs_resid_q<p>_<t>` (`resid_quantiles`) | EW quantile of `\|resid\|` at level `p` via decaying DDSketch per slot (within `0.78%` of exact weighted quantile) | none |
| `lo_<t>`, `hi_<t>`, `coverage_<t>` (or `*_c<lvl>_<t>` for lists) (`conformal`, `conformal_symmetric`) | adaptive symmetric or asymmetric prediction intervals targeting requested coverage plus realized coverage | none |
| `conformal_p_<t>` (`emit_conformal_p`) | standalone out-of-sample conformal p-value of `\|resid\| / sigma` against a ring buffer | exchangeability over the ring window |

`sigma`'s weight decays on every row the model sees — including rows with no prediction — so gaps decay cleanly across the clock (while zero-weight rows do not advance the clock). Under `window_size`, `sigma` tracks the hard window just like the fit. **The rows a readiness gate withholds are folded, and the rows the model itself refuses are not.** `min_weight`, `max_error_inflation` and `min_settled_frac` withhold output only. The fit has a prediction for such a row, so its error joins `sigma`, `drift` and the scores behind `emit_selected` and `emit_averaged`. What is a multiple of `sigma` (`zscore`'s scale, the conformal bounds `m · sigma`) follows it. A row the model refuses, such as a `glm` row past `max_se` (`not_identified`), has no prediction to take an error from. It joins none of them, even while the model is also under `min_weight`. Such a fit can predict any value: on one simulated Poisson stream (6 features, half-life 100) it gave 6 billion on the third row, where the true mean was 0.8. Folding that error would have held `sigma` at more than ten times its reading on 4,010 of the rows served later.

A young fit's residual carries its estimation error, on average `eps` times the noise, so a raw mean reads the noise high through the warm-up and a raised gate does not clean it. On `ewridge`, `ar` and `vector_ar` each residual is folded over its row's deflator `eps`, left out where `eps` is infinite (Kish's size not above `p + 1`), and `sigma` reads `eps · sqrt(S)`. Where `eps` is steady it cancels, so a stream in its steady state reads what the raw mean did. With no decay and equal weights, `eps²` is exactly the mean of a fresh row's error variance over the noise's (Gaussian features), so `S` reads the noise from the first fit. Under `error_inflation_form="in_sample"` the mean is raw, and `ewridge` skips folding below one row per unknown, where the system is underdetermined. Each switch adds under 25 ns per row and is supported by all linear models.

### Conformal intervals

**`conformal` adapts a scale multiplier on `|resid| / sigma` so long-run empirical coverage converges to the requested level without distributional assumptions.** Each interval spans `pred ± m · sigma`. On a miss, `m` increases by `conformal_rate · coverage`. On a hit, it decreases by `conformal_rate · (1 − coverage)`. This implements Angelopoulos, Candès, and Tibshirani's (2023) quantile-tracking control directly on scale-free `|resid| / sigma`, bringing online conformal prediction (Vovk, Gammerman, and Shafer 2005) to streaming models with no held-out calibration set.

**Initializing `m` at the Gaussian quantile (`1.645` for 90%) lets intervals track shrinking warm-up errors immediately.** Intervals begin right after the first residual. While the fit improves and `sigma` shrinks, `pred ± m · sigma` narrows at once while `m` only tracks slow tail-shape adjustments. Tracking raw width directly starts far too wide. On a delayed stream (50 to 300 rows late), a direct width tracker opened at 5× steady width and needed 7,000 rows to stabilize. Multiplier tracking achieved `90.6%` coverage on rows 1,000 to 2,000.

**Row weights and arrival density.** With a `weight` column, each adjustment scales by row weight divided by mean weight so heavy misses move `m` proportionally (unweighted row coverage can sit slightly off target). Under `label_clock`, a row learned after newer rows adjusts `m` by its own weight, undiminished by the decay it has already taken. An adjustment that shrank with the delay would count early misses for more than late ones, and coverage would drift off target wherever a label's delay goes with its error. The decay does count in the mean weight, so on equal weights every row steps by exactly `conformal_rate`. Steps apply once per predicted row, so intervals adapt faster in wall-clock time during busy stretches. The spec builders default `conformal_rate` to `"auto"` under `embargo`, `label_clock`, or a formula target. `"auto"` uses a step of `0.05` while no row waits, which covers every row of a spec without delayed targets. A bank saved by release 2.1.0 or before without the key keeps the fixed `0.05`.

**Under delayed feedback (`embargo` or `label_clock`), `"auto"`, the default, shrinks the step.** When `n` rows are waiting in flight for their targets, every in-flight row receives an interval using the old multiplier, creating an `n`-step delayed feedback loop. Each step shifts miss rate by roughly `conformal_rate · g`, where `g` is the density of `|Z|` for standard normal `Z` at the target quantile. Its value is `0.64` at 50%, `0.21` at 90%, `0.12` at 95%, and `0.029` at 99%. Feedback stays stable while `conformal_rate · g · n` remains below `0.5` and oscillates past `1.6`, inflating mean width. Using `0.05 / (1 + 0.1 · g · n)` (for 90%: `0.05 / (1 + n / 48)`) restores stability while matching `0.05` bit for bit when `n = 0`.

`"auto"` applies that formula online using the EW mean of in-flight rows per group over the model's `half_life`. Smoothing `n` intentionally prevents rush-hour bias: using instantaneous queue counts shrinks steps right when delays spike (which pushed afternoon 90% flight coverage to `92.1%`). Under constant delay, `"auto"` matches the fixed-`n` formula directly. `"auto"` also withholds its first interval until released targets outnumber pending rows, preventing noisy early spreads from locking in under a small step (zero wait when nothing is pending).

Benchmarked on 2013 NYC flights (327,346 departures, tree arrival-delay residuals evaluated October–December), `"auto"` kept 90% interval half-widths within 4% to 11% of zero-delay baselines:

| feedback timing | pending rows | fixed `0.05` (covered, half-width) | formula rate | formula (covered, half-width) | `"auto"` (covered, half-width) |
|---|---:|---:|---:|---:|---:|
| immediate | 0 | 90.0%, 44.9 minutes | 0.05 | 90.0%, 44.9 minutes | 90.0%, 44.9 minutes |
| `embargo` of 1 hour | 54 | 90.0%, 48.0 | 0.024 | 90.0%, 46.7 | 90.0%, 46.7 |
| arrival (`label_clock`) | 152 | 90.0%, 65.8 | 0.012 | 90.0%, 50.0 | 90.0%, 50.0 |
| `embargo` of 8 hours | 338 | 90.2%, 203 | 0.0063 | 90.0%, 48.1 | 90.0%, 48.0 |

At 50% coverage under an 8-hour delay, fixed `0.05` oscillated into zero-clamp (`71%` coverage at `134` minutes half-width), whereas `0.0022` hit `50.1%` at `15.5` minutes. Note the trade-off: smaller steps react more slowly to shape shifts that `sigma` does not capture, and no controller can react faster than target arrival. If tail shape shifts faster than your delay, tune `conformal_rate` on prior history via [CALIBRATION.md](CALIBRATION.md). See [Put an interval on a prediction](how-to/put-an-interval-on-a-prediction.md) for runnable comparisons across Gaussian, quantile, and delayed conformal intervals.

**Multi-level and asymmetric intervals.** Passing a sorted list such as `conformal=[0.8, 0.9, 0.95]` tracks independent multipliers per level and outputs `lo_c<lvl>_<t>`, `hi_c<lvl>_<t>`, and `coverage_c<lvl>_<t>` (with `coverage` populated in `output_index`). Offsets are sorted at read time so lower bounds stay non-increasing and upper bounds stay non-decreasing across levels. Setting `conformal_symmetric=False` replaces the single radius multiplier with separate signed trackers: `m_lo` on `−resid / sigma` and `m_hi` on `+resid / sigma`. Each targets tail `alpha / 2` with no zero floor, allowing asymmetric intervals on skewed residuals. If `m_lo + m_hi` falls below `0`, bounds are ordered before output so `lo <= y <= hi` always matches `coverage_<t>`. Both options compose freely with `conformal_rate="auto"`, `embargo`, and `label_clock`.

**Standalone conformal p-values (`emit_conformal_p=True`).** Independent of `conformal`, `emit_conformal_p=True` emits `conformal_p_<t>` against a ring buffer (Tibshirani et al. 2019). It equals the weighted conformal p-value $`\bigl(\sum \omega_i \mathbf{1}\{a_i \ge a_t\} + w_t\bigr) / \bigl(\sum \omega_i + w_t\bigr)`$ for $`a = \lvert \text{resid} \rvert / \sigma`$. Including test weight $`w_t`$ preserves invariance under uniform weight rescaling, reducing to $`(\text{count} + 1) / (n + 1)`$ at unit weights. Zero-weight rows evaluate at the ring's mean weight without entering the ring.

Default ring sizes adapt automatically to the clock and decay:

- **Row clock with finite decay:** `ceil(10 * half_life)` positive-weight rows (minimum `10`, capturing 99.9% of decayed weight, shrunk if needed to fit `max_state_bytes`).
- **Clocked stream with finite decay:** clock span of `10×` the grid's longest half-life (beyond `2^-10` weight).
- **No decay (`inf`):** `1,000` positive-weight rows (`conformal_p_window_rows`).

Set `conformal_p_window_size` explicitly for a custom clock-span ring. Memory stays bounded by `max_state_bytes` (256 KiB default, at most `max_total_bytes`; warns past half and refuses atomically before exceeding the cap).

## Sources

Every theoretical claim on this page not derived empirically here comes from:

| reference | topic |
|---|---|
| Angelopoulos, A. N. and Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. *arXiv:2107.07511*. | size-stratified coverage (`ssc`) in `rp.eval.interval_metrics` |
| Angelopoulos, A. N., Candès, E. J. and Tibshirani, R. J. (2023). Conformal PID control for time series prediction. *Advances in Neural Information Processing Systems* 36. | quantile-tracking step behind `conformal` |
| Åström, K. J. and Wittenmark, B. (1995). *Adaptive Control*, 2nd ed. Addison-Wesley. | estimator windup under exponential forgetting |
| Baena-García, M., del Campo-Ávila, J., Fidalgo, R., Bifet, A., Gavaldà, R. and Morales-Bueno, R. (2006). Early drift detection method. *Fourth International Workshop on Knowledge Discovery from Data Streams*, 77–86. | `drift_kind="eddm"` |
| Bartlett, M. S. (1935). Some aspects of the time-correlation problem in regard to tests of significance. *Journal of the Royal Statistical Society* 98(3), 536–543. | serial-correlation count adjustment in `marginal`'s `t_stat_serial` |
| Belsley, D. A., Kuh, E. and Welsch, R. E. (1980). *Regression Diagnostics*. Wiley. | DFFITS behind `influence` |
| Bifet, A. and Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *Proceedings of the 2007 SIAM International Conference on Data Mining*, 443–448. | `drift_kind="adwin"` |
| Box, G. E. P. and Pierce, D. A. (1970). Distribution of residual autocorrelations in autoregressive-integrated moving average time series models. *Journal of the American Statistical Association* 65(332), 1509–1526. | finite-memory form of `ljung_box` |
| Breusch, T. S. and Pagan, A. R. (1979). A simple test for heteroscedasticity and random coefficient variation. *Econometrica* 47(5), 1287–1294. | `breusch_pagan` |
| Brown, R. L., Durbin, J. and Evans, J. M. (1975). Techniques for testing the constancy of regression relationships over time. *Journal of the Royal Statistical Society, Series B* 37(2), 149–192. | recursive residuals, the CUSUM and the CUSUM of squares, and their boundaries |
| Chu, C.-S. J., Hornik, K. and Kuan, C.-M. (1995). MOSUM tests for parameter constancy. *Biometrika* 82(3), 603–617. | the moving-sum form of the CUSUM |
| Clark, T. E. and McCracken, M. W. (2001). Tests of equal forecast accuracy and encompassing for nested models. *Journal of Econometrics* 105(1), 85–110. | why equal-accuracy tests lean toward the smaller of two nested models |
| Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1), 291–311. | `rp.eval.clark_west` |
| Cook, R. D. (1977). Detection of influential observation in linear regression. *Technometrics* 19(1), 15–18. | `cooks_distance` |
| Dawid, A. P. (1984). Statistical theory: the prequential approach. *Journal of the Royal Statistical Society, Series A* 147(2), 278–292. | judging predictions made before each row is learned |
| Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics* 13(3), 253–263. | `rp.eval.diebold_mariano` |
| Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica* 50(4), 987–1007. | `arch_lm` |
| Gama, J., Medas, P., Castillo, G. and Rodrigues, P. (2004). Learning with drift detection. *Advances in Artificial Intelligence – SBIA 2004*, Lecture Notes in Computer Science 3171, 286–295. Springer. | `drift_kind="ddm"` |
| Giacomini, R. and White, H. (2006). Tests of conditional predictive ability. *Econometrica* 74(6), 1545–1578. | `rp.eval.giacomini_white` |
| Hansen, L. P. and Hodrick, R. J. (1980). *Journal of Political Economy* 88(5), 829–853. | the truncated window under a horizon (`hac_kernel`) |
| Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting* 13(2), 281–291. | `harvey_correction=True` in `rp.eval.diebold_mariano` |
| Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests. *Biometrika* 58(3), 509–523. | the Page-Hinkley detector behind `drift` |
| Howard, S. R., Ramdas, A., McAuliffe, J. and Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics* 49(2), 1055–1080. | `method="cm_eb"` in `rp.eval.mean_seqtest` |
| Jarque, C. M. and Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters* 6(3), 255–259. | `jarque_bera` |
| Kish, L. (1965). *Survey Sampling*. Wiley. | the Kish count of unequal weights |
| Koenker, R. (1981). A note on studentizing a test for heteroscedasticity. *Journal of Econometrics* 17(1), 107–112. | the `n R²` form of `breusch_pagan` |
| Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2), 297–303. | `ljung_box` |
| Mincer, J. A. and Zarnowitz, V. (1969). The evaluation of economic forecasts. In *Economic Forecasts and Expectations*, ed. J. A. Mincer, 3–46. NBER. | the calibration regression |
| Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. | `se_coef_hac`, and the variance in `diebold_mariano` and `clark_west` |
| Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41(1/2), 100–115. | the CUSUM detector behind `drift` |
| Raab, C., Heusinger, M. and Schleif, F.-M. (2020). Reactive soft prototype computing for concept drift streams. *Neurocomputing* 416, 340–351. | `drift_kind="kswin"` |
| Ramsey, J. B. (1969). Tests for specification errors in classical linear least-squares regression analysis. *Journal of the Royal Statistical Society, Series B* 31(2), 350–371. | `ramsey_reset` |
| Spiegelhalter, D. J. (1986). Probabilistic prediction in patient management and clinical trials. *Statistics in Medicine* 5(5), 421–433. | `spiegelhalter` |
| Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. | conformal prediction and conformal p-values |
| Waudby-Smith, I. and Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society, Series B* 86(1), 1–27. | `method="betting"` in `rp.eval.mean_seqtest` |
| Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *Journal of the American Statistical Association* 67(337), 187–191. | the Winkler interval score (`winkler`) |
| White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. *Econometrica* 48(4), 817–838. | `se_coef_hc0`, `white` |
