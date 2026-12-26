<!-- kind: explanation -->
# How the diagnostics work

Every streaming model emits predictions, but trusting those predictions prompts separate diagnostic questions: Are predictions properly scaled? Has the underlying relationship broken? Can coefficient t-statistics be trusted? Is the model missing lags or curvature? Would another model perform better, or is the model still warming up?

Each question maps to a [diagnostic](../GLOSSARY.md#fitting-a-model) — either a [switch](../GLOSSARY.md#fitting-a-model) on a [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) that emits fields on every row, or an offline call in `rp.eval` ([DIAGNOSTICS.md](../DIAGNOSTICS.md)). Four principles govern every per-row diagnostic:

- **Strictly out-of-sample:** Every diagnostic reads residuals computed before the model learns each row ([Why every prediction is out-of-sample](out-of-sample.md)).
- **Independent memory:** Each diagnostic maintains its own decay memory, tuned for the bias it measures.
- **Continuous monitoring:** Evaluating a statistic on every row changes how single-row thresholds behave.
- **Explicit overhead:** Each switch adds known per-row work and applies to specific model families ([Which models take each diagnostic](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).

## Run once or windowed

**Run-once tests assume a stationary relationship and a non-decaying fit.** Under those assumptions, classical test statistics follow known null distributions with exact false-alarm rates. Once a model decays past rows to track a moving relationship, the question shifts from global validity to local health: is the fit wrong *now*?

A windowed diagnostic answers that question by computing the same statistic from exponentially decayed moments, substituting Kish's effective sample size for raw row count. Kish's effective sample size measures how many equally weighted rows a set of decayed weights represents (Kish 1965):

```math
n_{\text{kish}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2} = \frac{1 + \lambda}{1 - \lambda} \approx 2.885\,H, \qquad \lambda = 2^{-1/H}
```

The closed form holds for unit-spaced rows under half-life $H$. A 200-row half-life therefore equals about 577 independent rows. Evaluated on clean streams, windowed specification tests and Jarque-Bera tests exceeded their 5% critical values on 2% to 7% of rows, matching their run-once calibration.

**By default, each diagnostic matches the model's memory so it judges the active fit rather than forgotten history.** Override any diagnostic's half-life via its dedicated parameter (such as `calibration_half_life`), or pass `inf` to run once across the entire stream ([One memory per diagnostic](../DIAGNOSTICS.md#one-memory-per-diagnostic-run-once-or-windowed)). Under a [hard window](../GLOSSARY.md#fitting-a-model), diagnostics default to the exponential half-life matching the window's Kish size. Beside `window_size=400` without decay across 200 streams, windowed `se_coef_hc0` estimated the true slope spread as 0.0495 versus 0.0498 realized, whereas run-once memory read one-third of it. On 30 clean streams beside `window_size=100`, windowed `ramsey_reset` exceeded its 5% critical value on 4.8% of rows, versus 51% when run once.

**Calibration defaults to four times the model's memory because a decaying fit partially absorbs its own miscalibration.** A calibration slope of 0.7 (regressing the target on the prediction) means predictions are 43% too large ($1 / 0.7 \approx 1.43$). As the model learns over one half-life, it drifts halfway toward the truth, erasing half the error from residuals measured over that same half-life. On a miscalibrated fit (slope 0.7), the calibration test exceeded its 5% critical value on just 5% of rows at 1× model memory, 42% at 4× memory, and 89% run once. On well-calibrated fits, false alarms stayed low: 0.3% to 0.6% at 1× memory and 0% to 0.3% at 4×. Calibration therefore defaults to 4× model memory, while other diagnostics default to 1×.

**Shorter diagnostic memories detect shifts faster but lose power against small effects.** A windowed statistic reacts within roughly one half-life, so detection delay scales directly with its memory. At the same time, a smaller `n_kish` shrinks test statistics for a given effect size, letting subtle shifts stay below threshold. Across 200 streams of 3,000 rows where the intercept shifted by 0.5 noise standard deviations at row 1,500, a 200-row CUSUM flagged every break within 100 rows. A run-once CUSUM had a median delay of 244 rows.

When a genuine regime shift arrives, windowed break tests (`break_wald`), adaptive conformal intervals, and Bayesian changepoint monitoring (`bocpd`'s `run_mode` and `p_change`) respond together ([Detect a break](../how-to/detect-a-break.md)):

![Streaming regime-break monitoring with ewridge break_wald, conformal width, and bocpd](../assets/regime-break-monitoring.svg)

## When a diagnostic starts to read

Diagnostics fold a row only once the model is [ready](../GLOSSARY.md#warm-up-and-readiness). For decaying models, diagnostics also wait until the stream reaches 95% of steady state along the model's longest finite memory ([One memory per diagnostic](../DIAGNOSTICS.md#one-memory-per-diagnostic-run-once-or-windowed)). Only the bread matrix of robust standard errors folds earlier — taking every learned row because the coefficients depend on all of them, while the residual meat still waits ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)).

**Waiting for the longest memory keeps warm-up bias from masquerading as a structural break.** Residuals produced before the slowest state approaches steady state carry systematic warm-up bias. Across 20 clean streams at half-life 200, starting `holt`'s CUSUM as soon as its level reached readiness gave a CUSUM spread of 2.7 and exceeded 3 on 28% of the next 2,000 rows. Waiting for its trend (whose default half-life is 4× the level's) brought the spread down to 0.74 with zero exceedances.

**Readiness warnings track the model's primary `half_life`, so they surface problems well before diagnostics activate.** `settled_frac`, `min_settled_frac`, `summary()`, and [gate](../GLOSSARY.md#warm-up-and-readiness) warnings project steady-state weight ($1 / (1 - \lambda^d)$ for clock step $d$, with $\lambda = 2^{-1/H}$) and the [noise gate](warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise) `error_inflation` along `half_life`. On `holt` with `half_life=50` (and default trend half-life 200), the level reaches 95% of steady state at row 218. A `min_weight` above the 72.6 ceiling triggers a warning one half-life later at row 268, long before `cusum` emits its first value at row 878 (past the trend's 95% mark at row 866).

**Models initialized far from the target level carry warm-up bias across many half-lives.** `kalman`, and `rls` with a prior (`delta` above 0), start the intercept from a prior at 0, so a target centered at 5,000 produces initial residuals thousands of standard deviations wide. On `rls` at `delta=1` and half-life 50, folding from the first prediction pushed Jarque-Bera past its 5% value on 81% of rows 1,000 to 2,000 (20 to 40 half-lives in) and calibration on 100%. Waiting for readiness cut those rates to 4.9% and 24%. What remains is genuine prior bias fading exponentially: at half-life 200, that `rls`'s mean residual still sat at +2.1 noise standard deviations over rows 400 to 1,000 and +0.16 over rows 1,000 to 2,000. Calibration and CUSUM rightly flag that remaining drift. `rls` at its default has no prior, and none of this bias. Because `kalman` sizes its prior from early rows, from row 1,000 onward it behaved identically at level 5,000 and level 0 (5% exceedances of 0.1% to 8.9%).

**Non-decaying models never reach a steady state, so set `min_weight` to several rows per coefficient before using run-once diagnostics.** A three-parameter fit on three rows emits noisy predictions whose residuals remain inside a run-once statistic permanently. Across 40 clean 6,000-row streams with `ewridge` (`half_life=float("inf")`), run-once `ramsey_reset` exceeded its 5% value on 26% of rows past row 2,000 at default `min_weight=0`. Setting `min_weight=10` cut that rate to 2.6% (and cut calibration from 19% to 9.4%). Beside a decaying fit at half-life 200, run-once `ramsey_reset` exceeded on 25.8% of rows 1,000 to 3,000 when folding from the first prediction, versus 4.8% from readiness.

## Reading a statistic that is read on every row

**Across many streams a windowed test exceeds its 5% threshold on ~5% of rows, yet on any single stream that share can range from 0% to 20%.** Consecutive rows share nearly identical underlying moments, so exceedances cluster in long runs rather than independent spikes. Across 40 clean streams, Ljung-Box at a 1,000-row memory exceeded its 5% threshold on 4.2% of rows overall, spanning 0% to 20% on individual streams. Judge health by a statistic's median over a stretch or how long it stays past threshold rather than a single flagged row.

## Checking a fit stage by stage

Multi-stage pipelines — such as feeding a fair-value model's residual as a feature into a second regression — should be diagnosed stage by stage. Each stage needs the checks matching its own risks ([Check each stage with the diagnostics it asks for](../how-to/check-a-two-stage-fit.md#check-each-stage-with-the-diagnostics-it-asks-for)).

**Stage-1 residuals work as stage-2 features because they are out-of-sample.** Each row's residual uses a prediction made before the model learns that row, so it contains zero lookahead and is available when the row arrives.

**Stage-1 estimation noise attenuates stage-2 slopes toward zero.** Feeding a noisy residual into stage 2 introduces errors-in-variables attenuation, shrinking least-squares slopes toward zero. In the worked two-stage recipe, a planted coefficient of −0.490 estimates near −0.450.

**Calibration checks whether stage-2 predictions need rescaling.** Following Mincer and Zarnowitz (1969), regressing the target on the prediction yields a slope near 1 when predictions are well scaled. A run-once calibration retains every early post-readiness row from a noisy stage-2 fit, keeping the slope biased long after the fit improves. Set a finite `calibration_half_life` to measure current scaling cleanly.

**Overlapping forward-looking targets require overlap-robust HAC standard errors.** When two rows lie closer than a target's lookahead window, their targets share future price moves and produce autocorrelated residuals. Against a slowly moving feature, naive t-statistics inflate by up to $\sqrt{h}$ on a flat $h$-row window, making pure noise look significant (exponentially weighted forward targets overlap less, reducing that factor). Enable `se_coef_hac` with `horizon_rows` to weight every overlap lag in full (`hac_kernel="truncated"`, floored by Newey and West 1987 over $2h$ lags) for both coefficient standard errors and calibration Wald tests ([Check a coefficient's standard error](../how-to/check-standard-errors.md)).

## Sources

Windowed sample sizes, calibration regressions, and overlap-adjusted standard errors draw on three references:

| source | for |
|---|---|
| Kish, L. (1965). *Survey Sampling*. Wiley. | effective sample size under unequal weights |
| Mincer, J. A. and Zarnowitz, V. (1969). The evaluation of economic forecasts. In *Economic Forecasts and Expectations*, ed. J. A. Mincer, 3–46. NBER. | calibration regression |
| Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. | HAC standard errors (`se_coef_hac`) |
