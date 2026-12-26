<!-- kind: explanation -->
# How the data quality checks work

A streaming model fits whatever numbers arrive in its input columns. It cannot tell on its own that `-999` represents a missing reading, that a quote feed froze and repeated its last value, or that a column holds raw price levels where returns were intended. Each flaw enters the fit as if it were a valid measurement, distorting coefficients in ways raw predictions rarely expose. This guide explains how `bank.check()` inspects a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) with zero extra pass overhead and why each detected issue degrades a fit.

For the full catalog of findings, thresholds, and Polars remedies, see [DATA-QUALITY.md](../DATA-QUALITY.md). To run checks alongside your own pipeline, see [Check a stream's data quality](../how-to/check-data-quality.md).

## What the check reads

**`check()` adds zero overhead to a run because it inspects only statistics the bank already retains.** Specifically, it reads per-spec counts, settings, and each group's final row (`summary()`, `describe()`, `solve_failures()`, and `last_row()`), the [Gram](../GLOSSARY.md#fitting-a-model) matrices of `ewridge`, `lasso`, and `ew_cov`, and the pairwise moments of `marginal`. Reloading a bank from a [state file](../GLOSSARY.md#saving-and-serving) produces the exact same findings, and chunking never alters them. Call `check()` after an exploratory pass before trusting a fit. Note that groups closed under `group_close` have already left the bank, so `check()` evaluates only open groups, and an audit spec rejects `group_close`.

**An audit spec tracks raw-stream properties that models discard.** Regular models skip rows containing null features and never record what was skipped. Adding [`rheon.spec.audit`](../models/covariance-and-moments.md#audit--what-a-streams-columns-hold) learns nothing; instead, it inspects every row to separate nulls, NaNs, and infinities, and tracks repeated values, flat runs, random-walk persistence, heavy tails, duplicate columns, and clock spacing. Memory stays bounded regardless of stream length: roughly 14 KiB per column plus 72 bytes per column pair in each group. Run an audit spec standalone during exploration or alongside models in the same pass. Without an audit spec in the bank, `check()` cannot report sentinels, frozen feeds, discrete low-cardinality columns, random walks, heavy tails, duplicate columns, or clock-spacing issues.

**Every threshold balances detection against false alarms.** Each threshold was calibrated on seeded streams of clean shapes and on the same streams with planted defects ([How the checks work](../DATA-QUALITY.md#how-the-checks-work)).

## Why each finding harms a fit

Each finding reported by `check()` reflects a concrete statistical or numerical failure mode when a model treats flawed rows as ordinary measurements. [DATA-QUALITY.md](../DATA-QUALITY.md) lists affected models and Polars fixes for every code.

### Nulls: when skipping a row is safe

**Skipping incomplete rows stays unbiased whenever missingness does not depend on the target.** Following Rubin (1976), gaps fall into three patterns: *missing completely at random* (independent of all variables), *missing at random* (dependent only on observed values), and *missing not at random* (dependent on the unobserved value). Dropping every row with a null feature — known as *listwise deletion* — cuts across those categories cleanly for regression. Its slopes stay unbiased whenever the probability of missingness is independent of the target given the features, even when missingness depends on the missing feature's own value (Little 1992; Allison 2001). The only penalty is higher variance from fewer rows. When missingness depends on the target, slopes become biased, and no feature-only fill can repair them; only target-conditioned imputation fixes that bias, which rheon does not provide.

In simulated regressions with 30% missing rows and 0.5 feature correlation, listwise deletion stayed within 0.2 standard errors when missingness depended on another feature or on the feature itself. When missingness depended on `y`, slopes drifted by 4.5 standard errors of the full-data estimate.

**Never fill missing features with a running mean.** Substituting a running mean injects flat values that carry zero variation. The filled column's slope shrinks toward zero while correlated features absorb its omitted-variable bias. On those same simulated regressions, running-mean fills biased slopes by 0.4 to 6 standard errors in regimes where listwise deletion remained unbiased. Forward filling creates the same attenuation plus staleness error. Forward-fill a column only when the physical value truly persists until the next update (such as a standing market quote, where the carried value *is* the current observation).

**Pairwise Grams keep more rows, but rheon omits them because they fail both statistically and numerically.** Accumulating each column pair over the rows where both columns are present loses fewer observations than listwise deletion. Yet on the same simulated regressions, pairwise Grams suffered 0.6 to 19 standard errors of bias whenever missingness depended on another feature, on the feature itself, or on `y`. At 30% missingness and 0.9 feature correlation, bias reached −4.6 (dependent on another feature), −5.8 (dependent on itself), and −14.2 (dependent on `y`), whereas listwise deletion stayed unbiased in the first two cases.

Worse, a pairwise matrix does not correspond to any single set of rows and need not be positive semi-definite. Across wide correlated tests (20 to 200 columns, 0.9 correlation, 30% missing per column), pairwise Grams turned indefinite in 62% to 100% of cases. Ridge-like stabilization removed no bias, and the [noise gate](warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise) missed the breakdown (`error_inflation` read 1.03 to 1.05 against 13.5 realized).

Pairwise Grams also ran 3.6 to 6.1× slower per row and used 1.5 to 3.5× more state. They helped only when data was missing completely at random across so many columns that listwise deletion left zero complete rows. Online expectation-maximization — the one method that measured unbiased under observed-value missingness — is not implemented.

### A sentinel erases a slope

**A sentinel value on just 5% of rows can collapse an estimated slope.** A regression slope equals covariance with the target divided by feature variance. While rheon automatically treats extreme magnitudes above `1e100` (and nonzero weights below `1e-100`) as missing, in-range sentinels such as `-999` enter the model normally. On a unit-variance feature, `-999` on 5% of rows inflates variance by $0.05 \times 999^2 \approx 50{,}000$ while adding almost nothing to covariance because sentinel placement is unrelated to the target. The fitted slope collapses by roughly a factor of 50,000.

### A frozen feature winds up `rls`

**With a prior, `rls` loses the slope of any feature stuck at a constant value.** This concerns `rls` with a `delta` above 0. At its default, `delta = 0`, rounding is kept out of a direction the rows do not excite, and the slope stays where it was ([`rls`](../models/regression.md#rls--recursive-least-squares)). `rls` maintains $A$, the decayed sum of $z z^\top$ (where $z$ stacks the intercept 1 and the features), and decays its prior `delta` alongside it. While a feature stays fixed at $c$, every new row adds information strictly along $(1, c)$ — the direction of $\text{intercept} + c \cdot \text{slope}$. Information separating the slope from the intercept decays away on every step with nothing renewing it. Once that orthogonal component falls below floating-point rounding, rounding dictates the slope and it drifts wildly, a failure known in adaptive control as *estimator windup* (Åström and Wittenmark 1995). Predictions remain accurate while the feature stays frozen because only $\text{intercept} + c \cdot \text{slope}$ matters, then blow up the instant the feature moves again.

Stabilized forgetting rules that place a floor under $A$ (Kulhavý and Zarrop 1993) were benchmarked and not adopted. In `rls`'s uncentered coordinates, a matrix floor acts like a ridge whose bias grows with the square of the feature level (see [`rls`](../models/regression.md#rls--recursive-least-squares) for measurements).

### A level far above its spread

**Large offsets erode floating-point precision in uncentered models.** An IEEE-754 double holds 53 bits of significand (~16 decimal digits). A feature at level $L$ with spread $s$ spends $\log_{10}(L/s)$ digits representing the level, leaving roughly $16 - \log_{10}(L/s)$ digits for variation (Goldberg 1991). Naive sum-form variance ($\frac{1}{n}\sum_i x_i^2 - \bar{x}^2$) subtracts two large numbers sharing their first $2\log_{10}(L/s)$ digits, wiping out precision (Chan, Golub, and LeVeque 1983). Centered models in rheon avoid level cancellation by keeping compensated running means (pairs of doubles) and accumulating centered co-moments. For uncentered models, subtracting any rough origin near $L$ restores full precision because accuracy depends only on $\lvert x - \text{origin} \rvert / s$.

**Large offsets also distort a prior given to `rls`.** At its default `rls` has none, and a level costs it only the digits above. In uncentered coordinates, a feature at level $L$ aligns almost colinearly with the intercept's column of ones. Separating slope from intercept carries information of only $n s^2 / L^2$ after $n$ rows. With `delta` above 0, `rls` starts with the prior $\delta I$, and an undecayed prior outweighs data along that direction once $L/s$ exceeds roughly $\sqrt{n / \delta}$, pinning the slope near zero. At `delta = 1` over 20,000 rows without decay, a level of 100 spreads dropped $R^2$ from 0.51 to 0.42, and 1,000 spreads collapsed it to 0.015; setting `delta=1e-6` restored 0.51 for both. Under decay, the prior fades with the sums, so `rls` matched `ewridge` at half-lives of 20 and 200. On short runs with long half-lives, residual prior weight still hurts: over 2,000 rows at half-life 200 (leaving one-thousandth of `delta` beside weight 289), a level of 10,000 spreads cut 0.16 from final-decile $R^2$. That is why `check()` evaluates `rls` using remaining prior weight relative to held weight rather than level alone ([A level far above its spread](../DATA-QUALITY.md#a-level-far-above-its-spread-and-scales-apart)).

**First-order gradient models depend on matched feature scales when standardization is turned off.** `sgd`, `pa`, and `ftrl` step along the gradient on every row, so each defaults to `standardize=True`. Without standardization, least mean squares converges only when the step size stays below $2 / \lambda_{\max}$ (the largest eigenvalue of $\mathbb{E}[z z^\top]$), and convergence speed depends on the condition ratio $\lambda_{\max} / \lambda_{\min}$ (Haykin 2002). A raw feature at level 5,000 pushes $\lambda_{\max}$ near 25 million, making a unit-tuned step diverge. Similarly, unstandardized features whose spreads differ by 1,000× inflate $\lambda_{\max} / \lambda_{\min}$ near a million, stalling the narrower feature's coefficient. Second-order methods (`kalman`, `rls`) need no step size, though an explicit unstandardized ridge still penalizes narrow features harder for an equivalent target effect.

### Collinear features leave the coefficients to chance

**Coefficient variance blows up when other features nearly predict a feature.** A slope's variance equals residual variance divided by $n$ times feature variance, scaled by its *variance inflation factor* $\mathop{\mathrm{VIF}}\nolimits_j = 1 / (1 - R_j^2)$, where $R_j^2$ is the $R^2$ of regressing feature $j$ on the rest. At 0.999 pairwise correlation, that factor approaches 500, multiplying the coefficient's standard error by 22×. To catch multi-column dependencies invisible to pairwise correlations, `check()` computes Belsley condition indexes (Belsley, Kuh, and Welsch 1980).

### Random walks make a relation out of drift

**Regressing one random walk on another makes t-statistics diverge instead of stabilizing.** Standard t-statistics assume independent residuals. When both target and feature are independent random walks, residuals remain a random walk with far fewer independent degrees of freedom than $n$. The t-statistic grows like $\sqrt{n}$ as more rows arrive, making spurious drift look overwhelmingly significant (Granger and Newbold 1974; Phillips 1986). Differencing both series restores independent increments and valid inference. Across 200 pairs of independent 5,000-row random walks, 98.5% produced $\lvert t \rvert > 1.96$ (median $\lvert t \rvert$ of 33, median $R^2$ of 0.18); differencing cut $\lvert t \rvert > 1.96$ to 2.5%. `check()` detects persistence using the Dickey-Fuller unit-root statistic (Dickey and Fuller 1979; [Random walks](../DATA-QUALITY.md#random-walks)).

### Heavy tails move a squared loss

**Under squared loss, a single row's pull grows without bound as its residual grows.** A residual twice as large pulls the least-squares fit twice as far (Huber 1964). Huber loss switches from quadratic to linear beyond `huber_delta` residual scales, capping each outlier's influence using `huber_scale` (by default `"mad"`, the exponentially weighted median absolute deviation). Quantile regression caps residual pull at a constant ([The robust scale and the refit of the first rows](robust-scale.md)).

**Heavy tails also distort RMS error scales and uncapped drift tests.** Because `sigma` tracks an exponentially weighted root mean square, one residual $k$ times normal inflates `sigma` for several half-lives. Under infinite-variance noise such as Student's t with 2 degrees of freedom, `sigma` never stabilizes, causing fixed-multiple `sigma` bands to over-cover during quiet periods. Default Page-Hinkley `drift_<t>` (`emit_drift=True`) caps standardized residuals at `cap=4.0` (`drift_threshold=8.0`) so occasional heavy-tailed spikes do not trigger false alarms. Uncapped Page-Hinkley (`cap=None`) remains sensitive to extreme tails: across ten clean 200,000-row streams with Student's t(3) noise, uncapped `drift_threshold=20` flagged 7 to 14 rows per stream (mean 11; see [Are its tails heavy?](../DIAGNOSTICS.md#are-its-tails-heavy)). Conformal intervals avoid this trap by tracking an empirical quantile of $\lvert \text{resid} \rvert / \sigma$, preserving target coverage under arbitrary tails (Vovk, Gammerman, and Shafer 2005).

### A target that looks ahead leaks without its embargo

**Learning a forward-looking target at prediction time leaks future returns into the model.** A target summarizing the next $k$ rows (such as the mean return over the next ten rows) is unknown until $k$ rows later. Learning that target immediately lets the model absorb returns belonging to upcoming rows it has not yet predicted, inflating apparent accuracy — especially for features built from recent returns. Setting an `embargo` of at least $k$ delays learning until the target is known (López de Prado 2018, ch. 7). When you pass a forward-looking [window expression](../how-to/make-a-target-that-looks-ahead.md) directly as a target, `fit_predict` enforces `embargo` >= window length automatically. Precomputed target columns carry no window metadata, so you must set `embargo` yourself ([A target that looks ahead](out-of-sample.md#a-target-that-looks-ahead)).

### Too little data leaves the fit to the ridge

**Under-determined groups or overly short half-lives leave the ridge penalty in control.** With fewer than $k$ rows for $k$ coefficients, the normal equations have no unique solution and the ridge determines the weights. Under decay, unit-spaced rows at half-life $H$ cap `weight_sum` at $1 / (1 - 2^{-1/H})$ — only 3.4 at $H = 2$, making a `min_weight` of 10 unreachable. Over elapsed clock span $T$, a stream reaches fraction $1 - 2^{-T/H}$ of that ceiling, reported as `settled_frac` ([Warm-up and readiness](warm-up-and-readiness.md); [Warm-up gates](../MODELS.md#warm-up-gates)).

## Sources

The statistical diagnostics and missing-data rules draw on the following references:

| source | for |
|---|---|
| Allison, P. D. (2001). *Missing Data*. Sage. | unbiasedness of listwise deletion when missingness does not depend on the target |
| Åström, K. J. and Wittenmark, B. (1995). *Adaptive Control*, 2nd ed. Addison-Wesley. | estimator windup under exponential forgetting |
| Belsley, D. A., Kuh, E. and Welsch, R. E. (1980). *Regression Diagnostics*. Wiley. | condition indexes |
| Chan, T. F., Golub, G. H. and LeVeque, R. J. (1983). Algorithms for computing the sample variance: analysis and recommendations. *The American Statistician* 37(3), 242–247. | precision loss of naive sum-form variance under large offsets |
| Dickey, D. A. and Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association* 74(366), 427–431. | unit-root statistic used by `random_walk` |
| Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys* 23(1), 5–48. | IEEE-754 double-precision significand limits |
| Granger, C. W. J. and Newbold, P. (1974). Spurious regressions in econometrics. *Journal of Econometrics* 2(2), 111–120. | spurious regressions between independent random walks |
| Haykin, S. (2002). *Adaptive Filter Theory*, 4th ed. Prentice Hall. | step-size stability bound and eigenvalue spread for least mean squares |
| Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics* 35(1), 73–101. | unbounded influence of squared loss and Huber's loss function |
| Kulhavý, R. and Zarrop, M. B. (1993). On a general concept of forgetting. *International Journal of Control* 58(4), 905–924. | stabilized exponential forgetting |
| Little, R. J. A. (1992). Regression with missing X's: a review. *Journal of the American Statistical Association* 87(420), 1227–1237. | properties of complete-case regression analysis |
| López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. Chapter 7. | purging and embargoing forward-looking targets |
| Phillips, P. C. B. (1986). Understanding spurious regressions in econometrics. *Journal of Econometrics* 33(3), 311–340. | asymptotic growth of spurious t-statistics |
| Rubin, D. B. (1976). Inference and missing data. *Biometrika* 63(3), 581–592. | MCAR, MAR, and MNAR missing-data mechanisms |
| Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. | conformal prediction intervals |
