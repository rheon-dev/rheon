<!-- kind: reference -->
# Models

This page documents all forty-seven models a spec can name, organized by family. Use it to look up how a model predicts, learns, and handles time and state. Each model's keyword arguments, defaults, and input refusals live in its docstring, and its output fields are listed in [OUTPUTS.md](OUTPUTS.md).

**All model equations share one notation.** A symbol in this table keeps the same meaning in every entry listed under *used by*. Each model entry defines any extra symbols right beside its own equations:

| symbol | what it is | used by |
|---|---|---|
| `z` | feature vector `[1, x]` when `fit_intercept=True`, or `x` without an intercept | the linear models |
| `w`, `W` | the current row's weight (`w`) and the decayed weight accumulated before the row (`W`) | every model |
| `λ` | the per-row decay factor `0.5 ** (Δclock / half_life)`, or `lam ** Δclock` when the spec gives `lam=`. Here `Δclock` is the clock step since the previous row that counted (not skipped and with weight above `0`), capped at `gap_cap` or replaced by `session_gap` at a session boundary ([Time and decay](explanation/time-and-decay.md)) | every model that decays |
| `S_j`, `η_j` | running weighted means of `z zᵀ` and `z·y_j` for target `j`, from which least-squares models solve their coefficients | `ewridge`, `huber`, `quantile`, `ar` |
| `e` | the row's out-of-sample residual: `y` minus the prediction made before learning the row | `huber`, `quantile` |
| `ω` | a fading ridge (`precision_prior`) added to a covariance, fading like `ew_cov`'s prior so the model can predict classes or states from the first row | `ew_class`, `hmm` under `"tied"` or `learn = False` |
| `P₀`, `ψ` | a non-fading prior that a covariance decays toward: `prior_rows` rows of weight at the pooled within-state covariance under `"full"`, or pooled variances `ψ` under `"diag"` and `"spherical"` (or each state's given covariance when `covs` is supplied) | `hmm` under `"full"`, `"diag"`, and `"spherical"` with `learn = True` |

Without a `clock` column, each row advances the clock by one unit. Models store their running sums as decayed means, decayed sums, or centered second moments. See [The running sums that decay](explanation/time-and-decay.md#the-running-sums-that-decay) for which form each model keeps and why.

## The models at a glance

rheon's forty-seven models fall into five families, each answering a different question about a stream. Each model name links to its builder's API reference (keywords and defaults), and *entry* jumps to its full entry on this page. For guidance on picking a starting model, see [Choose a model](how-to/choose-a-model.md).

| model | learns by | what it is |
|---|---|---|
| **[Linear models](#linear-models)** | | predict a numeric target from features or from its own past |
| [`ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) · [entry](#ewridge--exponentially-weighted-ridge-regression) | solve | exponentially weighted ridge regression; solves grids of ridge values and feature sets from shared running sums at minimal extra work |
| [`rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls) · [entry](#rls--recursive-least-squares) | solve | recursive least squares in numerically stable square-root form |
| [`lasso`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso) · [entry](#lasso--lasso-path-its-penalty-chosen-as-it-runs) | solve | lasso and elastic-net regularization path with online penalty selection |
| [`kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) · [entry](#kalman--random-walk-β-dynamic-linear-model) | filter | Kalman filter whose coefficients drift as random walks, with EKF/UKF nonlinear observations and fixed-lag smoothing |
| [`huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber) · [entry](#huber--robust-regression) | reweight | robust Huber regression that down-weights rows with large residuals |
| [`quantile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile) · [entry](#quantile--robust-regression) | reweight | quantile regression targeting the conditional `tau` quantile of each target |
| [`expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile) · [entry](#expectile--expectile-regression) | reweight | asymmetric least-squares expectile regression weighting positive residuals by `tau` and negative ones by `1 - tau`, exact over a row or clock window |
| [`sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd) · [entry](#sgd--stochastic-gradient-descent) | step | stochastic gradient descent supporting squared, Huber, quantile, ε-insensitive, Poisson, and logistic losses |
| [`pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa) · [entry](#pa--passive-aggressive-regression) | step | passive-aggressive regression with closed-form per-row steps and no learning rate to tune |
| [`ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl) · [entry](#ftrl--online-logistic-regression) | step | FTRL-proximal regression (logistic by default) with an L1 penalty that drives weak coefficients to exact zero |
| [`glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm) · [entry](#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) | step | online Poisson, Gamma, binomial, and Tweedie regression via per-row Newton steps on the likelihood for counts, positive amounts, proportions, and zero-inflated totals |
| [`holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt) · [entry](#holt--holts-linear-trend) | step | Holt's linear trend and seasonal Holt-Winters baseline using no external features |
| [`ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar) · [entry](#ar--an-autoregression-on-the-targets-own-past) | solve | AR(p) autoregression per target solved by least squares over internal lags plus optional features, matching `AutoReg` without decay |
| [`isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic) · [entry](#isotonic--a-monotone-function-of-one-feature) | solve | monotone isotonic regression of each target on one feature maintained by local pool-adjacent-violators repair; matches scikit-learn's `IsotonicRegression` on identical rows (scikit-learn pools values within `1e-15`, whereas this model pools equal values only) |
| [`krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) · [entry](#krls--online-kernel-regression) | solve | online kernel ridge regression (RBF, Laplacian, polynomial, or linear) using ALD sparsification or an exact sliding window matching scikit-learn's `KernelRidge` |
| [`vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar) · [entry](#vector_ar--a-vector-autoregression-with-granger-tests) | solve | joint VAR(p) vector autoregression across multiple targets with per-row Granger causality tests and bank-level impulse responses; matches statsmodels' `VAR` without decay |
| [`hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor) · [entry](#hoeffding_tree_regressor--incremental-regression-tree) | step | incremental regression tree per target splitting by variance reduction on bounded quantization observers under a Hoeffding bound and per-group byte cap |
| [`sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima) · [entry](#sarima--seasonal-arima-estimated-online) | step | online seasonal ARIMA with exogenous features (SARIMAX): exact differencing, conditional-likelihood initialization held until standard errors shrink, then recursive prediction error |
| **[Moments and correlation](#moments-and-correlation)** | | track running moments, volatility, distributions, quantiles, and dependence across columns |
| [`ew_cov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov) · [entry](#ew_cov--exponentially-weighted-moments) | accumulate | running mean, variance, covariance, correlation, partial correlation, Mahalanobis distance, and principal components |
| [`pca`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca) · [entry](#pca--streaming-principal-components) | step | streaming principal components (incremental SVD, CCIPCA, or Oja's rule) with state proportional to components times columns rather than columns squared, withholding each component until it separates from its neighbors |
| [`ewm_moments`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments) · [entry](#ewm_moments--moments-to-any-order-lagged-or-not) | accumulate | arbitrary-order moments, cross-moments, and lagged terms (skewness, kurtosis, cumulants, co-skewness, autocovariances, autocorrelations), decayed or over a hard window, unbiased through order 4 with standard errors |
| [`marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal) · [entry](#marginal--every-pairs-moments-kept-in-the-state) | accumulate | pairwise running mean, variance, covariance, correlation, slope, and t-statistic for every `(feature, target)` pair (with optional lags and binned nonlinear target profiles), kept in state and read as a table |
| [`dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence) · [entry](#dependence--nonlinear-dependence-mutual-information-and-rank-correlations) | accumulate | nonlinear dependence for every `(feature, target)` pair: binned mutual information, Miller-Madow bias-corrected MI, Spearman's rho, Kendall's tau-b, and Chatterjee's xi, emitted per row and readable via `ModelBank.dependence` |
| [`deco`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco) · [entry](#deco--one-correlation-for-the-whole-matrix) | accumulate | Engle & Kelly's dynamic equicorrelation, summarizing the whole matrix as one correlation or one per block and block pair |
| [`rcov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov) · [entry](#rcov--a-blocks-realized-covariance-robust-to-noise) | accumulate | noise-robust realized covariance per block using the Barndorff-Nielsen–Hansen–Lunde–Shephard kernel or Christensen–Kinnebrock–Podolskij pre-averaging, reported when each group closes |
| [`audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit) · [entry](#audit--what-a-streams-columns-hold) | accumulate | single-pass column profiler counting nulls, NaNs, infinities, repeated values, constant runs, persistence, heavy tails, duplicated columns, and clock duplicates or gaps; read as a table or via `bank.check()` |
| [`spectral`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral) · [entry](#spectral--how-strong-is-each-cycle) | accumulate | power of each target at chosen cycle periods from an exponentially weighted Fourier transform on the clock, normalized like scipy's periodogram |
| [`garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch) · [entry](#garch--how-large-will-the-next-return-be) | step | conditional variance models (GARCH(1,1), GJR, EGARCH, and FIGARCH) with normal, Student-t, or skewed-t innovations, initialized by likelihood and refined row by row |
| [`dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit) · [entry](#dist_fit--what-values-will-the-target-take) | accumulate | exponentially weighted distribution fit (normal, Student's t, Hansen's skewed t, generalized error, Johnson's SU, or normal inverse Gaussian) emitting out-of-sample quantiles, lower-tail expected shortfall, probability integral transform, and log score |
| [`dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) · [entry](#dcc--how-do-the-correlations-move-from-row-to-row) | step | symmetric or asymmetric dynamic conditional correlation over GARCH-standardized return series, with parameters fixed or learned online after quasi-likelihood initialization |
| [`realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized) · [entry](#realized--how-much-did-it-move-and-did-it-jump) | accumulate | realized variance, bipower and tripower variation, tripower quarticity, Barndorff-Nielsen and Shephard's ratio jump test, and per-return Lee–Mykland jump statistics and flags |
| [`power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation) · [entry](#power_variation--power-variation-and-kernel-weighted-autocovariance) | accumulate | multipower variation terms, kernel-weighted autocovariance sums (Bartlett, Parzen, Tukey-Hanning, rectangular; flat-top or centered), and subsampled scales with return counts |
| [`tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest) · [entry](#tdigest--where-do-this-columns-quantiles-stand) | accumulate | merging t-digest tracking chosen quantiles per column with rank-uniform accuracy, withholding any quantile level until enough rows identify it |
| [`ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch) · [entry](#ddsketch--how-large-are-this-columns-quantiles-and-tails) | accumulate | DDSketch tracking quantiles and tail means within relative value error `relative_accuracy`, across all rows or a hard row or clock window |
| **[Clustering and classification](#clustering-and-classification)** | | assign rows to clusters or discrete classes |
| [`kmeans`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) · [entry](#kmeans--exponentially-weighted-k-means) | step | exponentially weighted k-means assigning out-of-sample cluster IDs, with split–merge moves that capture clusters appearing after seeding |
| [`gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm) · [entry](#gmm--a-gaussian-mixture-by-online-em) | step | online EM Gaussian mixture emitting out-of-sample component responsibilities, log-density, and top component after offline EM initialization confirms component separation |
| [`micro`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro) · [entry](#micro--density-based-clustering-any-shape) | step | DenStream density-based clustering linking micro-clusters into clusters of arbitrary shape and count while flagging noise rows |
| [`ew_class`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class) · [entry](#ew_class--gaussian-classification-on-ew_cov-moments) | accumulate | Gaussian classification (QDA, LDA, or naive Bayes) maintaining per-class running moments from a discrete `label` column to emit class probabilities |
| [`hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier) · [entry](#hoeffding_tree_classifier--incremental-classification-tree) | step | incremental classification tree splitting by information gain, Gini, or Hellinger distance on Gaussian observers under a Hoeffding bound and per-group byte cap |
| **[Sequential tests and regimes](#sequential-tests-and-regimes)** | | test whether a property holds or has shifted, and identify the active regime |
| [`seqtest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest) · [entry](#seqtest--a-sequential-test-of-a-sign-by-betting) | test | anytime-valid sequential sign test by betting, testing a single column's sign or comparing two specs (`a` and `b`) in the same bank |
| [`corrchange`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.corrchange) · [entry](#corrchange--has-the-correlation-structure-changed) | test | correlation-structure change detection: Wied–Krämer–Dehling span constancy test, Wied–Galeano sequential monitor, or two-window permutation test |
| [`bocpd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd) · [entry](#bocpd--how-long-has-this-regime-lasted) | filter | Adams & MacKay Bayesian online changepoint detection tracking the posterior distribution over regime run length |
| [`hmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm) · [entry](#hmm--which-regime-are-we-in) | filter | online Gaussian hidden Markov model filtering latent regime probabilities (like unlabeled `ew_class`) with optional online transition-matrix learning |
| [`hawkes`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes) · [entry](#hawkes--how-much-does-each-event-excite-the-next) | solve | multivariate self-exciting point process emitting pre-event intensities and cross-excitation weights, solved exactly by least squares over exponential kernels |
| **[Bandits and anomaly detection](#bandits-and-anomaly-detection)** | | select actions from context or score how anomalous each row is |
| [`bandit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit) · [entry](#bandit--linear-contextual-bandits) | solve | disjoint linear contextual bandit (LinUCB, linear Thompson sampling, or linear epsilon-greedy) on logged arm and reward streams, decaying each arm's data separately from its ridge prior |
| [`half_space_trees`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.half_space_trees) · [entry](#half_space_trees--streaming-half-space-trees-anomaly-detection) | accumulate | unsupervised streaming Half-Space Trees anomaly detector producing weight-scale-invariant `[0, 1]` mass-profile scores over tumbling windows |
| [`random_cut_forest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.random_cut_forest) · [entry](#random_cut_forest--robust-random-cut-forest-anomaly-detection) | step | unsupervised Robust Random Cut Forest anomaly detector computing collusive displacement (CoDisp) over bounded FIFO cut trees with optional shingling |

**A model's learning mechanism determines whether row order affects its final result when decay is off:**

| learns by | what the model does with a row | with decay off | order-dependent cases |
|---|---|---|---|
| **solve** | accumulates running sums and solves coefficients from them | matches the full-sample fit in any row order | `lasso`'s `penalty_selected` ranks penalties by out-of-sample error, though the full regularization path matches in any order |
| **accumulate** | accumulates running sums and reports statistics from them | matches the full-sample statistic in any row order | lagged terms in `ew_cov`, `marginal`, or `ewm_moments` (which count learned rows); per-block `rcov` and per-row `deco` estimates; and in `audit`, constant runs, smallest change, lag pairs, clock steps, plus sketch-approximated fields past `distinct_cap` (`median`, `mad`, `robust_z`, `top_value`, `top_count`, `second_count`, and `equal_by_chance`, each within its error bound) |
| **reweight** | solves from running sums, using the pre-row fit to weight each incoming row | depends on row order | |
| **step** | nudges parameters incrementally on each row | depends on row order | |
| **filter** | propagates a posterior belief forward from row to row | depends on row order | |
| **test** | accumulates sequential evidence as rows arrive | depends on row order | |

## What every spec takes

Every spec accepts a shared set of stream, clock, grouping, warm-up, and memory parameters. Most models support all of them, and any model that rejects a parameter raises an error when the spec is built. When `group` is set, every parameter applies independently within each group, including the clock. See the [`rheon.spec`](https://rheon-dev.github.io/rheon/spec.html) API reference for exact signatures and defaults.

### Parameters

Shared spec parameters fall into fourteen functional areas:

| the question | the parameters | where it is described |
|---|---|---|
| which columns a model reads, and what its output column is called | the spec's name, `targets`, `features`, `fit_intercept` | [What a spec names](#what-a-spec-names) |
| how far apart two rows are, and how fast the past fades | `clock`, `half_life`, `lam`, `gap_cap` | [The clock and its units](#the-clock-and-its-units), and [Time and decay](explanation/time-and-decay.md) for why |
| what a session boundary, a gap and a step back do | `session`, `session_gap`, `gap_cap`, `restart_after_step_back`, `on_step_back` | [The clock's policy](#the-clocks-policy) |
| what a fit becomes when nothing fades | `half_life=inf`, `lam=1.0` | [Without a decay](explanation/time-and-decay.md#without-a-decay) |
| when an old row stops counting at all | `window_size`, in the models [A hard window](#a-hard-window) names | [A hard window](#a-hard-window), and [Forget rows past a window](how-to/forget-rows-past-a-window.md) |
| how to fit along a feature instead of time | `clock` | [Fit locally along a feature](how-to/fit-locally-along-a-feature.md) |
| which row order a bank needs, and how it checks it | | [Put rows in clock order](how-to/put-rows-in-clock-order.md), and [why you set the order](explanation/chunk-invariance-and-streaming.md#why-you-set-the-row-order) |
| which rows belong to which model | `group`, `group_close` | [Fit one model per group](how-to/fit-one-model-per-group.md) and [Close groups and read each one's row](how-to/close-groups.md) |
| how much each row counts | `weight` | [Weight rows](how-to/weight-rows.md) |
| when a model has seen enough to report | `min_weight`, `min_settled_frac`, `max_error_inflation` | [Warm-up gates](#warm-up-gates) |
| when a target may be learned | `embargo`, `label_clock`, `max_held_rows`, `held_overflow` | [Learn targets known late](how-to/learn-targets-known-late.md) |
| what a null does, and how to keep a model from learning a row | a null, a weight of 0, `predict` | [Hold a row back](how-to/hold-a-row-back.md) |
| which coefficients and diagnostics each row writes | `coef_every`, `max_rows_between_coefs`, the `emit_*` switches and their half-lives | [OUTPUTS.md](OUTPUTS.md) and [DIAGNOSTICS.md](DIAGNOSTICS.md) |
| how much memory a group's bounded state may hold, and the bank in all | `max_state_bytes`, `max_total_bytes` | [What a group holds](#what-a-group-holds) |

#### What a spec names

A spec defines one model: its algorithm, its input columns, and its clock and decay settings. The first argument names the spec and becomes the name of its output column. For example, `rheon.spec.ewridge("ridge", ...)` appends a column named `ridge` whose rows hold the model's output fields, leaving every input column untouched.
This example reads `df` from [Example data](EXAMPLE-DATA.md):

```python
ridge_spec = rp.spec.ewridge(
    "ridge",
    targets=["y"],                 # one or more targets; all targets share the feature running sums
    features=["x0", "x1", "x2"],   # numeric columns (any integer/float width, Decimal, or Boolean), cast to Float64
    fit_intercept=True,            # default: include an intercept term
    clock="t", half_life=600.0, gap_cap=300.0,   # clock and decay settings (see The clock and its units)
)
fitted = rp.ModelBank([ridge_spec]).fit_predict(df)
print(len(df.columns), "columns in, then", fitted.columns[len(df.columns):])
print("each row of ridge holds", fitted["ridge"].struct.fields)
```

```text
13 columns in, then ['ridge']
each row of ridge holds ['pred_y', 'resid_y', 'weight_sum', 'settled_frac', 'withheld_reason', 'coef', 'support_coef']
```

Targets can be forward-looking Polars expressions computed from subsequent rows. See [Make a target that looks ahead](how-to/make-a-target-that-looks-ahead.md) for formula targets and zero-centered ratio targets.

#### The clock and its units

**Match every clock parameter's type to the clock column.** A timestamp carries calendar units, whereas a numeric clock carries none:

| the clock | a clock parameter is | for example |
|---|---|---|
| a `Datetime`, `Date` or `Duration` column (a *temporal* clock) | a duration | `half_life=pl.duration(minutes=10)` |
| a numeric column, such as elapsed seconds or cumulative traded volume | a number in that column's own units | `half_life=600.0` |
| none | a number of rows | `half_life=100`: a row 100 rows back carries half the weight of the latest row |

Write durations in any of three equivalent forms: `pl.duration(minutes=10)`, `timedelta(minutes=10)`, or a Polars duration string such as `"10m"`. On a numeric clock or without a clock, `lam` (the decay multiplier kept per clock unit) can be supplied instead of `half_life`.

**Clock parameters measure elapsed clock distance, so decay stays constant regardless of row arrival rate.** The shared clock parameters are `half_life`, `gap_cap`, `restart_after_step_back`, `session_gap`, `embargo`, `drift_threshold`, and `coef_every`. Model-specific clock parameters include `window_size`, periodic cadences (`snapshot_every`, `solve_every`, `pca_every`, `prune_every`), and diagnostic or internal half-lives. A few parameters always count rows, such as `warm_rows` and `max_rows_between_*` caps. Each model's docstring documents its own row-count settings.

**Row-count parameters that represent time spans have clock-span equivalents.** Each clock form accepts a numeric clock distance or a duration, and cannot be combined with its row-count counterpart:

| role | clock-span parameter | row-count counterpart |
|---|---|---|
| initial warm-up seeding | `warm_span` | `warm_rows` in `kmeans`, `hmm`, and `bocpd` |
| initial refit window | `refit_span`, `huber_refit_span`, `quantile_refit_span` | `refit_rows` in `glm` and `expectile`; `huber_refit_rows` and `quantile_refit_rows` in `huber` and `quantile` |
| periodic maintenance cadences | `update_every`, `split_merge_every`, `permute_every` | row counts in `kmeans` (`update_every`, `split_merge_every`) and `corrchange` (`permute_every`) |

A warm-up or refit span buffers rows from a target's first learned row through the first row at least that span ahead on the exact clock. A cadence fires whenever the elapsed clock since its previous firing reaches the span. Rows with weight `0` never count toward a span. On a unit-step clock (one unit per row), a span of `D` matches a row count of `D + 1` for initialization and `D` for a cadence to the bit. Because row arrival rate determines how many rows fall inside a span, the buffer enforces its memory cap as rows arrive. Crossing half the cap triggers one warning per group, and exceeding the cap stops the run with an error naming the group and byte count. Row counts that define observation lags, detector sample sizes, or fixed state bounds have no clock-span form, as noted in each docstring.

**Rates measured against a temporal clock are reported per second.** For example, `holt` reports its slope in units per second on a `Datetime` clock. Clock fields themselves keep the input clock's exact Polars type, including `emit_clocks` ([Learn targets known late](how-to/learn-targets-known-late.md#check-that-it-worked)) and the clock columns in `summary()`, `groups()`, and `closed_groups()`. See [Two clocks, one rate](#two-clocks-one-rate) for a side-by-side comparison.

**Temporal clocks are read as exact integer nanoseconds, and integer clocks as exact integers**, avoiding floating-point rounding in clock differences. See [Decay along the clock](explanation/time-and-decay.md#decay-along-the-clock) for implementation details and supported date ranges.

#### The clock's policy

Real event streams contain session breaks, quiet gaps, and occasional backward timestamps. Three groups of parameters define how a model responds to them (its clock *policy*). See [Handle sessions, gaps and steps back](how-to/handle-sessions-gaps-and-steps-back.md) for concrete examples:

| the stream has | the parameter | what it does |
|---|---|---|
| a **session** boundary, such as the start of a trading day, where the clock jump is not active time | `session` (column whose value changes at each boundary) and `session_gap` (required with `session` unless `group_close="session"` closes the group at the change instead; see [Close groups and read each one's row](how-to/close-groups.md)) | replaces the elapsed jump with `session_gap` (still capped by `gap_cap`), or resets the model cleanly when `session_gap="reset"` |
| a **gap** in the clock, such as an idle hour with no rows | `gap_cap` (required with any `clock`; must be finite and positive) | caps every clock step between consecutive learned rows so an idle stretch decays the state by at most `gap_cap`, even after a run of skipped rows |
| a clock **step back**, such as a replayed day or a late row | `restart_after_step_back`, `on_step_back` | `on_step_back="error"` (the default) rejects backward steps whenever `restart_after_step_back` is unset or the step back is no larger than that threshold, resetting only on strictly larger jumps. `on_step_back="skip"` drops stale rows for that group (emitting all-null outputs, leaving state and clock untouched, incrementing `clock_backwards`, and issuing one `ReadinessWarning` per chunk) while still resetting on jumps strictly larger than `restart_after_step_back` when set ([Put rows in clock order](how-to/put-rows-in-clock-order.md)) |

**A *clock break* occurs wherever `gap_cap` clamps a step or `session` changes value.** Models that keep lag buffers by row position clear those buffers at a clock break, because the preceding row no longer represents the immediately prior observation.

#### A hard window

Setting `window_size` drops every row older than that span so its weight becomes exact zero ([Forget rows past a window](how-to/forget-rows-past-a-window.md)). Eight models (`ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal`, and `spectral`) enforce a hard window by subtracting periodic stored copies of their running sums, governed by `snapshot_every`, `max_rows_between_snapshots`, and `window_budget`. Ten other models (`expectile`, `isotonic`, `krls`, `hawkes`, `realized`, `power_variation`, `ddsketch`, `ewm_moments`, `corrchange`, and `dependence`) maintain their own exact window structures without stored sum copies, detailed in each model's entry. Keep five behaviors in mind when using a subtraction-based hard window:

| property | behavior |
|---|---|
| **decayed clock age** | a row's age accumulates clock steps after `gap_cap` and `session_gap` are applied |
| **stepwise edge** | when a row ages past `window_size`, its remaining weight drops to zero at once, creating small steps absent from plain exponential decay |
| **subtraction precision** | numerical precision drops as the discarded weight share grows; errors are negligible when `window_size` is at least three half-lives, and increase as the window approaches one half-life |
| **`weight_sum` ceiling** | `weight_sum` reflects only weight inside the window, so `min_weight` tests a quantity that plateaus once the window fills |
| **empty window on large gaps** | a single step longer than `window_size` (after `gap_cap`) empties the window so subsequent rows return nulls rather than stale estimates; keeping `gap_cap` shorter than `window_size` prevents accidental emptying |

#### Warm-up gates

A model should withhold predictions until it has learned enough data to produce reliable numbers. Every decaying model shares two warm-up gates (`min_weight` and `min_settled_frac`), and seven models (`ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, `kalman`, and `lasso`) add a third (`max_error_inflation`). Gates withhold output only. The model still learns from every row during warm-up. See [Warm-up and readiness](explanation/warm-up-and-readiness.md) for the theory behind each gate and [Decide when a model is ready](how-to/decide-when-a-model-is-ready.md) for choosing thresholds.

| setting | default | withholds a prediction while | read from |
|---|---|---|---|
| `min_weight` | by model, as the table of defaults gives | `weight_sum` is below it | the weight behind the state |
| `min_settled_frac` | `0`, off | the model has progressed less than this fraction toward its steady state under decay | `settled_frac = 1 − 2^(−T / half_life)`, with `T` the total decayed clock seen (`0.5` at one half-life, `0.75` at two, regardless of row rate) |
| `max_error_inflation` | `sqrt(2)` on `ewridge`, `ar`, `vector_ar` and `hawkes`; off on `rls`, `kalman` and `lasso` | estimation error would inflate prediction error above the noise floor by more than this factor | `error_inflation = sqrt(1 + edf / n_kish)`: effective degrees of freedom divided by Kish's effective count |

**`weight_sum` has the same definition in every model, so one `min_weight` threshold behaves consistently across a bank.** It records the accumulated weight left by prior rows before the current row's decay or learning step. That count starts at `0` on row `1` and reflects the state behind each prediction ([`weight_sum`: the weight behind a prediction](explanation/warm-up-and-readiness.md#weight_sum-the-weight-behind-a-prediction)).

**Predictions stay null until accumulated weight reaches `min_weight`, along with most fields derived from the fit ([OUTPUTS.md](OUTPUTS.md)).** Readiness fields such as `weight_sum` and `withheld_reason` remain populated. Regression models test each target against that target's own learned weight (rows where that target was non-null), so a sparse target becomes ready later than a dense one. In `rls`, which learns a row only when all targets are present, every target shares that joint learned weight. Either way, `weight_sum` reports the shared weight. Pass a list to `min_weight` to set a separate threshold per target.

**Enable `emit_target_weight=True` to emit each target's own gate weight as `weight_sum_<target>` alongside `weight_sum`.** Rows where a target is null add to `weight_sum` without adding to that target's learned weight. As a result, a row can show `weight_sum` above `min_weight` while `withheld_reason = "below_min_weight"` because `weight_sum_<target>` has not yet cleared the floor. Like `weight_sum`, `weight_sum_<target>` reports pre-decay weight before learning the current row (or the in-window weight under a hard window). Every target-bearing model tracks per-target weights except `seqtest`, `hawkes`, and `dcc`, which gate all targets on the shared weight so their `weight_sum_<target>` equals `weight_sum`. Models without targets (and `marginal`, which emits no predictions to withhold) refuse `emit_target_weight=True`. To predict a row without learning from it, pass weight `0` in the `weight` column. That row is predicted, and the model learns nothing.

The default depends on the model:

| default | models |
|---|---|
| one per unknown: the features, and the intercept when there is one | `lasso`, `kalman`, `huber`, `quantile`, `expectile`, `rls`, `sgd`, `pa`, `ftrl`, `glm` |
| the feature count plus one (1 for `holt`) | `ew_cov`, `ew_class`, `kmeans`, `micro`, `holt` |
| 3 | `marginal`, `deco` |
| 1 | `bocpd` |
| 0, each having a gate of its own or nothing to gate | `ewridge`, `ewm_moments`, `seqtest`, `rcov`, `hmm`, `corrchange`, `audit`, `hawkes`, `garch`, `dcc`, `realized`, `pca`, `power_variation`, `tdigest`, `ddsketch`, `ar`, `spectral`, `sarima`, `gmm`, `isotonic`, `krls`, `vector_ar`, `dependence`, `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `bandit`, `dist_fit`, `half_space_trees`, `random_cut_forest` |

When `ewridge` constrains slopes with `coef_min`, `coef_max`, or `coef_sum`, it keeps its default `min_weight` of `0` and applies `max_error_inflation` from the unconstrained fit on the same moments. Because the constrained estimate projects onto a convex set containing the true coefficients, its estimation error cannot exceed the unconstrained error, making the unconstrained gate conservative.

**`min_settled_frac` is off by default.** Enable it when your `half_life` spans regimes or seasonal cycles that a shorter warm-up history cannot represent ([`settled_frac`: how near the steady state](explanation/warm-up-and-readiness.md#settled_frac-how-near-the-steady-state)).

**`max_error_inflation` scales automatically with model complexity.** Adding features holds predictions back longer until enough data supports them. Each model that supports this gate computes its own estimation variance ([The noise gate](explanation/warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise)), while unsupported models refuse the parameter with a descriptive error:

| model | `error_inflation` | default and behavior |
|---|---|---|
| `ewridge` | `sqrt(1 + edf / n_kish)` | on by default at `sqrt(2)` (along with `ar`, `vector_ar`, and `hawkes`); under `coef_min`, `coef_max`, or `coef_sum`, read from the unconstrained fit on the same moments |
| `rls` | `sqrt(1 + k / n_kish)`, where `k` is the coefficient count (`edf` is bounded by `k` under the fading prior) | off unless set |
| `lasso` | `sqrt(1 + df / n_kish)` per penalty, where `df` counts active coefficients plus any intercept | off unless set |
| `kalman` | `sqrt(1 + z' P z / R)` per row, using the posterior covariance propagated across the clock gap over the observation noise | off unless set; evaluated per row so out-of-support feature vectors can be withheld while typical rows pass |

**Every output row reports model readiness and why any prediction was withheld.** Gates are checked in fixed precedence order, and `withheld_reason` records the first active reason (see [Three gates on one spec](#three-gates-on-one-spec) for a working example):

| field | on | what it holds |
|---|---|---|
| `settled_frac` | every model except `marginal`, `rcov`, and `audit` | how far the model has progressed toward its steady state under decay |
| `withheld_reason` | every model except `marginal`, `rcov`, and `audit` | why `pred_y` is null, or null when ready, checked in this precedence order: `below_min_settled_frac`, `below_min_weight`, `above_max_error_inflation`, `below_warm_rows` (seeding rows for `kmeans`, `hmm`, and `bocpd`; startup buffers for `garch` and heuristic `holt`; rows before `kalman` sizes a standardized target prior without an intercept; or rows before `deco`'s standardizer exceeds five effective rows), `ill_conditioned` (near-singular `ewridge` normal equations or `krls` kernel system, or a `gmm` covariance that fails factorization even with `reg_covar`, which resets), `unstable_rate` (an `sgd` target whose learning rate exceeded its stability bound in a legacy saved state prior to per-step capping), `not_identified` (a `garch` start indistinguishable from constant variance, an `isotonic` query beyond observed features, or a `krls` query before learning any row or after a clock window empties), `scale_ratio_moved` (a `corrchange` flag withheld when two columns' scale ratio drifted), `not_separated` (a `pca` component not yet separated from neighbors, or a `gmm` start failing `delta_bic` against one fewer component), `level_beyond_sample` (a `tdigest` or `ddsketch` quantile beyond what observed rows identify), `feature_negative` (a negative input on a GARCH or GJR `garch` row), `target_not_positive` (a multiplicative `holt` season row whose target or step is non-positive: the prediction is still emitted without learning, and this code appears only in that `enum`), `not_converged` (a `gmm` start still moving across tries), or `above_max_state_bytes` (a `gmm` buffer hitting its byte cap before starting). The last two codes exist only in a `gmm` spec's `Enum` |
| `error_inflation_y` | `ewridge`, `rls`, `kalman` under `emit_error_inflation` | per-row estimation variance relative to noise; spikes when a row relies on poorly observed feature directions (one triangular solve per row) |
| `support_coef` | `ewridge`, `huber`, `quantile` alongside `coef` | each coefficient's data share, `1 - ridge * (S^-1)_jj` on the inverted system; an exact pair of duplicate features reads `0.5` each |
| `se_coef` | `ewridge`, `rls`, `kalman` under `emit_se_coef` alongside `coef` | each coefficient's standard error in its own units (`sigma` times fit covariance, or `kalman`'s exact posterior); informational rather than a gate, and conservative during warm-up or heavy ridge shrinkage |

**`summary()` exposes the same readiness status per group, and learning calls warn when a gate cannot clear.** `summary()` includes `weight_sum_settled`, the steady-state ceiling of `weight_sum`. Once `settled_frac` reaches `0.95`, `fit`, `fit_predict`, `fit_predict_batches`, and `.rheon.fit_predict` emit a one-time `ReadinessWarning` under two conditions. Either a coefficient remains dominated by ridge shrinkage rather than data, or `min_weight`/`max_error_inflation` would still withhold every row one full half-life ahead at the observed arrival rate. The warning suggests a half-life or threshold that lets the gate open (assuming a similar arrival rate). The command line prints one closing line per spec if any group finishes withheld or ridge-dominated.

### What the bank refuses

Before learning any row, the bank validates every spec against the input schema and checks every clock parameter against the clock column's type. Row-dependent errors such as negative weights or null clocks are rejected as soon as the offending chunk arrives. Every error names the spec or column involved and ends with an actionable fix:

| refused | because |
|---|---|
| a spec named the same as an input column | its output column would overwrite that input column |
| a text column in `targets` or `features` | models require numeric columns; convert text in the query before the bank with `with_columns`, using `cast(pl.Float64)` for numeric strings or a comparison such as `pl.col("venue") == "X"` for categories ([Refused specs](#refused-specs)) |
| a column missing from the input | names the missing column, the spec requesting it, and its role |
| a plain number as a clock parameter on a `Datetime` clock | plain numbers would silently inherit storage units (`half_life=600` on microseconds would mean 600 microseconds) |
| a duration as a clock parameter on a numeric clock | numeric clocks have no calendar unit to convert durations against |
| a spec mixing plain numbers and durations across clock parameters | all clock parameters on one spec must share one representation |
| a duration finer than the clock's resolution (such as `gap_cap="12h"` on a `Date` clock) | a `Date` clock advances in whole days |
| `lam` on a temporal clock | `lam` is a per-unit factor without a duration form; pass `half_life` on temporal clocks |
| a negative weight | weight `0` is valid and predicts without learning ([Weight rows](how-to/weight-rows.md)), while negative weights are refused |

Only `0` and `inf` remain valid as plain numbers on temporal clocks, because both values are unit-invariant.

**Catch refusals by exception type: `TypeError` for mismatched types, `ValueError` for invalid values or missing columns.** Missing columns raise `rheon.ColumnNotFoundError` (a subclass of both Polars' `ColumnNotFoundError` and `ValueError`). Type mismatches such as text features raise `rheon.WrongTypeError` (a subclass of `TypeError`). Out-of-range or inconsistent settings raise `ValueError` or `rheon.RefusedValueError` (a subclass of `ValueError`).

**Clock columns that cannot be represented exactly are refused by name or by row.** A `UInt64` clock value exceeding `Int64` maximum fails on that row. An `Int128` or `UInt128` clock fails by name—cast it to `Int64` (subtracting an origin first if needed). Any `UInt128` column anywhere in the input frame is rejected before reaching the bank. Changing a clock column's type between chunks (for example, to float or a different integer width) fails by name. Null, NaN, or infinite clock values—and float clock magnitudes above `1e100` ([the range of numbers](DATA-QUALITY.md#the-range-of-numbers))—fail by row. Unlike a null feature, which skips a row cleanly, a missing clock value cannot be skipped because subsequent clock steps depend on it.

### What a group holds

A bank maintains an independent state per spec and per group, so total memory is the sum of those group states. `max_state_bytes` caps one group's combined state within a spec (default `256 KiB`, upper limit `64 MiB`). `max_total_bytes` caps the entire bank across all specs and groups (default `1 GiB`, or `inf` for unbounded). At the defaults, a bank fits `4,096` groups at full group capacity. Because an unbounded group key (such as order IDs or dates) can create arbitrarily many groups regardless of per-group size, `max_total_bytes` is the cap that bounds total RAM.

Both caps sum the logical byte size of the numeric state each component stores. Empty groups count their fixed arrays, and settings-sized structures count their maximum capacity. Data-grown structures count what they currently hold: embargo buffers, clock windows, formula-target windows, tree leaves, forest points, sketch centroids, active changepoint runs, and startup or refit buffers. This logical count differs from both saved file size and process heap usage. Measured on arm64 at peak state, saved files (serializing field names beside values) took `0.7` to `2.5` times the logical count on data-grown models. Live heap took `1.1` to `2.2` times the count from allocator overhead and spare capacity. Leave headroom above `max_total_bytes` for heap overhead, and provision disk space from actual state file sizes rather than logical counts.

Every part of a group's state falls into one of three accounting categories:

| kind of part | its size is set by | checked | at the cap |
|---|---|---|---|
| settings-sized | spec parameters alone (row windows, lags, smoother lags, trees and points, states, arms) | at spec construction and when loading state | spec is refused, naming the offending setting and byte count |
| data-sized | incoming rows (rows inside a clock span, held target buffers, buckets, distinct values, tree nodes) | before accepting each row, warning once past half the cap | window buffers refuse the entire chunk before learning anything so bank state stays intact; bounded summaries trade accuracy using model-specific eviction or merging rules |
| per-group | the total number of active groups | whenever a new group is created | checked against `max_total_bytes`: warns past half, and refuses new groups when `max_total_bytes` is enforced |

When a spec sets `max_state_bytes`, that budget covers the entire group. Fixed settings-sized diagnostics (`emit_robust_se`, feature KS rings, `emit_arch_lm`, `emit_white`) and count-sized structures (lags in `ew_cov` and `marginal`, `rcov` rings, `lasso` penalties, `micro` clusters, ridge grids, diagnostic lags) are reserved first. The remaining bytes are divided evenly among each model instance (one per half-life), conformal p-value rings, calibration clock rings, and embargoed target buffers. Thus an eight-half-life grid fits inside `max_state_bytes` rather than multiplying it by eight, and any refusal names the per-part share. Setting `max_held_rows` converts the embargo buffer into a fixed settings-sized reserve (`max_held_rows` times the worst-case bytes per row), leaving the rest of the budget to the model instead of splitting it in half. When `max_state_bytes` is omitted, each part defaults to `256 KiB`.

How each model and feature bounds its state beyond fixed parameters:

| model | what grows | kind | bound |
|---|---|---|---|
| `ewridge`, `lasso`, `ew_cov`, `ew_class`, `marginal`, `ar`, `spectral`, `vector_ar` | stored hard-window sum copies | data | `window_budget` (`256 MiB` per instance): refuses chunk or thins stored copies |
| `marginal` | feature-target histogram bins | settings | `bin_budget` |
| `huber`, `quantile`, `sgd` under `loss="huber"`, `glm`, `expectile`, `marginal` | initial refit row buffer | settings | `refit_budget` shared across a spec's groups; new groups past the budget skip the refit |
| same models under a clock refit span (`*_refit_span`) | rows buffered inside the span | data | `max_state_bytes` |
| `hawkes`, `expectile`, `realized`, `power_variation`, `isotonic`, `krls`, `dependence`, `corrchange`, `ddsketch`, `ewm_moments` | rows inside a clock window | data | `max_state_bytes` |
| `garch`, `dcc` | startup estimation buffer | data | `max_state_bytes` |
| `dist_fit` under likelihood-fitted families | startup estimation buffer | data | its share of `max_state_bytes`; once full, the oldest row is evicted |
| `kmeans`, `hmm`, `bocpd` | warm-up buffer under `warm_span` | data | `max_state_bytes` |
| `bocpd` | active run-length hypotheses | data | `max_run` and `max_state_bytes` |
| `isotonic` | distinct feature values | data | `max_state_bytes` (refuses the run if exceeded) |
| Hoeffding trees, `krls`, `micro`, `audit`, `tdigest`, `ddsketch` | leaves, kernel atoms, micro-clusters, distinct values, centroids, buckets | data | model-specific degradation: stop splitting, stop admitting, evict lightest, merge centroids, or collapse smallest magnitudes (queries hitting a collapsed bucket return null with `level_collapsed`) |
| `gmm` | startup EM buffer | data | `max_state_bytes` (stops buffering at the cap) |
| `kalman`, `hmm` | fixed-lag smoother ring | settings | `max_state_bytes` |
| `hmm` | state transition matrices and emission moments | settings | `max_state_bytes` |
| `holt`, `pca`, `bandit`, `half_space_trees`, `random_cut_forest`, `rcov`, `ar`, `spectral`, `vector_ar`, `realized`, `power_variation` | internal rings, components, arms, trees, and moment sums | settings | `max_state_bytes`, or the default settings' own footprint when larger |
| any spec under `embargo`, `label_clock`, or a formula target | rows held awaiting known targets | data | `max_state_bytes` when set (warns past default otherwise); under `max_held_rows`, counted as settings-sized and refuses chunks past the limit |
| any spec with `emit_conformal_p` on a clock, or `emit_calibration` under a clock `embargo` | residuals inside the active window | data | its share of `max_state_bytes` |

Streaming operators (`rp.stream.bars`, `refresh_time`, `merge`, and `with_windows`) maintain per-group state and accept `max_total_bytes` with the same `1 GiB` default. For strictly increasing group keys such as dates, `group_close="monotone"` in `bars` and `refresh_time` keeps only one active group in memory at a time. Memory caps are runtime settings rather than model parameters and are never written into saved state files. You can load a saved state under a larger cap, while loading one that exceeds the caller's cap fails immediately.

### Examples

These three recipes run on [Example data](EXAMPLE-DATA.md) and demonstrate input validation, clock units, and warm-up gates.

#### Refused specs

This example prints two validation errors and then encodes the categorical `venue` column as a Boolean comparison. The final coefficients recover the true data-generating values in `y`: intercept `1`, `2` on `x0`, `-1` on `x1`, and `0` on `venue`. It reads `df` and `lf` from [Example data](EXAMPLE-DATA.md):

```python
# Build two invalid specs and print each refusal message.
for refused in [
    rp.spec.ewridge("x0", targets=["y"], features=["x1"], half_life=600.0),          # collides with input column x0
    rp.spec.ewridge("by_venue", targets=["y"], features=["venue"], half_life=600.0),  # non-numeric String feature
]:
    try:
        rp.ModelBank([refused]).fit_predict(df)
    except (TypeError, ValueError) as err:   # text features raise WrongTypeError (TypeError)
        print(err)

# Encode venue as a Boolean indicator and fit the regression.
by_venue = rp.spec.ewridge("by_venue", targets=["y"], features=["x0", "x1", "is_x"], half_life=float("inf"))
coded = lf.with_columns(is_x=pl.col("venue") == "X").rheon.fit_predict([by_venue]).collect()
print("intercept, x0, x1, venue X:", [round(c, 2) for c in coded["by_venue"].struct.field("coef")[-1]])
```

```text
spec "x0": it has the same name as an input column, and its output column would replace that column. Rename the spec.
spec "by_venue": feature column "venue" must be a number, but it is String. Cast it, such as with pl.col("venue").cast(pl.Float64).
intercept, x0, x1, venue X: [1.02, 1.99, -1.01, -0.05]
```

#### Two clocks, one rate

This example fits `holt` to `t` (which increases by 1 per minute) on both the numeric clock `t` and the `Datetime` clock `ts`. Both clocks track the same elapsed time, so `weight_sum` matches and the fitted slope expresses the same rate in minutes versus seconds. The final block shows the `ValueError` raised when plain numbers are passed on a `Datetime` clock. It reads `df` from [Example data](EXAMPLE-DATA.md):

```python
import textwrap

# Fit the same Holt trend on numeric minutes (t) and Datetime timestamps (ts).
on_t = rp.spec.holt("on_t", targets=["t"], clock="t", half_life=100.0, gap_cap=300.0)       # numeric units (minutes)
on_ts = rp.spec.holt("on_ts", targets=["t"], clock="ts", half_life="100m", gap_cap="300m")  # calendar durations for Datetime
last = rp.ModelBank([on_t, on_ts]).fit_predict(df).tail(1)
for name, unit in [("on_t", "per unit of t, a minute"), ("on_ts", "per second")]:
    fields = last[name].struct
    print(f"{name}: weight_sum {fields.field('weight_sum')[0]:.2f}, trend {fields.field('coef')[0][1]:.6f} {unit}")

# Passing plain numbers for a Datetime clock raises ValueError.
try:
    rp.ModelBank([rp.spec.holt("wrong", targets=["t"], clock="ts", half_life=100.0, gap_cap=300.0)]).fit_predict(df)
except ValueError as err:   # numeric clock parameters are refused on Datetime clocks
    print(textwrap.fill(str(err), 100))
```

```text
on_t: weight_sum 135.66, trend 1.000000 per unit of t, a minute
on_ts: weight_sum 135.66, trend 0.016667 per second
spec "wrong": clock column "ts" is Datetime("us"), a temporal clock, but half_life is a plain
number. A number has no unit, so the unit the column is stored in, such as microseconds since 1970,
would silently become its unit. Give half_life and the other clock parameters as durations, such as
"10m" or pl.duration(minutes=10), or cast the clock to a number of the units you mean, such as with
pl.col("ts").dt.epoch("s").cast(pl.Float64) (pl.col("ts").dt.total_seconds() for a Duration).
```

#### Three gates on one spec

This example enables all three warm-up gates on one `ewridge` spec and counts how many rows each gate withholds before the first prediction appears. It reads `df` from [Example data](EXAMPLE-DATA.md):

```python
warm = rp.spec.ewridge(
    "warm", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=300.0,
    min_settled_frac=0.02,      # wait until 2% of the way to steady state under decay
    min_weight=8.0,             # wait until accumulated weight reaches 8
    max_error_inflation=1.05,   # wait until estimation error adds at most 5% over the noise floor
)
# Count withheld rows by reason and print the first ready row.
rows = rp.ModelBank([warm]).fit_predict(df).unnest("warm")
counts = rows.group_by("withheld_reason").len().sort("withheld_reason", nulls_last=True)
for reason, n in counts.iter_rows():
    print(f"{reason or 'predicted'}: {n} rows")
first = rows.filter(pl.col("pred_y").is_not_null()).row(0, named=True)
print(f"first prediction at t = {first['t']:g}: weight_sum {first['weight_sum']:.2f}, settled_frac {first['settled_frac']:.3f}")
```

```text
above_max_error_inflation: 21 rows
below_min_settled_frac: 4 rows
below_min_weight: 5 rows
predicted: 370 rows
first prediction at t = 30: weight_sum 27.18, settled_frac 0.182
```

## Linear models

Eighteen models predict numeric targets. Fourteen regress targets on features (including monotone calibration via `isotonic`, kernel regression via `krls`, and tree splits via `hoeffding_tree_regressor`). Meanwhile `holt` tracks level, trend, and seasonality without features, `ar` and `sarima` model each target's own lags (with optional exogenous features), and `vector_ar` models multiple targets jointly on all targets' lags. Several models share parameters:

| parameters | taken by | explained under |
|---|---|---|
| `ridge` | `ewridge` (scalar or list grid); `huber`, `quantile`, `expectile`, `glm`, `ar`, `krls`, and `vector_ar` (scalar). `rls` refuses `ridge` and takes `delta` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`rls`](#rls--recursive-least-squares) |
| `solve_every`, `max_rows_between_solves` | `ewridge`, `lasso`, `huber`, `quantile`, `vector_ar` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) |
| `target_gaps` | `ewridge`, `lasso` | [`ewridge`'s docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) |
| `window_size` | `ewridge`, `lasso`, `ar`, `expectile`, `isotonic`, `krls`, `vector_ar` | [A hard window](#a-hard-window), and [Forget rows past a window](how-to/forget-rows-past-a-window.md) |
| `standardize` | `ewridge`, `huber`, `quantile`, and `ftrl` (off by default); `kalman`, `sgd`, and `pa` (on by default). `lasso` always standardizes. `rls`, `expectile`, and `glm` refuse `standardize` by name: `rls`'s prior (`delta`, `coef_prior`) lives in raw feature units so scale features before the bank; `expectile` and `glm` already scale `ridge` automatically by each feature's spread or mean square | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression), [`kalman`](#kalman--random-walk-β-dynamic-linear-model), and [`ftrl`](#ftrl--online-logistic-regression) |
| `coef_min`, `coef_max`, `coef_sum` | `ewridge` (and `rheon.gram.solve`), `sgd`, `pa` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`sgd`](#sgd--stochastic-gradient-descent) |
| `constraints` | `ewridge`, `rls` (and `rheon.gram.solve`) | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`rls`](#rls--recursive-least-squares) |
| `weight` | every model, though `rls`, `kalman`, `sgd`, `pa`, `ftrl`, and `glm` interpret weights differently from a weighted mean | [Weights](how-to/weight-rows.md) |

What `half_life` decays depends on the model (`hoeffding_tree_regressor` and `sarima` refuse `half_life` and weigh all learned rows equally):

| model | `half_life` decays |
|---|---|
| `ewridge` | running sums used to solve the regression |
| `lasso` | running sums, plus online selection error unless `select_half_life` is set |
| `rls` | decayed sums `A` and `b` |
| `kalman` | observation-noise estimate and feature standardization; `coef_half_life` controls coefficient drift |
| `huber`, `quantile` | per-target running sums and residual spread `σ` (or `huber_scale_half_life` when given for `huber`) |
| `sgd` | `weight_sum`, feature standardization moments, loss scales (using `huber_scale_half_life` for Huber when given), and AdaGrad sums, leaving coefficients untouched |
| `pa` | `weight_sum`, per-target weights, feature standardization moments, and margin spread, leaving coefficients untouched |
| `ftrl` | per-coordinate sums, leaving penalties untouched so shorter half-lives shrink more strongly |
| `glm` | each target's Gram `G`, leaving `ridge` untouched so early penalties fade and weight-0 rows never move coefficients |
| `expectile` | per-target asymmetric running sums |
| `holt` | level (trend decays at `trend_half_life`, defaulting to four times `half_life`) |
| `ar` | per-target running sums (lags count learned rows rather than clock time) |
| `isotonic` | per-row weights relative to a moving clock origin |
| `krls` | dictionary sums `S` and `c` in ALD mode (refused in sliding-window mode) |
| `vector_ar` | joint running sums for coefficients, tests, and bank tables (lags count learned rows) |

### `ewridge` — exponentially weighted ridge regression

*API:* [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) — *Rust:* [`ewridge.rs`](../crates/rheon-core/src/ewridge.rs) — *Outputs:* [fields](OUTPUTS.md#ewridge)

Exponentially weighted ridge regression solved from running sums.

Start with `ewridge` for any numeric target. Because it keeps a [Gram](GLOSSARY.md#fitting-a-model) (running sums of feature means and co-moments), a single spec fits grids of `ridge` penalties and `feature_sets` with only one extra solve per grid point. Switch to another linear model when the data require extra structure: [`kalman`](#kalman--random-walk-β-dynamic-linear-model) for drifting coefficients, [`huber`](#huber--robust-regression) for heavy outliers, [`quantile`](#quantile--robust-regression) for conditional quantiles, or [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for sparse coefficients. When per-row learning must stay `O(k)` for `k` features instead of `O(k²)`, use [`sgd`](#sgd--stochastic-gradient-descent) or [`pa`](#pa--passive-aggressive-regression).

Keyword arguments, defaults, and refusals are documented in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge), and emitted fields in [OUTPUTS.md](OUTPUTS.md#ewridge). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Under the default `target_gaps="own_rows"`, `S_j`, `η_j`, and their weight `W_j` accumulate strictly over rows where `y_j` is non-null. Under `"pairwise"`, a single `S` weighted by `W` accumulates over every row, while `η_j`, `W_j`, and the feature means used to center the intercept stay restricted to `y_j`'s rows. Slopes then solve the centered system described under *Target gaps* in the docstring's Notes. `W` is the `weight_sum` reported on every row. The equations below show the default mode, with coefficients solved on the solve schedule:

```
W'   = λW + w                       weight_sum, over every row
W_j' = λW_j + w                     on the rows where y_j is present, λW_j on the others
S_j' = (λW_j·S_j + w·z zᵀ) / W_j'   η_j' = (λW_j·η_j + w·z·y_j) / W_j'
solve, ridge_scale="mean":  (S_j + ridge·D) β_j = η_j + ridge·D·β₀      D = I with a 0 at the intercept
solve, ridge_scale="sum":   (W_j·S_j + p·ridge·I) β_j = W_j·η_j + p·ridge·β₀
                            p the product of every decay so far, β₀ = coef_prior (0 by default)
solve, evidence=True:       maximize log marginal likelihood over (α, λ) on the centered, scaled Gram's eigenvalues;
                            pred_std = sqrt(1/α + zᵀ Σ z)
```

#### Example

**Fit a grid of half-lives and ridge penalties in one pass.** Each half-life maintains its own Gram, and each `ridge` value runs one additional solve on that Gram. Here a true slope drifts linearly from 1 to 3 across 20,000 rows, and four grid points track it:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a slope on x drifting linearly from 1 to 3 over 20,000 unit-spaced rows.
rng = np.random.default_rng(1)
n = 20_000
x = rng.standard_normal(n)
slope = 1.0 + 2.0 * np.arange(n) / n
y = slope * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}).write_parquet("drift.parquet")

# Fit all four (half_life, ridge) combinations in a single spec and pass.
drift = rp.spec.ewridge(
    "drift", targets=["y"], features=["x"], clock="t", gap_cap=10.0,
    half_life=[200.0, 20_000.0],   # two half-lives -> two independent Grams
    ridge=[1e-6, 0.1],             # two ridges solved from each Gram -> four grid points
)
bank = rp.ModelBank([drift])
bank.fit(pl.scan_parquet("drift.parquet"))   # learn all rows without materializing output
# Compare the final true slope with each grid point's estimate.
print(f"the true slope at the last row: {slope[-1]:.2f}")
for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
    print(f"half-life {r['instance']}, ridge {r['ridge']:g}: slope {r['coef']:.2f}")
```

```text
the true slope at the last row: 3.00
half-life @h200, ridge 1e-06: slope 2.98
half-life @h200, ridge 0.1: slope 2.71
half-life @h20000, ridge 1e-06: slope 2.11
half-life @h20000, ridge 0.1: slope 1.92
```

The `200`-row half-life tracks the final slope closely (`2.98` versus `3.00`), whereas the `20,000`-row half-life averages over the entire stream where the slope hovered near `2`. Adding `ridge=0.1` divides each slope by roughly `1 + 0.1/var(x)` (here `1.1`) because `ridge` adds directly to the feature variance in the normal equations.

#### See also

Guides for configuring `ewridge`:

- Fit grids of `ridge` values and `feature_sets` from one shared Gram in [Grids, instances and slots](explanation/grids-and-instances.md#how-a-grid-shares-its-work).
- Control solve frequency with `solve_every` and `max_rows_between_solves` in [Choose when `ewridge` solves](how-to/choose-when-ewridge-solves.md).
- Initialize from a previous fit using `coef_prior` and `ridge_scale="sum"` in [Start from a prior fit](how-to/start-from-a-prior-fit.md).
- Blend each new session toward a long-run fit with `session_shrink` and `long_half_life` in [Blend each session with the long run](how-to/blend-each-session-with-the-long-run.md).
- Accelerate wide feature sets with `gram_block_rows` and `gram_threads` in [Fit hundreds of features](how-to/fit-hundreds-of-features.md).

Related models and offline tools:

- [`rls`](#rls--recursive-least-squares): exact recursive least squares with half the precision loss on near-collinear designs.
- [`huber`](#huber--robust-regression): running sums of the same shape with residual-based outlier down-weighting.
- [GRAM.md](GRAM.md): extract, pool, and solve saved Grams offline.

#### Notes

**Empirical Bayes (`evidence=True`).** With decay off and `evidence=True`, `ewridge` matches scikit-learn's `BayesianRidge` in both fitted coefficients and predictive standard deviation `pred_std_<t>`. Parity holds under both the scale-invariant default `evidence_prior=0.0` (exact maximum marginal likelihood) and scikit-learn's `1e-6` prior (which scales with target variance).

**Exact OLS parity and memory.** With decay off and `ridge=0`, `ewridge` computes ordinary least squares over all seen rows in any order, matching `numpy.linalg.lstsq` to `2e-13` forward or backward. On `6M` rows × `20` features streamed from Parquet, peak memory reached `1.4 GB` compared to `3.97 GB` for `lstsq`.

**Linear equality constraints (`constraints=(R, r)`).** Passing a full-row-rank `q × k` matrix `R` and length-`q` vector `r` constrains the `k` slopes to satisfy `R β_slopes = r` while leaving any intercept free. Both `ewridge` and `rls` solve the constrained quadratic program by exact null-space projection `β_c = β_u − A Rᵀ (R A Rᵀ)⁻¹ (R β_u − r)`. Both project `se_coef`, `error_inflation`, and `support_coef` via `A_c = A − A Rᵀ (R A Rᵀ)⁻¹ R A`, preserving exact parity between `rls` and `ewridge(ridge_scale="sum")`. In TOML or JSON, write `constraints = { matrix = [[...]], rhs = [...] }`. Equality constraints cannot be combined with `feature_sets`, `coef_min`, `coef_max`, or `coef_sum`, and are refused if `R` is rank-deficient or if `q < 1` or `q > k`.

**Box bounds and fixed slope sums (`coef_min`, `coef_max`, `coef_sum`).** Passing slope bounds (`coef_min` and `coef_max`, as scalars or per-feature lists using `-inf`/`inf` for unbounded entries) or a fixed sum (`coef_sum`) solves a constrained ridge quadratic program in original feature units, even when `standardize=True`. A warm-started primal active-set solver runs on `ewridge`'s solve schedule and leaves the intercept unconstrained when `fit_intercept=True`. Setting `coef_min=0.0, coef_sum=1.0` fits simplex-constrained convex combinations directly.

Under box or sum constraints, `ewridge` keeps `min_weight` at `0` and gates readiness on the unconstrained `max_error_inflation` over the same moments. Because the constrained fit projects the unconstrained estimate onto a convex set containing the true coefficients (in the Gram's metric), its estimation error cannot exceed the unconstrained error. A bare row-per-unknown count says nothing about conditioning, whereas checking the unconstrained noise gate requires one `k × k` factorization per solve. A zero-variance feature takes the value in its box closest to `0` (or to `coef_prior` when set), and the remaining features satisfy `coef_sum` without it—matching how linear equality constraints drop constant columns. If the Hessian is singular (collinear features at `ridge = 0`), the solver starts from the projection of zero so `rheon.gram.solve` stays deterministic across Grams, incrementing `solve_failures`. Reaching the iteration cap increments `solve_failures` identically. Because active constraint sets depend on the data, `support_coef` is omitted, and `emit_se_coef`, `emit_robust_se`, `emit_error_inflation`, `emit_influence`, `feature_sets`, and `constraints` are refused.

**Hierarchical shrinkage (`prior_from`, `prior_weight`, `prior_include_intercept`, and column `coef_prior`).** Setting `prior_from="<parent>"` with a positive `prior_weight` shrinks a child `ewridge` spec toward a parent spec in the same `ModelBank` (for example, shrinking per-ticker models toward a sector or market model). Under `standardize=False`, the sum-scale normal equations add `prior_weight * D_prior * (β − β_parent)`, where `D_prior = I` when `prior_include_intercept=True` (the default) and `D_prior = diag(0, 1, ..., 1)` when `prior_include_intercept=False`. Because that penalty acts in raw feature units, a slope shifts from the parent toward the child once `W · var(x_i)` exceeds `prior_weight`. Thus `prior_weight` acts like a row count for unit-variance features, while a feature of spread `0.01` requires `10⁴` times as many rows. Under `standardize=True`, shrinkage acts on standardized coordinates `[β₀ + m·β, s∘β]`, making `prior_weight` act as a consistent row count in every unit. Zero-variance columns inherit the parent's slope directly. When a child group has little or zero weight `W`, it borrows smoothly from the parent and predicts from its first row. `min_weight` defaults to `0`, falling back to one row per unknown whenever the parent supplies no prior for a solve.

Within each chunk, the bank evaluates parent specs before children in topological order. Predictions on row `t` never see row `t`'s target from either spec, and after row `t` the child solves toward the parent's post-row-`t` coefficients on its own solve schedule. Parent and child must share identical `targets`, `features` (in the same order), and `fit_intercept`. The parent must fit linear coefficients on a single decay and ridge combination and cannot have a shorter `embargo` or looser `label_clock` than the child. Without a clock, an embargo counts rows per group, so a grouped child with an embargo must pair with a parent using the same `group`. Otherwise an ungrouped parent would release targets early and leak them into its coefficients. With formula targets over window operators, parent and child must share the same `group`, `clock`, and clock policy. On any row behind the parent's clock—such as a skipped stale row or a zero-weight row—the parent has already learned future targets, so the child ignores the parent prior on that row.

Passing a column name to `coef_prior="<col>"` with `prior_weight` reads a row-varying prior vector from a `List(Float64)` column instead of a parent spec. Each row's prior represents the prior *after* that row and may incorporate that row's target. Under `embargo`, `label_clock`, or a formula target, every held row retains its own prior until release rather than taking the releasing row's prior, preventing leakage before the target is known. Both `prior_from` and column `coef_prior` compose with `standardize=True`, `fit_intercept=False`, `ridge_scale`, `window_size`, linear `constraints`, and box/sum bounds (`coef_min`, `coef_max`, `coef_sum`), and incorporate the prior precision into `se_coef`, `error_inflation`, and `support_coef`. Both are refused alongside `feature_sets`.

**Conditioning limit on NIST reference datasets.** On NIST's hardest datasets solvable via normal equations in double precision, correlation condition numbers reach `2.7e6`, well inside `ewridge`'s conditioning ceiling. On `Filip` (a degree-10 polynomial conditioned at `1.5e16`), `ewridge` detects the rank loss and withholds the fit, whereas `rls` preserves `7` accurate digits by rotating the design instead of squaring it. See the docstring's Notes for the exact conditioning threshold and check.

### `rls` — recursive least squares

*API:* [`rheon.spec.rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls) — *Rust:* [`rls.rs`](../crates/rheon-core/src/rls.rs) — *Outputs:* [fields](OUTPUTS.md#rls)

Square-root recursive least squares that updates the exact ridge solution on every row.

Use `rls` when coefficients must update on every single row or when feature designs are heavily collinear. It updates a Cholesky factor via rotations in `O(k²)` per row for `k` features, whereas `ewridge` solves a `k × k` system periodically. Its initial prior fades exponentially as rows arrive. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) on long streams where a feature can stay constant for extended periods (which causes RLS wind-up), and use [`huber`](#huber--robust-regression) with `ridge_scale="sum"` when you want sum-scale ridge regression with Huber robustness.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls), and output fields in [OUTPUTS.md](OUTPUTS.md#rls). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

`A` and `b_j` store decayed sums (rather than means) of `z zᵀ` and `y_j·z`, initialized at `A₀ = delta·I` (corresponding to the textbook prior `P₀ = I/delta`). Because `A` is a sum, row weights enter on the sum scale and larger weights overwhelm the prior sooner ([Weights](how-to/weight-rows.md)). The engine maintains the Cholesky factor of `A` and folds each row in through Givens rotations (the square-root form):

```
A'   = λA + w·z zᵀ        b_j' = λb_j + w·y_j·z        β_j = A⁻¹ b_j
A₀   = delta·I            b_j₀ = delta·β₀_j             β₀_j = coef_prior (0 by default)
```

#### Example

**`rls` matches `ewridge(ridge_scale="sum")` solved on every row to better than `1e-9`.** Here `delta` plays the role of `ridge` on a stream whose slope drifts from 1 to 2:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 0.5 + slope * x0 - x1 + noise with slope drifting from 1 to 2.
rng = np.random.default_rng(2)
n = 5_000
x0, x1 = rng.standard_normal((2, n))
y = 0.5 + (1.0 + np.arange(n) / n) * x0 - x1 + 0.3 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": y}).write_parquet("rls.parquet")

# Compare rls directly against sum-scale ewridge solved on every row.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=10.0, half_life=300.0)
specs = [
    rp.spec.rls("rls", delta=2.0, **common),                      # fading prior A_0 = 2*I
    rp.spec.ewridge("sum", ridge=2.0, ridge_scale="sum",          # matching fading prior on sum scale
                    max_rows_between_solves=1, **common),         # solve every row
]
out = pl.scan_parquet("rls.parquet").rheon.fit_predict(specs).collect()
# Check maximum prediction difference and inspect final rls coefficients.
gap = (out["rls"].struct.field("pred_y") - out["sum"].struct.field("pred_y")).abs().max()
print(f"the two predictions differ by less than 1e-9 on every row: {gap < 1e-9}")
print("planted at the last row: [0.50, 2.00, -1.00]")
print("rls's coefficients at the last row:", [round(c, 2) for c in out["rls"].struct.field("coef").drop_nulls()[-1]])
```

```text
the two predictions differ by less than 1e-9 on every row: True
planted at the last row: [0.50, 2.00, -1.00]
rls's coefficients at the last row: [0.52, 1.92, -0.99]
```

#### See also

Alternatives and multi-target notes:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): equivalent fit under `ridge_scale="sum"` solved on a schedule, with a mean-scale default `ridge` that avoids wind-up (see *Wind-up* in `rls`'s docstring Notes).
- [`huber`](#huber--robust-regression): sum-scale ridge regression with Huber outlier down-weighting.
- [`kalman`](#kalman--random-walk-β-dynamic-linear-model): explicit random-walk coefficient drift.
- [Fit targets that go missing on different rows](how-to/fit-targets-that-go-missing-on-different-rows.md): because `rls` shares one factor across targets, it learns a row only when every target is non-null.

#### Notes

**Reference parity and numerical stability.** `rls` agrees with `ewridge(ridge_scale="sum")` solved on every row to better than `1e-9`. On unit-weighted row clocks, it agrees with padasip's `FilterRLS` (which updates `P` directly) to `1.6e-14` relative error. On NIST's `Filip` degree-10 polynomial (correlation condition number `1.5e16`), `rls` retains `7` accurate digits where `ewridge` withholds the fit, because Givens rotations update the triangular factor directly instead of squaring `zᵀz`.

### `lasso` — lasso path, its penalty chosen as it runs

*API:* [`rheon.spec.lasso`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso) — *Rust:* [`lasso.rs`](../crates/rheon-core/src/lasso.rs) — *Outputs:* [fields](OUTPUTS.md#lasso)

Online lasso and elastic-net regularization path with automatic per-row penalty selection.

Use `lasso` when you want sparse regression models where weak features drop to exact zero. Every penalty in `penalties` emits a prediction, and `penalty_selected_<t>` tracks whichever penalty has the lowest exponentially weighted out-of-sample squared error so far, reusing the same Gram. Use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for dense ridge fits, and [`ftrl`](#ftrl--online-logistic-regression) for sparse logistic regression on `0/1` targets.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso), and output fields in [OUTPUTS.md](OUTPUTS.md#lasso). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

`lasso` accumulates the same centered running sums as `ewridge`. On each scheduled solve, it runs warm-started coordinate descent across `penalties` on standardized moments: the first penalty starts from the previous solve, and each subsequent penalty starts from the previous penalty's solution. Let `C` be the feature correlation matrix, `s_i` the standard deviation of feature `i`, and `c_i = cov(x_i, y)/s_i`. Here `b_i = β_i·s_i` is the standardized slope, and `s_y` is the target spread (standard deviation with an intercept, or root mean square without one). Each coordinate pass steps every `i`:

```
ρ_i = c_i − Σ_{j≠i} C_ij b_j
b_i = soft(ρ_i, l·l1_ratio) / (C_ii + l·(1 − l1_ratio))      soft(v, t) = sign(v)·max(|v| − t, 0)
stop after a sweep that moves no b_i by tol·max(s_y, maxᵢ |c_i|) or more, or after max_iter sweeps
β_i = b_i / s_i         β_0 = ȳ − m·β         m the features' means, ȳ the target's
```

Without an intercept, moments are uncentered, features scale by root mean square, and no intercept is computed. Under `positive=True`, slope updates clamp at zero (`max(ρ_i − l·l1_ratio, 0)`) while leaving any intercept unconstrained.

#### Example

**Track an entire penalty path and read the online winner on every row.** Here 3 of 20 features drive the target, and the selected penalty recovers exactly those three nonzero slopes:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 20 features where only x0, x1, and x2 have nonzero true slopes.
rng = np.random.default_rng(3)
n, k = 5_000, 20
x = rng.standard_normal((n, k))
y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 1.0 * x[:, 2] + rng.standard_normal(n)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(x, schema=names).with_columns(y=y).write_parquet("wide.parquet")

# Fit four decreasing penalties together and select the lowest-error penalty online.
las = rp.spec.lasso(
    "las", targets=["y"], features=names,
    half_life=float("inf"),                  # equal weight on every row
    penalties=[0.3, 0.1, 0.03, 0.01],        # warm-started path from strongest to weakest penalty
)
bank = rp.ModelBank([las])
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("wide.parquet")))   # stream output chunks
# Inspect the final selected penalty and its surviving nonzero slopes.
chosen = out["las"].struct.field("penalty_selected_y")[-1]
slopes = bank.coef().filter(pl.col("penalty") == chosen, pl.col("term") != "intercept")
kept = slopes.filter(pl.col("coef") != 0.0)
print(f"penalty in force at the last row: {chosen}")
print("planted: x0 2.00, x1 -1.50, x2 1.00, the other 17 0")
print(f"coefficients left nonzero: {kept.height} of {slopes.height}:",
      {r["term"]: round(r["coef"], 2) for r in kept.iter_rows(named=True)})
```

```text
penalty in force at the last row: 0.03
planted: x0 2.00, x1 -1.50, x2 1.00, the other 17 0
coefficients left nonzero: 3 of 20: {'x0': 1.97, 'x1': -1.44, 'x2': 0.99}
```

#### See also

Related models and path-tuning guides:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): dense ridge regression on the same running sums.
- [GRAM.md](GRAM.md): offline `rheon.gram.lasso_path` running identical coordinate descent on a saved Gram.
- [`ftrl`](#ftrl--online-logistic-regression): sparse online logistic regression for `0/1` targets.
- [Forget rows past a window](how-to/forget-rows-past-a-window.md): hard windows cut both sums and selection errors at the same boundary so a feature constant inside the window receives an exact zero slope.
- [Choose columns on the lasso path](how-to/choose-columns-on-the-lasso-path.md): scaling `penalties` to target spread, ranking across all past residuals, and adjusting iteration counts.

#### Notes

**Online penalty selection evaluates every prediction, including rows withheld by `min_weight`.** Skipping warm-up rows in the selection metric would make the chosen penalty depend on `min_weight`. Across 50 random seeds (`6` penalties, `t(4)` noise, `3,000` rows), gating the selection metric changed the chosen penalty relative to `min_weight=0` on `6` seeds at default `min_weight` and `13` at `min_weight=50`.

**Reference parity.** With decay off, every point on `lasso`'s path matches statsmodels' elastic net on the same rows: at penalty `0.1` with a pure-noise third feature, coefficients match within `1e-7` and both zero the noise column. At penalty `0`, predictions match NumPy least squares within `1e-6`. Every solution is verified against Karush-Kuhn-Tucker optimality conditions, and `rheon.gram.lasso_path` is checked against scikit-learn's `enet_path`.

### `kalman` — random-walk-β dynamic linear model

*API:* [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) — *Rust:* [`kalman.rs`](../crates/rheon-core/src/kalman.rs) — *Outputs:* [fields](OUTPUTS.md#kalman)

Dynamic linear regression whose coefficients drift as random walks, tracked by a Kalman filter.

Use `kalman` when individual coefficients drift at their own speeds—faster than a single exponential half-life can track—or when unsupported coefficients should revert toward zero (`revert_half_life`). Use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for coefficients that stay steady over a half-life, and [`rls`](#rls--recursive-least-squares) for exact least squares with a fading prior.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman), and output fields in [OUTPUTS.md](OUTPUTS.md#kalman). Shared spec settings live in [What every spec takes](#what-every-spec-takes). Here `half_life` decays the observation-noise estimate and feature standardization, while `coef_half_life` governs how quickly each coefficient can drift.

**Multi-horizon predictions (`forecast_spans`).** Setting `forecast_spans` emits predictions at each clock horizon `Δ` ahead of the current row, holding the current row's features fixed with no intervening observations. `forecast_<h>_<t>` gives the expected prediction, `forecast_sum_<h>_<t>` gives its integral over `[0, Δ]`, and `forecast_var_<h>_<t>` gives its variance after propagating the posterior covariance across `Δ` plus elapsed drift since the previous observation. At `Δ = 0`, `forecast_<h>_<t>` equals `pred_<t>`. Under a plain random walk, predictions stay flat with `Δ` while variance grows. With `revert_half_life`, predictions decay toward zero while variance widens. Against `filterpy` on identical unstandardized rows with known observation noise, all three fields match to `1.4e-15`.

#### The update

For each target `j`, `β_j` holds the coefficients and `R_j·P_j` their posterior covariance. `P_j` is stored in units of the observation noise `R_j` (or fixed `obs_var` when supplied). `R_j` tracks the exponentially weighted mean of each row's normalized squared innovation (`e² / v`, counting one per row) so the predictive variance `R_j·v` stays calibrated across varying leverage and row weights. Let `z̃` denote `z` standardized by prior running means `m` and standard deviations `s`, i.e., `[1, (x − m)/s]` (or `x/r` using root mean square `r` without an intercept), or raw `z` under `standardize=False`. Let `d` be the capped clock step (at `gap_cap`), `κ_i` be coefficient `i`'s `revert_half_life`, and `Q` be the process noise in `P_j`'s units—`(ln 2/h_i)²` from `coef_half_life` `h_i`, or `q_i/R_j` from `q`:

```
β_j ← Φβ_j     P_j ← ΦP_jΦ        Φ = diag(2^(−d/κ_i))        the reversion, every row
D_j ← D_j + d                                                the clock since y_j was last observed
P_j ← P_j + Q·D_j²,  D_j ← 0                                 the drift, on a row that observes y_j
v   = z̃ᵀP_j z̃ + 1/w                 the innovation's variance
K   = P_j z̃ / v                     the gain
β_j ← β_j + K(y_j − z̃ᵀβ_j)          P_j ← P_j − K z̃ᵀP_j
```

A row's weight `w` scales observation precision so its observation variance is `R_j / w`. For a reverting coefficient across gap `D`, drift uses `Q_i·g_i(D)²` in place of `Q_i·D²`, where `g_i(D) = (1 − 2^(−D/κ_i))/θ_i` and `θ_i = ln 2/κ_i`. That matches `Q_i·D²` for short gaps and saturates at `Q_i/θ_i²`, keeping uncertainty bounded across long runs of null targets. See the docstring's update equation for the absolute-covariance form used when `obs_var` is fixed.

The final covariance subtraction cancels two values of size `P_j` to form the smaller posterior, incurring rounding error around `u·p0` (where `u` is machine unit roundoff). At `p0 = 1e12`, standard covariance updates lose precision to the fourth decimal place. Setting `covariance_form = "square_root"` stores `P_j` as an upper-triangular factor `P_j = C Cᵀ` and updates `C` column by column via Carlson's algorithm (`f = Cᵀz̃`, `a_0 = 1/w`, `a_j = a_{j−1} + f_j²`):

```
C_j ← √(a_{j−1}/a_j)·C_j − f_j/√(a_{j−1}a_j) · Σ_{i<j} C_i f_i
```

Because `C` has magnitude `√p0`, rounding drops to `u·√p0`. Use `"square_root"` for vague priors (`p0` around `1e8` or larger). On arm64, square-root steps take `1.14`–`1.72×` standard runtime without drift, and `2.4`–`16×` with `coef_half_life` or `q` (`5`–`50` coefficients, updating `C` per coefficient). At `p0 = 1e15`, it matches statsmodels' exact diffuse Kalman filter to `3.3e-13`, whereas standard covariance form drifts by up to `0.78`.

#### Nonlinear observations (EKF and UKF)

Set `filter = "ekf"` (iterated extended Kalman filter) or `filter = "ukf"` (unscented Kalman filter) for nonlinear inverse links `μ = g⁻¹(η)` over the drifting linear index `η = z̃ᵀβ`, with variance `φ V(μ) / w`:

| `family` | `link` (default first) | variance `V(μ)` | target support |
|---|---|---|---|
| `"gaussian"` | `"log"`, `"logit"` | `1` (fixed `obs_var` required) | any finite value |
| `"poisson"` | `"log"` | `μ` | `y ≥ 0` |
| `"binomial"` | `"logit"` | `μ(1 − μ)` | `0 ≤ y ≤ 1` |
| `"gamma"` | `"log"`, `"inverse"` | `μ²` | `y > 0` |
| `"tweedie"` (`var_power = p`) | `"log"`, `"power"` | `μᵖ` (`p > 1`, `p ≠ 2`, default `1.5`) | `y ≥ 0` (`1 < p < 2`) or `y > 0` (`p > 2`) |

Gaussian observations with the identity link are already linear, so `filter = "linear"` is exact and `"ekf"`/`"ukf"` refuse that combination.

State transition `β⁻ = Φβ`, `P⁻ = ΦPΦ + Q·g(D)²` stays identical under nonlinear observations. `P` is kept on the absolute `η` scale with explicit `q` and per-slope prior `p0`. The intercept prior is diffuse: the first target observation `y` initializes `η = g(μ₀)` with variance `φ V(μ₀) / (w m²)`. Here `μ₀` equals `y` inside the link domain, or the Jeffreys posterior mean `1/(2w)` (for zero counts) or `(wy + ½)/(w + 1)` (for `0` or `1` binomial targets). `coef_half_life`, `share_p`, `forecast_spans`, and `covariance_form = "square_root"` are refused under nonlinear filters. Use `dispersion` to set the fixed scale `φ > 0` on non-Gaussian families (where `obs_var` is refused).

- **EKF (`filter = "ekf"`):** Each row depends on `β` only through `η = z̃ᵀβ`, so the posterior mode lies along `P⁻z̃`. It minimizes `min_δ δ²/(2v) + w d(y, g⁻¹(η̃ + δ))/(2φ)` (`v = z̃ᵀP⁻z̃`, unit deviance `d`). Newton steps on observed curvature (falling back to Fisher scoring when non-positive) converge from `δ = 0` to machine precision via backtracking line search inside the link domain—yielding the iterated EKF posterior. Its first Fisher step matches plain EKF: `δ = v m (y − μ̃) / s`, `s = m² v + φ V(μ̃) / w`, `m = dμ/dη`. At the mode, `β ← β⁻ + (δ / v) P⁻z̃` and `P ← P⁻ − s K Kᵀ` with `K = (m / s) P⁻z̃` (`O(k²)` per row, `O(1)` per iteration). For `"log"` and `"logit"`, `η` clips to `±30`. Without iterating, a single linearized step sent mean-50 counts to `4.4e10` on the first prediction and pushed `"inverse"` links into `η ≤ 0`, halting learning permanently.
- **UKF (`filter = "ukf"`):** Propagates sigma points through `g⁻¹(clip(·))` to compute predicted mean `ζ̄`, innovation variance `s`, and cross-covariance `C`. It then sets `β ← β⁻ + K(y − ζ̄)` and `P ← P⁻ − s K Kᵀ` (`K = C / s`). `ukf_noise = "expected"` (default) uses `φ Σ Wm_i V(ζ_i) / w`, while `"plugin"` uses `φ V(g⁻¹(η̃)) / w`.
  - `ukf_rule = "scalar_index"` (default) applies the 3-point Gauss-Hermite rule (`0, ±√3·s`, weights `2/3, 1/6, 1/6`) directly along `η ~ N(z̃ᵀβ⁻, z̃ᵀP⁻z̃)` in `O(k²)` with 3 link evaluations per row. It is feature-order invariant and beat the full rule against the exact posterior on 8 of 9 `k = 2` grid settings and 7 of 9 static MAP settings.
  - `ukf_rule = "merwe"` builds `2k + 1` Wan and van der Merwe scaled sigma points via Cholesky in `O(k³)` with defaults `ukf_alpha = 1`, `ukf_beta = 2`, `ukf_kappa = 0`. Using `ukf_alpha = 1` keeps the center weight at `0` rather than `−10⁶` at `ukf_alpha = 1e-3`.
- **Domain and stability guards:** A UKF row falls back cleanly to iterated EKF (without artificial jitter) whenever Cholesky fails on `P⁻` or a sigma point hits `η ≤ 0` under `"inverse"` or `"power"`. It falls back identically if the UKF posterior index lacks a valid mean or lowers observation likelihood relative to the prior. Both `"inverse"` and `"power"` require `fit_intercept = True`. Rows with non-positive prior index withhold their prediction (`withheld_reason` `not_identified`) while still stepping the filter from the observation's own index.
- **Fixed-lag smoothing:** `smooth_lag` composes directly with `filter = "ekf"` and `filter = "ukf"`, running the RTS backward recursion along the linear state transition over stored filter steps.

#### Prior mean (`coef_prior`) and innovation diagnostics (`emit_loglik`, `emit_mahal`)

Both linear and nonlinear filters accept a prior coefficient mean via `coef_prior`. The linear Gaussian filter supports per-row out-of-sample innovation diagnostics via `emit_loglik` and `emit_mahal`.

- **`coef_prior`:** Sets the prior mean `β_0` per target with shape `(n_targets, k_total)` in original feature units (intercept first when `fit_intercept = True`), with all finite entries. Supported for both linear and `"ekf"`/`"ukf"` filters. Because the prior defines `c_0 + Σ c_i x_i` in caller units, coordinate changes preserve it. Under `standardize = True`, each slope prior acts on raw features until that feature's scale stabilizes, then maps into standardized coordinates while shifting the intercept by `c_i m_i` so predictions stay unchanged. Wherever the intercept prior is diffuse (linear filter without `obs_var`, and all nonlinear filters), the intercept entry is ignored because the first observation anchors the level directly. `revert_half_life` always reverts toward `0` (`β ← Φβ`), never toward `coef_prior`.
- **`emit_loglik` and `emit_mahal`:** Linear Gaussian filter only (refused under `filter = "ekf"`, `filter = "ukf"`, non-Gaussian families, or non-identity links). Evaluated strictly before learning the row from one-step innovation `ν = y − z̃ᵀβ⁻` and innovation variance `S = z̃ᵀP⁻z̃ + R / w`:
  - `loglik_<t> = −½ (ln(2π) + ln(S) + ν² / S)` (Gaussian innovation log-likelihood)
  - `mahal_<t> = |ν| / √S` (innovation Mahalanobis distance in standard deviations, unsquared)

  When `obs_var` is unset, `R` uses the pre-row noise estimate `σ²_j` (never the current row's innovation), so both outputs stay null until `σ²_j` is positive. Both outputs remain null while withheld by a gate, on zero-weight rows, when the target is null or a formula target, on a diffuse intercept's first observation, or while `P` is unsized.

#### The fixed-lag smoother

Setting `smooth_lag = L` emits retrospective coefficient estimates `L` target observations later, incorporating all data seen up to the emitting row. Outputs appear in `smoothed_coef` (same layout as `coef`), `smoothed_se_coef` (when `emit_smoothed_se` is enabled), and `smoothed_for_<t>` (the clock stamp of the earlier row being described). Whereas `coef` uses data only up to that row, smoothed outputs incorporate the next `L` positive-weight observations of that target (zero-weight rows and null targets do not advance the lag).

After observation `t`, the Rauch-Tung-Striebel recursion steps back `L` observations. Let `β_n`, `P_n` denote the filtered state after observation `n`, and `β⁻`, `P⁻` the prior entering `n + 1` through transition `F` (reversion `Φ` plus any standardizer coordinate transform):

```
G_n = P_n Fᵀ (P⁻_{n+1})⁻¹
m ← β_n + G_n (m − β⁻_{n+1})          from m = β_t
V ← P_n + G_n (V − P⁻_{n+1}) G_nᵀ     from V = P_t
```

Each backward step uses only observation `n`'s filtered pair and the smoothed pair at `n + 1`, so `L` steps yield the exact smoother for `t − L` given observations through `t`. Gains are computed once per arrival from the next observation's prior, and the backward pass runs only on emitting rows. State holds `L` gain matrices of `k²` entries per covariance (`k` coefficients), validated upfront against `max_state_bytes` (`256 KB` per group by default).

Smoothed estimates never feed back into filtering, so live predictions match the plain filter bit for bit. Each smoothed output is written on the row that *completes* the lag (tagged with `smoothed_for_<t>`) rather than on the historical row itself, preventing accidental look-ahead leakage. If fed as a target for the earlier row, attach an `embargo` at least as wide as the lag span on the downstream spec. When the spec itself uses `embargo` or a formula target, one arriving row can release zero, one, or multiple held rows. In that mode, `smoothed_coef` and `smoothed_se_coef` become `List(List(Float64))` and `smoothed_for_<t>` becomes `List(<clock>)`, holding one entry per emitting release in release order (or null when none emit). `smooth_lag` is refused under `covariance_form = "square_root"`. Whenever the filter resets continuity (covariance re-sizing, rejected coordinate change, or failed factorization), smoothing stops at the break so earlier observations smooth strictly up to that boundary. Retrieve the final `L` unfinished observations at end of stream via [`bank.smoothed_tail()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.smoothed_tail).

#### Example

**A drifting Kalman slope adapts rapidly to a regime jump that running sums average away.** Here the true slope jumps from 1 to 3 at row 2,000. `kalman` uses `coef_half_life=20.0` while `ewridge` decays with `half_life=200.0`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a slope on x that jumps from 1 to 3 at row 2,000 (1 row per clock unit).
rng = np.random.default_rng(4)
n = 3_000
x = rng.standard_normal(n)
slope = np.where(np.arange(n) < 2_000, 1.0, 3.0)
y = slope * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}).write_parquet("jump.parquet")

# Compare drifting Kalman coefficients against exponentially weighted ridge sums.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=200.0, coef_every=0)
specs = [
    rp.spec.kalman("kalman", coef_half_life=20.0, **common),            # drifting coefficients
    rp.spec.ewridge("ewridge", max_rows_between_solves=1, **common),    # solved on every row
]
out = pl.scan_parquet("jump.parquet").rheon.fit_predict(specs).collect()
# Compare estimated slopes immediately before and after the jump.
for row in (1_999, 2_010, 2_050, 2_200):
    k = out["kalman"].struct.field("coef")[row][1]     # [intercept, slope] after row
    e = out["ewridge"].struct.field("coef")[row][1]
    print(f"row {row}: truth {slope[row]:.0f}, kalman {k:.2f}, ewridge {e:.2f}")
```

```text
row 1999: truth 1, kalman 1.00, ewridge 1.01
row 2010: truth 3, kalman 1.56, ewridge 1.09
row 2050: truth 3, kalman 2.76, ewridge 1.45
row 2200: truth 3, kalman 3.04, ewridge 2.05
```

Ten rows past the jump, `kalman` has closed over a quarter of the gap, and by 200 rows it has fully converged, while `ewridge` is still averaging pre-jump history across its 200-row half-life.

#### See also

Related models and tuning guides:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): coefficients that remain steady across a half-life.
- [`rls`](#rls--recursive-least-squares): exact match to a zero-drift Kalman filter with fixed noise, `standardize=False`, no `revert_half_life`, `half_life=inf`, and `delta = 1/p0`.
- [`bank.predict()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.predict): applies reversion `Φ` across elapsed clock time since the last learned row when serving.
- [Choose a Kalman filter's drift speed](how-to/choose-a-kalman-drift-speed.md): setting per-coefficient drift and reversion rates and bounding out-of-sample extrapolation.
- [Scale a feature by its spread](how-to/scale-a-feature-by-its-spread.md): expressing slopes per current standard deviation under `standardize=False`.

#### Notes

**Under `coef_half_life`, the Kalman gain is independent of the running noise estimate.** Feeding an online noise estimate into the gain weights rows by inverse estimated noise, so a burst of large residuals can distort regression weights severely. In *The noise* (docstring Notes), a zero-drift filter exposed to a burst across one fifth of its first `500` rows pushed slopes to `[-25.5, 33.6]` against the least-squares fit `[4.1, -1.4]`. On the intraday returns of [VALIDATION.md](VALIDATION.md) section 5, noise-weighted gains gave R² `−0.059` (1-minute) and `−0.075` (5-minute) versus `−0.070` and `−0.101` for noise-independent gains—trading modest volatility-clustering R² for stability against residual bursts.

**Without `obs_var`, the intercept uses a diffuse prior so target level shifts cancel on row one.** The first target observation absorbs its entire innovation into the intercept, matching the exact infinite-variance limit (Durbin and Koopman, *Time Series Analysis by State Space Methods*, §5.2). By contrast, scaling an intercept prior by the online noise estimate absorbs level offsets slowly. At level `1e4` (`coef_half_life=200`, `half_life=300`), predictions remained `0.019`–`0.032` target standard deviations off the unshifted fit across rows `3,000`–`6,000`. Under `coef_half_life` without `obs_var`, neither gain nor prior reads noise scale, making warm-up completely invariant to target units.

**Reference parity.** With `standardize=False`, zero `q`, no `revert_half_life`, and fixed `obs_var=`, `kalman` reduces to exact Bayesian linear regression with ridge penalty `1/p0`, matching river's `BayesianLinearRegression` (no intercept) within `1e-12`. With `standardize=True`, each slope prior waits for its feature's scale and diverges from a static ridge. Against filterpy's `KalmanFilter`, matching explicit `q`, fixed `obs_var` with `p0`, and per-coefficient `coef_half_life` agree to `1.1e-15` relative error (and no-intercept standardized fits to `1.0e-14`). Setting `share_p=True` leaves predictions identical whenever all targets are present on every row (except under explicit `q`), matching per-target `P` bit for bit on section 4 of [VALIDATION.md](VALIDATION.md).

### `huber` — robust regression

*API:* [`rheon.spec.huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber) — *Rust:* [`robust.rs`](../crates/rheon-core/src/robust.rs) — *Outputs:* [fields](OUTPUTS.md#huber)

Exponentially weighted Huber regression on running sums that down-weights rows with large residuals.

Use `huber` instead of [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) when heavy outliers would pull ordinary least squares off course. Use [`quantile`](#quantile--robust-regression) for conditional medians or tail quantiles, and [`sgd`](#sgd--stochastic-gradient-descent) with `loss="huber"` when `O(k)` per-row updates are required instead of `O(k²)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber), and output fields in [OUTPUTS.md](OUTPUTS.md#huber). Unlike `ewridge`, `huber` accepts `ridge=` as a single scalar only (never a list). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Let `e` be the out-of-sample residual against the pre-row fit, `δ` be `huber_delta`, and `σ` be the pre-row residual scale. By default, `σ` is the MAD (exponentially weighted median of `|e|` divided by `Φ⁻¹(3/4) = 0.6745`). Each row enters [`ewridge`'s](#ewridge--exponentially-weighted-ridge-regression) running sums `S_j`, `η_j`, and `W_j` with its weight reduced by its residual, and `β_j` solves on `ewridge`'s schedule:

```
w_r = w · min(1, δσ / |e|)           the row's Huber weight; w itself until σ is above 0
S_j, η_j, W_j:  ewridge's update equations, at weight w_r in place of w
solve, ridge_scale="mean":  (S_j + ridge·D) β_j = η_j          D = I with a 0 at the intercept
solve, ridge_scale="sum":   (W_j·S_j + p·ridge·I) β_j = W_j·η_j
                            W_j after the Huber weights, and the intercept penalized too
```

Symbols `z`, `w`, `S_j`, and `η_j` match the [notation table](#models), `W_j` is the Huber-weighted sum behind `S_j` and `η_j`, and `p` is the cumulative decay product.

Because robust weights differ per target, `huber` maintains separate running sums per target rather than sharing one Gram across targets. The `norm` parameter switches from Huber's monotone weight (`"huber"`) to any of four redescending M-estimator norms matching `statsmodels.robust.norms`: `"tukey"` (biweight, default `huber_delta=4.685`), `"andrews"` (wave, `1.339`), `"hampel"` (three-part, `2.0`), or `"ramsay"` (exponential, `0.3`). Both `weight_sum` and the per-target weight checked by `min_weight` track raw weights `w`. Once a target reaches `huber_refit_rows` learned rows, those initial rows are refit once to convergence and online learning continues from that solution. See *The refit of the first rows* and *The scale* in the docstring's Notes for full details.

#### Example

**Outliers pull ordinary least squares far off slope, whereas default `huber` and `quantile` stay near truth.** Here roughly 2% of rows jump by +50 whenever `x > 0`, tilting the slope upward. Using non-robust RMS scaling (`huber_scale="rms"`) lets far more pull leak through:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 2x + noise with ~2% of rows corrupted by +50 where x > 0.
rng = np.random.default_rng(5)
n = 10_000
x = rng.standard_normal(n)
y = 1.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
wild = (rng.random(n) < 0.04) & (x > 0)
y[wild] += 50.0
pl.DataFrame({"x": x, "y": y}).write_parquet("wild.parquet")

# Compare least squares, MAD-scaled Huber, RMS-scaled Huber, and median regression.
common = dict(targets=["y"], features=["x"], half_life=float("inf"))
specs = [
    rp.spec.ewridge("ewridge", **common),
    rp.spec.huber("huber", **common),                         # defaults: huber_delta=1.345, huber_scale="mad"
    rp.spec.huber("huber_rms", huber_scale="rms", **common),  # non-robust RMS residual scale
    rp.spec.quantile("median", quantile=0.5, **common),
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("wild.parquet"))
# Print each model's fitted slope alongside the true slope of 2.
print(f"wild rows: {wild.sum()} of {n}; the true slope: 2")
for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
    print(f"{r['spec']}: slope {r['coef']:.2f}")
```

```text
wild rows: 218 of 10000; the true slope: 2
ewridge: slope 2.89
huber: slope 2.02
huber_rms: slope 2.18
median: slope 2.03
```

`huber` still assigns small nonzero weights to extreme outliers, landing close to truth (`2.02`). Median regression (`quantile=0.5`) reads only the residual sign beyond its narrow band ([`quantile`](#quantile--robust-regression)), bounding any outlier's pull to that of an ordinary row (`2.03`). Because outliers inflate the root mean square itself, `huber_rms` widens its threshold and drifts to `2.18`.

#### See also

Related models and guides:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least-squares fit on identical running sums.
- [`quantile`](#quantile--robust-regression): conditional quantile regression sharing the same sums, MAD scale, and refit mechanism.
- [`sgd`](#sgd--stochastic-gradient-descent) with `loss="huber"`: `O(k)` per-row Huber steps.
- [`rls`](#rls--recursive-least-squares): reproduced within `1e-9` by `huber` with `ridge_scale="sum"`, `huber_delta=inf`, `solve_every=0`, and `ridge` equal to `rls`'s `delta`.
- [Fit a Huber regression on a Gram](how-to/fit-huber-on-a-gram.md): exact offline Huber regression from a shared Gram in two passes per iteration.
- [Bound a run's memory](how-to/bound-memory.md#bound-the-rows-a-refit-holds): capping cross-group refit memory via `refit_budget`.
- [Reproduce an earlier version's fit](how-to/reproduce-an-earlier-versions-fit.md): disabling the initial refit with `huber_refit_rows=0`.

#### Notes

See [The robust scale and the refit of the first rows](explanation/robust-scale.md) for why residual scaling must be robust, 40-seed refit benchmarks, and the trade-off during abrupt level shifts.

**Initial refit sizing and iteration cap.** The refit executes once, and subsequent per-row throughput stays within `2%` of normal speed. By default, `huber_refit_rows` scales at `10` rows per feature above `50` and disables itself above `100` features (where one target's buffer would exceed `0.8 MB`), though an explicit count works at any width. Passing a count smaller than the number of coefficients (such as `200` rows at `1,000` features) leaves the problem ridge-dominated and hits the `200`-pass iteration cap (~`9 s` once, logged in `solve_failures`). Although a `50`-pass cap would take ~`2 s` there, `200` passes is needed for heavy one-sided contamination. Across `3,000` streams (`50`–`500` rows, up to `45%` one-sided shifts), `50` passes hit the cap on `127` streams for `huber` versus `8` at `200` passes (slowest: `428` passes). For `sgd(loss="huber")`, those counts were `149` and `9` (all nine above `39%` contamination).

**Reference parity.** One-pass `huber` matches a NumPy reference of its exact recursion within `1e-12` of `1 + |pred|` (max observed `1.9e-15`), and its initial refit matches statsmodels' `RLM` within `1e-5`. With `huber_delta=inf`, `ridge_scale="sum"`, and solving every row, it matches `rls` (`delta=ridge`) within `1e-9`. Against a full-stream offline objective such as scikit-learn's `HuberRegressor`, online `huber` lands close rather than exact for two structural reasons:

| reason | applies to |
|---|---|
| each row's Huber weight is computed from the pre-row fit | every row after the refit, or every row when the refit is disabled or skipped |
| `σ` is an exponentially weighted median (exact over buffered residuals before refit, sketch-estimated afterward or without refit) rather than the offline median of final residuals | every row (or root mean square under `"rms"`) |

### `quantile` — robust regression

*API:* [`rheon.spec.quantile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile) — *Rust:* [`robust.rs`](../crates/rheon-core/src/robust.rs) — *Outputs:* [fields](OUTPUTS.md#quantile)

Exponentially weighted quantile regression targeting the conditional `quantile` level of each target.

Use `quantile` for a conditional median immune to extreme targets, or for conditional tails such as the `0.9` quantile of returns where a conditional mean misses tail behavior. Use [`huber`](#huber--robust-regression) for a robust mean, and [`sgd`](#sgd--stochastic-gradient-descent) with `loss="quantile"` when `O(k)` per-row updates are required instead of `O(k²)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile), and output fields in [OUTPUTS.md](OUTPUTS.md#quantile). `quantile` accepts a scalar `ridge=` (refusing lists) and refuses `feature_sets` because out-of-band rows step through one per-target system. Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

`quantile` takes one out-of-sample Newton step per row on the check loss smoothed over a uniform kernel of half-width `h`, linearized around the pre-row fit. Let `e` be the residual, `τ` be `quantile`, and `σ` be the target's MAD residual scale (`|e|` median divided by `Φ⁻¹(3/4) = 0.6745`). Here `k` is the coefficient count, `n` is the decayed present-row count (1 per present row), `A` is the factorized in-band system, and `u` is the deviation from band feature means. Symbols `z`, `w`, `S_j`, and `η_j` follow the [notation table](#models):

```
ψ_τ(e) = τ − 1{e < 0}
h      = σ · max(quantile_eps, (k/n)^(2/5))      the band's half-width
|e| <  h:  a least-squares row (ewridge's update equations for S_j and η_j), with target  y + 2h(τ − ½)
|e| ≥  h:  nothing to S_j;  w · 2h · ψ_τ(e) · z  into η_j, over the band's weight,
           capped at  |e| / (1 + uᵀA⁻¹u)
```

The leverage cap ensures no single row moves its own prediction past its target residual. Rows fall back to plain least squares until `σ > 0` and while out-of-sample predictive variance `σ²(1/n + (k − 1)/(n − k − 1))` exceeds `σ²` (roughly two rows per coefficient). Like `huber`, `quantile` stores per-target running sums and runs a one-time exact refit once a target reaches `quantile_refit_rows` learned rows. See *Warm-up and rebuilding*, *The band*, and *The refit of the first rows* in the docstring's Notes.

#### Example

**`quantile=0.9` recovers the conditional 90% quantile line.** With unit-variance normal noise around `1 + 2x`, the true 0.9 quantile is `1 + 1.28 + 2x`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 2x + N(0, 1); its true 0.9 quantile is 2.28 + 2x.
rng = np.random.default_rng(4)
x = rng.standard_normal(20_000)
y = 1.0 + 2.0 * x + rng.standard_normal(20_000)
pl.DataFrame({"x": x, "y": y}).write_parquet("tail.parquet")

q90 = rp.spec.quantile(
    "q90", targets=["y"], features=["x"], half_life=float("inf"),
    quantile=0.9,                                  # target conditional quantile level
)
bank = rp.ModelBank([q90])
bank.fit(pl.scan_parquet("tail.parquet"))          # learn all rows without materializing output
# Compare fitted coefficients against the true 0.9 quantile line.
print("the true line: intercept 2.28, slope 2.00")
c = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
print(f"found: intercept {c['intercept']:.2f}, slope {c['x']:.2f}")
```

```text
the true line: intercept 2.28, slope 2.00
found: intercept 2.31, slope 1.99
```

Beyond its narrow band, median regression reads only the sign of each residual, so outliers exert no extra pull. In [`huber`'s example](#huber--robust-regression), `quantile(quantile=0.5)` estimates slope `2.03` against a true `2` where `ewridge` is pulled to `2.89`.

#### See also

Related models:

- [`huber`](#huber--robust-regression): robust conditional mean sharing the same MAD scale sketch.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): ordinary least squares on identical running sums.
- [`sgd`](#sgd--stochastic-gradient-descent) with `loss="quantile"`: `O(k)` per-row quantile gradient steps.

#### Notes

See [The refit of the first rows](explanation/robust-scale.md#the-refit-of-the-first-rows) for 50-stream benchmarks comparing `quantile`'s refit against statsmodels' `QuantReg`. Refit buffer sizing, default row count, and `refit_budget` behave identically to [`huber`](#huber--robust-regression).

**Reference parity.** One-pass `quantile` matches a NumPy reference of its recursion within `1e-9` of `1 + |pred|`. Against full-stream offline `QuantReg`, online `quantile` lands close rather than exact for three reasons:

| reason | applies to |
|---|---|
| each row is linearized around the pre-row fit | every row after the refit, or every row when the refit is disabled or skipped |
| `σ` is an exponentially weighted median (exact before refit, sketch-estimated afterward or without refit) rather than the offline median of final residuals | every row |
| the check loss is kernel-smoothed across the band `[-h, h]` | every row |

See *Why a Newton step* and *The scale* in the docstring's Notes for skewed-noise comparisons against `QuantReg` and MAD versus RMS scaling.

### `expectile` — expectile regression

*API:* [`rheon.spec.expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile) — *Rust:* [`expectile.rs`](../crates/rheon-core/src/expectile.rs) — *Outputs:* [fields](OUTPUTS.md#expectile)

Asymmetric least-squares expectile regression that weights positive residuals by `tau` and non-positive residuals by `1 - tau`.

Use `expectile` when a conditional tail summary should reflect *how far* observations fall into the tail rather than only their count—for instance, the `0.9` expectile of losses, latency, or demand. At `expectile=0.5`, the objective equals ordinary least squares. Use [`quantile`](#quantile--robust-regression) when you want a rank-based tail that extreme values cannot pull.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile), and output fields in [OUTPUTS.md](OUTPUTS.md#expectile). Because each expectile level assigns different asymmetric weights to every row, two levels share no running sums, so each spec fits one level. Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Let `a(r)` equal `tau` when `r > 0` and `1 - tau` when `r ≤ 0`, with `x`, `y`, `w`, and `λ` as in the [notation table](#models). Per target, `expectile` stores asymmetrically weighted `m`, `C`, `ȳ`, `c`, and total weight `S` beside raw-weighted `W`, feature means `μ`, and feature variances `s`:

```
pred = β₀ + xᵀβ_s             r = y − pred       (before the update)
a    = a(r), or ½ before the target's first fit
S    = λ S + w a              f = w a / S
W    = λ W + w                g = w / W
d    = x − m                  e = y − ȳ
m    = m + f d                ȳ = ȳ + f e
C    = (1 − f)(C + f d dᵀ)    c = (1 − f)(c + f d e)
s    = (1 − g)(s + g (x − μ)²)          μ = μ + g (x − μ)
β_s  = (C + ridge (W / S) diag(s))⁻¹ c        β₀ = ȳ − mᵀβ_s
```

`ridge` scales each slope penalty by `W` times that feature's variance while sparing the intercept, acting as `ridge` pseudo-rows in every feature's own units so `x`, `1000·x`, and `x + 10⁴` yield identical predictions. Feature spread `s` uses raw weights regardless of residual sign, matching the exact refit so online learning stays aligned immediately afterward. The default `ridge=1e-6` makes every solve well-defined from row one. Setting `ridge=0` targets the exact unpenalized loss and waits for one row per coefficient. Centered moments preserve numerical accuracy even when feature means dwarf their spreads.

Because one row's step cannot flip its own residual sign, one solve per row suffices—except that online sums cannot retroactively flip earlier rows' signs after coefficients shift. Each target therefore runs a one-time exact refit on its initial rows and rebuilds its running sums with those exact sign assignments. By default (when `refit_rows`, `refit_span`, and windows are unset), the buffer doubles from `max(16, 2 k)` rows up to the remaining share of `max_state_bytes` without a hard feature-count cutoff. It commits once the exact refit satisfies `n_kish ≥ 16 edf` and `max_i h_i ≤ 1/16` (or ≥95% of rows satisfy `h_i ≤ 1/32`). Both checks use asymmetric weights `w a` so tail levels wait for enough heavy-side rows. It commits early if decayed weight from the previous check has fallen to at most `7.5%`, or upon reaching the byte cap. Intermediate checks install their exact refit while waiting. At `expectile = 0.5`, one-pass sums are already exact least squares, so the default refit stays off. Each group reserves `max_state_bytes` against `refit_budget` (`1,280` concurrent refitting groups at defaults). Setting `refit_rows` fixes an exact count, while `refit_span` buffers from a target's first learned row through the first row at least `refit_span` ahead on the clock (enforcing `max_state_bytes` as rows arrive). Passing `window_rows` or `window_size` instead refits all rows inside the active window exactly on every row, iterating weighted least squares (with step halving if loss rises) until no residual sign changes.

#### Example

**`expectile=0.9` tracks the upper asymmetric tail pulled by right-skewed noise.** Unit-mean exponential noise has a `0.9` expectile near `2.03`, putting the true line around `1 + 2.03 + 0.5x`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 0.5x + Exp(1); its true 0.9 expectile is ~3.03 + 0.5x.
rng = np.random.default_rng(7)
x = rng.standard_normal(20_000)
y = 1.0 + 0.5 * x + rng.exponential(1.0, 20_000)
pl.DataFrame({"x": x, "y": y}).write_parquet("skewed.parquet")

# Fit the 0.9 expectile across the entire stream.
upper = rp.spec.expectile(
    "upper", targets=["y"], features=["x"], half_life=float("inf"),
    expectile=0.9,                                 # asymmetric tail level
)
bank = rp.ModelBank([upper])
bank.fit(pl.scan_parquet("skewed.parquet"))        # learn all rows without materializing output
# Inspect the recovered intercept and slope.
c = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
print(f"found: intercept {c['intercept']:.2f}, slope {c['x']:.2f}")
```

```text
found: intercept 3.03, slope 0.51
```

#### See also

Related models:

- [`quantile`](#quantile--robust-regression): rank-based conditional quantile insensitive to extreme values.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): exact least squares (equivalent to `expectile=0.5`) with full diagnostics.
- [`huber`](#huber--robust-regression): outlier-resistant conditional mean.

#### Notes

**Reference parity.** `expectile` implements the same objective as statsmodels' `RLM` with `MQuantileNorm(tau, LeastSquares())`: the initial refit matches it to `2.3e-14` relative error, and exact hard-window fits match to `7.6e-15`. An intercept-only window matches `scipy.stats.expectile` within `2` ulps of the largest target. At `tau = 0.5`, the one-pass step is exact decayed least squares to rounding. At asymmetric levels (`tau ≠ 0.5`), one-pass steps are a streaming approximation. Across 10 seeds with decay, fitted values averaged `0.02` to `0.4` full-sample sampling standard errors from exact decayed expectiles (worst case `1.2` at `500` rows, `tau = 0.9`). Without decay, the initial refit shrank that discrepancy fivefold at `500` rows.

**State bounds.** Running sums store `k(k+1)/2 + 2k + 4` numbers per target for `k` coefficients. Fixed refit buffers store `refit_rows · (features + 2)` numbers per target until refit, and `window_rows` stores `8 (features + targets + 1) + targets` bytes per row. Both validate upfront against `max_state_bytes` (`256 KB` default, `64 MiB` max). Clock windows (`window_size`) check `max_state_bytes` dynamically as rows arrive, issuing one warning per group at half capacity and refusing the chunk at the cap with the group name and byte count.

**Zero-weight rows.** Rows with weight `0` receive predictions without entering any clock step, window, or `weight_sum`. The next positive-weight row decays directly from the previous counted row.

### `sgd` — stochastic gradient descent

*API:* [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd) — *Rust:* [`sgd.rs`](../crates/rheon-core/src/sgd.rs) — *Outputs:* [fields](OUTPUTS.md#sgd)

Online stochastic gradient descent taking one gradient step per row across six loss functions.

Use `sgd` when per-row learning must stay `O(k)` for `k` features without solving linear systems. With `loss="poisson"`, it fits count targets in `O(k)` per row (compared to `O(k³)` Newton steps in [`glm`](#glm--generalized-linear-models-poisson-gamma-binomial-tweedie)), and it supports slope bounds and sum constraints (`coef_min`, `coef_max`, `coef_sum`) for problems like portfolio weights. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact `O(k²)` ridge regression, [`huber`](#huber--robust-regression) or [`quantile`](#quantile--robust-regression) for moment-based robust or quantile regression, and [`pa`](#pa--passive-aggressive-regression) when you want closed-form steps with no learning rate.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd), and output fields in [OUTPUTS.md](OUTPUTS.md#sgd). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Let `p` be the pre-row prediction, `h` the inverse link, `d` the loss derivative with respect to `eta`, `lrᵢ` the step size for coefficient `i`, and `Gᵢ` AdaGrad's decayed sum of squared gradients. Under `standardize=False` (`z = [1, x]` in raw caller units), each row takes:

```
eta = zᵀβ        p = h(eta)        d = dL/d eta
g₀ = d·w         gᵢ = d·zᵢ·w + l2·βᵢ     each clipped to ±clip_gradient·u; the intercept takes no l2
βᵢ -= lrᵢ·gᵢ     lrᵢ = learning_rate                           schedule="constant"
                     = learning_rate/(1 + λ·W)^power           schedule="inv_scaling"
                     = learning_rate/(√Gᵢ + 1e-8·u)            schedule="adagrad"
                     = 1 / (α·(t₀ + t))                        schedule="optimal" (α = l1 + l2 > 0)
```

With `l1 > 0`, `sgd` applies Tsuruoka et al.'s cumulative L1 penalty alongside `l2` (matching scikit-learn's `SGDRegressor(penalty="l1"/"elasticnet")`). With `invariant=True` (squared loss on non-AdaGrad schedules), each row takes Karampatziakis and Langford's importance-weight-invariant step `−expm1(−lr·w·‖z‖²) / ‖z‖²`. With `average=True`, predictions use a decay-weighted Polyak-Ruppert running average of the live iterates.

Because `λ·W` is the pre-row weight decayed to the current clock and `Gᵢ` decays by `λ` identically, an intervening zero-weight row leaves subsequent learning rates unchanged.

The unit factor `u` makes gradient clipping and AdaGrad's epsilon scale-invariant. Under `squared` and `huber` losses (whose gradients share target units), `u` equals the target spread `s_y`, and clipping waits until `s_y` is defined. Under the other four losses (whose gradients are signs, counts, or probability errors), `u = 1`.

Each loss determines its link, inverse link `h`, and derivative `dL/d eta`:

| loss | link | `p = h(eta)` | `dL/d eta` |
|---|---|---|---|
| `squared` | identity | `eta` | `p − y` |
| `huber` | identity | `eta` | `clamp(p − y, ±delta·s)` |
| `quantile` | identity | `eta` | `1{y < p} − τ` |
| `epsilon_insensitive` | identity | `eta` | 0 within `eps·s_y` of `y`, else `sign(p − y)` |
| `poisson` | log, for count targets | `exp(clamp(eta, ±30))` | `p − y` |
| `logistic` | logit, for 0/1 targets | `sigmoid(eta)` | `p − clamp(y, 0, 1)` |

Here `delta` is `huber_delta`, `τ` is `quantile`, `eps` is the insensitive tube half-width, and `s_y` is the target's exponentially weighted standard deviation. Residual scale `s` defaults to out-of-sample MAD `|y − p| / 0.6745` (`huber_scale="mad"`, or RMS under `"rms"`).

Under the default `standardize=True`, steps operate on standardized features `z̃ᵢ = (xᵢ − mᵢ)/sᵢ` (or uncentered `z̃ᵢ = xᵢ/sᵢ` using root mean square `sᵢ` without an intercept). The ridge term reads `l2·sᵢ·βᵢ`, so `gᵢ` equals `d·z̃ᵢ·w + l2·sᵢ·βᵢ`. Once standardization warms up, each step maps directly into raw caller coordinates:

```
βᵢ -= lrᵢ·gᵢ / sᵢ        β₀ -= lr₀·g₀ − Σᵢ mᵢ·lrᵢ·gᵢ / sᵢ
```

For identity-link losses with an intercept, early rows step the intercept via a running mean instead of a raw gradient step. Letting `W_y` be the target's cumulative undecayed learned weight (including the current row), `a = w/W_y`, and `n` be Kish's effective count:

```
squared, huber:                  β₀ += −a·d        while a is above the row's rate, or n ≤ 22
                                                   (under schedule="adagrad", only while n ≤ 22)
quantile, epsilon_insensitive:   β₀ += a·(y − p)   while n ≤ 22
```

See *The target's level* in the docstring's Notes for details and benchmarks.

#### Example

**Fit count targets with `loss="poisson"` and adaptive per-coordinate rates (`schedule="adagrad"`).** The log link guarantees positive predicted rates for true log-rate `0.5 + 0.3·x0 − 0.2·x1`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate Poisson counts with log-rate 0.5 + 0.3*x0 - 0.2*x1.
rng = np.random.default_rng(6)
n = 50_000
x0, x1 = rng.standard_normal((2, n))
y = rng.poisson(np.exp(0.5 + 0.3 * x0 - 0.2 * x1)).astype(float)
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("counts.parquet")

# Fit Poisson SGD with AdaGrad per-coordinate step sizes.
counts = rp.spec.sgd(
    "counts", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
    loss="poisson",                          # negative targets fail with an error naming the row
    schedule="adagrad", learning_rate=0.05,  # adaptive per-coefficient step sizes
)
bank = rp.ModelBank([counts])
bank.fit(pl.scan_parquet("counts.parquet"))
print("truth:  {'intercept': 0.5, 'x0': 0.3, 'x1': -0.2}")
print("fitted:", {r["term"]: round(r["coef"], 2) for r in bank.coef().iter_rows(named=True)})
```

```text
truth:  {'intercept': 0.5, 'x0': 0.3, 'x1': -0.2}
fitted: {'intercept': 0.51, 'x0': 0.31, 'x1': -0.21}
```

Every fitted coefficient lands within `0.01` of the generating log-rate.

#### See also

Related models and tuning guides:

- [`pa`](#pa--passive-aggressive-regression): closed-form steps with no learning rate, sharing the same scaler and slope bounds.
- [`huber`](#huber--robust-regression) and [`quantile`](#quantile--robust-regression): moment-based robust and quantile fits.
- [`ftrl`](#ftrl--online-logistic-regression): sparse logistic or linear steps with exact L1 zeroing.
- [Choose a learning rate](how-to/choose-a-learning-rate.md#choose-sgds-learning-rate): setting effective memory via learning rates.
- [Follow a level that moves](how-to/follow-a-level-that-moves.md#give-sgds-huber-scale-a-shorter-memory): shortening `huber_scale_half_life` when levels shift.
- [Fit a count target](how-to/fit-a-count-target.md): configuring `loss="poisson"` and `clip_gradient`.
- [Bound the coefficients](how-to/bound-the-coefficients.md#bound-the-slopes-of-sgd): enforcing `coef_min`, `coef_max`, and `coef_sum`.

#### Notes

**Automatic per-row step-size cap prevents single-row overshoot.** A gradient step multiplies the row's residual by `1 − q`, where `q = lr·(w·c·|z|² + l2)` and `c` is the loss curvature. Crossing `q = 1` overshoots the target, and crossing `2` moves farther from it than before. Whenever `q > 1`, `sgd` caps that row's rate to `1 / (w·c·|z|² + l2)` (normalized least mean squares) while leaving all other rows bit-identical. Constant rates past the uncapped stability threshold (`0.261` across five standardized features) now converge cleanly instead of diverging. The cap guards single-row spikes identically. When a feature sat constant for `3,000` rows before jumping to `z = 35.5` at half-life `1,000`, uncapped SGD spiked its slope to `11.8` (true slope `1`), while the cap held it within `1.21`. Legacy saved states predating this cap continue using their original check, emitting `unstable_rate` while gains exceed the stability bound. See *The step's cap* in the docstring's Notes.

**Default standardization keeps one learning rate usable across heterogeneous feature scales.** Without it, features 100× wider push the default learning rate past its stability ceiling and throttle every step to normalized LMS speed. Once every feature's variance reaches relative standard error `0.3` (row `24` at earliest, later for heavy-tailed features), coefficients stay in raw caller units so ongoing scaler movement does not shift predictions. At `half_life=10` (true slope `2`), storing coefficients in moving standardized coordinates drifted the slope to `3.03` (R² `0.978`), whereas storing them in caller units held it at `2.02`.

**Huber refit, quantile convergence, and squared-loss parity.** Initial refitting brings `sgd(loss="huber")` close to statsmodels' `RLM`. See [The refit of the first rows](explanation/robust-scale.md#the-refit-of-the-first-rows) for 40-seed comparisons alongside `huber`. Under `loss="quantile"` with `schedule="inv_scaling"`, 100,000 rows of skewed noise land within `0.022` (median) and `0.027` (`0.9` quantile) of `QuantReg` (where least squares sits `0.3` and `1.3` away). Under squared loss with `standardize` and no intercept, `sgd` finishes within `0.05` of NumPy least squares over `20,000` rows, and reported coefficients reproduce predictions to `1e-13`.

### `pa` — passive-aggressive regression

*API:* [`rheon.spec.pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa) — *Rust:* [`pa.rs`](../crates/rheon-core/src/pa.rs) — *Outputs:* [fields](OUTPUTS.md#pa)

Passive-aggressive regression taking the smallest coefficient step needed to pull each row inside an error margin.

Use `pa` for `O(k)` per-row updates without tuning a learning rate. Use [`sgd`](#sgd--stochastic-gradient-descent) when you need other losses or an explicit learning-rate schedule, and [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact moment-based ridge regression.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa), and output fields in [OUTPUTS.md](OUTPUTS.md#pa). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each row requires the fit to land within `eps·s_y` of `y`, where `s_y` is the target's exponentially weighted standard deviation (matching `sgd`'s epsilon-insensitive tube). Letting `p` be the prediction and `z = [1, x]` under `standardize=False`, the update follows the chosen `mode`:

```
loss = max(0, |y − p| − eps·s_y)      q = ‖z‖²
pa    τ = loss / q          pa1  τ = min(c, loss/q)      pa2  τ = loss / (q + 1/(2c))
β    += min(w, 1) · τ · sign(y − p) · z
```

Under the default `standardize=True`, `sgd`'s scaler forms standardized vector `z̃` in place of `z`. After scaler warm-up, coefficients remain in caller units and each step maps back using the row's running means `mᵢ` and standard deviations `sᵢ`:

```
step  = min(w, 1)·τ·sign(y − p)
βᵢ   += step·z̃ᵢ / sᵢ        β₀ += step − Σᵢ mᵢ·step·z̃ᵢ / sᵢ
```

See *The margin's scale*, *c and the target's units*, and *The margin* in the docstring's Notes for scaling details. Setting `average=True` predicts from a decay-weighted Polyak-Ruppert running average of the iterates.

#### Example

**Enforce slope caps (`coef_max`) in `pa` just as in `sgd`.** Here the true model is `1 + 2·x0 − x1`, and setting `coef_max=1.5` holds `x0`'s slope below `1.5` while the remaining coefficients adjust:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 2*x0 - x1 + noise.
rng = np.random.default_rng(7)
n = 20_000
x0, x1 = rng.standard_normal((2, n))
y = 1.0 + 2.0 * x0 - 1.0 * x1 + 0.3 * rng.standard_normal(n)
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("pa.parquet")

# Compare unconstrained PA against PA with slopes capped at 1.5.
common = dict(targets=["y"], features=["x0", "x1"], half_life=float("inf"), c=0.1)
specs = [
    rp.spec.pa("free", **common),
    rp.spec.pa("capped", coef_max=1.5, **common),   # cap every slope at 1.5
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("pa.parquet"))
# Print final fitted coefficients for both specs.
for name in ("free", "capped"):
    fitted = {r["term"]: round(r["coef"], 2) for r in bank.coef().filter(pl.col("spec") == name).iter_rows(named=True)}
    print(f"{name}: {fitted}")
```

```text
free: {'intercept': 0.99, 'x0': 2.02, 'x1': -0.98}
capped: {'intercept': 0.89, 'x0': 1.48, 'x1': -1.09}
```

The unconstrained fit recovers truth within `0.02`. Capping `x0` below `1.5` shifts the intercept to `0.89` and `x1`'s slope to `−1.09` to compensate.

#### See also

Related models and tuning guides:

- [`sgd`](#sgd--stochastic-gradient-descent): gradient steps across multiple losses sharing the same scaler and slope bounds.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): exact moment-based ridge regression.
- [Follow a level that moves](how-to/follow-a-level-that-moves.md): increasing `c` or differencing targets when levels drift.
- [Choose a learning rate](how-to/choose-a-learning-rate.md#choose-pas-mode): selecting a capped or damped `mode` for streams with outliers.
- [Bound the coefficients](how-to/bound-the-coefficients.md#bound-the-slopes-of-pa-with-a-small-c): choosing a small `c` when combining `pa` with `coef_min`, `coef_max`, or `coef_sum`.

#### Notes

**Reference parity.** With `eps=0`, no intercept, raw features, and unit weights, `pa` matches river's `PARegressor` across all three modes to `2e-15` in predictions and `9e-16` in coefficients over `500` rows. Comparison uses `eps=0` because river measures its margin in raw target units whereas `pa` measures it in units of `s_y`.

### `ftrl` — online logistic regression

*API:* [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl) — *Rust:* [`ftrl.rs`](../crates/rheon-core/src/ftrl.rs) — *Outputs:* [fields](OUTPUTS.md#ftrl)

Online logistic regression (or sparse linear regression) using Follow-The-Regularized-Leader Proximal updates.

Use `ftrl` for `0/1` targets or high-dimensional sparse regression updated in `O(k)` per row. FTRL-Proximal (McMahan et al. 2013) drives weak coefficients to exact zero via `l1` while adapting per-feature step sizes to gradient history. Use [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for a mean-scale L1 penalty that stays invariant to sample size, and [`sgd`](#sgd--stochastic-gradient-descent) for other loss functions.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl), and output fields in [OUTPUTS.md](OUTPUTS.md#ftrl). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Let `β` be the coefficient vector, `zz`, `n`, and `d` be per-coordinate sums, and `λ_t` be the decay since the target's previous learned row (equal to `λ` when every row has a positive-weight target). Parameters `alpha`, `beta`, `l1`, and `l2` control step rate and regularization:

```
β_i  = 0 if |zz_i| ≤ l1 else −(zz_i − sign(zz_i)·l1) / (beta/alpha + d_i + l2)
p    = sigmoid(zᵀβ)                  zᵀβ itself under loss="squared"
zz_i ← λ_t·zz_i    n_i ← λ_t·n_i    d_i ← λ_t·d_i    on a row the target is learned from
g_i  = (p − y)·z_i·w      s_i = (√(n_i + g_i²) − √n_i)/alpha
zz_i += g_i − s_i·β_i      n_i += g_i²      d_i += s_i
```

With decay off, `d_i` collapses to `√n_i/alpha`, yielding `(beta + √n_i)/alpha + l2` in the denominator—the exact closed form of river's `FTRLProximal`.

Under `standardize=True`, updates run on features standardized by their running moments (including the admitted row, matching `sgd`), so `l1` thresholds evidence in units of each feature's spread rather than raw units. Internal state stays standardized, while `coef` maps back into raw feature units using current moments.

#### Example

**`l1` zeroes out noise features while keeping true features.** Here a `0/1` target depends on 5 of 50 features, and `ftrl` isolates those 5 while classifying the second half out-of-sample:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a binary target driven only by x0 through x4 out of 50 features.
rng = np.random.default_rng(8)
n, k = 20_000, 50
x = rng.standard_normal((n, k))
logit = x[:, :5] @ np.array([1.5, -1.0, 1.0, 0.8, -0.8])
up = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(x, schema=names).with_columns(up=up).write_parquet("clicks.parquet")

# Fit sparse online logistic regression across all 50 features.
sparse = rp.spec.ftrl(
    "sparse", targets=["up"], features=names, half_life=float("inf"),
    l1=300.0,                      # zero coefficients whose accumulated gradient stays within 300
    strict_binary=True,            # refuse targets outside {0, 1}
)
bank = rp.ModelBank([sparse])
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("clicks.parquet")))
# Collect nonzero feature slopes after learning.
slopes = bank.coef().filter(pl.col("term") != "intercept")
kept = slopes.filter(pl.col("coef") != 0.0)["term"].to_list()
# Measure out-of-sample accuracy on the second half of the stream.
p_up = out["sparse"].struct.field("pred_up")      # out-of-sample predicted probabilities
hits = ((p_up > 0.5).cast(pl.Float64) == out["up"])[n // 2:].mean()
print(f"coefficients left nonzero: {len(kept)} of {slopes.height}: {kept}")
print(f"rows of the second half classed right, out-of-sample: {hits:.2f}")
```

```text
coefficients left nonzero: 5 of 50: ['x0', 'x1', 'x2', 'x3', 'x4']
rows of the second half classed right, out-of-sample: 0.81
```

`l1` preserves all five active features and sets all 45 noise slopes to exact zero.

#### See also

Related models and tuning guides:

- [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs): mean-scale L1 regularization path solved from running sums.
- [`sgd`](#sgd--stochastic-gradient-descent): gradient steps across six loss functions.
- [Choose `ftrl`'s penalties](how-to/choose-ftrl-penalties.md): understanding how `l1` and `l2` interact with decay.
- [Choose a learning rate](how-to/choose-a-learning-rate.md#choose-ftrls-alpha): tuning `alpha` for responsiveness after breaks.
- [Scale a feature by its spread](how-to/scale-a-feature-by-its-spread.md): centering and scaling features before unstandardized `ftrl`.

#### Notes

**Reference parity.** With decay off, `ftrl` matches river's `FTRLProximal` row by row to `1e-12`, and matches Vowpal Wabbit's `--ftrl` within single precision.

### `glm` — generalized linear models: Poisson, Gamma, binomial, Tweedie

*API:* [`rheon.spec.glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm) — *Rust:* [`glm.rs`](../crates/rheon-core/src/glm.rs) — *Outputs:* [fields](OUTPUTS.md#glm)

Online generalized linear models updated via one Fisher-scoring (IRLS) Newton step per row.

Use `glm` when target variance scales with the mean or targets are bounded. Supported families cover counts (`family="poisson"`), strictly positive prices or durations (`"gamma"`), `0/1` or proportional targets (`"binomial"`), and zero-inflated non-negative totals (`"tweedie"`). Predictions return on the target's natural scale. Each row takes `O(k³)` per target for `k` coefficients (one Cholesky factorization). Use [`sgd`](#sgd--stochastic-gradient-descent) (`loss="poisson"` or `"logistic"`) for `O(k)` gradient steps on the same likelihood.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm), and output fields in [OUTPUTS.md](OUTPUTS.md#glm). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each target maintains a weighted Gram `G` and coefficient vector `β`. With pre-row linear index `η = zᵀβ`, mean `μ = g⁻¹(η)` through link `g`, variance function `V`, and diagonal penalty `P`:

```
W  = 1 / (g'(μ)² V(μ))          z̃ = η + (y − μ) g'(μ)
G  = λ·G + w·W·z zᵀ
β += (G + P)⁻¹ · w·W·(z̃ − η)·z
```

`P` equals `0` on the intercept and `R·sᵢ` on slope `i`, where `R` is `ridge` and `sᵢ` is feature `i`'s decayed mean square. That represents `R` pseudo-rows in natural units so `x` and `1000·x` predict identically. Leaving the intercept unpenalized matches glum and scikit-learn (penalizing it biases a `0.1%` event rate upward by `1.6×` even at `10,000` rows). The score `w·W·(z̃ − η)` simplifies analytically (`w·(y − μ)` for Poisson and binomial). `pred` emits `μ` before learning. Without decay, this recursion acts as online penalized IRLS with working weights `W` evaluated at pre-row fits, tracking statsmodels' `GLM` with `freq_weights`. Freezing working weights introduces an asymptotic drift of roughly `k·ln(n/n₀)/(2·μ̄·n)`—corrected for Poisson and binomial by a second-order term (see Notes)—plus an early-row bias removed by initial refitting. Supported links are canonical plus log: `"log"` (Poisson), `"log"` and `"inverse"` (Gamma), `"logit"` (binomial), and `"log"` and power `μ^(1 − p)` (Tweedie).

**Exact per-row deviance minimization for inverse and power links.** `"inverse"` and `"power"` links require `η > 0`. On an extreme target (such as a Gamma observation `1000` times its mean), a plain Fisher step can push `β` into `η ≤ 0` and halt learning. After the initial refit, each row minimizes its exact penalized deviance—`w·d(y, μ) / 2` plus `(b − β)ᵀ(G + P)(b − β) / 2`. Including `R` on the intercept in `P` anchors the prior fit. Set `A = (G + P)⁻¹` and `q = zᵀA z`. The new linear index then moves to the unique positive root `u > 0` of `u − η + (w·q / (p − 1))·(y − u^(−1/(p − 1)))` (`p = 2` for Gamma):

```
β += ((u − η) / q) · A·z
G  = λ·G + w·min(W(η), W(u))·z zᵀ
```

Because `u` always lies strictly between `η` and the link evaluated at `y`, every step stays inside `u > 0` without overshooting the observation (even from zero coefficients if `refit_budget` skips the refit). `max_step` bounds `|u − η|`. Gamma solves `u` in closed form, and Tweedie converges in two or three scalar Newton iterations.

Evaluated against statsmodels' `GLM` across 16 adversarial streams of `3,000` rows (20 seeds each) after default refitting, the errors are small. On non-extreme adversarial streams (`η` near domain edge, rare categories near `0`, feature-sorted arrivals, heavy noise, misspecified means, zero weights), median errors sat at `0.03`–`0.21` standard errors. At 20 features and `10,000` rows, median error was `0.58` (worst `0.11`–`0.86` across the non-extreme cases). On extreme outlier streams (a target `1000×` its mean or initial target `1e6`), median errors were `0.8` to `1.6` standard errors (worst `6.2`, at most `16` null predictions after refit). Plain Fisher steps on those same streams drifted up to `58` standard errors with up to `933` null predictions.

**Target scaling under inverse and power links.** Because coefficients scale as `1/μ` (or `μ^(1 − p)`), dividing target units by 100 multiplies coefficients by 100, making the same `ridge` pull far harder toward zero. On the `3,000`-row benchmark (`ridge=1`), error versus unpenalized statsmodels `GLM` grew from `0.06` standard errors at `η ≈ 0.5` to `1.1` at `η ≈ 5` and `36` at `η ≈ 50`. Under `"log"`, rescaling target units merely shifts the intercept by its log. For `"inverse"` or `"power"` links, scale targets so `η` sits near `1`, or reduce `ridge`.

**Initial exact refit.** Before seeing `k` rows, underdetermined Fisher steps can diverge permanently—a Gamma row at very negative `η` steps by `y·e^|η|`, while an overestimated Poisson row starves curvature. `glm` therefore buffers each target's first learned rows, runs offline penalized IRLS to convergence, rebuilds `G`, and frees the buffer. By default (when `refit_rows` and `refit_span` are unset), buffer checks double from `max(16, 2 k)` rows up to `max_state_bytes` with no fixed feature-width cliff. The refit commits once `n_kish ≥ 16 edf` and `max_i h_i ≤ 1/16` (or ≥95% of rows satisfy `h_i ≤ 1/32` supplying half of `edf`), with every penalty pseudo-row ≤ `1/16` of its coefficient. Under log and logit links, each row's `η` must stay pinned within `0.25` so 16 all-zero counts never commit an unidentified rate. It commits early if decayed weight from the previous check drops to `7.5%` or at the byte cap, installing intermediate exact refits along the way. Groups reserve `max_state_bytes` against `refit_budget` (`1,280` concurrent refitting groups at defaults). Setting `refit_rows` fixes a row count (`0` disables refitting and activates `max_step = 1` instead). While the buffer fills, per-row `η` moves cap at `1` to keep early predictions safe. Using `max_step` bounds every step without a buffer, trading larger non-decaying bias for memory savings.

**Exact upward steps under the log link.** An upward Fisher step scales as `y μ^(1−p)` (variance power `p`) and can overshoot the row's optimum `ln y`. Without a refit or step cap, single extreme targets destabilized `19` of `100` Gamma streams (`300` rows) and `56` of `100` Tweedie streams (`p = 3`). Even after default refitting, a `1000×` spike destabilized `23` to `43` of `100`. Whenever the startup step cap is inactive, upward rows move `η` to the exact penalized-deviance root in `(η, ln y]` (still bounded by `max_step`), eliminating divergence across all tested seeds. For `p ≤ 2`, every upward row solves this scalar root so steps grow monotonically with `y` (guarding only past `ln y` made Poisson `y = 3.509` step `1.255` vs `0.945` for `3.516`). For `p > 2`, only rows whose Fisher step would pass `ln y` take the exact root, and downward rows always take standard Fisher steps. Each exact upward step takes four or five scalar Newton passes and serves as a safety net alongside refitting or `max_step`.

**Optional post-refit step cap (`max_step = 1`).** Once the refit commits, steps are uncapped by default so online learning tracks offline GLM closely. Under `"log"`, a Fisher step shifts `η` by leverage times `y/μ − 1`, so an extreme feature vector or rare count (`y = 1` at `μ = 0.05`) can push `η` past `1`. Across 20 calm `4,000`-row streams, `max_step = 1` left Poisson and Gamma predictions unchanged and tracked 20× mean shifts just as quickly. After a `1000×` outlier, it cut mean `log μ` error over the next `200` rows from `1.08` to `0.32` (Poisson) and `0.95` to `0.32` (Gamma). Against full-stream offline fits *including* the outlier, `max_step = 1` sat farther for Poisson (`24` vs `15` standard errors at `4,000` rows) and closer for Gamma (`0.86` vs `2.6`). Closest caps were `1`–`2` for Gamma and `2`–`4` for Poisson. Because capping alters the estimand, it stays opt-in.

**Spans and memory bounds.** `half_life`, `gap_cap`, and `refit_span` accept numeric clock units (rows without a clock) or calendar durations, while `refit_rows` counts positive-weight rows. `refit_span` buffers from a target's first learned row through the first row at least `refit_span` ahead on the exact clock (once at least one row per coefficient has arrived). On a unit clock, that covers `refit_span + 1` rows and matches `refit_rows = refit_span + 1` bit for bit. Both respect `max_state_bytes` (`256 KB` default, `64 MiB` max). Count buffers validate at spec construction, whereas clock-span buffers check arrival size dynamically, warning once per group at half capacity and failing with the group and byte count if exceeded.

#### Example

**Predict Poisson count rates directly on the target's scale while learning log-linear coefficients.** Here true counts follow log-mean `0.5 + 0.3·x`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate Poisson counts with true log-mean 0.5 + 0.3*x.
rng = np.random.default_rng(5)
x = rng.standard_normal(20_000)
y = rng.poisson(np.exp(0.5 + 0.3 * x)).astype(float)
pl.DataFrame({"x": x, "y": y}).write_parquet("counts.parquet")

# Fit an online Poisson GLM with no decay over the Parquet stream.
bank = rp.ModelBank([rp.spec.glm("pois", targets=["y"], features=["x"], half_life=float("inf"))])
bank.fit(pl.scan_parquet("counts.parquet"))
# Print fitted coefficients (on the log-link scale).
print({r["term"]: round(r["coef"], 2) for r in bank.coef().iter_rows(named=True)})
```

```text
{'intercept': 0.5, 'x': 0.3}
```

#### See also

Related models:

- [`sgd`](#sgd--stochastic-gradient-descent) (`loss="poisson"` or `"logistic"`): `O(k)` gradient steps on the same likelihood.
- [`ftrl`](#ftrl--online-logistic-regression): sparse online logistic regression.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least squares when target variance does not scale with the mean.

#### Notes

**Reference parity.** Across 5 seeds with `20` coefficients and matching `ridge`, `glm` matches statsmodels and glum closely. At `10,000` rows, largest gaps are `0.10` (Poisson), `0.15` (Gamma shape `2`), and `0.11` (Tweedie `p = 1.5`, dispersion `2`) standard errors. By `100,000` rows those tighten to `0.023`, `0.057`, and `0.058`, matching offline estimation error against true coefficients.

**Second-order correction for Poisson and binomial.** Pre-row working weights slightly favor rows predicted high, shifting expected scores by `½·μ''(η)·v` (predictive variance `v`) and the intercept by `k·ln(n/n₀)/(2·μ̄·n)` (`k` coefficients, mean `μ̄`, commit row `n₀`). For Poisson and binomial (known dispersion `1`), `glm` corrects each target by `y − ½·μ''(η)·v` (with `v` capped at `1/16`), cutting 20-coefficient Poisson error at `10,000` rows from `0.23` to `0.10` standard errors. Gamma and Tweedie omit this correction because computing `v` requires an unknown dispersion parameter.

**Fixed state footprint and no hard window.** Each target stores `k(k+1)/2 + k + 1` floats plus its temporary `refit_rows·(features + 2)` refit buffer, checked upfront against `max_state_bytes` (`256 KB` default, shrinking defaults automatically to fit). Because each row's contribution to `G` depends on the fit at arrival, removing old rows exactly would require retaining raw rows (`2,000` rows at `20` coefficients would take `384 KB` per target). `glm` therefore forgets via exponential decay rather than a hard window.

### `holt` — Holt's linear trend

*API:* [`rheon.spec.holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt) — *Rust:* [`holt.rs`](../crates/rheon-core/src/holt.rs) — *Outputs:* [fields](OUTPUTS.md#holt)

Holt's linear trend and seasonal Holt-Winters smoothing, extrapolating each target's own level, slope, and optional seasonality.

Use `holt` as a feature-free baseline that feature-based regressions should beat. Run it beside a regression with `emit_sigma=True` to compare residual spread ([How wide is its error?](DIAGNOSTICS.md#how-wide-is-its-error)), or compare both specs via [`seqtest`](#seqtest--a-sequential-test-of-a-sign-by-betting) (`a` and `b`).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt), and output fields in [OUTPUTS.md](OUTPUTS.md#holt). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features`, which `holt` does not accept.

**Multi-horizon extrapolations (`forecast_spans`).** On plain level/trend fits, `forecast_spans` projects `forecast_<h>_<t> = l + b (s + Δ)` a clock span `Δ` ahead from pre-row state (`Δ = 0` equals `pred_<t>`). Its integral `forecast_sum_<h>_<t> = Δ (l + b (s + Δ/2))` accumulates that line over `[0, Δ]`. Each span is expressed in clock units (rows without a clock, or a duration like `"30d"`). `holt` does not emit horizon variances because analytical exponential-smoothing variance (`statsmodels`' `ETSModel`) assumes evenly spaced, equal-weight rows under fixed gains. Where those assumptions hold, analytical variance matches empirical error variance within `0.7%` at 1–10 steps across `195,000` simulated rows. Arbitrary clocks carry unknown future arrival counts, and `holt` keeps no noise variance state.

#### The update

Each observation updates level `l` and trend `b` using residual `e = y − pred` across elapsed clock `s` since the target's previous observation (accumulating steps capped at `gap_cap` or replaced by `session_gap`). Zero-weight rows and null targets leave `l` and `b` unchanged and carry their elapsed time forward into `s`. Let `W` and `V` be accumulated level and trend weights, and `S0`, `ā`, and `Q` be the weighted line-fit sums (weight, mean age, and age variance). Each row selects the larger of the textbook and line-fit gains:

```
λ_l = 0.5^(s/half_life)                        λ_b = 0.5^(s/trend_half_life)
pred = l + b·s                                 e = y − pred
textbook:  g_t = w/(λ_l·W + w)                 W' = λ_l·W + w
           h_t = w/(λ_b·V + w) · g/s           V' = λ_b·V + w     (s > 0)
line fit:  S0' = S0 + w     ā' = S0·(ā + s)/S0'     Q' = Q + S0·w·(ā + s)²/S0'
           g_f = w·(1/S0' + ā'²/Q')            h_f = w·ā'/Q'
l' = pred + g·e     g = g_f under half_life=inf, else max(g_f, g_t)
b' = b + h·e        h = h_f under trend_half_life=inf or at s = 0, else max(h_f, h_t)
```

With `trend=False`, the line fit is inactive: `g = g_t` at every half-life and `b = 0`. A target's first observation sets `l = y` and `b = 0` with no prediction. See *The textbook gains*, *The line fit*, and *Which gain a row takes* in the docstring's Notes.

#### Seasons, damping and the starts

Setting `seasonal="add"` or `"mul"` adds a cycle of `seasonal_periods` factors `S` spanning `period` clock units, and `damping_half_life` damps trend extrapolation. `start` selects initialization. `"warm"` uses the adaptive warm-start equations, and `"known"` starts from user-supplied initial states (supporting `forecast_spans` on non-seasonal, undamped fits). `"heuristic"` estimates initial states from the target's first rows (`10` rows, or `5` seasons) matching statsmodels' heuristic, then learns those rows while withholding them as `below_warm_rows` (or `below_min_weight` when `min_weight > 0`). Heuristic initialization aggregates rows in the same bucket by weighted mean. When a clock skips phases (such as Monday–Friday on a 7-day cycle), unvisited phases default to `0` (`"add"`) or `1` (`"mul"`). Any seasonal or damped fit requires `"known"` or `"heuristic"`. Under those modes, gains are fixed (`α = 1 − λ_l` at unit weight) and steps follow Holt-Winters with phase `p` and carried level `L`:

```
φ_s = φ·(1 − φ^s)/(1 − φ)  (s undamped)        φ = 0.5^(1/damping_half_life)
L = l + φ_s·b                                   pred = L + S[p]  or  L·S[p]
l' = α·y − α·S[p] + (1 − α)·L    (add)          l' = α·y/S[p] + (1 − α)·L    (mul)
b' = β·(l' − l)/s + (1 − β)·φ^s·b
S'[p] = γ·y − γ·L + (1 − γ)·S[p] (add)          S'[p] = γ·y/L + (1 − γ)·S[p] (mul)
```

Here `β = 1 − λ_b` and `γ = 1 − 0.5^(Δ/seasonal_half_life)`, where `Δ` is elapsed clock since phase `p` was last learned (one full period on evenly spaced rows). Weighted rows replace each gain `α` with `w·α/(λ + w·α)`. On unit-weighted row clocks, this recursion reproduces statsmodels' `ExponentialSmoothing` operation for operation, bit-identically on Linux x86-64.

Phase index `⌊m·(c − c₀)/P⌋ mod m` reads raw clock values `c` relative to first clock `c₀` (exact integer arithmetic on temporal/integer clocks, unaffected by `gap_cap` or `session_gap`). Null targets preserve phase position, and without a clock column, zero-weight rows do not advance phase. Under `"mul"`, any row whose target, new level, or new seasonal factor would be non-positive is predicted without learning and tagged `withheld_reason = "target_not_positive"`. Seasonal factors add `16` bytes per phase per target, and heuristic startup buckets reserve `36` bytes each, checked upfront against `max_state_bytes` (`256 KB` default).

#### Example

**Verify that a feature-based model beats the feature-free `holt` baseline.** Here a drifting trend rides under `2·x`. `ewridge` halves residual spread compared to `holt`, and `seqtest` confirms the improvement at the 5% level by row 15:

```python
import math

import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a wandering trending level plus 2*x and noise (1 row per clock unit).
rng = np.random.default_rng(9)
n = 2_000
t = np.arange(n, dtype=float)
x = rng.standard_normal(n)
level = 0.02 * t + np.cumsum(0.1 * rng.standard_normal(n))
y = level + 2.0 * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": t, "x": x, "y": y}).write_parquet("trend.parquet")

# Run ewridge alongside feature-free holt and test which predicts closer with seqtest.
common = dict(targets=["y"], clock="t", gap_cap=10.0, half_life=20.0, emit_sigma=True)   # emit running residual spread
specs = [
    rp.spec.ewridge("with_x", features=["x"], **common),    # feature slope plus adaptive intercept
    rp.spec.holt("naive", **common),                         # feature-free level-and-trend baseline
    rp.spec.seqtest("gain", targets=["y"], a="with_x", b="naive"),   # anytime-valid comparison test
]
out = pl.scan_parquet("trend.parquet").rheon.fit_predict(specs).collect()
# Report final error spreads and the first row crossing the 5% sequential threshold.
for name in ("with_x", "naive"):
    print(f"{name}: sigma_y at the last row {out[name].struct.field('sigma_y')[-1]:.2f}")
passed = out["gain"].struct.field("log_e_a_y") >= math.log(20)   # 5% anytime-valid evidence threshold
print(f"with_x predicts closer at the 5% level from row {passed.arg_true()[0]}")
```

```text
with_x: sigma_y at the last row 1.14
naive: sigma_y at the last row 2.21
with_x predicts closer at the 5% level from row 15
```

Adding `x` cuts residual spread roughly in half (`1.14` vs `2.21`), and `seqtest` confirms the gain by row `15`.

#### See also

Related models and guides:

- [`seqtest`](#seqtest--a-sequential-test-of-a-sign-by-betting): sequential significance testing comparing a regression against `holt`.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): feature-based regression to benchmark against `holt`.
- [How wide is its error?](DIAGNOSTICS.md#how-wide-is-its-error): interpreting `sigma` across competing specs.
- [Choose Holt's smoothing](how-to/choose-holts-smoothing.md): tuning level/trend half-lives and flat baselines.
- [Group on a column made in the query](how-to/fit-one-model-per-group.md#group-on-a-column-made-in-the-query): fitting independent per-phase baselines by grouping.

#### Notes

**Line-fit gains prevent early-row anchoring.** Plain `1/n` gains pin the trend to row `1`, letting initial noise accumulate as `ln n`. Across 50 seeds (noise `0.5`), drift reached `11` on a flat `40,000`-row stream without decay and `6.3` over `10,000` rows at `half_life=10000`. Line-fit gains held worst-case error to `0.010` and `0.026`, matching exact weighted least squares.

**Reference parity.** With decay off, `holt` equals statsmodels' `WLS` on `(1, t)` to `1e-15` under any clock and weights. With finite half-lives, gains converge to statsmodels' fixed `Holt` gains within a few half-lives (from row `745` at half-lives `6` and `25`), matching statsmodels' `Holt` to `1e-12` from row `1,000` onward.

### `ar` — an autoregression on the target's own past

*API:* [`rheon.spec.ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar) — *Rust:* [`ar.rs`](../crates/rheon-core/src/ar.rs) — *Outputs:* [fields](OUTPUTS.md#ar)

Per-target autoregression (`AR(p)`) regressing each target on its own recent values and optional exogenous features via exponentially weighted least squares.

Use `ar` to predict a series one step ahead from its recent history without materializing lag columns in your query—the model maintains each target's lag buffer internally. With decay off, coefficients match statsmodels' `AutoReg` on identical rows. With finite `half_life`, coefficients adapt as dynamics drift. Every target runs an independent series with its own lag buffer and regression fit.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar), and output fields in [OUTPUTS.md](OUTPUTS.md#ar). Shared spec settings live in [What every spec takes](#what-every-spec-takes), with `features` optional.

#### The update

For lags `ℓ_1 < … < ℓ_q`, row `t` builds design vector `z_t = (y_{t−ℓ_1}, …, y_{t−ℓ_q}, x_t)` from the target's most recent learned values. Letting `W_y` be the target's learned weight and `S`, `r` its centered running means of `z zᵀ` and `z·y`:

```
pred_t = c + β·z_t                       from the fit before the row
W_y'   = λ·W_y + w                       a learned row of the target only
S'     = (λ·W_y·S + w·z zᵀ)/W_y'          r' = (λ·W_y·r + w·z·y)/W_y'
β      = (S + ridge·I)⁻¹ r                c = ȳ − β·z̄     after every learned row
```

A row counts as learned for a target only when `w > 0` and that target is non-null. Each learned row enters the lag buffer and updates `S` and `r` once `max(lags)` prior learned values exist. Zero-weight rows and null targets do not enter the lag buffer. Lags count learned rows (not clock units), and any session change or gap exceeding `gap_cap` clears the lag buffer while preserving fitted coefficients. Predictions start once `S + ridge·I` is positive definite with every Cholesky pivot above `1e-10` of its diagonal, so `min_weight` defaults to `0`.

#### Example

**Recover an `AR(2)` process directly from the raw series.** Here `y` follows `2 + 0.6·y₋₁ − 0.3·y₋₂` plus unit normal noise:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate AR(2): y_t = 2 + 0.6*y_{t-1} - 0.3*y_{t-2} + noise (1 row per clock unit).
rng = np.random.default_rng(3)
y = [5.0, 5.0]
for e in rng.standard_normal(20_000):
    y.append(2.0 + 0.6 * y[-1] - 0.3 * y[-2] + e)
pl.DataFrame({"y": y}).write_parquet("series.parquet")

# Fit two internal lags plus an intercept with no decay.
bank = rp.ModelBank([rp.spec.ar("a", targets=["y"], lags=2, half_life=float("inf"))])
bank.fit(pl.scan_parquet("series.parquet"))
for row in bank.coef().iter_rows(named=True):
    print(f"{row['term']}: {row['coef']:.3f}")
```

```text
intercept: 2.022
lag1: 0.603
lag2: -0.309
```

After 20,000 rows, the estimates sit within sampling error of `(2, 0.6, −0.3)`.

**Supply trends and seasonal cycles as exogenous `features`.** `ar` intentionally omits built-in `trend` and `seasonal` flags because `gap_cap` shortens long gaps inside the model, which would drift an internal phase counter. Compute trend and cyclical features directly from the raw clock column in your query and pass them in `features`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate hourly series: 10 + 0.001*t + 2*sin(2*pi*t/24) + AR(1) noise (phi = 0.6).
rng = np.random.default_rng(5)
n = 24 * 400
t = np.arange(n, dtype=float)
e = np.zeros(n)
for i in range(1, n):
    e[i] = 0.6 * e[i - 1] + rng.standard_normal()
y = 10.0 + 0.001 * t + 2.0 * np.sin(2 * np.pi * t / 24) + e
pl.DataFrame({"t": t, "y": y}).write_parquet("hourly.parquet")

# Build trend and daily Fourier harmonics from the raw clock column.
phase = 2 * np.pi * pl.col("t") / 24
lf = pl.scan_parquet("hourly.parquet").with_columns(
    trend=pl.col("t"), day_sin=phase.sin(), day_cos=phase.cos()
)
spec = rp.spec.ar(
    "a", targets=["y"], lags=1, features=["trend", "day_sin", "day_cos"],
    clock="t", gap_cap=24.0, half_life=float("inf"),
)
bank = rp.ModelBank([spec])
bank.fit(lf)
for row in bank.coef().iter_rows(named=True):
    print(f"{row['term']}: {row['coef']:.4g}")
```

```text
intercept: 3.983
lag1: 0.6042
trend: 0.0003951
day_sin: 0.8368
day_cos: 0.3044
```

Because `y_{t-1}` absorbs part of the trend and cycle, exogenous slopes reflect filtered effects: `0.001 · (1 − 0.6)` for `trend`, `2 (1 − 0.6 cos(2π/24))` (~`0.84`) for sine, and `2 · 0.6 sin(2π/24)` (~`0.31`) for cosine.

#### See also

Related models:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least squares over custom cross-column lags built in a query.
- [`holt`](#holt--holts-linear-trend): exponential smoothing of level, trend, and seasonality without autoregressive lags.
- [`garch`](#garch--how-large-will-the-next-return-be): conditional variance dynamics rather than conditional mean.

#### Notes

**Reference parity.** With decay off, `ar` matches `AutoReg(y, lags, trend="c", exog=x).fit()` within `1e-9` relative error across `5,000` rows (tested for orders 2 to 5 and sparse lags `[1, 2, 12]`), handling null targets like `AutoReg(missing="drop")`. Under finite `half_life`, coefficients match statsmodels' `WLS` weighted by `w·0.5^(age/half_life)` within `1e-9`.

**Online order selection (`select`).** Ordering features before lags makes every smaller order a leading principal submatrix of the maximum-order Gram, so one Cholesky factor yields residuals for every tested order. AIC and BIC use Kish's effective count (exact row count without decay). With decay off, `select` matched `ar_select_order` on all twelve test series (true orders 1 to 4, AIC and BIC, with and without features). Under decay, it matched the minimum-criterion order from per-order `WLS` on all six test series.

### `isotonic` — a monotone function of one feature

*API:* [`rheon.spec.isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic) — *Rust:* [`isotonic.rs`](../crates/rheon-core/src/isotonic.rs) — *Outputs:* [fields](OUTPUTS.md#isotonic)

Online isotonic regression of each target on one feature, maintaining the best non-decreasing (or non-increasing under `increasing=False`) function over all prior rows.

Use `isotonic` for monotone calibration—mapping raw model outputs to probabilities or rankings to expected values—whenever direction is known without assuming a parametric curve. It matches scikit-learn's `IsotonicRegression` on identical rows and weights across full streams, row or clock windows, or exponential decay.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic), and output fields in [OUTPUTS.md](OUTPUTS.md#isotonic). Shared spec settings live in [What every spec takes](#what-every-spec-takes), and `features` must contain exactly one column.

#### The update

For target `t` and prior learned rows `(x_i, y_i, w_i)` with decay weights `d_i` (`1` without decay):

```text
f_t  = argmin_f  sum_i w_i d_i (y_i - f(x_i))^2   subject to  f non-decreasing in x
f_t  <- min(max(f_t, y_min), y_max)
pred = f_t at the row's x, on the line between the two nearest x fitted
```

Tied feature values pool into one weighted mean first, and pool-adjacent-violators (PAV) merges neighboring monotone violations into weighted-mean blocks, backtracking whenever a merge violates preceding blocks to produce the unique least-squares optimum. Queries interpolate linearly between fitted knots like `numpy.interp`. Outside the observed feature range, predictions return null (`out_of_bounds="nan"`, default, tagged `not_identified`) or clamp to the nearest boundary (`"clip"`). A single distinct feature value predicts its constant mean everywhere.

**Local PAV repair avoids full refitting.** Because a block merge depends strictly on its constituent points, inserting a row leaves every untouched block valid. `isotonic` re-runs PAV only across the single block receiving the new row and merges outward with adjacent violating blocks (and performs the same local repair when a row exits a window). Runtime scales with touched block size rather than total distinct knots `m`. On a noisy trend (~`50` points per block at `m = 6,000`, arm64 macOS release, one target), local repair took `0.11 µs` (`100` knots), `0.45 µs` (`1,000`), and `2.2 µs` (`6,000`). Full refitting took `0.29`, `1.85`, and `10.9 µs`. Long flat regions form large blocks whose repair scales with that block's size, and inserting brand-new knots shifts higher knots.

Block values use compensated (Neumaier) sums recomputed from block points, breaking near-ties within a few ULPs via exact sums. Every merge therefore matches the exact offline PAV solution, reloaded states match live repaired fits bit for bit, and every knot value sits within rounding of the exact block mean.

**State bounds and rounding continuous inputs.** Each target stores either one weighted summary per distinct feature value (unbounded mode) or every active row sorted by feature and target (hard-window mode). Neither is fixed by spec settings, so memory checks `max_state_bytes` as rows arrive and stops on overflow naming the group. Because unrounded floating-point inputs generate unbounded distinct knots, round continuous inputs beforehand—for example, `pl.col("score").round(3)` caps `[0, 1]` to at most `1,001` knots and matches scikit-learn on the rounded column. Exponential decay alone never evicts old knots—only a hard window does.

**Clock-origin decay scaling.** Decay stores each row's weight as `w / decay(t_i - t_0)` relative to a moving clock origin `t_0` (rebased every `128` half-lives). Uniform rescaling leaves isotonic regression invariant, so existing weights need no per-row touch.

**Reference parity.** scikit-learn runs scipy's PAV (which re-multiplies block means by weights at each merge), so the two agree within a few ULPs wherever merges occur and bit for bit without merges. We checked `isotonic` against exact rational-arithmetic PAV across `46,540` predictions spanning twenty setups (ties, decay, row/clock windows, zero weights, clock gaps, binary targets). Both stay within `2.1e-15` on unit-scale targets, and `isotonic` matches or beats scikit-learn's mean error in every mode (`5.7e-17` vs `9.8e-17` on continuous unwindowed inputs). Decayed weights use one `exp2` call on elapsed clock, matching scikit-learn given the same weights.

### `krls` — online kernel regression

*API:* [`rheon.spec.krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) — *Rust:* [`krls.rs`](../crates/rheon-core/src/krls.rs) — *Outputs:* [fields](OUTPUTS.md#krls)

Online kernel ridge regression (KRLS) fitting smooth nonlinear functions of multiple features in a reproducing kernel Hilbert space.

Use `krls` when targets depend smoothly and nonlinearly on feature combinations (curves, radial effects, or interactions) that linear regressions leave in residuals. Supported kernels are `"rbf"` (default, `exp(-gamma * ||x - y||²)`), `"laplacian"` (`exp(-gamma * ||x - y||_1)`), `"poly"` (`(gamma * x'y + coef0) ** degree`), and `"linear"` (`x'y`). All targets share one dictionary and kernel factor, so any row with a null target is predicted without learning. `ridge` acts on the sum scale, matching scikit-learn's `KernelRidge(alpha=ridge)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls), and output fields in [OUTPUTS.md](OUTPUTS.md#krls). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

`krls` supports two operating modes:

**ALD dictionary mode** (default without `window_rows` or `window_size`) keeps a dictionary `D = {d_1, ..., d_m}` of up to `max_atoms` rows (`100` default) and Cholesky factor `L_D L_Dᵀ = K_DD`. Each row `x` maps to whitened Nyström coordinates `z = L_D⁻¹ k(D, x)` with squared RKHS projection residual `δ = k(x, x) − ||z||²`. After prediction, if `m < max_atoms` and `δ > max(ald_threshold, 1e-12) · k(x, x)`, `x` joins `D` by extending `L_D` with `[zᵀ, √δ]` (no division by `δ`) and setting `ψ = [z; √δ]`. Otherwise `ψ = z`:

```text
pred = b + zᵀ θ                                     before the row is learned
S'   = λ S + w ψ ψᵀ        c' = λ c + w ψ yᵀ        (centered when fit_intercept)
(S' + ridge·I) θ' = c'     b' = ȳ' − θ'ᵀ ψ̄'
```

With decay off (`half_life=inf`, default), the Cholesky factor of `S + ridge·I` (and its centered form under `fit_intercept=True`) advances in `O(m²)` per row via orthogonal Givens rotations. With finite decay (`half_life` or `lam < 1`), `S` and `c` decay multiplicatively and refactor in `O(m³/3)`.

**Sliding-window mode** (`window_rows` or `window_size`, decay off) retains active positive-weight rows and maintains `L_W L_Wᵀ = K_WW + ridge · diag(1 / w)` in `O(W²)` per row. Evicting the oldest row applies a drift-free positive rank-1 Givens step, and appending extends `L_W` by one row. When `fit_intercept=True`, an unpenalized intercept is eliminated exactly via Schur complement on the ones vector (`b = (1ᵀ v_y) / (1ᵀ v_1)`, `α = v_y − v_1 bᵀ`). Under `window_size`, rows expire by clock age according to `closed` (`"right"` or `"both"`), and `predict` checks each query's clock against window expiration without mutating state.

**Conditioning safeguard.** Every solve checks that the diagonally scaled matrix `H` (window system, or `S + ridge·I` under decay) satisfies `3 m γ_{3m+1} ‖H⁻¹‖₁ < 1`. This matches `ewridge`'s digit-loss ceiling (`3.8e12` at `16` rows, `1.0e11` at `100`), withholding predictions as `ill_conditioned` past it. Dual weights `(y − fit)/ridge` cancel into rounding noise when kernel entries dwarf `ridge`. For example, a linear kernel on features near `1e10` with `ridge=1` drifted `1e4` standard deviations, where scikit-learn's least-squares fallback succeeds on some streams and misses by a standard deviation on numerically indistinguishable ones. Unscaled features under `"linear"` or `"poly"` kernels are the usual cause: standardize features, increase `ridge`, or use `rls` or `ewridge` for linear fits. Small `ridge` values on well-conditioned matrices pass freely. Most windows certify in `m` operations via `ridge`, while borderline cases estimate `‖H⁻¹‖₁` from the factor via Hager's method. In ALD mode, admission residuals must clear floating-point roundoff (unaffected at default `ald_threshold`).

**State footprint and throughput.** ALD stores `m(m + 1) + m·k + 2m·T` floats (plus `2m + 3T` with `fit_intercept=True`), and `window_rows` stores `W(W + 1)/2 + W·(k + 2T + 1) + 2T` floats. Both validate upfront against `max_state_bytes` (`256 KB` default, `64 MiB` ceiling). `window_size` adds `32` bytes per row for exact timestamps and checks the cap on arrival, warning once past half capacity and refusing chunks before exceeding it. Measured on an Apple M4 Pro (arm64 release build, one target, load average `6`–`7`, 2026-11-27):

| mode | settings | µs a row | state |
|---|---|---:|---:|
| ALD, no decay | `k=5`, `max_atoms=50` | 2.12 | 24.3 KB |
| ALD, no decay | `k=5`, `max_atoms=100` | 6.67 | 86.8 KB |
| ALD, no decay | `k=20`, `max_atoms=100` | 6.91 | 98.5 KB |
| ALD, decayed (`λ=0.99`) | `k=5`, `max_atoms=50` | 12.0 | 24.3 KB |
| ALD, decayed (`λ=0.99`) | `k=5`, `max_atoms=100` | 83.3 | 86.8 KB |
| `window_rows=50` | `k=5` | 3.94 | 13.9 KB |
| `window_rows=100` | `k=5` | 12.6 | 46.6 KB |

**Reference parity.** Across a 50-seed grid spanning all four kernels, varying weights, and both intercept settings, uncapped ALD matches `KernelRidge(alpha=ridge)` to `1.3e-15` and decayed ALD matches arrival-whitened `Ridge` to `8.7e-16`. Well-conditioned sliding windows match `KernelRidge` to `6.4e-16` (`fit_intercept=False`) and Nyström + `Ridge` to `2.3e-14` (`fit_intercept=True`). Capped ALD (`max_atoms=50`) stays within `1.7%` of offline `KernelRidge` held-out MSE at worst.

### `vector_ar` — a vector autoregression with Granger tests

*API:* [`rheon.spec.vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar) — *Rust:* [`vector_ar.rs`](../crates/rheon-core/src/vector_ar.rs) — *Outputs:* [fields](OUTPUTS.md#vector_ar)

Joint vector autoregression (`VAR(p)`) regressing multiple targets on all targets' recent lags and optional exogenous features, with per-row Granger causality tests.

Use `vector_ar` when past values of one series help predict another, or to test Granger causality online. Every row emits the declared causality test statistics and p-values, while [`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar) exposes impulse responses (with standard errors), variance decompositions (`fevd`), characteristic roots, long-run means, and order-selection criteria. With decay off, coefficients, standard errors, and tests match statsmodels' `VAR(y, exog).fit(p)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar), and output fields in [OUTPUTS.md](OUTPUTS.md#vector_ar). Shared spec settings live in [What every spec takes](#what-every-spec-takes), with `features` optional.

#### The update

Row `t` forms design vector `z_t = (x_t, y_{t−1}, …, y_{t−p})` of length `d = e + kp` (`e` features, `k` targets) using the targets' most recent learned values. Because every target equation shares the same inputs, least squares solves all equations from shared centered means `S_zz`, `S_zy`, and `S_yy` (of `z zᵀ`, `z yᵀ`, and `y yᵀ`):

```
pred_t = c + Bᵀ z_t                       from the fit before the row
W_y'   = λ·W_y + w                        a learned row only
M'     = (λ·W_y·M + w·v vᵀ)/W_y'           v = (z_t, y_t), M holding the three
B      = (S_zz + ridge·I)⁻¹ S_zy           c = ȳ − Bᵀ z̄     at each solve
SSE    = S_yy − S_zyᵀ B                    the residual co-moments
```

A row counts as learned only when `w > 0` and every target is non-null, entering the lag buffer and advancing `M` once `p` prior learned rows exist. Zero-weight rows and rows with any null target skip lag steps (though rows with null targets still emit predictions for all targets). Lags count learned rows rather than clock units, and session changes or gaps beyond `gap_cap` empty the lag buffer while keeping fitted sums. Predictions begin once `S_zz + ridge·I` is positive definite with every Cholesky pivot above `1e-10` of its diagonal (otherwise withheld as `not_identified`). Solves follow `ewridge`'s schedule, reusing one Cholesky factor `S_zz = L Lᵀ` for coefficients, standard errors, and causality tests. With Kish count `n = W_y² / Σw²`, `df = n − (d+1)`, and `Σ_u = SSE·n/df`, testing lag columns `R` of series `J` in equations `E` computes the Wald statistic without a restricted fit:

```
λ = df · tr(SSE_E⁻¹ βᵀ G⁻¹ β)              G = (S_zz⁻¹)_RR,  β = B[R, E]
```

#### Example

**Detect directed lead-lag structure with online Granger causality and impulse responses.** Here `a` drives `b` at lag 1 while `b` has no effect on `a`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate coupled series: a_t = 0.5*a_{t-1} + e, b_t = 0.3*b_{t-1} + 0.4*a_{t-1} + e.
rng = np.random.default_rng(4)
a, b = [0.0], [0.0]
for _ in range(5_000):
    a.append(0.5 * a[-1] + rng.standard_normal())
    b.append(0.3 * b[-1] + 0.4 * a[-2] + rng.standard_normal())
df = pl.DataFrame({"a": a, "b": b})

# Fit VAR(2) with Granger causality tests in both directions and no decay.
spec = rp.spec.vector_ar(
    "v", targets=["a", "b"], lags=2, half_life=float("inf"),
    causality=[{"caused": "b", "causing": "a"}, {"caused": "a", "causing": "b"}],
)
bank = rp.ModelBank([spec])

# Inspect final Granger p-values and b's 2-step impulse response to a unit shock in a.
last = bank.fit_predict(df)["v"][-1]
print(f"a -> b: p = {last['causality0_p']:.0e}")
print(f"b -> a: p = {last['causality1_p']:.2f}")
irf = bank.vector_ar(table="irf", steps=2).filter(response="b", impulse="a")
print([(p, round(v, 2)) for p, v in irf.select("period", "value").rows()])
```

```text
a -> b: p = 1e-190
b -> a: p = 0.98
[(0, 0.0), (1, 0.38), (2, 0.32)]
```

The test of `a -> b` rejects decisively (`p = 1e-190`) while `b -> a` does not (`p = 0.98`). A unit shock to `a` moves `b` by `~0.4` at step 1 and `0.4 (0.5 + 0.3)` (`0.32`) at step 2.

#### See also

Related models:

- [`ar`](#ar--an-autoregression-on-the-targets-own-past): independent per-target autoregressions.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least squares on custom lag columns built in a query.

#### Notes

**Choosing between `ar` and `vector_ar`.** Use `ar` when targets evolve independently, go null on different rows (each target keeps its own lag buffer), or number in the dozens: per-row work is `k (p + e)²`. Use `vector_ar` for cross-series lead-lag effects, Granger tests, impulse responses, or variance decompositions when targets arrive together. Its per-row work is `(kp + e + k)²` on shared running means, and any missing target skips learning. With one target and no features, both produce identical fits to rounding.

**Reference parity.** With decay off, `vector_ar` matches statsmodels' `VAR(y, exog).fit(p).params` within `1e-12`, standard errors (`bse`) within `1e-11`, and `select_order` criteria within `1e-13`. Both `test_causality` and `grangercausalitytests` match within `1e-11` (p-values `1e-10`), and impulse responses, their standard errors, and `fevd` match within `1e-10`. Under finite `half_life`, coefficients match per-equation statsmodels `WLS` weighted by `w·0.5^(age/half_life)` within `1e-11`.

**Test calibration under decay.** Covariance uses Kish's effective count in `(S_zz⁻¹/n) ⊗ Σ_u` (matching statsmodels without decay). Across `1,000` independent 2-series `VAR(1)` null streams (`2,000` rows), the 5% F test rejected `4.4%` at `λ = 0.99` (~`199` effective rows) and `3.6%` at `λ = 0.95` (~`39`). The test holds its nominal size once memory covers a few hundred rows, and stays slightly conservative below that.

**Fixed state bounds.** State holds lag buffers (`8kp` bytes), running means across `d + k + 1` dimensions, and the latest solve, validated upfront against `max_state_bytes`. The default `256 KB` fits up to `41` lags of `2` targets, `15` of `5`, or `7` of `10`.

### `hoeffding_tree_regressor` — incremental regression tree

*API:* [`rheon.spec.hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor) — *Rust:* [`hoeffding_tree_regressor.rs`](../crates/rheon-core/src/hoeffding_tree_regressor.rs) — *Outputs:* [fields](OUTPUTS.md#hoeffding_tree_regressor)

Incremental FIMT regression tree with mean leaves—one independent tree per target—growing splits via bounded quantization observers inside a fixed per-group byte cap.

Use `hoeffding_tree_regressor` when targets depend nonlinearly on features or feature interactions missed by linear fits. Each tree routes rows through axis-aligned splits and predicts the weighted target mean of the reached leaf. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for linear relationships and [`isotonic`](#isotonic--a-monotone-function-of-one-feature) for monotone curves in one feature.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor), and output fields in [OUTPUTS.md](OUTPUTS.md#hoeffding_tree_regressor). It refuses exponential decay (`half_life`, `lam`, `min_settled_frac`) and hard windows, treating row weights as frequency weights.

#### The update

Each target maintains its own tree. On arrival, each tree routes the row from the root (`x[f] <= threshold` goes left) to a leaf and emits that leaf's pre-row weighted target mean. When `w > 0` and the target is non-null, the leaf updates target statistics `(W, mean, S)` (sample variance `S / (W - 1)`). If active, the leaf updates one bounded quantization observer per feature: bucket index `floor(x / radius)`, up to `max_slots` buckets per feature, folding overflow buckets into the nearest existing bucket. Every `grace_period` of learned weight at a leaf, each observer tests midpoints between adjacent sorted buckets by variance reduction over `{slots <= i - 1} | {slots >= i}`:

```text
VR   = var(S_obs) - (W_l / W_obs) var(S_l) - (W_r / W_obs) var(S_r)
       (0 when W_l < min_child_weight or W_r < min_child_weight)
eps  = sqrt(ln(1 / delta) / (2 W))
split when  VR(best) > 0  and  (VR(second) / VR(best) < 1 - eps  or  eps < tau)
```

Under the default `merit_preprune = True`, proposed splits must clear a Bonferroni-adjusted two-sample `t` test at level `delta` across evaluated cuts so pure noise never triggers splits. Setting `merit_preprune = False` reproduces classic FIMT-DD (Ikonomovska, Gama, and Dzeroski 2011) and river, where the tie-break `eps < tau` eventually splits pure noise. Because any greedy one-step test examines single-feature cuts, pure parity interactions like `y = sign(x0) sign(x1)` look identical to noise at the root and will not split under `merit_preprune = True`. Set `merit_preprune = False` if the root must force an initial tie-break split so children can uncover the interaction. All transcendentals run through pure-Rust `libm` so splits and saved states match across platforms.

#### Example

**Capture piecewise nonlinearities and feature interactions that ridge regression misses.** Here `y` jumps across quadrants of `(x0, x1)` and interacts with `x2`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a piecewise nonlinear target with a quadrant-and-sign interaction.
rng = np.random.default_rng(7)
n = 4_000
x0, x1, x2 = rng.standard_normal((3, n))
y = 2.5 * (x0 > 0) - 2.0 * (x1 > 0.25) + 1.5 * ((x0 > 0) & (x2 < 0)) + 0.3 * rng.standard_normal(n)
df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y})

# Compare an incremental Hoeffding tree against non-decaying ridge regression.
tree = rp.spec.hoeffding_tree_regressor(
    "tree", targets=["y"], features=["x0", "x1", "x2"], grace_period=50.0, delta=1e-4,
)
ridge = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=float("inf"),
)
out = rp.ModelBank([tree, ridge]).fit_predict(df).tail(1_000)
for name in ("tree", "ridge"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:5} tail MAE: {mae:.3f}")
```

```text
tree  tail MAE: 0.269
ridge tail MAE: 1.059
```

#### Notes

**Per-group memory cap and dynamic leaf deactivation.** `max_state_bytes` defaults to `256 KB` (up to `64 MiB`), divided equally across targets. Each active leaf's observers occupy `features × (2 + 40 × max_slots)` bytes. If a target's share fits fewer than four active leaves, spec construction emits a `ReadinessWarning` suggesting a smaller `max_slots`. Trees never refuse chunks at the cap: splitting pauses once tree structure alone would exceed the budget. After every split—and every `ceil(grace_period) * max(1, active_leaves)` learned rows while capped—leaves are ranked by squared target deviation `S` so only top-ranked leaves keep observers within remaining bytes. Deactivated leaves continue stepping their target means and reactivate with empty observers if their `S` rises back into range.

### `sarima` — seasonal ARIMA, estimated online

*API:* [`rheon.spec.sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima) — *Rust:* [`sarima.rs`](../crates/rheon-core/src/sarima.rs) — *Outputs:* [fields](OUTPUTS.md#sarima)

Online seasonal ARIMA with optional exogenous features (`SARIMAX(order, seasonal_order, trend="n")`), estimating parameters directly on the stream.

Use `sarima` to predict a series one step ahead when moving-average terms or seasonal differencing are essential—such as hourly load with a daily cycle or weekly counts. The model performs exact differencing and maintains its own lag buffers. All learned rows receive equal weight (exponential decay is not supported).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima), and output fields in [OUTPUTS.md](OUTPUTS.md#sarima). Shared spec settings live in [What every spec takes](#what-every-spec-takes). `features` is optional, and `half_life` and `lam` are refused.

#### The update

Let `B` be the backshift operator, `w_t = (1 − B)^d (1 − B^s)^D y_t` the differenced target, and `xw` the differenced features in `φ(B) Φ(B^s) (w_t − xw_tᵀβ) = θ(B) Θ(B^s) e_t`. Each target buffers incoming rows until Kish's count `(Σw)²/Σw²` exceeds the parameter count plus `d + sD`, then maximizes concentrated conditional log-likelihood in `SARIMAX`'s unconstrained parameterization `x`. An initial fit is accepted only when it converges strictly inside stationarity and invertibility bounds and every standard error stays at or below `max_se` (`0.1`). That bound checks raw standard errors for ARMA parameters, standardized standard errors (multiplied by feature spread over innovation spread) for feature slopes, and relative standard errors for `σ²`. The feature check catches collinear inputs that leave ARMA polynomials identified while leaving individual slopes indeterminate. With two features correlated `0.99995`, polynomial standard error hit `0.044` while standardized feature standard error stayed at `3.7` (still `2.1` at `1,233` rows), whereas a `0.5`-correlated pair passed at `366` rows. Rejected initial fits keep buffering and retry whenever Kish's count grows by 50%. Once accepted, each learned row of weight `w` steps via recursive prediction error (`ψ = −∂e/∂x`):

```
pred_t = xw_tᵀβ − Σ A_i z_{t−i} + Σ C_j e_{t−j}      z = w − xwᵀβ
V'     = V + w,   a = w/V'
R'     = R + a (ψψᵀ − R)
x'     = x + a R'⁻¹ ψ e_t
σ²'    = σ² + a (e_t² − σ²)
```

Here `A` and `C` hold the non-leading coefficients of `φ(B)Φ(B^s)` and `θ(B)Θ(B^s)`, and `pred` inverts differencing back to the original level. Zero-weight rows and null targets preserve seasonal lag alignment without changing parameters and predict through cleanly. Before startup acceptance, rows emit `withheld_reason = "below_warm_rows"` while buffering or `"not_identified"` while trial fits remain above `max_se`.

#### Notes

**Reference parity.** Across fifty `3,000`-row seeds of `(1,0,0)(0,0,1,4)`, `(1,0,1)`, and `(0,1,1)`, startup opened between `162` and `366` rows. Final online parameters landed within `0.0071` of statsmodels' `SARIMAX.fit` on every ARMA term and `0.0042` relative on `σ²` (`≤ 0.35` standard errors).

**State footprint.** After startup, each target uses `9 (n + 2 + n² + L (6 + 2k))` bytes, with `n = k + p + q + P + Q` and `L = max(p + sP, q + sQ, 1)`. That comes to `1,548` bytes for `(1,1,1)(1,1,1,24)` and `9,324` bytes at `s = 168`. During startup buffering, each buffered row takes `9 (2 + k)` bytes under `max_state_bytes`.

## Moments and correlation

Sixteen models summarize distributions, moments, dependence, volatility, and data quality across columns without fitting a regression target. `ew_cov`, `pca`, `ewm_moments`, `deco`, `spectral`, `dist_fit`, `realized`, `power_variation`, `tdigest`, `ddsketch`, and `dependence` emit statistics on every row strictly from pre-row state. Running means, spreads, correlations, and `rho` therefore feed downstream models without leakage. Row-level diagnostics such as `mahal`, principal-component scores, `u`, and `loglik` evaluate the current row against that pre-row state. `marginal`, `rcov`, and `audit` write only `weight_sum` on each row (unless `audit` enables `distinct_precision`) and expose their full tables from bank state or when groups close. `garch` and `dcc` track conditional return variances and dynamic correlations row by row.

### `ew_cov` — exponentially weighted moments

*API:* [`rheon.spec.ew_cov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov) — *Rust:* [`ewcov.rs`](../crates/rheon-core/src/ewcov.rs) — *Outputs:* [fields](OUTPUTS.md#ew_cov)

Exponentially weighted moments, covariances, correlations, partial correlations, Mahalanobis distances, and principal components across feature columns.

Use `ew_cov` whenever you need per-row out-of-sample means, spreads, correlations, principal components, or Mahalanobis distances across a moderate number of columns. Each row takes one `O(k²)` step for `k` columns, whereas Polars expressions require `O(k²)` separate passes over the dataset for pairwise exponentially weighted correlations. Use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) to screen thousands of features against a few targets, [`deco`](#deco--one-correlation-for-the-whole-matrix) for a single matrix-wide equicorrelation, and [`rcov`](#rcov--a-blocks-realized-covariance-robust-to-noise) for noise-robust realized covariance per block.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov), and output fields in [OUTPUTS.md](OUTPUTS.md#ew_cov). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

`ew_cov` maintains the weighted mean `m`, centered second moment `C` (weighted mean of `(x − m)(x − m)ᵀ`), accumulated weight `W`, and sum of squared weights `Q`. It uses Welford's centered recursion because raw moments (`E[x xᵀ] − m mᵀ`) lose precision when column means sit far from zero. Factor `c` applies Bessel's correction using the Kish effective count `n = W² / Q`, matching Polars' `ewm_var` under its default (`bias=False`). Passing `bias=True` returns `C` directly (matching Polars' `bias=True` and `ddof=0`), while correlations stay unchanged because `c` cancels. Precision matrix `P` (evaluated pre-row) backs `partial_corr`, `mahal`, and `loglik`, with fading scale `s` on `precision_prior`. `raw_cov` reports uncentered second moments `C + m mᵀ` (divided by `W`, independent of `bias`), and both `raw_cov` and `loglik` accept one or more columns. Each lag `ℓ` in `lags` maintains `C_ℓ` using deviations from pre-row means:

```
W' = λW + w      Q' = λ²Q + w²      a = λW / W'      b = w / W'      δ = x − m      (a + b = 1)
m' = m + b·δ     C'ᵢⱼ = a·Cᵢⱼ + a·b·δᵢδⱼ
c = W² / (W² − Q)       (1 under bias=True)
varᵢ = c·Cᵢᵢ     covᵢⱼ = c·Cᵢⱼ     raw_covᵢⱼ = Cᵢⱼ + mᵢmⱼ     corrᵢⱼ = Cᵢⱼ / √(CᵢᵢCⱼⱼ)
Σ_reg = c·(C + s·precision_prior·I)      P = Σ_reg⁻¹      s = 1 on the first row, s' = a·s on each row after
partial_corrᵢⱼ = −Pᵢⱼ / √(PᵢᵢPⱼⱼ)      mahal = √(δᵀ P δ)      loglik = −½(k ln 2π + ln|Σ_reg| + δᵀ P δ)
C_ℓ' = a·C_ℓ + a·b·(x_t − m)(x_{t−ℓ} − m)ᵀ      the co-moments' a and b, so lag 0 would be C exactly
```

See *Bias* in the docstring's Notes for steady-state values of `c` at half-lives of `20` and `2` rows.

#### Example

**Track a shifting correlation at the speed set by `half_life`.** Here the true correlation between `a` and `b` jumps from `0.2` to `0.8` at row `2,000`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two series whose true correlation jumps from 0.2 to 0.8 at row 2,000.
rng = np.random.default_rng(1)
n = 4000
rho = np.where(np.arange(n) < 2000, 0.2, 0.8)                 # correlation step change at row 2,000
a, e = rng.standard_normal((2, n))
pl.DataFrame({"a": a, "b": rho * a + np.sqrt(1 - rho**2) * e}).write_parquet("pair.parquet")

# Track pairwise correlation with a 200-row half-life.
mv = rp.spec.ew_cov("mv", features=["a", "b"], half_life=200.0, stats=["corr"])   # 200-row half-life (no clock)
out = pl.scan_parquet("pair.parquet").rheon.fit_predict([mv]).collect()
corr = out["mv"].struct.field("corr_a_b")
for row in (1999, 2200, 2400, 3999):                         # before jump, +1 and +2 half-lives, and end
    print(f"row {row}: corr {corr[row]:.2f}")
```

```text
row 1999: corr 0.20
row 2200: corr 0.49
row 2400: corr 0.68
row 3999: corr 0.80
```

One half-life past the jump, `corr` closes half the gap (`0.49`), and after two half-lives it closes roughly three quarters (`0.68`). Shorter half-lives react faster with higher variance.

#### See also

Guides:

- Flag multivariate outliers with `mahal` and `mahal_quantiles` in [Flag joint outliers](how-to/flag-joint-outliers.md).
- Track scheduled principal components via `pca`, `pca_every`, and `max_rows_between_pcas` in [Track principal components](how-to/track-principal-components.md).
- Detect lead-lag structure with `lags` and `"lag_corr"` in [Find which series leads](how-to/find-which-series-leads.md).

Related models and state inspection:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): linear regression built on the same running co-moments.
- [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) and [`hmm`](#hmm--which-regime-are-we-in): supervised and unsupervised Gaussian models over these moments.
- [`marginal`](#marginal--every-pairs-moments-kept-in-the-state): pairwise moments scaled to thousands of features.
- [`bank.gram()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.gram): read stored moments directly from bank state.

#### Notes

**Reference parity.** Every row matches pandas' `ewm(halflife=...)` mean, variance, covariance, and correlation from the preceding row within `1e-12` under either `bias` setting (for zero-centered columns). Under a hard window, means and covariances match NumPy's weighted moments inside the window within `1e-12`, and `pc0_var` matches `numpy.linalg.eigh` within `1e-9` relative error.

**Streaming speed versus Polars in-memory windows.** Under `window_size`, Polars' `df.rolling("t", period="3h").agg(...)` with matching exponential weights and `c` reproduces `ew_cov` within `1e-12` ([Forget rows past a window](how-to/forget-rows-past-a-window.md)). However, Polars recomputes each window from scratch (`O(n × window)`), whereas `ew_cov` runs in `O(n)`—measuring `24×` faster on a `74`-row window and `1,100×` faster on a `4,680`-row window. See *Against Polars* in the docstring's Notes for exact weighting details.

### `pca` — streaming principal components

*API:* [`rheon.spec.pca`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca) — *Rust:* [`streampca.rs`](../crates/rheon-core/src/streampca.rs) — *Outputs:* [fields](OUTPUTS.md#pca)

Streaming principal components updated one row at a time in memory linear in feature count.

Use `pca` to track top directions, explained variances, and per-row projections when `k` is too large to maintain a `k x k` covariance matrix per group. State takes `8 (2 + 3k + qk + 2q)` bytes for `k` features and `q` tracked directions (plus one guard direction when budget allows). For `2,000` columns and `12` components, that is `256,224` bytes versus `16 MB` for `ew_cov`. For a few hundred columns or fewer, [`ew_cov`](#ew_cov--exponentially-weighted-moments)'s `pca` computes exact eigenvectors of the full covariance matrix and supports hard windows.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca), and output fields in [OUTPUTS.md](OUTPUTS.md#pca).

#### The update

All three algorithms track weight `W`, squared weight sum `Q`, mean `m`, and covariance trace `tr` without ever forming `C`. Letting `a = λW / W'`, `b = w / W'`, and `d = x - m`, the implicit covariance follows `C' = a C + a b d d'`:

- **`svd`** (default): decayed row-by-row incremental SVD (the streaming counterpart of scikit-learn's `IncrementalPCA`). The `q` directions scaled by `sqrt(a)` times their singular values are orthogonalized pairwise alongside `sqrt(a b) d`, retaining the `q` longest vectors. Exact whenever data rank is at most `q`.
- **`ccipca`**: candid covariance-free incremental PCA updating each variance-scaled eigenvector `v' = a v + a b (u . e) u` while deflating the residual vector across components in order.
- **`oja`**: Oja's stochastic rule updating `V` by `eta (V d) d'` with `eta = learning_rate b / tr'`, followed by sequential orthonormalization.

#### When a component is written

An eigenvector tied with a neighboring eigenvalue is unidentifiable because any rotation within their subspace fits equally well. Component `j` therefore emits only when it passes Anderson's (1963) likelihood-ratio separation test against both adjacent eigenvalues. At Kish's effective count `n`, `(n - 1) ln(((l + m)/2)^2 / (l m))` must exceed `9.21` (99th percentile of chi-squared with two degrees of freedom) times `1 + κ`. For elliptical distributions with kurtosis `κ` (Muirhead and Waternaux 1980), estimating `κ` from pooled fourth moments `Σ m4 / (3 Σ l²)` (floored at normal) calibrates false separation rates. On tied multivariate `t(5)` streams, the unscaled test falsely opened on `13` to `15%` of `4,000` draws, while the scaled test held near `1%`. No fixed row floor is needed: early rows wait naturally while `n` is small, and genuine ties remain withheld with `withheld_reason = "not_separated"`.

Unlike `"svd"` and `"ccipca"`, `"oja"` tracks variances along moving vectors with effective rate `c/t` (`c = learning_rate / tr` per unit variance). Directions converge faster than sampling noise shrinks only when `c` times the gap to a neighbor exceeds `1/2`. Below that threshold, convergence lag mimics an eigenvalue gap. Across `20` features with variances `4, 4, 1, ...` at default gain (`4 · 3/26 = 0.46`), tied components leaked on `3` of `8` seeds. `"oja"` therefore additionally requires `learning_rate · gap / tr > 1/2` against each neighbor (otherwise emitting `"not_separated"`). High-dimensional streams with smaller gap-to-trace ratios require a larger `learning_rate`.

#### Checked against

Every method is validated against standard offline or incremental references:

- **`svd` vs scikit-learn's `IncrementalPCA.partial_fit`** (row by row, no decay): components, `explained_variance_`, and `explained_variance_ratio_` agree within `7.0e-13 rad` and `5.4e-13`.
- **`svd` vs scikit-learn's `PCA` and scipy's `eigh`** (all directions kept, decay-weighted): agree within `1.4e-14 rad` and `3.3e-13`.
- **`ccipca` and `oja`**: match explicit NumPy implementations to rounding, and match `PCA` subspaces over ten `20,000`-row seeds within `0.0045 rad` (no decay) and `0.0082` (`half_life=2,000`, worst seed).

#### See also

Exact dense principal components:

- [`ew_cov`](#ew_cov--exponentially-weighted-moments)'s `pca`: exact eigendecomposition of the full covariance matrix, including under hard windows.

### `ewm_moments` — moments to any order, lagged or not

*API:* [`rheon.spec.ewm_moments`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments) — *Rust:* [`ewm_moments.rs`](../crates/rheon-core/src/ewm_moments.rs) — *Outputs:* [fields](OUTPUTS.md#ewm_moments)

Exponentially weighted or hard-window moments, cross-moments, cumulants, and lagged autocovariances to arbitrary order.

Use `ewm_moments` to monitor higher-order distributional shape and serial dependence—skewness, kurtosis, cumulants, co-skewness across columns, or lagged autocovariances and autocorrelations—using named moment terms. Every field is computed strictly before learning the row so it can serve as an out-of-sample feature, in fixed state bounded by the requested terms, lags, and window. Use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for full mean, covariance, and correlation matrices across many columns, and use [`rp.ops.ewm_moments`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.ewm_moments) ([WINDOWS.md](WINDOWS.md)) to compute a single moment term as an inline Polars window column.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments), and output fields in [OUTPUTS.md](OUTPUTS.md#ewm_moments). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each entry in `terms` maps an output name to column legs and integer powers. For example, `{"m3": {"x": 3}}` defines the third moment of `x`, `{"xy2": {"x": 1, "y": 2}}` a cross-moment, and `{"ac1": {"x": 1, "x@1": 1}}` the lag-1 autocovariance. Letting `ω_t` be row `t`'s cumulative decayed weight, `W = Σ ω_t`, and `z_t` the vector of legs:

```
mean           m    = Σ ω_t z_t / W
central        μ_a  = Σ ω_t (z_t − m)^a / W          (a, the powers over the legs)
raw            μ'_a = Σ ω_t z_t^a / W
standardized   s_a  = μ_a / Π_j μ_{2e_j}^(a_j/2)     (a skew, a kurtosis, a correlation)
cumulant       κ_p  = μ_p − Σ_{j=2..p−2} C(p−1, j−1) κ_j μ_{p−j}     (one leg)
```

State holds `W`, means `m`, centered moments `c_a = μ_a` for all required sub-orders, and weight-power ratios `r_k = Σ ω_t^k / W^k` (`1 / r_2` is Kish's effective count). Each row merges via Pébay's centered recurrence:

```
W' = λW + w      a = λW / W'      b = w / W'      d = z − m
c'_a = Σ_{β ≤ a} C(a, β) a c_{a−β} (−b d)^β  +  b (a d)^a      (c_0 = 1, c_1 = 0)
r'_k = a^k r_k + b^k      m' = m + b d
```

Because every product scales with deviations rather than raw levels, a series centered at `1e6` with unit spread preserves full fourth-moment precision where raw power sums lose every digit. Decay scales only `W`, leaving moments unchanged across idle gaps. Under `bias=False`, orders `2` through `4` apply Rimoldini's exact unbiased weighted corrections (matching scipy's `kstat`, `skew(bias=False)`, and `kurtosis(bias=False)` at equal weights). Lags pair each row with the row `k` learned rows back (or on a clock, the latest row at or before `t − k` within `lag_tolerance`), centering pairs on their own weighted means. Hard windows merge exact block summaries rather than subtracting exiting rows, avoiding catastrophic cancellation.

#### Example

**Track skewness, kurtosis, and lag-1 autocorrelation simultaneously on a stream.** Here `g` is Gamma(4) (true skewness `1.00`, kurtosis `4.50`) and `ar` is AR(1) with true lag-1 autocorrelation `0.60`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a Gamma(4) column (skew 1, kurtosis 4.5) and an AR(1) column (phi = 0.6).
rng = np.random.default_rng(5)
n = 50_000
e, ar = rng.standard_normal(n), np.zeros(n)
for t in range(1, n):
    ar[t] = 0.6 * ar[t - 1] + e[t]                            # true lag-1 autocorrelation 0.6
frame = pl.DataFrame({"g": rng.gamma(4.0, size=n), "ar": ar})    # true skew 1.0, kurtosis 4.5

# Track skewness, kurtosis, and lag-1 autocorrelation with a 10,000-row half-life.
model = rp.spec.ewm_moments(
    "shape",
    terms={"skew": {"g": 3}, "kurt": {"g": 4}, "ac1": {"ar": 1, "ar@1": 1}},
    kind="standardized",
    half_life=10_000.0,
)
last = rp.ModelBank([model]).fit_predict(frame)["shape"][-1]
print(f"skew: true 1.00, found {last['skew']:.2f}")
print(f"kurtosis: true 4.50, found {last['kurt']:.2f}")
print(f"lag-1 autocorrelation: true 0.60, found {last['ac1']:.2f}")
```

```text
skew: true 1.00, found 0.99
kurtosis: true 4.50, found 4.43
lag-1 autocorrelation: true 0.60, found 0.60
```

A `10,000`-row half-life corresponds to roughly `29,000` effective observations (`2 · 10,000 / ln 2`), with fourth-order kurtosis naturally showing the largest sampling variance.

#### See also

Related operators and models:

- [`rp.ops.ewm_moments`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.ewm_moments): single-term Polars window operator weighting each row by held duration like `rp.ops.ewm_var`.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): full pairwise means, covariances, correlations, and principal components.
- [`audit`](#audit--what-a-streams-columns-hold): single-pass column summary of tails and lag correlations across the full stream.

#### Notes

**Reference parity.** With unit weights and no decay, terms match scipy's `moment`, `skew`, `kurtosis`, and `kstat` within `1e-12`, and order-`(1, 1)` lagged terms match NumPy's `cov(x[k:], x[:-k], bias=True)`. With decay and weights, values match NumPy weighted averages of the same products. On row windows, they match Polars' `rolling_skew` and `rolling_kurtosis`.

**Autocorrelation centering convention.** `ewm_moments` centers each lagged leg on its own paired-row mean, differing from statsmodels' `acf` (which uses whole-series mean and variance) by a few thousandths on AR series. `ew_cov`'s `lag_corr` uses pre-row stream means and stream variance—a third convention that differs by roughly `4e-2` at lag `2` on an AR(1) series.

### `marginal` — every pair's moments, kept in the state

*API:* [`rheon.spec.marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal) — *Rust:* [`marginal.rs`](../crates/rheon-core/src/marginal.rs) — *Outputs:* [fields](OUTPUTS.md#marginal)

Pairwise exponentially weighted moments between every feature and every target, stored in bank state and read back as a Polars table.

Use `marginal` to screen hundreds or thousands of features against a few targets in one streaming pass. Each `(feature, target)` pair maintains a two-column [`ew_cov`](#ew_cov--exponentially-weighted-moments), taking `O(p·T)` per row for `p` features and `T` targets instead of `O((p + T)²)` for full joint covariance. Prefer `ew_cov` for joint covariance among a small set of columns, and [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) or [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for multivariate regression.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal). Rows emit only `weight_sum` ([OUTPUTS.md](OUTPUTS.md#marginal)), while [`bank.marginal()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal) extracts the full pairwise table (see its docstring for every column definition). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

Five optional features extend the pairwise screen (the first two add columns to the table):

| setting | what it adds |
|---|---|
| `lags`, with `serial_rule` | lagged pair moments, serial-correlation-adjusted effective sample counts, and lead-lag correlations |
| `bins` | target moments binned across feature quantiles to capture nonlinear relationships missed by correlation |
| `window_size` | pairwise moments restricted to a hard window |
| `feature_moments="shared"` | one shared feature mean/variance across all targets, matching exact per-pair results whenever targets share non-null rows |
| `shards` | multi-threaded horizontal sharding of one wide spec with bit-identical results at any thread count |

When a group closes, `bank.closed_groups()` writes pairwise summaries in `pair_*` list columns (such as `pair_split_gain`), using nested lists for per-pair vector metrics like `pair_lag_corr_xx` and `pair_bin_n` (`lag_corr_*` and `bin_*`).

#### The update

Each `(feature j, target t)` pair keeps its own `m_x`, `S_xx`, and `S_xy` over rows where `y_t` is present, alongside target-level `m_y` and `S_yy`. On each present-target row, with pre-row target weight `W_t` and squared weight sum `Q_t`:

```
W'_t = λW_t + w        a = λW_t / W'_t        b = w / W'_t        Q'_t = λ²Q_t + w²
S'_yy = a·S_yy + a·b·(y_t − m_y)²             S'_xx = a·S_xx + a·b·(x_j − m_x)²
S'_xy = a·S_xy + a·b·(x_j − m_x)(y_t − m_y)    m' = m + b·(value − m)      for m_y and each m_x
n_kish = W_t² / Q_t
```

Here `value` stands for `y_t` (stepping `m_y`) or `x_j` (stepping `m_x`), with every deviation measured against pre-row means. A null target decays `W_t` by `λ` and `Q_t` by `λ²` without changing moments, while any null feature skips the row.

At unit weights spaced by `Δclock`, `n_kish` approaches `(1 + λ)/(1 − λ)`. Under `bin_stat="huber"`, each bin maintains location `m` and Huber weight `Ω`. With threshold `c`, set by `bin_huber_delta` (default `1.345`) times pre-row target robust scale `σ_t`, and deviation `e = y − m`:

```
ω = w·min(1, c/|e|)      Ω' = λΩ + ω      m' = m + (ω/Ω')·e
```

Because `m` is the weighted mean under weights `ω`, its fixed point is the exact bin Huber M-location. Each row shifts it by at most `c·w/Ω' = c·w/(λΩ + ω)` (at most `1/λ` times `c·w/Ω` under decay). See the docstring's update equation for `feature_moments="shared"`.

#### Example

**Screen 500 features in one pass and rank by `|t_stat|`.** Here only five features drive `y`, and all five rise straight to the top:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 500 features where only 5 carry nonzero loadings on y.
rng = np.random.default_rng(2)
n, p = 2000, 500
x = rng.standard_normal((n, p))
y = x[:, [7, 42, 99, 250, 401]] @ np.array([0.5, -0.4, 0.3, 0.3, -0.2]) + rng.standard_normal(n)   # 5 true features
features = [f"f{j}" for j in range(p)]
pl.DataFrame(x, schema=features).with_columns(y=y).write_parquet("screen.parquet")

# Screen all 500 (feature, target) pairs in one pass and inspect the top 6 by |t_stat|.
screen = rp.spec.marginal("screen", targets=["y"], features=features, half_life=float("inf"))   # equal weight per row
bank = rp.ModelBank([screen])
bank.fit(pl.scan_parquet("screen.parquet"))                  # accumulate state only
table = bank.marginal("screen").sort(pl.col("t_stat").abs(), descending=True)
for r in table.head(6).iter_rows(named=True):
    print(f"{r['feature']}: corr {r['corr']:+.2f}, t_stat {r['t_stat']:+.1f}")
```

```text
f7: corr +0.40, t_stat +19.2
f42: corr -0.34, t_stat -16.0
f250: corr +0.23, t_stat +10.7
f99: corr +0.23, t_stat +10.6
f401: corr -0.19, t_stat -8.5
f275: corr -0.07, t_stat -3.1
```

The five active features rank first in coefficient order, while the largest noise column (`f275`) reaches `t_stat = −3.1`. Such extremes are typical across `495` independent trials, making `t_stat` a ranking statistic rather than a multiple-testing p-value.

#### See also

Guides:

- Rank pairs by `t_stat`, adjust for autocorrelation with `lags` and `serial_rule`, and inspect `split_gain` or `bin_stat="huber"` in [Screen features against a target](how-to/screen-features-against-a-target.md).
- Restrict screening to recent data with `window_size` in [Forget rows past a window](how-to/forget-rows-past-a-window.md).
- Parallelize one wide spec across cores using `shards` in [Split one wide spec across threads](how-to/use-more-cores.md#split-one-wide-spec-across-threads).

Related models and methods:

- [`bank.marginal()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal): retrieve the pairwise table and column definitions.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): joint covariance using identical pairwise arithmetic.
- [`huber`](#huber--robust-regression): Huber weighting mirrored by `bin_stat="huber"`.
- [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs): joint sparse feature selection.

#### Notes

**Shared feature moments for multi-target speed (`feature_moments="shared"`).** When all targets are present on every row, sharing one mean and variance per feature across targets cuts memory below half while producing bit-identical tables. At `20,000` pairs and ten targets, shared mode runs `2.7×` faster (measured 2026-09-29 over `4,000` rows, best of five runs of `crates/rheon-core/examples/marg_bench.rs`). When targets have missing entries, `var_x` and covariance centering reflect all rows—valid only under missingness independent of feature values. Shared mode supports `lags` and refuses `window_size`.

**Huber bins (`bin_stat="huber"`), initial refit (`bin_refit_rows`), and spike recovery.** A bin's first observation is evaluated against target location `m_t` and winsorized to `m_t ± c`, while spikes on a target's first two rows (before `σ_t` exists) enter unclipped. Because early outliers can bias one-pass bins, `bin_refit_rows` refits initial rows once to convergence. Measured against statsmodels' exact bin M-location (`16` bins, `20`-scale spikes, no decay, worst bin of worst of `50` streams, in target scales):

| spikes | after 2,000 rows: one pass / refit | after 20,000 rows: one pass / refit |
|---|---|---|
| 5% | 0.36 / 0.005 | 0.03 / 0.001 |
| 12% | 1.29 / 0.015 | 0.23 / 0.004 |
| 20% | 3.5 / 0.14 | 1.0 / 0.057 |

Against statsmodels' `estimate_location` (`HuberT(1.345)` at target MAD, `20,000` rows, `16` bins, no decay, `50`-scale spikes, worst across ten streams), one-pass `"huber"` (`bin_refit_rows=0`) already dominates the sample mean:

| spikes | `"huber"`, one pass alone, against the exact estimate | the mean against it |
|---|---|---|
| none | 0.0006 | 0 |
| 1% | 0.0010 | 0.45 |
| 5% | 0.0016 | 1.51 |
| 12% | 0.030 | 2.95 |

Adding the `500`-row refit lowered worst error across `50` streams to `7.7e-16`, `3.0e-4`, `1.2e-3`, and `3.1e-3` scales across those four spike rates. On `2,000` rows (`125` per bin), one-pass error reached `0.013` at `1%` and `0.37` at `5%`, driven by second-row spikes. Stepping over Huber weight `Ω` rather than raw weight `W` yields exponential recovery `E(n) = E₀·exp(−c·n/(Ω₀E₀))` from an initial spike `E₀` at weight `Ω₀`. Error drops within one scale `σ` in `(Ω₀E₀/c)·ln(E₀/σ)` rows (`27`, `101`, and `381` rows for `10`, `30`, and `100`-scale spikes with unit weights and fixed `σ`). By contrast, stepping over `W` caps each row's pull at `c·w/W`, so `n` rows recover at most `c·ln n` (`13` scales in `20,000` rows). That leaves `30`- and `100`-scale spikes `17` and `87` scales off after `20,000` rows. At `16` bins (`100` to `10,000` features, `1` to `10` targets), `"huber"` runs at `0.75` to `0.9×` mean-bin throughput with `20%`–`33%` larger saved state.

**Serial-correlation rules and hard-window lag centering.** `serial_rule="geometric"` fits `ρ(l) = φˡ` and sums `2φ_xφ_y/(1 − φ_xφ_y)` in closed form (ideal for sparse lags). `"truncated"` suits dense lags, and `"bartlett"` applies linear weights `1 − l/(L + 1)` up to maximum lag `L` to damp noisy long lags. Under a hard window, lag moments center on each series' initial value for exact truncation and recenter on window means at readout. Centering directly on running means leaked historical offsets into the window and produced lag correlations of `22`, outside `[−1, 1]`.

**Reference parity.** Every pair's means and variances match a two-column `ew_cov(bias=True)` bit for bit, and `cov`/`corr` agree within floating-point rounding (`(a·b·dx)·dy` versus symmetric `(a·b·dy)·dx`). Pairwise `corr` matches pandas' `ewm(halflife=...).corr` within `1e-12` relative error, and hard-window moments match NumPy weighted moments. See the docstring's Notes for AR(1) effective-count checks, Huber bin parity against statsmodels, and hard-window lags against statsmodels' `acf`.

### `deco` — one correlation for the whole matrix

*API:* [`rheon.spec.deco`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco) — *Rust:* [`deco.rs`](../crates/rheon-core/src/deco.rs) — *Outputs:* [fields](OUTPUTS.md#deco)

Engle and Kelly's dynamic equicorrelation summarizing an entire feature correlation matrix with a single running correlation.

Use `deco` (Engle & Kelly) to track the average co-movement of many series in `O(m)` per row instead of `O(m²)`. It collapses the `m(m−1)/2` pairwise correlations of `m` series into one *equicorrelation* (`rho`), or one correlation per block and block pair when `blocks` is supplied. Use [`ew_cov`](#ew_cov--exponentially-weighted-moments) when you need individual pairwise correlations.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco), and output fields in [OUTPUTS.md](OUTPUTS.md#deco). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each row is standardized against pre-row means and variances, `ζ_i = (x_i − m_i)/√v_i`, with sums `S₁ = Σ ζ_i` and `S₂ = Σ ζ_i²` taken over the `n` standardized features. The single-row estimate `u` follows Engle and Kelly's equation 20 (mean off-diagonal product divided by mean square), bounded in `[−1/(n − 1), 1]` (Lemma 2.3). Across two blocks `A` and `B`, the cross-block ratio is `u_AB`:

```
u    = A / V,       A = (S₁² − S₂) / (n(n − 1)),   V = S₂ / n
u_AB = C / √(V_A·V_B),   C = S₁_A·S₁_B / (n_A·n_B)
```

Because `u` is a single-row ratio, its expectation is biased toward `0`—reading `1/3` for a true `0.6` on two series and ~`0.41` for many series—regardless of matrix width or half-life. The reported correlation `rho` therefore averages numerator and denominator separately before dividing once, using weights `α` and `β` under `"linear"`:

```
W' = λW + w,  b = w/W',  Ā' = Ā + b·(A − Ā),  V̄' = V̄ + b·(V − V̄)
"ew":      ρ = Ā / V̄
"linear":  N' = (1 − α − β)·Ā' + α·A + β·N,   D' = (1 − α − β)·V̄' + α·V + β·D,   ρ = N / D
```

The `"ew"` dynamic equals the exponentially weighted Gaussian maximum-likelihood equicorrelation (Lemma 2.4). The `"linear"` dynamic runs a DCC-style recursion targeted at the exponentially weighted means `Ā` and `V̄`. Both wait until the standardizer exceeds five effective rows (ensuring finite fourth moments of standardized inputs). See *The clock*, *The standardizer's warm-up*, and *Departures from the paper* in the docstring's Notes for how gaps, weights, and `(1 - alpha - beta)` intercepts work.

#### Example

**Track matrix-wide average correlation in `O(m)` per row.** Here ten series jump from pairwise correlation `0.2` to `0.6` at row `2,000`, and `deco` matches the mean of all `45` pairwise `ew_cov` correlations:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 10 series whose common pairwise correlation jumps from 0.2 to 0.6 at row 2,000.
rng = np.random.default_rng(3)
n, m = 4000, 10
rho = np.where(np.arange(n) < 2000, 0.2, 0.6)                 # true pairwise correlation step change
common, own = rng.standard_normal(n), rng.standard_normal((m, n))
names = [f"s{i}" for i in range(m)]
pl.DataFrame(dict(zip(names, np.sqrt(rho) * common + np.sqrt(1 - rho) * own))).write_parquet("ten.parquet")

# Run O(m) deco alongside O(m^2) ew_cov over the same 10 columns.
eq = rp.spec.deco("eq", features=names, half_life=100.0)
pairs = rp.spec.ew_cov("pairs", features=names, half_life=100.0, stats=["corr"])
out = pl.scan_parquet("ten.parquet").rheon.fit_predict([eq, pairs]).collect()
# Compare deco's rho against the mean of all 45 pairwise correlations.
level = out["eq"].struct.field("rho")
mean_corr = out["pairs"].struct.unnest().select(pl.mean_horizontal(pl.selectors.starts_with("corr_"))).to_series()
for row in (1999, 3999):
    print(f"row {row}: truth {rho[row]:.1f}, deco's rho {level[row]:.2f}, the mean of ew_cov's corr {mean_corr[row]:.2f}")
```

```text
row 1999: truth 0.2, deco's rho 0.19, the mean of ew_cov's corr 0.19
row 3999: truth 0.6, deco's rho 0.59, the mean of ew_cov's corr 0.60
```

`deco` matches the full pairwise average (`0.19` and `0.59`) while scaling linearly with the number of columns.

#### See also

Guides and related models:

- Read `u` and `rho`, configure `blocks`, and exclude constant columns in [Track the average correlation](how-to/track-the-average-correlation.md).
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): full pairwise correlation matrix in `O(m²)` per row.
- [`corrchange`](#corrchange--has-the-correlation-structure-changed): formal tests for structural changes in correlation.

#### Notes

**Unbiased `rho` versus attenuated `u`.** On five series, `u` averages `0.130` for true `0.2` and `0.379` for true `0.6`, whereas `rho` averages `0.198` and `0.607` at `half_life=100`. See [`deco`: an equicorrelation that moves](REGIMES.md#7-deco-an-equicorrelation-that-moves) for full benchmarks.

**Reference parity.** The `"ew"` level matches scipy's weighted Gaussian MLE over the window, and `"linear"` matches averaging the full `n × n` DCC recursion (reducing bit-identically to `"ew"` when `alpha` and `beta` equal `0`). `loglik` matches the exact dense Gaussian log-density of the implied equicorrelation matrix. See *Departures from the paper* in the docstring's Notes for the omitted alternative row estimate.

### `rcov` — a block's realized covariance, robust to noise

*API:* [`rheon.spec.rcov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov) — *Rust:* [`rcov.rs`](../crates/rheon-core/src/rcov.rs) — *Outputs:* [fields](OUTPUTS.md#rcov)

Block-level realized covariance of feature returns, robust to microstructure noise.

Use `rcov` to estimate return covariance over discrete blocks such as trading days when tick-level bid-ask bounce biases plain realized covariance. Use `kind="preavg"` for asynchronous or noisy observations, and use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for exponentially weighted per-row moments.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov). `rcov` requires `group` (identifying each block) and `group_close`, and refuses `half_life` and `lam` because closing a block resets memory. Per-row output emits only `weight_sum` ([OUTPUTS.md](OUTPUTS.md#rcov)). Each finished block's estimate appears in `bank.closed_groups()`. Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each return vector `x` accumulates lag cross-products within its active block, and closing the block computes the estimator selected by `kind`. In `"kernel"`, `Gamma_h` sums lag-`h` cross-products up to bandwidth `H` using Parzen weights `k`, with noise-to-variance ratio `xi² = omega2 / iv_sparse`. In `"preavg"`, returns are pre-averaged over `k_n` rows using tent weights `g` scaled by `theta` (default `1`), yielding `rcov_n` terms with finite-sample constants `psi1` and `psi2` (limiting to `1` and `1/12`). For a block of `n` returns and expected length `block_rows`:

```
"plain":    sum_j x_j x_jᵀ
"kernel":   K = sum_{h=−H}^{H} k(h/(H+1))·Gamma_h      Gamma_h = sum_j x_j x_{j−h}ᵀ,   Gamma_{−h} = Gamma_hᵀ
            H = ceil(c*·xi^(4/5)·n^(3/5)),  c* = 3.5134, unless bandwidth= fixes it
"preavg":   Ybar_i = sum_{j=1}^{k_n−1} g(j/k_n)·x_{i+j}      g(x) = min(x, 1 − x)
            MRC = n / rcov_n / (psi2·k_n) · sum_i Ybar_i Ybar_iᵀ
            psd=True:   MRC                                  k_n = ceil(theta * block_rows^0.6)
            psd=False:  (MRC − b·sum_j x_j x_jᵀ) / (1 − b)    k_n = floor(theta * sqrt(block_rows)),  b = psi1 / (2 psi2 k_n^2) → 6 / k_n^2
```

**Strictly causal estimation.** Kernel endpoint jittering averages observations already in state at block close, and cross-products enter `Gamma_h` only after both legs are finalized.

#### Example

**Recover true return correlation under heavy observation noise.** Across 20 blocks of two noisy price series (true return correlation `0.60`), plain realized correlation collapses to `0.29` while the realized kernel recovers `0.59`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20 blocks of two latent prices (return correlation 0.6) observed with additive noise.
rng = np.random.default_rng(4)
blocks, rows = 20, 1000
z = rng.standard_normal((2, blocks * rows))
latent = np.cumsum([z[0], 0.6 * z[0] + 0.8 * z[1]], axis=1)  # efficient prices with 0.6 return correlation
observed = latent + rng.normal(0.0, 0.7, latent.shape)        # add tick-level microstructure noise
pl.DataFrame({
    "block": np.repeat(np.arange(blocks), rows),              # block key (for example, trading day)
    "p1": observed[0], "p2": observed[1],
}).write_parquet("blocks.parquet")

# Compute within-block returns and compare plain vs. realized-kernel estimators.
returns = pl.scan_parquet("blocks.parquet").with_columns(pl.col("p1", "p2").diff().over("block"))   # per-block returns
specs = [
    rp.spec.rcov(kind, features=["p1", "p2"], group="block", group_close="monotone", kind=kind, block_rows=rows)
    for kind in ("plain", "kernel")
]
bank = rp.ModelBank(specs)
bank.fit(returns)
# Average realized correlation across all closed blocks.
for kind in ("plain", "kernel"):
    closed = bank.closed_groups(kind)                        # one summary row per closed block
    corr = closed["rcorr"].list.get(1)                         # packed upper triangle [1, r, 1]
    print(f"{kind}: mean correlation {corr.mean():.2f} over {closed.height} blocks (truth 0.60)")
```

```text
plain: mean correlation 0.29 over 19 blocks (truth 0.60)
kernel: mean correlation 0.59 over 19 blocks (truth 0.60)
```

Because `group_close="monotone"` closes a block when the next block key arrives, `19` of the `20` blocks report while block `19` stays open.

#### See also

Guides and related tools:

- Choose `kind` and inspect block summaries in [Estimate a block's covariance from ticks](how-to/estimate-a-blocks-covariance-from-ticks.md).
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): exponentially weighted per-row covariance.
- [Align series that tick at their own times](how-to/align-series-that-tick-at-their-own-times.md): refresh-time alignment via `rp.stream.refresh_time` prior to differencing.
- [`bank.closed_groups()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.closed_groups): extract each closed block's covariance and correlation matrix.

#### Notes

**Reference parity.** `"plain"` matches `n` times `ew_cov(lam=1)`'s uncentered second moment at close bit for bit. The jittered realized kernel matches hfhd's `krvm` on identical jittered prices within `1e-13` of the largest entry across three features. `"preavg"` (`psd=True`) matches hfhd's `mrc(bias_correction=False)` within `1e-13` once conventions align. Prepend a duplicate initial price (matching hfhd's `n + 1` returns to `block_rows = n + 1` and `k_n`) and rescale `(n + 1)/(n − k_n + 3)` to `n/(n − k_n + 2)`. See [`rcov`: three estimators against each block's truth](REGIMES.md#8-rcov-three-estimators-against-each-blocks-truth) for accuracy benchmarks.

### `audit` — what a stream's columns hold

*API:* [`rheon.spec.audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit) — *Rust:* [`audit.rs`](../crates/rheon-core/src/audit.rs) — *Outputs:* [fields](OUTPUTS.md#audit)

Single-pass data-quality profiler that inspects column distributions, anomalies, and clock hygiene without fitting a predictive model.

Use `audit` before modeling—or alongside live models in the same pass—to spot sentinel codes, frozen feeds, extreme tails, duplicate columns, and clock irregularities. Pass the fitted bank to [`bank.check()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check) for automated diagnostics with actionable remedies, or call `bank.describe()` for compact stats on columns already fed to another model.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit). Without `distinct_precision`, per-row output holds only `weight_sum` ([OUTPUTS.md](OUTPUTS.md#audit)) and [`bank.audit()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.audit) returns the full column table (see its docstring for every column). Setting `distinct_precision` (`8` to `16`) enables a HyperLogLog++ sketch per column (SplitMix64 hashing with HLL++ linear-counting thresholds and empirical bias tables), adding `approx_n_unique` beside `n_unique` in `bank.audit()` and per-row out-of-sample `approx_n_unique_<col>` fields in `fit_predict`. Optional `distinct_window_rows` or `distinct_window_size` (`closed="right"` or `"both"`) restricts only the HLL++ sketch to a sliding window via per-register Pareto frontiers of `(rank, stamp)` pairs, while all other audit counts remain whole-stream. Clock windows read raw clock stamps (gaps exceeding `gap_cap` empty a shorter window, and pooled groups share one clock). `max_state_bytes` (`256 KB` default, `64 MiB` max) caps sketch overhead when omitted and total group state when set, validated upfront and dynamically on sliding windows. Each sliding HLL++ column uses `8 · 2^p` bytes plus heap overhead (`1,024` bytes on rows, `3,072` on clocks) and `48` bytes (rows) or `120` (clocks) per undominated value. That frontier averages `0.74` entries per register at `m` distinct values and rises by `0.5` per doubling, reaching the default cap near `1,500` distinct values on one clock column at `p = 12`. Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each incoming value `x` is classified first: nulls, NaNs, `+inf`, `-inf`, and finite magnitudes above `1e100` increment separate counters, and all remaining values are usable. Usable values step central moment sums `M2`, `M3`, and `M4` via Terriberry's recursion (`n` prior usable values) and increment exact value counters (switching to a Misra-Gries summary past `distinct_cap` distinct values). Nothing decays. Zero-weight rows never enter counts, moments, counters, pairs, or clock steps. Because `audit` takes no `weight` column, every row weighs `1`:

```
n' = n + 1      d = x − mean      e = d / n'      t = d·e·n
mean' = mean + e
M4' = M4 + t·e²·(n'² − 3n' + 3) + 6e²·M2 − 4e·M3
M3' = M3 + t·e·(n' − 2) − 3e·M2
M2' = M2 + t
```

#### Example

**Detect a frozen price feed and `-999` sentinel values in one pass.** Here `price` freezes at row `1,200` and `size` injects `-999` every 40th row, while `bank.audit()` measures the counts and `bank.check()` classifies the faults:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a stream with a frozen price after row 1,200 and -999 sentinels in size.
rng = np.random.default_rng(5)
n = 2000
price = 100 + np.cumsum(rng.normal(0.0, 0.1, n))
price[1200:] = price[1199]                                    # feed freezes at row 1,200
size = rng.exponential(1.0, n)
size[::40] = -999.0                                           # sentinel code on 1 in 40 rows
pl.DataFrame({"price": price, "size": size, "flow": rng.standard_normal(n)}).write_parquet("feed.parquet")

# Run audit and print both raw summary metrics and automated check findings.
bank = rp.ModelBank([rp.spec.audit("audit", columns=["price", "size", "flow"])])
bank.fit(pl.scan_parquet("feed.parquet"))
for r in bank.audit().iter_rows(named=True):                  # per-column audit counts
    print(f"{r['column']:>5}: longest run of one value {r['longest_run']}, smallest value {r['min']:g}")
for r in bank.check().iter_rows(named=True):                  # findings ordered by severity
    print(f"{r['severity']}: {r['code']} on {r['column']}")
```

```text
price: longest run of one value 801, smallest value 97.3958
 size: longest run of one value 1, smallest value -999
 flow: longest run of one value 1, smallest value -3.22357
warning: frozen on price
warning: random_walk on price
warning: sentinel on size
info: heavy_tails on size
```

Each finding's `message` explains the impact and links directly to its Polars fix in [DATA-QUALITY.md](DATA-QUALITY.md).

#### See also

Interpretation and data-cleaning guides:

- [`bank.check()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check): interpret audit counts as actionable findings.
- [DATA-QUALITY.md](DATA-QUALITY.md): complete catalog of finding codes, model effects, and Polars remedies.
- [Find a duplicated column](how-to/check-data-quality.md#find-a-duplicated-column) (`pairs=True`) and [read every group as one stream](how-to/check-data-quality.md#read-every-group-as-one-stream) (`bank.audit(pooled=True)`).

#### Notes

**Reference parity.** Means match NumPy within `1e-14` relative (`1e-12` near `0`), standard deviations match `np.std(ddof=1)` within `1e-10`, and biased skewness and excess kurtosis match scipy within `1e-8` relative. `unit_root_t` matches statsmodels' `adfuller` (constant, zero lags), `autocorr` matches NumPy lag-1 correlation, and median/MAD match NumPy exactly while below `distinct_cap` (and within ~`1%` rank error past the cap). Pairwise correlations match `np.corrcoef` on jointly usable rows within `1e-13` relative both per group and pooled.

### `spectral` — how strong is each cycle?

*API:* [`rheon.spec.spectral`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral) — *Rust:* [`spectral.rs`](../crates/rheon-core/src/spectral.rs) — *Outputs:* [fields](OUTPUTS.md#spectral)

Exponentially weighted Fourier and Lomb-Scargle power at specified cycle periods, normalized like scipy's periodogram.

Use `spectral` to monitor known periodicities online—such as daily load cycles, weekly sales rhythms, or vibration harmonics. Every row reports pre-row spectral power at each target period under the spec's `half_life`. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral), and output fields in [OUTPUTS.md](OUTPUTS.md#spectral). `spectral` takes no `features`.

#### The update

For each frequency `f` (inverse period), clock step `Δ`, weight `w`, and target `x`, let `r = e^{2πi f Δ}` rotate the complex transform:

```
X ← λ·r·X + w·x        U ← λ·r·U + w
A ← λ·A + w            B ← λ·B + w·x        Q ← λ²·Q + w²
P = c·|X − m·U|²·spacing / Q      (density; m = B / A, the weighted mean)
```

Here `X` tracks the exponentially weighted Fourier sum at amplitudes `w·λ^age` referenced to the current clock, and `U` subtracts the weighted mean `m`. Factor `c` equals `1` at zero frequency and Nyquist, and `2` elsewhere. Setting `scaling="spectrum"` emits `c·|X − m·U|² / A²`. Trigonometric evaluations use a deterministic pure-Rust math implementation so states stay bit-identical across platforms. Any session change or gap exceeding `gap_cap` clears the transform because phase continuity breaks across the gap.

**Lomb-Scargle for irregular clocks (`method="lomb_scargle"`).** Computes generalized Lomb-Scargle power—the share in `[0, 1]` of weighted target variance explained by `a·cos + b·sin` (plus a constant when `detrend` is enabled)—requiring no uniform spacing and carrying no Nyquist ceiling. Two extra sums (`V ← λ·r²·V + w`, `S ← λ·S + w·x²`) form `CC = (A + Re V)/2`, `SS = (A − Re V)/2`, and `CS = Im V / 2`. Power returns null until observed phases span enough of a cycle to separate cosine from sine, and matches scipy's `lombscargle(normalize=True, weights=a, floating_mean=detrend)` to `1e-9`.

Because `S − B²/A` cancels digits under large nonzero means, each target anchors its sums once raw squared sums exceed `2^26` times variance (leaving series within ~`8,000` spreads of `0` untouched). Series starting at a large offset anchor immediately to their first value. Series drifting later re-anchor at their current mean and on hard-window refreshes. As a result, series centered at `1e5` or `1e8` with unit spread match scipy on mean-subtracted rows to `1e-9`.

**Hard windows (`window_size`).** Computes exact sliding-window power over rows younger than `window_size` (matching scipy's `periodogram` when decay is off). Rows group into blocks closed by `snapshot_every` and `max_rows_between_snapshots` (every row by default), rotated once onto a reference origin that re-anchors every two windows to avoid repeated rotation drift. Over ten million rows (even with clocks starting near `2^40`), power stays within `1e-12` of the direct sum. Whenever an exiting block's weight, squared weight, or Lomb-Scargle squared sum exceeds `2^25` times the remaining window, the total recomputes cleanly so a billion-scale outlier leaves zero residue upon exit. `closed` and `window_budget` behave like `ewridge`.

#### Example

**Isolate a 24-hour cycle in noisy hourly observations:**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a 24-row sine wave buried in unit-variance normal noise.
rng = np.random.default_rng(1)
t = np.arange(24 * 60, dtype=float)
y = np.sin(2 * np.pi * t / 24) + rng.standard_normal(t.size)
pl.DataFrame({"y": y}).write_parquet("hourly.parquet")

spec = rp.spec.spectral("s", targets=["y"], periods=[24.0, 10.0], half_life=float("inf"))
out = pl.scan_parquet("hourly.parquet").rheon.fit_predict([spec]).collect()
last = out["s"][-1]
print(f"24 h: {last['power_p0_y']:.1f}, 10 h: {last['power_p1_y']:.1f}")
```

```text
24 h: 684.0, 10 h: 1.4
```

Power at the true `24`-hour period exceeds the off-cycle `10`-hour period by hundreds of times.

#### See also

Related time-series and moment models:

- [`ar`](#ar--an-autoregression-on-the-targets-own-past): predict a series from its own autoregressive lags.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): running variance without decomposing into cycle periods.

#### Notes

**Reference parity.** On evenly spaced clocks (spacing `0.5`), pre-row power matches scipy's `periodogram(x − m, fs=2, window=a, detrend=False)` (with decay amplitudes `a`) to `1e-9` across arbitrary frequencies, Nyquist, both scalings, and with or without decay. On weighted irregular clocks, it matches the direct NumPy definition to `1e-9`.

### `garch` — how large will the next return be?

*API:* [`rheon.spec.garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch) — *Rust:* [`garch.rs`](../crates/rheon-core/src/garch.rs) — *Outputs:* [fields](OUTPUTS.md#garch)

Online conditional variance estimation across the GARCH family, fitting process parameters one row at a time.

Use `garch` on returns or zero-mean residuals whose magnitude clusters in time, whenever you need a strictly out-of-sample variance estimate before each row arrives (for risk limits, position sizing, or standardized residuals downstream). Each target is modeled independently with its own parameters. Warm-up rows report null until an adaptive start (doubling from `64` rows by default) identifies the volatility process. Afterward, every row reports its conditional variance, its standardized residual, and—at each horizon in `forecast_rows`—both the single-step variance ahead and the cumulative return variance over that span.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch), and output fields in [OUTPUTS.md](OUTPUTS.md#garch). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `half_life` and `lam`, which `garch` refuses because the recursion steps per observation and weights every learned row equally in the likelihood. Optional `features` enter the variance equation as exogenous GARCH-X inputs (described below). Row weights scale likelihood contributions. Rows with weight `0` or a null target emit pre-row fields without advancing lags or learning.

#### The processes

Let `s_t` denote the conditional variance of return `e_t` given prior rows, with standardized residual `z_t = e_t / √s_t`:

```
garch    s_t = ω + α e²_{t−1} + β s_{t−1}
gjr      s_t = ω + α e²_{t−1} + γ 1[e_{t−1} < 0] e²_{t−1} + β s_{t−1}
egarch   ln s_t = ω + α (|z_{t−1}| − √(2/π)) + γ z_{t−1} + β ln s_{t−1}
figarch  s_t = ω/(1 − β) + Σ_{j=1..M} λ_j e²_{t−j}
         λ_1 = φ − β + d,  λ_j = β λ_{j−1} + δ_j − φ δ_{j−1},  δ_j = d Π_{i=2..j} (i − 1 − d)/i
```

`vol` selects the volatility recursion, defaulting to GARCH(1,1). GJR adds asymmetric leverage so negative returns lift variance more than positive returns of equal size. EGARCH models log-variance directly, keeping variance positive without sign constraints. FIGARCH replaces exponential decay with power-law memory over squared returns truncated at `truncation` lags (default `1,000`). `dist` selects the innovation law: normal, Student's t (learning degrees of freedom `ν`, supported on `garch` and `gjr`), or Hansen's skewed t (learning both `ν` and skew `λ`, supported on `garch`). Pre-sample lags initialize to the `0.94^i`-weighted backcast of the first `75` squared returns.

**Exogenous inputs (GARCH-X).** Optional `features` enter the variance equation as inputs `x_t`, each with its own learned coefficient `π` (up to `8` inputs, unsupported with FIGARCH or variance targeting):

```
garch-X   s_t = ω + π'x_t + α e²_{t−1} + β s_{t−1}                       π ≥ 0, x_t ≥ 0
gjr-X     s_t = ω + π'x_t + α e²_{t−1} + γ 1[e_{t−1} < 0] e²_{t−1} + β s_{t−1}
egarch-X  ln s_t = ω + π'x_t + α (|z_{t−1}| − √(2/π)) + γ z_{t−1} + β ln s_{t−1}
```

Like every model in `rheon`, `garch` reads `x_t` on the same row as the target because features are assumed known beforehand (matching `rugarch`'s `external.regressors`). Lag any prior-period measure such as realized variance before passing it. Under GARCH and GJR, both `π ≥ 0` and `x_t ≥ 0` keep variance positive. Any row with a negative input withholds output (`withheld_reason = "feature_negative"`) and skips learning, matching a null feature. Under EGARCH, both `x_t` and `π` may take any sign. Parameter sensitivities follow the filter recursion driven by each input: `∂s_t/∂π = x_t + β ∂s_{t−1}/∂π`, with EGARCH substituting `β − (α |z| + γ z)/2` for `β`.

#### The update

Each learned row of weight `w_t` steps parameters along the score of its log-likelihood `l_t = log f(z_t) − ½ ln s_t`. The score is `g_t = ½ w ∂ln s_t/∂θ`, where `w = z² − 1` under normal innovations and a bounded influence function under a t, with `∂ln s_t/∂θ` propagated recursively:

```
a_t = w_t / W_t          W_t the weight learned, the start's included
H  ← H + a_t (I_t − H)   I_t = ½ ∂ln s ∂ln sᵀ, or the score's outer product under a t
θ  ← Proj_H(θ + a_t H⁻¹ g_t)
```

`Proj_H` projects onto the admissible parameter set (persistence capped at `1 − 10⁻⁴`) in the metric of `H`. Unlike Euclidean projection—which can move downhill along flat ridges near `α + β ≈ 1`—projection in `H`'s metric preserves ascent. Student's t steps `ln(ν − 2)` so `ν` never crosses `2`.

**EGARCH stability guard.** EGARCH constrains parameters to `0 ≤ α ≤ 1`, `|γ| ≤ 1`, and `0 ≤ β < 1`. Variance stays between `10⁻⁶` and `10⁶` times the `0.94`-weighted (or running) mean square, growing only logarithmically beyond the upper guard so zero-return runs never pin the floor. To keep filter perturbations contracting, the running mean of `ln |β − (α |z| + γ z)/2|` (empirical Lyapunov exponent) stays strictly below `0`, backtracking any violating step. This condition permits news curves with `|γ| > α` where positive shocks lower variance, matching Nelson's model and `arch` wherever `arch`'s fit sits inside the box and contracts. This guard does not prove estimator consistency. Wintenberger's stricter stable-likelihood guard does, but excludes persistent contracting processes with `β` near `1`.

**Warm-up start and convergence.** The initial `warm_rows` rows (or `warm_span` clock span) are fitted by projected Newton from a small grid and replayed to initialize `H`. Without explicit warm-up settings, the first try uses `max(64, next_power_of_two(8 n_free))` rows (`64` without inputs) and doubles on retry, emitting null with `below_warm_rows`. Newton runs to machine precision and accepts a fit once its projected Newton gain inside the bounds is at most `10⁻⁶` nats. That gain is `½ gᵀ M⁻¹ g` in the interior, or the `M`-metric projected step on an active boundary such as `α = 0` in GJR or `α + β` at `1 − 10⁻⁴`. Fits short of that optimum never hand off to online stepping and withhold with `not_converged`.

**Identification gate.** When returns have constant variance, `β` becomes unidentifiable whenever `α = 0` and any fit along that flat ridge is pure noise. A start therefore opens only after passing three checks:

1. **Likelihood-ratio test against constant variance:** `2 (l_fit − l_const)` at Kish's effective count must exceed χ² for the constant-variance restrictions. Those count `2` for `garch` (`α = β = 0`), `3` for `gjr`, `egarch`, and `figarch` (`d = 0`, `φ = β` collapsing to `ω/(1 − β)`), plus `1` per input (`π = 0`). The `0.001` alpha budget is spent as `0.001 / (j (j + 1))` on try `j`, summing to `0.001` across all tries. First-try cuts are `15.2` (2 restrictions), `17.7` (3), and `20.0` (4), rising for 2 restrictions to `17.4` on try `2` and `23.2` on try `10`. Constant-variance Student's t fits obey the same convergence tolerance.
2. **Parameter localization:** Expected-information standard errors at Kish's count must bound each dimensionless parameter (`α`, `β`, `γ`, `γ/2`, `d`, `2/ν`, `λ/2`) within `1 / (2 Φ⁻¹(0.9995)) ≈ 0.152` of its domain width. That keeps a two-sided `99.9%` interval inside the domain. Without inputs, explicit `warm_rows`/`warm_span` starts bound relative errors on `SE(ω)/ω` at `1 / Φ⁻¹(0.90) ≈ 0.78`, shock feedback at `1 / Φ⁻¹(0.99) ≈ 0.43`, and `1 − P` at `2`. Default starts halve those bounds, take a third for t shape, and hold `1 − P` (plus `egarch`'s `α` and `1 − β`) to `1 / Φ⁻¹(0.975) ≈ 0.51`. Looser default bounds left online estimates `2×`–`7×` farther from `arch` at `10,000` and `100,000` rows. Active bounds—persistence at `1 − 10⁻⁴` (seen on BTCUSDT 1-minute closes), `ω` at its floor, or an uninformative input at `π = 0`—are not tested against zero. Very persistent interior processes (`0.999`) may exceed the default `16,372`-row buffer cap under default bounds and start sooner with an explicit `warm_rows`.
3. **Input conditioning (GARCH-X):** With exogenous inputs, collinear or constant features are rejected whenever any Cholesky pivot of the diagonally scaled variance-equation information matrix falls to or below `10⁻¹⁰` of the largest diagonal entry.

Rows failing identification (or all-zero starts) withhold with `not_identified`. Failed tries retain their buffer and retry once the buffer doubles, up to each target's share of `max_state_bytes` (`16,372` rows for one target at `256 KB`, `8,181` each for two). Once full, the buffer slides the latest rows indefinitely without resetting.

**Variance targeting.** Setting `variance_targeting=True` (`vol="garch"`, normal innovations) fixes `ω = v̄ (1 − α − β)` from the running mean square and learns only `α` and `β` using a Huber-clipped score. It requires finite fourth moments and is not more accurate. At persistence `0.98` over `8,000` rows, pre-row predictions lost a mean `3.4` nats to truth versus `2.8` nats with unconstrained `ω`, because `ω` rides on one stream-wide mean.

**State size.** Steady state takes `8 (2k + q + m + n(n + 1)/2 + 9)` bytes per target (`k` variance parameters, `q` inputs `π`, `m` shape parameters, `n` stepped coordinates), plus `512` bytes (`64` residual bins) on EGARCH. That totals `168` bytes for `garch`, `216` for `gjr`, `728` for `egarch`, `208` for `garch` with t, `288` for `garch` with two inputs, and `216 + 8 M` for `figarch` (`8,216` at `1,000` lags). Before handoff, the start buffer uses `16` bytes per row (`+8` per input) up to the target's share of `max_state_bytes`. For `figarch`, the buffer and lag ring never coexist, taking `216 + max(16 rows, 8 M)` bytes (up to `500` warm-up rows at `1,000` lags add zero overhead).

#### Forecasts at horizons

`forecast_rows` requests multi-step variance projections at integer horizons `h` (counting from the current row, so `h = 1` equals `var_<t>`). Each horizon emits the single-step variance `h − 1` rows ahead (`var_h<h>_<t>`) and the cumulative `h`-row return variance (`var_sum_h<h>_<t>`), matching the variance span of an `h`-period option. Passing a dict names horizons directly (e.g., `forecast_rows={"week": 5, "month": 21}` writes `var_month_<t>`). All projections run strictly from pre-row state before learning the current row.

Multi-step recursions replace future squared returns with their projected variances (and half of that for GJR's asymmetric term), matching `arch`'s analytic formula:

```
garch, gjr  f_1 = s_t,  f_h = ω + α f_{h−1} + γ f_{h−1}/2 + β f_{h−1}
egarch      f_h = exp(L_h) Π_{j=1..h−1} M(β^{j−1}),  L_1 = ln s_t,  L_h = ω + β L_{h−1}
            M(c) = E exp(c (α (|z| − √(2/π)) + γ z))
figarch     f_h = ω/(1 − β) + Σ_{j=1..M} λ_j e²_{t+h−1−j},  a forecast for each row at or after t
sum         F_h = f_1 + … + f_h
```

Under GARCH-X, horizon `1` uses `x_t`, and later steps hold inputs at their weighted mean `x̄`. Replacing `ω` with `ω̄ = ω + π'x̄` makes projections revert to the input-adjusted long-run variance.

GARCH and GJR revert geometrically to `ω/(1 − P)` (`P = α + γ/2 + β`). EGARCH uses Nelson's exact closed form under normal innovations, multiplying the exponentiated log-variance by the news MGF `M(c) = e^{−cα√(2/π)} [e^{(cα+cγ)²/2} Φ(cα + cγ) + e^{(cα−cγ)²/2} Φ(cα − cγ)]`. (`arch` estimates this by simulation and agrees within sampling error.) Multi-step projections are not clamped to the single-step filter bounds.

A single compensated pass up to the largest requested horizon populates all horizons with zero extra state. Per-step work is `4` multiply-adds for `garch` and `gjr`, `truncation + 2` for `figarch`, and `164` for `egarch` (five `exp`/`erfc` evaluations counted at `32` each). Any spec exceeding `max_forecast_work` (`2^20` per target per row by default) is refused upfront, capping horizons at `262,144` rows for `garch`, `6,393` for `egarch`, and `1,046` for `figarch` at `1,000` lags.

#### Rows and the clock

**Per-observation recursion.** Lags always refer to the previous learned row regardless of elapsed clock time, so gaps, `gap_cap`, and session boundaries never interrupt the filter. Volatility parameters have no continuous-time duration form: `β` scales the prior observation's variance rather than an elapsed hour. Only warm-up accepts a clock span via `warm_span` (clock units or a duration such as `"1d"` on temporal clocks), warning past half of `max_state_bytes` and refusing at the cap. Multi-step horizons count learned rows rather than clock time. Zero-weight rows do not advance lags and read the same projections as the next learned row.

#### Example

**Recover true GARCH(1,1) parameters online.** Simulate `20,000` returns with `(ω, α, β) = (0.05, 0.08, 0.9)` and inspect the learned coefficients:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 returns from GARCH(1,1) with omega=0.05, alpha=0.08, beta=0.90.
rng = np.random.default_rng(7)
e, s, r = 0.0, 2.5, []
for z in rng.standard_normal(20_000):
    s = 0.05 + 0.08 * e * e + 0.9 * s
    e = np.sqrt(s) * z
    r.append(e)
pl.DataFrame({"r": r}).write_parquet("returns.parquet")

# Fit online: adaptive likelihood start once identified, then one score step per row.
model = rp.spec.garch("g", targets=["r"])
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("returns.parquet"))

# Inspect fitted parameters against ground truth.
coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
print(f"alpha: true 0.08, found {coef['alpha']:.2f}")
print(f"beta: true 0.90, found {coef['beta']:.2f}")
```

```text
alpha: true 0.08, found 0.07
beta: true 0.90, found 0.91
```

#### See also

Related volatility and clustering models:

- [`ew_cov`](#ew_cov--exponentially-weighted-moments): fixed-decay running variance without parameter estimation.
- [`hawkes`](#hawkes--how-much-does-each-event-excite-the-next): self-exciting clustering of event arrival times rather than return magnitudes.

#### Notes

**First-order parity with `arch`.** As a recursive prediction-error estimator with gain `1/W` from an MLE start, `garch` agrees with `arch`'s full-sample fit to first order. Across `50` simulated `10,000`-row streams per supported form, all parameters fell within `2` of `arch`'s standard errors. Cumulative log-likelihood loss versus `arch`'s path had median `0.9` times its theoretical expectation `(k/2)(ln(n/n₀) + 1)` (worst `2.6×`). By `100,000` rows, median parameter gap shrank to `0.04`–`0.14` standard errors.

**Omitted variants.** GARCH(2,2) (where `arch` splits its two `β` terms ambiguously) and skewed-t GJR (whose persistence reads `E[z² 1(z < 0)]` rather than half of `E[z²]`) are omitted. Student's t on EGARCH or FIGARCH (plus infinite multi-step variance `E e^{c|z|}` under t-EGARCH), APARCH, GED innovations, and conditional mean models remain omitted until validated online against `arch`.

### `dist_fit` — what values will the target take?

*API:* [`rheon.spec.dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit) — *Rust:* [`dist_fit.rs`](../crates/rheon-core/src/dist_fit.rs) — *Outputs:* [fields](OUTPUTS.md#dist_fit)

Exponentially weighted maximum-likelihood distribution fitting per target, reporting out-of-sample quantiles, expected shortfall, probability integral transforms, and log scores.

Use `dist_fit` to track the full distribution of each target rather than just its mean—for risk bands, value at risk (VaR), expected shortfall (ES), and per-row surprise scoring. Supported families are normal, Student's t, Hansen's skewed t, generalized error distribution (GED), Johnson's SU, and normal inverse Gaussian (NIG). Each target is fitted independently, emitting pre-row `loc`, `scale`, requested `quantiles`, lower-tail expected shortfalls (`es_levels`), `pit`, and `log_score` before learning the row.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit), and output fields in [OUTPUTS.md](OUTPUTS.md#dist_fit). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features`, which `dist_fit` refuses. Row weights scale likelihood terms. Zero-weight rows emit pre-row fields without advancing clocks or learning. Null targets skip learning while decaying that target's weight, so `min_weight` enforces each target's present-row weight floor.

#### The fit

For each target with row weight `w` and decay `λ = 0.5^(Δ / half_life)` over elapsed clock `Δ`, the normal family tracks weighted moments via Welford's centered mean recursion:

```
W' = λ W + w,   a = λ W / W',   b = w / W'
d  = y − m
m' = m + b d
c' = a c + a b d²
```

This yields the exact weighted normal MLE `loc = m` and `scale = √c` without degrees-of-freedom adjustment, matching `scipy.stats.norm.fit`. Fixing `floc` centers moments on `y − floc` and sets `scale = √(c + m²)`. From `loc`, `scale`, standard normal CDF `Φ`, and density `φ`:

```
q_p       = loc + scale Φ⁻¹(p)
es_α      = E[y | y ≤ q_α] = loc − scale φ(Φ⁻¹(α)) / α
z         = (y − loc) / scale
pit       = Φ(z)
log_score = −ln scale − ½ ln 2π − ½ z²
```

A target withholds all outputs when it has zero weight (`no_weight`), falls below `min_weight` (`min_weight`), or has constant observations giving zero scale (`degenerate_variance`), reporting the cause in `withheld_reason_<t>`.

Individual outputs can exceed floating-point range even when a fit is valid. Examples include normal `log_score` where `½ z²` overflows `f64`, Student's t expected shortfall at `df = 1` (`−∞` tail mean), or extreme quantile levels near `0` or `1`. Such fields emit null with `withheld_reason_<t>` set to `infinite`, while the remaining fields still report. Heavy-tailed families (t, skewed t, Johnson's SU, NIG) decay polynomially or exponentially in `|z|` and keep finite log scores at any magnitude.

Normal-family state takes `32` bytes per target (weight, compensated mean, and second moment) alongside shared weight and clock, independent of stream length or requested levels.

#### Student's t

`family="t"` fits Student's t in `scipy.stats.t` parameterization (`loc`, `scale`, and `df_<t>` after `scale_<t>`), where standard deviation is `scale √(df/(df − 2))` for `df > 2`. The tail parameter steps on `η = 1/df` between `0` (normal) and `1` (Cauchy). With `z = (y − loc)/scale` and `u = η z²`:

```
log f(y) = −ln B(df/2, ½) − ½ ln df − ln scale − ((1 + η)/(2η)) ln(1 + u)
```

Because Student's t has no exact one-pass running moments, the model buffers initial rows (`16` bytes/row) and runs weighted Fisher scoring from the weighted median, MAD, and `η = 0`. The start opens once `ln scale` reaches standard error `≤ 1/4` and the `95%` ellipsoid `χ²_p(0.95) Σω²/W²` lies inside the quadratic trust radius `0.2`. That takes `30`–`40` equal-weight rows (more under heavy tails, fast decay, or uneven weights). Starting from sample moments fails under heavy tails or single outliers. After handoff, the buffer is freed and each row of weight `w` maximizes the exact row log-density regularized by the prior expected information `I` over `θ = (loc, ln scale, η)`:

```
θ' = argmax  w log f(y; θ) − ½ W (θ − θ_prev)ᵀ I(θ_prev) (θ − θ_prev)
```

Solving this proximal step by Newton keeps outliers bounded, whereas a raw score step grows as `z⁴` in `η`. Against scipy's weighted MLE, the online fit stays within `0.2%` in `loc` and `scale` and `0.01` in `η`.

Quantiles, shortfall, `pit`, and `log_score` evaluate the regularized incomplete beta function. Two extra gates withhold unreliable fits:

- **`not_converged`**: withholds all fields while recent rows learned since the last large parameter shift hold under half the total weight or carry a non-zero mean score beyond sampling noise. Under stationary decay, recovery takes one half-life. After a regime change, older rows pull against the new law until they decay out. On `t(4)` returns (`half_life=1,000`), `1.5×`, `2×`, and `4×` scale jumps cleared in `1.6`, `3.5`, and `4.8` half-lives (`3.0`–`3.5` at `half_life=250`), with scipy's decayed MLE within `4%` of the bound.
- **`shape_unidentified`**: withholds tail-dependent fields while a boundary Wald test (`½χ²₀ + ½χ²₁` at `η = 0`) cannot distinguish the tail from normal, still reporting normal-MLE `loc` and `scale`. On genuinely normal `3,000`-row streams, `18` of `20` ended in `shape_unidentified`, signaling that `family="normal"` fits better.

State adds `136` bytes per target beyond the normal state (plus the temporary start buffer).

#### Hansen's skewed t

`family="skewt"` fits Hansen's (1994) skewed t in `arch`'s `SkewStudent` parameterization: `loc` is the mean, `scale` the standard deviation, `df > 2` (`df_<t>`) the tail weight, and `lambda` (`lambda_<t>`, between `−0.99` and `0.99`) the skew. Setting `λ = 0` recovers the symmetric t, while positive `λ` lengthens the right tail. With `z = (y − loc)/scale`:

```
c = Γ((df + 1)/2) / (√(π (df − 2)) Γ(df/2))
a = 4 λ c (df − 2)/(df − 1),    b = √(1 + 3λ² − a²)
x = b z + a,    q = 1 − λ where x < 0, else 1 + λ
log f(y) = ln b + ln c − ln scale − ((df + 1)/2) ln(1 + (x/q)²/(df − 2))
```

Here `x` is a unit-variance split t (left half scaled by `1 − λ`, right half by `1 + λ`), standardized by its mean `a` and standard deviation `b`. Online steps use the same proximal step with closed-form expected information over `θ = (loc, ln s, η, λ)`, where `η = 1/df` runs from `0` to `1/2.05`. Stepping inner scale `s = scale √(1 − 2η)` avoids the near-collinear ridge between `ln scale` and `η` near `df = 2`.

Buffered warm-up starts from normal (`η = λ = 0`) and opens once `ln scale` and `λ` reach standard error `≤ 1/4` inside the trust radius (`40`–`50` equal-weight rows). Moment starts from `λ₀ = 0` drifted near the skew boundary for multiple half-lives. At boundary optima (`|λ| = 0.99`), local information inflates by `1/(1 − |λ|)` and understates error ~`7×`. That previously let `30`-row `t(5)` (`λ = 0.3`) starts lock onto the boundary and stay `not_converged` past `6,000` rows. Boundary starts therefore validate precision via the one-sided `95%` profile-likelihood interval (`χ²₁(0.95)/2` drop), requiring it to sit within `1.96 · 1/4` of the edge and inside the trust radius.

Quantiles, shortfall, `pit`, and `log_score` map onto each half of `x`, and `not_converged` behaves like Student's t. `shape_unidentified` withholds shape fields whenever a joint Wald test of `(η, λ) = (0, 0)` falls below `5.1384`. Because `η = 0` sits on the boundary while `λ = 0` is interior, the null law is `½χ²₁ + ½χ²₂` whose `95%` quantile is `5.1384`. A detected skew with normal tail reports `df = inf`. Against `arch`'s density maximized by scipy, fits stay within `0.5%` of `scale` in `loc`, `2%` in `scale`, `0.011` in `η`, and `0.005` in `λ`. State adds `192` bytes per target plus the start buffer.

#### The generalized error distribution

`family="ged"` fits the generalized error distribution in `scipy.stats.gennorm` form: `loc`, density `scale`, and `nu_<t>` for shape `ν ∈ [0.55, 200]`. Here `ν = 2` is normal, `ν = 1` is Laplace, and standard deviation is `scale √(Γ(3/ν)/Γ(1/ν))`. With `z = (y − loc)/scale`:

```
log f(y) = ln ν − ln 2 − ln scale − ln Γ(1/ν) − |z|^ν
```

Because `|z|^ν` follows a Gamma(`1/ν`) law, scores and expected information have closed forms. Online estimation runs Fisher scoring over `θ = (loc, ln scale, ν)` from a buffered start initialized at `ν = 2`. At `ν ≤ 1`, the cusp at `z = 0` yields a subgradient interval, so updates stopping on the cusp contribute their active first-order subgradient to the convergence check. A Wald test of `ν = 2` (`χ²₁`, threshold `3.8415`) gates shape reporting via `shape_unidentified`. State adds `136` bytes per target.

#### Johnson's SU and the normal inverse Gaussian

`family="johnsonsu"` (`scipy.stats.johnsonsu`) and `family="nig"` (`norminvgauss`) share scipy's `loc` and `scale` conventions, adding skew `γ` and tail `δ` (`gamma_<t>`, `delta_<t>`) for Johnson's SU or tail `a` and skew `b` (`a_<t>`, `b_<t>`) for NIG. Both approach the normal only in the limit (`δ → ∞`, `a → ∞`) rather than at an interior point. Because normal streams have no interior maximum, both families first run a one-sided Jarque-Bera score test (`½χ²₁ + ½χ²₂`, threshold `5.1384`) on weighted moments. Until it rejects, output reports `shape_unidentified` with normal `loc` and `scale`, and buffered starts wait for rejection.

Both step in orthogonalized coordinates `(mean, ln sd, skew, ln tail)` rather than scipy's coupled `(loc, scale, skew, tail)` coordinates, preventing ordinary rows near normality from throwing the fit along a ridge. Neither has closed-form expected information (computed via quadrature), and NIG additionally evaluates quantiles and shortfalls by Gauss-Legendre integration. State adds `288` bytes per target plus the start buffer (capped at the target's share of `max_state_bytes` on normal streams that never reject).

#### Example

**Recover distribution parameters and a 5% quantile online.** Fit a normal model to `20,000` draws from `N(5, 2²)` and inspect the final pre-row output:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 draws from N(5, 2^2).
rng = np.random.default_rng(7)
y = 5.0 + 2.0 * rng.standard_normal(20_000)
pl.DataFrame({"y": y}).write_parquet("levels.parquet")

# Fit an exponentially weighted normal distribution with a 5,000-row half-life.
fit = rp.spec.dist_fit("d", targets=["y"], quantiles=[0.05], half_life=5_000.0)
out = rp.ModelBank([fit]).fit_predict(pl.read_parquet("levels.parquet")).unnest("d")

# Inspect the final row's pre-row loc, scale, and 5% quantile.
last = out.row(-1, named=True)
print(f"loc {last['loc_y']:.2f}, scale {last['scale_y']:.2f}, q0.05 {last['q0.05_y']:.2f}")
```

```text
loc 4.99, scale 1.98, q0.05 1.74
```

#### See also

Related moment and volatility models:

- [`ew_cov`](#ew_cov--exponentially-weighted-moments): joint weighted moments and covariances across multiple columns.
- [`garch`](#garch--how-large-will-the-next-return-be): conditional variance driven by volatility clustering rather than a fixed decay.

#### Notes

**Exact parity with weighted two-pass fits.** Normal `loc` and `scale` match statsmodels' `DescrStatsW` with `ddof=0` under irregular clocks, unequal weights, and levels from `0` to `−1,000` within `10⁻¹⁵` relative error.

**Tail misspecification check.** Under `family="normal"`, expected shortfall moves solely with `loc` and `scale`. Heavy-tailed series produce shortfalls beyond the normal formula, which appears diagnostically as excess `pit` values clustered near `0` and `1`.

#### The generalized error distribution

Density details for `family="ged"` (`scipy.stats.gennorm`), with `z = (y − loc)/scale`, mean `loc`, scipy `scale` `s`, and shape `nu_<t>` (`ν = 2` normal, `ν = 1` Laplace). Standard deviation equals `scale · √(Γ(3/ν)/Γ(1/ν))`:

```
f(y) = ν / (2 scale Γ(1/ν)) · exp(−|z|^ν)
```

Fisher scoring updates shape row by row, reporting only once rows learned since the last anchor carry at least half the total weight. After a regime shift under decay, output stays `not_converged` until older rows decay past that pull, mirroring Student's t. When `ν` cannot be distinguished from `2`, `loc` and `scale` report while `nu_<t>` withholds as `shape_unidentified`.

#### Johnson's SU

Density and solver details for `family="johnsonsu"` (`scipy.stats.johnsonsu`), transforming a standard normal `u` through `sinh` with `z = (y − loc)/scale`:

```
u = γ + δ asinh(z) ~ N(0, 1),    f(y) = δ / (scale √(2π) √(1 + z²)) · exp(−u²/2)
```

`loc` and `scale` match scipy, `gamma_<t>` is skew `γ` (`0` symmetric, `> 0` longer left tail), and `delta_<t>` is tail parameter `δ ∈ [0.25, 100]` (approaching normal as `δ → ∞`). Skew and tail decouple cleanly, with closed-form quantiles `q_p = loc + scale sinh((Φ⁻¹(p) − γ)/δ)` and shortfalls.

Online Fisher scoring uses quadrature for expected information over `u`, initializing from `δ = 2`, `γ = 0`, and normal moments once `scale` reaches standard error `≤ 1/4`. Reporting requires half the weight since the last large move with gradient within sampling noise. Shape identification uses the one-sided Jarque-Bera test `n (S²/6 + max(K, 0)²/24)` (Jarque and Bera 1980) over weighted skewness `S`, excess kurtosis `K`, and Kish size `n`, requiring it to exceed `5.1384`. On normal data, the flat ridge toward `δ → ∞` causes slow drift marked `not_converged`, indicating `family="normal"` should be used.

#### The normal inverse Gaussian

Density and numerical integration details for `family="nig"` (`scipy.stats.norminvgauss`), a normal mean-variance mixture with inverse Gaussian mixing whose exponential tails sit between normal and Student's t. With `x = (y − loc)/scale`, `q = √(1 + x²)`, and `ζ = √(a² − b²)`:

```
f(y) = a K₁(a q) / (π scale q) · exp(ζ + b x)
```

`loc` and `scale` follow scipy, `a_<t>` governs tail weight (approaching normal as `a → ∞`), and `b_<t>` governs skew (`|b| < a`). Because CDF, quantiles, and shortfalls lack closed forms, `dist_fit` integrates the density via Gauss-Legendre quadrature in `asinh x` (where the integrand decays doubly exponentially) and solves quantiles by Newton's method on log-tail probability. When median-anchored integration would lose accuracy near `10⁻⁹` tails (`10⁻¹⁶` rounding), it switches to direct log-tail integration in a log-linearized variable, preserving accuracy down to `10⁻³⁰⁰` within `10⁻¹⁵` of 30-digit reference values. Any level failing solver tolerance emits null with `withheld_reason_<t>` set to `level_not_converged`. Online stepping and gating mirror Johnson's SU, reparameterized in the mean, log standard deviation, `asinh(b/ζ)`, and `ln ζ` to eliminate ridge drift between skew and location near normality.

### `dcc` — how do the correlations move from row to row?

*API:* [`rheon.spec.dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) — *Rust:* [`dcc.rs`](../crates/rheon-core/src/dcc.rs) — *Outputs:* [fields](OUTPUTS.md#dcc)

Dynamic conditional correlation (Engle 2002) and asymmetric DCC (Cappiello, Engle, and Sheppard 2006), tracking the full correlation matrix of `k` return series with two or three scalar parameters (fixed or learned row by row).

Use `dcc` on return series whose correlations evolve—or spike during joint sell-offs—for strictly out-of-sample pairwise correlation estimates (portfolio risk, hedge ratios, pair spreads). Each series is standardized by its own GARCH(1,1) margin, matching `garch`. Some series (such as a pegged rate or monthly series) lack conditional variance. If a margin buffer fills its cap without identifying a process, it falls back to a constant-variance margin standardized by the prior returns' root mean square. Its own variance reports null, while pairwise correlations still emit. If that margin later identifies a GARCH process, the correlation stage resets from that row so no fit mixes two standardization regimes. If a margin's retry fails to converge, the correlation pauses learning until the next retry. By default, margin warm-up doubles from `64` rows (reporting no variance), followed by correlation warm-up doubling from `max(64, next_power_of_two(2 k))` rows (reporting no correlation). Afterward, every row emits per-series variances, pairwise correlations, and the joint Gaussian log-density.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc), and output fields in [OUTPUTS.md](OUTPUTS.md#dcc). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features` (refused). Either `half_life` or `lam` is required (`"inf"` for no decay). Row weights scale likelihood contributions. Rows with weight `0` or any null target emit pre-row fields without learning.

#### The recursion

Let `z_t` be the row's standardized residuals (each return divided by the square root of its pre-row margin variance) and `n_t` their negative parts:

```
Q_{t+1} = (1 − α − β) Q̄ − γ N̄ + α z_t z_tᵀ + γ n_t n_tᵀ + β Q_t
R_t     = diag(Q_t)^{−1/2} Q_t diag(Q_t)^{−1/2}
Q̄ ← Q̄ + (w/W)(z zᵀ − Q̄),   N̄ ← N̄ + (w/W)(n nᵀ − N̄),   W ← λ W + w
```

`R_t` is the correlation matrix reported for row `t`, reverting toward the stream's weighted sample targets `Q̄` and `N̄`. Standard DCC(1,1) fixes `γ = 0`, while `asymmetric=True` enables `γ` to respond to joint negative shocks. With `margins="none"`, targets are treated as already standardized.

**Admissible parameter set.** Parameters stay within `α, β, γ ≥ 0` and `α + β + δ γ ≤ 1 − 10⁻⁴`, where `δ` is the largest eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}`. This keeps the intercept `(1 − α − β) Q̄ − γ N̄` positive semi-definite, guaranteeing positive definite `Q_t` and valid correlation matrices `R_t`. Under finite fourth moments, it guarantees covariance stationarity because mean and variance recursions carry `β I` and `β² I` (a Student's t margin at `≤ 4` degrees of freedom triggers a one-time warning). Because `Q̄`, `N̄`, and `δ` evolve on every row, parameters pushed outside the set project back before computing the next `Q_t`. Fixed user-supplied parameters project fresh on each row so they recover automatically once targets move back.

#### The update

Each learned row of weight `w` steps parameters along the score of the second-stage quasi-log-likelihood `l_t = −½ (ln |R_t| + z_tᵀ R_t⁻¹ z_t)`, propagating `∂Q` recursively to obtain `∂R`:

```
r = w / W
H ← H + r (I_t − H)          I_t = ½ tr(R⁻¹ ∂R_i R⁻¹ ∂R_j)
θ ← Proj_H(θ + r H⁻¹ g_t)    g_t = ½ (uᵀ ∂R_i u − tr(R⁻¹ ∂R_i)),  u = R⁻¹ z
```

`Proj_H` projects onto the admissible set in `H`'s metric, mirroring `garch`. Without decay, `r = 1/(n + N)` after an `N`-row start. Under a finite half-life, `r` floors at `1 − λ` so targets and information forget at the same rate.

**Warm-up start.** After margins open, the first `warm_rows` rows (or `warm_span` clock span) buffer to compute weighted targets `Q̄` and `N̄`. Projected Fisher scoring fits `θ` from a small grid with `Q_1 = Q̄` to machine precision, then replays the buffer to initialize `H`.

**Identification gate.** A start opens only when its buffered sample identifies the correlation recursion:

1. **Well-conditioned target `Q̄`:** `Q̄` must be positive definite with condition number at most `1 / (k ε)`, rejecting constant or collinear series. When `alpha` and `beta` are fixed by the caller, this alone suffices to start.
2. **Sufficient evidence and LRT against constant correlation:** Learned starts require Kish count strictly above `k`, positive definite `H`, and a likelihood-ratio test against constant correlation. The null sets `α = β = 0` (plus `γ = 0` for ADCC). The test spends alpha `0.001 / (j (j + 1))` on try `j`, giving first-try χ² cuts of `15.2` (DCC, two restrictions) and `17.7` (ADCC, three).
3. **Convergence and localization:** The start must reach a projected Newton gain `≤ 10⁻⁶` nats (including boundary optima) and localize its parameters. Explicit `warm_rows`/`warm_span` starts check expected Fisher standard errors at Kish's count: `alpha`, `beta`, and ADCC `δ γ` each at most `1 / (2 √χ²₁(0.999)) ≈ 0.152`. They also require positive shock feedback `α + δ γ` and `SE(ln(1 − P)) ≤ 2`. Default starts (neither given) use conservative Bollerslev-Wooldridge sandwich errors `max(H⁻¹, H⁻¹ J H⁻¹)` (with score outer product `J`) so heavy-tailed streams wait as needed. Their cuts tighten to `max_se ≤ 1 / (4 √χ²₁(0.999)) ≈ 0.076`, `SE(ln(α + δ γ)) ≤ 1 / Φ⁻¹(0.95) ≈ 0.608`, and `SE(ln(1 − P)) ≤ 2`. Using plain cuts on default starts left online estimates `2×`–`7×` farther from full-sample fits, while explicit `warm_rows` keeps plain cuts so short half-lives can still open.

Failed starts retain their buffer and retry once the buffer doubles (up to `max_state_bytes`, then sliding the latest rows indefinitely without clearing). Withheld rows report `not_identified` when failing identification, `below_warm_rows` during warm-up or when short of the optimum, and `not_converged` while a margin's start has not reached its optimum. Under exponential decay, buffer evidence caps at Kish count `≈ (1 + λ)/(1 − λ)` (`289` at `half_life=100`). Choose a half-life several times larger than the sample needed to separate dynamic from constant correlation.

**State size and compute.** Steady state for `k` series takes `32 k² + 96` bytes for learned DCC and `48 k² + 144` for ADCC (`16 k² + 64` and `24 k² + 72` fixed). Each GARCH margin adds `168` bytes (`+17` for constant-variance fallback). Temporary warm-up buffers add `16` bytes per row per series for margins and `8 (k + 2)` bytes per row for correlation up to `max_state_bytes`. Each row takes `O(p k³)` work for `p` parameters (factoring/inverting `R` and forming `R⁻¹ ∂R`).

#### Rows and the clock

**Per-observation recursion.** Like `garch`, `Q_{t+1}` advances once per learned row regardless of elapsed clock gaps. Decay acts on the clock through targets `Q̄`/`N̄`, weight `W`, and step gain `r`, so a clock-based half-life forgets consistently across varying arrival rates. Warm-up accepts row counts (`warm_rows`, `margin_warm_rows`) or clock spans (`warm_span`, `margin_warm_span`, numeric or duration strings such as `"1d"`), warning past half of `max_state_bytes` and refusing at the cap.

**No hard window.** Although targets could run over a window, the online parameter sensitivities and information `H` depend on the full recursive path and cannot remove exiting rows. Use `half_life` to match memory across both targets and parameter tracking.

#### Example

**Recover true DCC(1,1) parameters online.** Simulate two standardized series with `(alpha, beta) = (0.04, 0.93)` over `20,000` rows and compare the learned fit to truth:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Configure true DCC(1,1) parameters and long-run correlation target.
rng = np.random.default_rng(3)
alpha, beta, qbar = 0.04, 0.93, np.array([[1.0, 0.5], [0.5, 1.0]])

# Simulate 20,000 standardized bivariate observations from the DCC recursion.
q, rows = qbar.copy(), []
for _ in range(20_000):
    d = np.sqrt(np.diag(q))
    z = np.linalg.cholesky(q / np.outer(d, d)) @ rng.standard_normal(2)
    q = (1 - alpha - beta) * qbar + alpha * np.outer(z, z) + beta * q
    rows.append(z)

# Persist the simulated series to Parquet.
z = np.array(rows)
pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}).write_parquet("z.parquet")

# Fit DCC online with no decay (already standardized inputs).
model = rp.spec.dcc("c", targets=["x", "y"], margins="none", half_life="inf")
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("z.parquet"))

# Inspect fitted alpha and beta against ground truth.
coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
print(f"alpha: true 0.04, found {coef['alpha']:.2f}")
print(f"beta: true 0.93, found {coef['beta']:.2f}")
```

```text
alpha: true 0.04, found 0.04
beta: true 0.93, found 0.93
```

#### See also

Related correlation and volatility models:

- [`garch`](#garch--how-large-will-the-next-return-be): single-series conditional variance.
- [`deco`](#deco--one-correlation-for-the-whole-matrix): single average equicorrelation across many series in `O(k)` per row.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): fixed-decay pairwise correlations without fitting recursion parameters.

#### Notes

**First-order parity with offline two-stage MLE.** With gain `1/W` from an MLE start, `dcc` agrees to first order with Engle's offline second-stage estimator (sample-mean targets, scipy SLSQP, sandwich standard errors). Across `50` simulated `10,000`-row streams in six setups (`2` and `3` series, DCC and ADCC, normal and `t(5)`), all parameters fell within `2` standard errors (`≤ 1.17` normal, `≤ 1.95` `t(5)`). Median second-half correlation-path gap stayed at or below `0.017`. With GARCH margins against `arch`'s margins plus the same second stage, `10` streams across two forms stayed within `1.2` standard errors.

**Two-stage separation.** As in standard two-stage DCC, margin estimation error is not propagated into the correlation quasi-likelihood, and each margin uses `garch` unchanged.

### `realized` — how much did it move, and did it jump?

*API:* [`rheon.spec.realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized) — *Rust:* [`realized.rs`](../crates/rheon-core/src/realized.rs) — *Outputs:* [fields](OUTPUTS.md#realized)

One-pass realized volatility (realized variance, bipower variation, tripower variation) paired with Barndorff-Nielsen-Shephard and Lee-Mykland jump tests for each return series.

Use `realized` on sampled log returns to decompose total movement into continuous diffusion versus price jumps. Realized variance (`RV`) captures all moves, while bipower (`BV`) and tripower (`TV`) variation isolate the continuous component so `RV − BV` measures the jump contribution. The Barndorff-Nielsen-Shephard ratio test (`bns`) detects whether any jump occurred within the active span, while Lee and Mykland's statistic (`lm`) tests whether the current row's return itself is a jump against prior spot volatility. Each target runs independently. Combine `session` with `session_gap="reset"` to measure per-session totals, or use a window or half-life to track recent activity.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized), and output fields in [OUTPUTS.md](OUTPUTS.md#realized). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features` (refused). Row weights scale return counts, while zero-weight rows do not advance clocks or enter products. Null returns are per target and bridge products across the skipped row to that target's previous present return. Gaps past `gap_cap` and session boundaries still decay sums as usual, but flush lag buffers (including Lee-Mykland's window) so no consecutive-return product spans across a gap or session boundary (`Σ_{j≥2}` within each session). Setting `session_gap="reset"` resets every sum at each new session.

#### The measures

For `n` returns `r_j`, let `a_j = |r_j|` and `μ_p = E|Z|^p` for standard normal `Z` (Barndorff-Nielsen and Shephard 2004, 2006, and Lee and Mykland 2008):

```text
RV  = Σ r_j²
BV  = μ_1^-2 Σ_{j≥2} a_j a_{j-1}                      μ_1^-2 = π/2
TV  = μ_{2/3}^-3 Σ_{j≥3} (a_j a_{j-1} a_{j-2})^(2/3)
TQ  = n μ_{4/3}^-3 Σ_{j≥3} (a_j a_{j-1} a_{j-2})^(4/3)
bns = √n (1 - BV/RV) / √(ϑ max(1, TQ/BV²))      ϑ = π²/4 + π - 5
lm  = r_i / σ_i,   σ_i² the mean of a_j a_{j-1} over the products before row i
```

`RV` estimates integrated variance plus squared jumps, whereas `BV` and `TV` isolate integrated variance alone. Under no jumps, `bns` is asymptotically standard normal, turning large and positive when jumps occur. Similarly, `√(2/π) · lm` approaches standard normal once `σ_i` averages enough prior products (following a Student's t with few degrees of freedom early on). Every output except `lm` and `lm_jump` uses strictly prior returns, so each row's return enters only its own jump test statistic and never the baseline volatility it is tested against.

**No small-sample factor.** Following the original papers, `realized` omits finite-sample multipliers such as `n/(n-1)` on `BV` or `n/(n-2)` on `TQ`. See [Tested against](#tested-against) below for exact conversion factors against libraries that include them.

**Window boundary counts.** A window of `W` returns contains `W - 1` adjacent pairs and `W - 2` adjacent triples, keeping every product inside the window only while all contributing returns remain inside.

**Effective count `n`.** `bns` and the jump flag use Kish's effective count `n = (Σ w)² / Σ w²` over active return weights (equal to the row count under unit weights and no decay). `TQ` scales instead by total weight `Σ w` so `TQ/BV² = 1` under constant volatility at any weights. Because `1 - BV/RV` has null variance `ϑ Σ w² / (Σ w)² = ϑ / n`, `bns` stays calibrated under exponential decay. Across `20,000` simulated null streams at `half_life=100`, its standard deviation stayed within `0.035` of `1` with `1%` rejection rate between `0.008` and `0.016`. Raw sums scale linearly with weights, whereas `n`, `bns`, and the jump flags are scale-invariant.

**Lee-Mykland jump flag.** Tests the maximum `|lm|` across `n` returns at family-wise significance `lm_alpha` (default `0.01`):

```text
C_n = √(2 ln n)/c - (ln π + ln ln n) / (2 c √(2 ln n))     S_n = 1 / (c √(2 ln n))
p_n = 2 Φ̄(c (C_n + S_n β*))       β* = -ln(-ln(1 - lm_alpha)),  c = √(2/π)
lm_jump = 2 P(t_ν > c |lm|) < p_n   ν = 2 m / (π²/4 + π - 3)
```

The asymptotic threshold `C_n + S_n β*` assumes known spot variance `σ_i²`, corresponding to per-row level `p_n` for normal `c · lm`. Here `σ_i²` averages `m` weighted adjacent products (Kish's count), each carrying relative variance `π²/4 + π - 3` (including adjacent-pair covariance). Satterthwaite's approximation therefore models `c · lm` as Student's t with `ν` degrees of freedom, converging to the asymptotic test as `m` grows. Without this finite-sample adjustment, jump-free `400`-return streams triggered false flags on `20%`–`25%` of runs (`260×` nominal size at `K = 10`). With the Student's t threshold, false-flag rates match the nominal `1%` level. Setting `lm_window_rows = K` computes `σ_i` exclusively from the target's `K - 1` preceding returns (the paper's local window). Omitting it reuses the active decay or window.

#### The forms

`realized` supports four memory modes:

- **One pass** (`half_life = inf`): cumulative measures over every return seen so far.
- **Exponential decay** (`half_life`): default mode, decaying each term by `0.5 ** (Δclock / half_life)`.
- **Row window** (`window_rows`): last `W` positive-weight rows, using `16 + 56 m` bytes per row for `m` targets (validated upfront against `max_state_bytes`, reporting the maximum fitting window on refusal).
- **Clock window** (`window_size`): rows within the trailing clock span (`closed` governs exact-boundary rows), monitored dynamically against `max_state_bytes` (warning once past half, refusing before exceeding).

Hard windows require `half_life = inf` because they forget by eviction rather than decay. Without a window, fixed state takes `8 + 160 m` bytes per group at any stream length.

#### Tested against

All measures and both jump tests are verified against R's `highfrequency` (`rRVar`, `rBPCov`, `rMPVar`, `rTPQuar`, `BNSjumpTest`, `intradayJumpTest`) and `yuima` (`bns.test`), with `RV` and `BV` verified against Python's `hfvol`. Tests span simulated paths (with and without planted jumps) alongside Binance BTCUSDT minute bars and ETCUSDT trades. Adjusting for `highfrequency`'s `N/(N-2)` tripower factor and `yuima`'s `n + 1` price-count convention, every measure matches within a few ulps and every test agrees to floating-point rounding. `intradayJumpTest` matches `√(2/π) · lm` under `dontIncludeLast = TRUE` (excluding the current return from its own spot variance, unlike its default).

#### See also

Related volatility and covariance models:

- [`rcov`](#rcov--a-blocks-realized-covariance-robust-to-noise): block-level realized covariance robust to microstructure noise.
- [`garch`](#garch--how-large-will-the-next-return-be): parametric conditional variance fitted to return clustering.

### `power_variation` — power variation and kernel-weighted autocovariance

*API:* [`rheon.spec.power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation) — *Rust:* [`power_variation.rs`](../crates/rheon-core/src/power_variation.rs) — *Outputs:* [fields](OUTPUTS.md#power_variation)

One-pass multipower return variations and kernel-weighted autocovariances—the composable primitives underlying realized volatility and HAC variance estimators.

Use `power_variation` when you need custom multipower or kernel-weighted return sums, or want to combine several scales downstream in Polars. Each named entry in `terms` defines an output column:

- **Multipower terms** (`powers`): sums of products of powers of consecutive absolute returns (oldest first), such as `[2]` for realized variance, `[1, 1]` for bipower variation, or `[4/3, 4/3, 4/3]` for tripower quarticity. Setting `normalize` scales each sum by `W^(Σp/2 - 1) / Π μ_p` (Barndorff-Nielsen and Shephard's multipower variation), where `W` is the total return weight (`n` at unit weights with no decay).
- **Kernel terms** (`kernel`, `bandwidth`): `Σ_j [r_j² + 2 Σ_h c_h r_j r_{j-h}]` through lag `H` using Bartlett (Newey-West), Parzen, Tukey-Hanning, or rectangular weights `c_h = k(h/(H + 1))`. Setting `flat_top` assigns full weight to lag `1` via `c_h = k((h - 1)/H)` for flat-top realized kernels that cancel bid-ask bounce. Setting `center` centers returns about their mean, returning the weighted HAC long-run variance multiplied by `W`. Divide by `weight_sum_<t>` (`emit_target_weight=True`) instead of `n_kish`: under decay, `W = 1/(1 - λ)` whereas `n_kish = (1 + λ)/(1 - λ)` is roughly twice as large (both equal `n` at unit weights without decay).
- **Multi-scale subsampling** (`scale = K`): applies either term type to `K`-step overlapping returns averaged across all `K` offset grids (divided by `K`). Combining two scales yields two-scale realized variance `sub_K - (n̄_K / n̄_J) sub_J`, with `n̄_K = (n - K + 1) / K`. Here `n` is the unweighted return count without decay (or total weight `W` under weights or decay).

Every target emits `n_kish` (`(Σ w)² / Σ w²`, equal to row count at equal weights) beside its terms. No term includes small-sample adjustments like `n/(n - h)`. Apply any convention in Polars afterward. Memory modes match `realized`: cumulative (`half_life=inf`), exponential decay, row window (validated against `max_state_bytes` upfront), or clock window (validated live), retaining a term in a window only while all contributing returns remain inside. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation).

### `tdigest` — where do this column's quantiles stand?

*API:* [`rheon.spec.tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest) — *Rust:* [`tdigest_model.rs`](../crates/rheon-core/src/tdigest_model.rs) — *Outputs:* [fields](OUTPUTS.md#tdigest)

Streaming quantiles and tail means (value at risk and expected shortfall) per target from a merging t-digest with uniform rank accuracy, evaluated strictly from prior rows.

Use `tdigest` for signed or zero-centered columns—returns, residuals, spreads—where relative-error sketches lose precision near zero. Each target maintains an independent digest per group. `tdigest` accumulates all history without forgetting. When you need expiring or decayed quantiles and tail means, use [`ddsketch`](#ddsketch--how-large-are-this-columns-quantiles-and-tails) with a half-life or hard window.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest), and output fields in [OUTPUTS.md](OUTPUTS.md#tdigest). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features`, `half_life`, and `lam` (all refused). `tdigest` refuses hard windows (merged centroids cannot subtract exiting rows) and exponential decay (min/max endpoints used for tail interpolation cannot decay). Row weights set centroid mass—uniform rescaling affects only `weight_sum`—and zero-weight or null rows emit pre-row fields without updating the digest.

#### The update

Each target `t` maintains a merging t-digest `D_t` (Dunning and Ertl 2019, scale function `k(q) = δ/(2π) asin(2q − 1)`), total weight `W_t`, and squared weight sum `S_t`. On a row of weight `w` and value `y`:

```text
q_p,t  = D_t.quantile(p)        read first: the rows before this one
es_p,t = the partial mass of the tail past q_p,t (below)
D_t    ← D_t + (y, w)           when w > 0 and y is present
W_t    ← W_t + w,   S_t ← S_t + w²
```

Centroids stay ordered by mean, spanning at most `1` unit in `k`-space, with an `8δ`-row incoming buffer. Before the first merge, queries read exact buffered rows. Afterward, reads merge a temporary copy (leaving state independent of read frequency) and interpolate between centroid centers from the observed minimum to maximum. Levels closer to `0` or `1` than `sin²(π/δ)/2` (`4.9e-4` at `δ = 100`) fall inside the outer half of an end centroid where interpolation collapses to a line toward the sample extreme. The constructor refuses such levels upfront and reports the required compression (`π / asin(√(2p))`, e.g., `223` for `0.0001`). Merge bounds `k⁻¹(k(q) + 1)` use series-evaluated `sin`/`cos` of `2π/δ` via sine addition for bit-identical centroids across platforms.

**Tail means from centroids.** Levels `< 0.5` report lower-tail expected shortfall `E[X | X ≤ q]`, while levels `≥ 0.5` (including the median) report upper-tail shortfall `E[X | X ≥ q]`. Accumulate tail mass `m = p W_t` from the lower end (or `m = (1 − p) W_t` from the upper end). Interior centroids enter at full mean, while the boundary centroid enters only for its remaining mass, clamped at `q_p,t` so `E[X | X ≤ q] ≤ q` (`max` for upper tails):

```text
es_p,t = (Σ_{i<j} m_i c_i + (m − M_{j−1}) min(c_j, q_p,t)) / m
```

Values retain their original sign (losses are not negated) and emit null whenever their quantile is withheld. Across `100,000`-row benchmark streams, centroid tail means stayed within `4.3%` of exact values at `δ = 100` and `1.2%` at `δ = 200`. Integrating the piecewise-linear CDF curve drifted up to `97%` on heavy tails because endpoint segments stretch to single extreme samples.

**Sample-size gating.** Using Kish's effective count `n_t = W_t²/S_t`, the `i`-th order statistic sits at expected rank `i/(n + 1)`. Levels past `1/(n + 1)` or `n/(n + 1)` extrapolate beyond sample extremes and emit null with `withheld_reason = "level_beyond_sample"`:

```text
p (n_t + 1) < 1   or   p (n_t + 1) > n_t
```

Under equal weights, `0.25`/`0.75` open at row `4`, `0.05`/`0.95` at row `20`, and `0.01`/`0.99` at row `100` without any hardcoded row floor.

**State size.** Each target stores up to `δ + 1` centroids and `8δ` buffered rows (`16` bytes each) plus a fixed header. That takes roughly `14.5 KB` per target at `δ = 100` and `29 KB` at `200`, fixed at any stream length. Specs exceeding `max_state_bytes` (`256 KB` default) are refused upfront.

#### Notes

**Rank accuracy against exact ranks and the `tdigest` package.** Benchmarks ran `20` seeds of `100,000` normal, lognormal, Student's `t(3)`, and Pareto(`2.5`) draws at levels `0.01`, `0.05`, `0.5`, `0.95`, and `0.99`. Maximum rank error `|F(q̂) − p|` was `2.0e-3` at `δ = 100` (bounded under `3.8e-3`) and `9.3e-4` at `δ = 200` (under `1.8e-3`), matching Python's `tdigest` package within the same tolerances. Error peaks at the median and tightens in the tails where `k_1` narrows centroids.

**Every read merges the buffer.** Each per-row query merges a copy of the buffer into the centroids in `O(δ log δ)` per target, making a `δ = 100` digest heavier per row than running moments.

### `ddsketch` — how large are this column's quantiles and tails?

*API:* [`rheon.spec.ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch) — *Rust:* [`ddsketch_model.rs`](../crates/rheon-core/src/ddsketch_model.rs) — *Outputs:* [fields](OUTPUTS.md#ddsketch)

Streaming quantiles and tail means (value at risk and expected shortfall) per target from a relative-accuracy DDSketch supporting exact hard windows and exponential decay, evaluated strictly from prior rows.

Use `ddsketch` when you want guaranteed relative accuracy (such as within `1%` of the true quantile across orders of magnitude) for latencies, sizes, prices, or losses. Each target keeps its own sketch per group and can forget via exact hard windows (`window_rows` or `window_size`), rounded exponential decay (`half_life` or `lam`), or retain all history (`half_life=inf`). For zero-centered or signed values where rank error matters more than relative value error, use [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch), and output fields in [OUTPUTS.md](OUTPUTS.md#ddsketch). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features` (refused) and `half_life`/`lam` beside a window (refused). Row weights set bucket mass—uniform rescaling changes only `weight_sum`—and zero-weight rows do not advance clocks or enter windows.

#### The update

Given `α = relative_accuracy` and `γ = (1 + α)/(1 − α)`, every positive value `x > 0` maps to bucket `k = ⌈log_γ x⌉` covering `(γ^(k−1), γ^k]`. Its representative `2γ^k/(1 + γ)` stays within relative error `α` of every value in the bucket (Masson, Rim, and Lee 2019, logarithmic mapping matching the `ddsketch` package). Negative values map by magnitude into a separate store, and values within ~`2.2e-308` of `0` enter a dedicated zero counter. For a row of weight `w` and value `y`:

```text
q_p,t  = the representative of the first bucket, in value order, whose weight reaches p W_t
es_p,t = (Σ_{k<j} c_k r_k + (m − C_{j−1}) r_j) / m
D_t    ← D_t + (y, w)           when w > 0 and y is present
W_t    ← W_t + w,   S_t ← S_t + w²
```

Levels `< 0.5` integrate the lower tail (`m = p W_t` from the smallest value), while levels `≥ 0.5` (including the median) integrate the upper tail (`m = (1 − p) W_t` from the largest). Truncating the boundary bucket to the exact remaining mass guarantees every quantile stays within relative error `α` of NumPy's `inverted_cdf`, and every tail mean stays within `α` times the tail's mean magnitude. Series-evaluated logarithms and powers keep bucket indices bit-identical across platforms.

**Exact hard windows.** A ring buffer stores each active row's weight and per-target bucket index. Exiting rows subtract their exact weight and drop emptied buckets. Whenever an exiting weight exceeds `2^20` times the remaining sum, bucket sums rebuild from the ring to prevent cancellation loss. Row windows too short to ever identify a requested level are refused upfront (`N ≥ 19` for `0.05`). Under clock windows, aged-out rows evict before the incoming row is read (`closed` governs rows at exact age `window_size`), and `weight_sum` reports only the active window's weight.

**Rounded exponential decay.** Under finite `half_life` or `lam`, each row multiplies every live bucket, the zero counter, and total weights by the clock-step factor `f` after reading and before adding itself, pruning buckets that underflow to `0`. A bucket created `k` rows earlier matches its exact rational decayed sum within relative error `2ku/(1 − 2ku)` (`u = 2⁻⁵³`, ~`2.2e-12` after `10,000` rows). Because decaying factors cannot be undone on single rows, use a hard window whenever exact row eviction is required. Platform math handles `f`, keeping decayed sketches consistent across platforms to the last bits.

**Sample-size gating.** Uses the same Kish-count rule as `tdigest`: any level with `p (n_t + 1) < 1` or `p (n_t + 1) > n_t` emits null with `withheld_reason = "level_beyond_sample"`.

**State size.** Only non-empty buckets are stored (`20` bytes per bucket, or `24` under a window to store row counts). Bucket count is bounded by the data's log-range divided by `ln γ` (roughly `1,470` per store spanning `1e-5` to `1e5` at default `α`), independent of stream length. Row windows add `window_rows (8 + 4m)` bytes for `m` targets (validated upfront). Bucket maps and clock-window rings are checked live against `max_state_bytes` (warning past half).

**Bounded collapse at `max_state_bytes`.** When live buckets hit the memory cap, the fullest sketch collapses the two smallest-magnitude buckets in its larger store (Masson, Rim, and Lee, Section 2.3), mapping future smaller values into that merged bucket. Total mass and ranks stay exact, so quantiles above the merged bucket preserve relative accuracy `α`, while quantiles or tails touching the merged bucket emit null with `withheld_reason = "level_collapsed"`. Under hard windows, exiting rows subtract from the merged bucket and restore uncollapsed accuracy once all merged rows leave. If a clock-window ring still exceeds the cap after full collapse, the run stops with an error.

#### Notes

**Parity against the `ddsketch` package and exact quantiles.** Benchmarks ran `20` seeds of `100,001` normal, lognormal, Student's `t(3)`, and Pareto(`2.5`) rows at unit and variable weights. Bucket keys and counts matched Python's `ddsketch` package exactly, representatives and quantiles agreed within `2` ulps, and every quantile and tail mean stayed within its theoretical `α` bound.

### `dependence` — nonlinear dependence: mutual information and rank correlations

*API:* [`rheon.spec.dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence) — *Rust:* [`dependence.rs`](../crates/rheon-core/src/dependence.rs) — *Outputs:* [fields](OUTPUTS.md#dependence)

Online nonlinear dependence between every `(feature, target)` pair: plug-in binned mutual information (`"mi"`), Miller-Madow bias-corrected mutual information (`"mi_mm"`), Spearman's rho (`"spearman"`), Kendall's tau-b (`"kendall"`), and Chatterjee's xi (`"xi"`).

Use `dependence` when linear correlation misses curved, periodic, threshold, monotone-nonlinear, or heavy-tailed relationships. Every measure is emitted strictly **before** learning the current row—both in the per-row struct output and on demand as a Polars table via `ModelBank.dependence(spec, group=None)`. Use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) when you need linear correlations, slopes, t-statistics, lags, and binned target profiles across wide feature sets.

#### Measures and windows

`measures` selects any non-empty subset of five estimators (`"mi"` by default):

- **`"mi"`**: plug-in binned mutual information (in nats) over per-pair `bins × target_bins` contingency tables, supporting cumulative history (`half_life=inf`), exponential decay (`half_life` or `lam`), or exact hard windows (`window_rows` or `window_size`).
- **`"mi_mm"`**: Miller-Madow bias-corrected mutual information (in nats), subtracting `(B_xy − B_x − B_y + 1) / (2 N_e)` over non-empty joint cells and marginals. Kish's effective count `N_e = (Σw)²/Σw²` matches weighted proportion variance `Σw²/(Σw)²` (replacing unweighted `1/N`). That gives the exact first-order bias correction under arbitrary weights or decay (reducing to `N_e = N` unweighted).
- **`"spearman"`, `"kendall"`, `"xi"`**: exact rank measures over a hard row window (`window_rows`) or clock window (`window_size`, with `closed="right"` or `"both"`). Rank measures require a hard window and refuse finite decay. `"kendall"` maintains exact concordant, discordant, and tie counts incrementally on every enter/exit in `O(W)` per pair. `"spearman"` and `"xi"` refresh per-row outputs every `rank_every_rows` learned rows (default `1`) or `rank_every` clock units, while `ModelBank.dependence()` always evaluates fresh exact ranks on demand.

#### Bin edges and warm-up

For `"mi"` and `"mi_mm"`, supplying `bin_edges` and `target_bin_edges` upfront skips warm-up and enables output from row `1`. Otherwise, edges are learned once from an initial sample using `bin_rule="quantile"` (default) or `"fixed"` over `bin_warm_rows` positive-weight rows or `bin_warm_span` clock units. Default `bin_warm_rows` is `max(ceil(125 * max(B_x, B_y)² / 32), 5 * B_x * B_y)`. That bounds every 1D quantile edge's rank standard error (`sqrt(q (1 − q) / n)`, largest at the median) within a quarter bin and averages at least `5` rows per 2D cell. It shrinks to `window_rows` when smaller and respects `max_state_bytes`. During warm-up, MI outputs emit null with `withheld_reason = "below_warm_rows"`. Once warm-up finishes, buffered rows replay into the contingency tables (evicting down to any active window).

#### The update

For each `(x, y)` pair, let `n_ab` be joint cell `(a, b)`'s weight, `n_a` and `n_b` the marginals, and `N = sum n_ab`. Let `B_xy`, `B_x`, and `B_y` count strictly positive cells and marginals:

```text
MI    = sum_{n_ab > 0} (n_ab / N) * ln((n_ab / n_a) * (N / n_b))
MI_MM = MI - (B_xy - B_x - B_y + 1) / (2 * N_e)        N_e = (sum w)² / sum w²
tau_b = (n_c - n_d) / sqrt((n_0 - n_1) * (n_0 - n_2))
rho   = corr(avg_rank(x), avg_rank(y))
xi    = 1 - n * sum_{i=1}^{n-1} |r_{i+1} - r_i| / (2 * sum_{i=1}^n l_i * (n - l_i))
```

`MI` evaluates the ratio form via `libm::log` for cross-platform bit stability and floors at `0` against rounding noise. `"xi"` orders rows by `x` (breaking `x` ties deterministically oldest-first) using upper and lower `y` tie ranks `r_i` and `l_i`. Hard-window MI cells store integer row counts alongside float weights and rebuild from the ring whenever an eviction causes `w_out > 1e8 * remaining`, preserving exact zero cells and full precision after extreme weights.

#### State

Fixed-size components are checked upfront against `max_state_bytes` (default `256 KiB`, ceiling `64 MiB`):

- **MI tables**: `k * T * (B_x * B_y) * 8` bytes (`+4` bytes per cell for hard-window row counts), plus `W * (12 + 2*(k + T))` bytes for a row-window ring.
- **Rank windows**: `W * (16 + 8*(k + T))` bytes, plus `k * T * 48` bytes for incremental Kendall counters.
- **Example footprint** (`k = 10, T = 1, 16 × 16` bins, `W = 1,000`): ~`22 KiB` decayed MI, ~`53 KiB` hard-window MI, ~`105 KiB` ranks only, and ~`157 KiB` combined (under `256 KiB`).

With `window_size` or `bin_warm_span`, live bytes are checked atomically before each row enters, emitting a `ReadinessWarning` once past half of `max_state_bytes` and refusing the run before exceeding the cap.

#### Notes

**Parity against scikit-learn and scipy.** Across `50` bivariate Gaussian seeds (`rho = 0.8`, `8 × 8` fixed octile bins, `2,000` rows), `"mi"` matches `sklearn.metrics.mutual_info_score` within `1e-13` and decayed MI matches `scipy.stats.entropy` within `1e-12`. `"mi_mm"` matches exact Python Miller-Madow within `1e-13`, removing finite-sample bias relative to Gauss-Legendre binned population MI. Across `50` noisy parabola seeds (`W = 200`), `"spearman"`, `"kendall"`, and `"xi"` match `scipy.stats.spearmanr`, `scipy.stats.kendalltau(..., variant="b")`, and `scipy.stats.chatterjeexi` (on distinct `x`) within `1e-14`.

## Clustering and classification

Five models assign each row to a cluster discovered from features alone or to a supervised class learned from a `label` column. Every assignment, distance, and class probability is computed strictly before learning the row so predictions remain out-of-sample.

### `kmeans` — exponentially weighted k-means

*API:* [`rheon.spec.kmeans`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) — *Rust:* [`cluster/kmeans.rs`](../crates/rheon-core/src/cluster/kmeans.rs) — *Outputs:* [fields](OUTPUTS.md#kmeans)

Exponentially weighted k-means clustering over numeric feature columns.

Use `kmeans` when cluster count is known and clusters are roughly spherical: each row is assigned to the nearest of `n_clusters` centers before learning. Use [`micro`](#micro--density-based-clustering-any-shape) for arbitrary cluster shapes or unknown counts, and [`hmm`](#hmm--which-regime-are-we-in) when cluster membership depends on the preceding row's regime.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans), and output fields in [OUTPUTS.md](OUTPUTS.md#kmeans). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each center tracks the exponentially weighted mean of rows assigned to it (`ew_cov`'s mean recursion per cluster). For feature vector `x`, center `c_j`, and decayed cluster weight `n_j`:

```
j*    = argmin_j ‖x − c_j‖²          distances in units of each feature's EW sd (standardize=False: raw units)
n'_j  = λn_j                          every other center
n'_j* = λn_j* + w                     c'_j* = c_j* + (w/n'_j*)(x − c_j*)
```

Three maintenance rules keep centers tracking live data: initial seeding, split-merge moves to capture clusters born after seeding, and dead-center re-placement when a cluster vanishes. Extreme outliers leave `n_j` and `c_j` unchanged and wait for a split-merge move. See *Seeding*, *Far rows, split and merge*, and *Dead centers* in the docstring's Notes.

Pass `centers` to assign rows against fixed centers without learning (`learn=False`, defaulting `standardize=False` and `min_weight=0`). Set `emit_distances=True` to emit distances `dist_0..dist_{k-1}` to every center, and `emit_inertia=True` to emit pre-row exponentially weighted `inertia` (weighted sum of squared distances to the nearest center).

#### Example

**Capture a cluster that appears mid-stream via split-merge.** Three spherical clusters run through row `4,000`, when a fourth cluster appears. `n_clusters=4` reallocates a redundant center onto the new cluster:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate three spherical clusters, introducing a fourth cluster at row 4,000.
rng = np.random.default_rng(6)
n = 8000
centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0], [6.0, 6.0]])
blob = rng.integers(0, 3, n)                                  # three initial clusters
late = np.arange(n) >= 4000
blob[late] = rng.integers(0, 4, late.sum())                   # fourth cluster added from row 4,000
xy = centers[blob] + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}).write_parquet("blobs.parquet")

# Fit exponentially weighted k-means and inspect cluster counts before and after row 4,000.
km = rp.spec.kmeans("km", features=["x", "y"], half_life=1000.0, n_clusters=4, warm_rows=500)
label = pl.scan_parquet("blobs.parquet").rheon.fit_predict([km]).collect()["km"].struct.field("cluster")
for lo, hi in ((3000, 4000), (7000, 8000)):
    counts = label[lo:hi].value_counts().sort("cluster")
    print(f"rows {lo}-{hi - 1}: " + ", ".join(f"cluster {c}: {k}" for c, k in counts.iter_rows()))
```

```text
rows 3000-3999: cluster 0: 322, cluster 1: 164, cluster 2: 338, cluster 3: 176
rows 7000-7999: cluster 0: 237, cluster 1: 266, cluster 2: 255, cluster 3: 242
```

Before row `4,000`, clusters `1` and `3` split one blob (~`170` rows each). Once the fourth blob appears, split-merge moves cluster `3` onto it so all four clusters settle near a quarter of incoming rows.

#### See also

Guides and related models:

- Tune `init` and `dead_frac` in [Keep `kmeans` centers on the data](how-to/keep-kmeans-centers-on-the-data.md).
- [`micro`](#micro--density-based-clustering-any-shape): arbitrary-shape density clustering with automatic cluster count and noise flags.
- [`hmm`](#hmm--which-regime-are-we-in): temporal Gaussian regimes seeded with `kmeans`'s `init`.
- [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments): supervised Gaussian classes from a `label=` column.

#### Notes

**Buffered seeding and replay.** Seeding collects `warm_rows` rows, places starting centers, and replays the buffer. See [Seeding](explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values) for why `10` starts are evaluated by default, Fränti benchmark results, and per-group overhead.

**Parity with scikit-learn.** `init="lloyd"` matches scikit-learn's `KMeans(n_init=10)` on identical weighted rows, and `init="k-means++"` matches scikit-learn's `kmeans_plusplus` in distribution. Across hundreds of thousands of rows, streaming assignments match both ground-truth clusters and scikit-learn's `KMeans`.

### `gmm` — a Gaussian mixture by online EM

*API:* [`rheon.spec.gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm) — *Rust:* [`cluster/gmm.rs`](../crates/rheon-core/src/cluster/gmm.rs) — *Outputs:* [fields](OUTPUTS.md#gmm)

Streaming Gaussian mixture model fitted row by row via online expectation-maximization.

Use `gmm` when observations come from a fixed number of Gaussian clusters differing in weight, spread, or covariance orientation. Before learning each row, `gmm` emits component responsibilities, mixture log-density, and the most probable component. Use [`kmeans`](#kmeans--exponentially-weighted-k-means) when distance to nearest spherical centers suffices.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm), and output fields in [OUTPUTS.md](OUTPUTS.md#gmm). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each component maintains an exponentially weighted mean and covariance updated with weight `w r_j`, using pre-row responsibilities (Cappé and Moulines' online EM in mean form):

```
r_j   = π_j N(x; μ_j, Σ_j) / Σ_l π_l N(x; μ_l, Σ_l)      Σ_j = C_j + reg_covar · I
W'_j  = λW_j + w r_j                                    μ'_j = μ_j + (w r_j / W'_j)(x − μ_j)
C'_j  = (λW_j / W'_j)(C_j + (w r_j / W'_j)(x − μ_j)(x − μ_j)ᵀ)
```

Under `covariance_type="tied"`, all components share one pooled covariance matching the offline M-step `Σ_j W_j C_j / W` (`W = Σ_j W_j`). Because the scatter update is linear in `W_j C_j`, summing across components updates the shared covariance directly without storing per-component `C_j`:

```
C'_W = (λW / W')C_W + Σ_j (λW_j / W'_j)(w r_j / W')(x − μ_j)(x − μ_j)ᵀ     Σ = C_W + reg_covar · I
```

Every term is a positive weighted outer product, avoiding subtraction cancellation regardless of cluster separation. Subtracting between-component scatter from total covariance instead retains error of order `(separation / σ)² ε`—losing all covariance digits when components sit `1e8` noise scales apart.

Before handoff, `gmm` buffers rows and runs offline EM whenever the buffer doubles. Online stepping opens once every component is identified, the fit beats `n_components − 1` by `delta_bic` (both on the buffer and on rows unseen by the previous try), and parameters stabilize between tries. See *The start* in the docstring's Notes for exact criteria.

#### Example

**Recover unequal mixture weights and component centers online.** Simulate two clusters (`65%` and `35%` weight) and read back fitted parameters from `bank.coef()`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two bivariate Gaussian clusters with 65/35 mixture weights.
rng = np.random.default_rng(1)
n = 4_000
far = rng.random(n) < 0.65
x = rng.standard_normal((n, 2)) * 0.5 + np.where(far[:, None], [4.0, 3.0], [0.0, 0.0])
pl.DataFrame(x, schema=["a", "b"]).write_parquet("pair.parquet")

# Fit a 2-component GMM with no decay and inspect learned weights and means.
gm = rp.spec.gmm("gm", features=["a", "b"], n_components=2, half_life=float("inf"))
bank = rp.ModelBank([gm])
bank.fit(pl.scan_parquet("pair.parquet"))
found = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
for r in found.iter_rows(named=True):
    a, b = round(r["a"], 1) + 0.0, round(r["b"], 1) + 0.0  # avoid printing "-0.0"
    print(f"weight {r['weight']:.2f} at ({a}, {b})")
```

```text
weight 0.66 at (4.0, 3.0)
weight 0.34 at (0.0, 0.0)
```

### `micro` — density-based clustering, any shape

*API:* [`rheon.spec.micro`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro) — *Rust:* [`cluster/micro.rs`](../crates/rheon-core/src/cluster/micro.rs) — *Outputs:* [fields](OUTPUTS.md#micro)

Streaming density-based clustering over numeric features by linking decayed micro-cluster summaries into arbitrary shapes.

Use `micro` when clusters are non-convex (rings, moons, filaments), their count is unknown, or isolated points should be flagged as noise. Clusters emerge, merge, and expire automatically as the stream evolves. Use [`kmeans`](#kmeans--exponentially-weighted-k-means) when cluster count is fixed and shapes are roughly spherical.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro), and output fields in [OUTPUTS.md](OUTPUTS.md#micro). See [Choose `micro`'s `eps`](how-to/choose-micro-eps.md) for setting `eps` and diagnosing poor values. Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Extending DenStream's micro-clusters with periodic linking, each *summary* stores a decayed weight `n`, center `c`, and RMS radius `ν`. A summary becomes *established* once its weight reaches `beta_mu` times the stream's mean row weight `w̄`. Distances are measured in units of each feature's exponentially weighted standard deviation floored by `scale_floor` (as in [`kmeans`](#kmeans--exponentially-weighted-k-means)). For `p` features, a row merges into a summary only if the resulting radius stays within `eps·√p`:

```
r²(j, v) = a ν²_j + a b ‖x − c_j‖²      a = n_j/(n_j + v),  b = v/(n_j + v)
n_j  ← λ n_j                                             every summary
j*   = the nearest established summary, if r²(j, w̄) ≤ eps² p,
       else the nearest summary not yet established, if r²(j, w̄) ≤ eps² p,
       else a new summary at x
ν²_j* ← min(r²(j*, w), eps² p)     c_j* ← c_j* + (w/(n_j* + w))(x − c_j*)     n_j* ← n_j* + w
```

Every `prune_every` clock units—or `max_rows_between_prunes` learned rows—weak summaries are pruned and established summaries within link distance `L` share a cluster ID. See *Pruning*, *The prune schedule*, and *The link* in the docstring's Notes.

#### Example

**Separate concentric rings and flag uniform background noise.** Two rings plus `5%` uniformly scattered noise are streamed through `micro`, evaluating the final `4,000` rows:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two concentric rings (radii 1 and 3) with 5% uniform background noise.
rng = np.random.default_rng(7)
n = 10000
ring = rng.integers(0, 2, n)                                  # 0 = inner ring (r=1), 1 = outer ring (r=3)
angle = rng.uniform(0.0, 2 * np.pi, n)
radius = np.where(ring == 0, 1.0, 3.0) + rng.normal(0.0, 0.1, n)
xy = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
# Replace 5% of rows with uniform noise over [-4, 4]^2.
noise = rng.random(n) < 0.05                                  # 5% uniform outliers
xy[noise] = rng.uniform(-4.0, 4.0, (noise.sum(), 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "ring": ring, "noise": noise}).write_parquet("rings.parquet")

# Cluster online with micro and inspect the final 4,000 rows.
mc = rp.spec.micro("mc", features=["x", "y"], half_life=3000.0, eps=0.07)
out = pl.scan_parquet("rings.parquet").rheon.fit_predict([mc]).collect().unnest("mc")
late = out.tail(4000)                                         # after summaries stabilize
# Report discovered cluster count and outlier rates by true region.
print(f"clusters: {late['n_clusters'][-1]}")
for name, ring_id in (("inner ring", 0), ("outer ring", 1)):
    rows = late.filter(~pl.col("noise") & (pl.col("ring") == ring_id))
    labels = rows.filter(~pl.col("outlier"))["cluster"].n_unique()
    print(f"{name}: {labels} label, {rows['outlier'].mean():.1%} flagged as noise")
print(f"scattered rows: {late.filter(pl.col('noise'))['outlier'].mean():.1%} flagged as noise")
```

```text
clusters: 2
inner ring: 1 label, 0.4% flagged as noise
outer ring: 1 label, 1.5% flagged as noise
scattered rows: 61.1% flagged as noise
```

Scattered rows that happen to fall directly onto a ring naturally join that ring's summaries and take its cluster ID.

#### See also

Related clustering and regime models:

- [`kmeans`](#kmeans--exponentially-weighted-k-means): fixed count of spherical clusters.
- [`hmm`](#hmm--which-regime-are-we-in): temporal Gaussian regimes with learned transitions.

#### Notes

**Cluster persistence.** An idle summary lingers for `half_life · log2(n / (beta_mu · w̄))` clock units given its peak weight `n`. Each linked cluster uses the smallest summary ID in its component, keeping that ID until that summary decays away.

**Arbitrary shapes and outlier separation.** Over `20,000` rows (`half_life=3,000`), `micro` reaches ARI `1.000` on moons (`eps=0.07`), concentric rings (`0.1`), and five `20`-dimensional Gaussians (`0.3`), where `kmeans` fails on moons and rings. On four clusters with `5%` uniform noise in a `3×`-wide box (`40,000` rows, `half_life=2,000`, `eps=0.07`), `94%` of noise rows flagged `outlier` versus `0.3%` of cluster rows. (The `61%` rate above reflects noise landing directly on the rings.) On four clusters where one stops mid-stream and a fifth appears (`half_life=1,000`), the new cluster received its ID within `31` rows.

### Keeping a covariance invertible: four words

Covariance matrices estimated from few rows are singular, yet density and Mahalanobis computations require an invertible matrix. Each model retains the regularization parameter name of its reference library:

| word | in | what it adds | does it fade? |
|---|---|---|---|
| `precision_prior` | `ew_cov`, `ew_class`, `hmm` | `ω I`, `ω = precision_prior · s` with `s` falling as rows arrive, to the co-moments (`hmm`'s states forget toward a prior and use it only where a feature has no pooled variance, or under `"tied"` and `learn=False`) | yes |
| `reg_covar` | `gmm` | `reg_covar · I` to each component's covariance, as scikit-learn's `GaussianMixture(reg_covar=)` | no |
| `reg_param` | `ew_class` | the mix `(1 − reg_param) · C + reg_param · I`, as scikit-learn's `QuadraticDiscriminantAnalysis(reg_param=)` | no |
| `var_smoothing` | `ew_class` under `"diag"` | `var_smoothing · max_i (total variance)_i` to every class variance, as scikit-learn's `GaussianNB(var_smoothing=)` | no |
| `shrinkage` | `ew_cov`, `ew_class` | a pull toward a target, `(1 − s) C + s T`, `s` estimated (`"ledoit_wolf"`, `"oas"`) or given, `T = μ I` or `shrinkage_target` | `s` is read afresh on each row |

`precision_prior` is a fading diagonal ridge (in squared feature units) that enables prediction from row `1` and washes out as data accumulate. The remaining parameters apply persistent regularization or dynamic shrinkage. Models supporting multiple regularizers refuse conflicting combinations on the same matrix (such as `reg_param` alongside `var_smoothing` or `shrinkage`).

### `ew_class` — Gaussian classification on `ew_cov` moments

*API:* [`rheon.spec.ew_class`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class) — *Rust:* [`ewclass.rs`](../crates/rheon-core/src/ewclass.rs) — *Outputs:* [fields](OUTPUTS.md#ew_class)

Supervised Gaussian classifier (QDA, LDA, or Gaussian naive Bayes) built on per-class exponentially weighted moments.

Use `ew_class` to classify rows against a known `label` column with declared `classes`. `covariance_type` selects quadratic discriminant analysis (`"full"`), linear discriminant analysis (`"tied"`), or Gaussian naive Bayes (`"diag"`). Use [`hmm`](#hmm--which-regime-are-we-in) when regimes are unlabeled and sequential, and [`kmeans`](#kmeans--exponentially-weighted-k-means) for unsupervised clustering.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class), and output fields in [OUTPUTS.md](OUTPUTS.md#ew_class). It takes `label` instead of `targets`. Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Each class `c` maintains an [`ew_cov`](#ew_cov--exponentially-weighted-moments) state (`n_c`, mean `μ_c`, and population centered covariance `C_c` without a `ddof` correction, matching `ew_cov(bias=True)`). With class share `π_c` and fading ridge `ω_c = precision_prior · s_c`, each row is classified by Gaussian Bayes rule before updating its true class:

```
π_c = n_c / Σ n         ω_c = precision_prior · s_c
M_c = C_c + ω_c I  ("full")      M = Σ π_c M_c  ("tied")      diag(C_c) + ω_c I  ("diag")
ℓ_c = ln π_c − ½ ln det M_c − ½ (x − μ_c)ᵀ M_c⁻¹ (x − μ_c)
p_c = exp(ℓ_c − max ℓ) / Σ exp(ℓ − max ℓ)                  class = argmax ℓ
n_c ← λ n_c + w·[y = c]        μ_c, C_c ← weighted Welford on the row's own class
s_c ← s_c · λn_c / (λn_c + w)  on the row's own class, and 1 on its first row
```

Pass `priors` (a list aligned with `classes` or a dict keyed by class name) to override empirical class shares `π_c`. For persistent regularization, pass `reg_param` in `[0, 1]` for `(1 - reg_param) · C_c + reg_param · I`. Under `covariance_type="diag"`, pass `var_smoothing` to add `var_smoothing · max_i total_var_i` via the law of total variance. Setting either regularizer defaults `precision_prior` to `0.0`.

#### Example

**Match the oracle Bayes classifier out-of-sample.** Three Gaussian classes with distinct spreads are classified online and evaluated on the final `5,000` rows against the true Bayes decision rule:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate three bivariate Gaussian classes with distinct per-class spreads.
rng = np.random.default_rng(8)
n = 6000
means = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 2.0]])
spread = np.array([[1.0, 0.6], [0.6, 1.0], [0.8, 0.8]])        # per-class standard deviations
label = rng.integers(0, 3, n)                                 # balanced class draws
xy = means[label] + rng.standard_normal((n, 2)) * spread[label]
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "kind": np.array(["a", "b", "c"])[label]}).write_parquet("classes.parquet")

# Evaluate online QDA strictly out-of-sample over the last 5,000 rows.
cl = rp.spec.ew_class("cl", features=["x", "y"], label="kind", classes=["a", "b", "c"],
                      precision_prior=0.1, half_life=float("inf"))
scored = pl.scan_parquet("classes.parquet").rheon.fit_predict([cl]).collect().unnest("cl").tail(5000)
print(f"classed right, out-of-sample: {(scored['class'] == scored['kind']).mean():.3f}")
# Compare against the oracle Bayes rule knowing exact means and spreads.
z = (xy[:, None, :] - means[None]) / spread[None]             # standardized residuals under true parameters
best = np.argmax(-0.5 * (z**2).sum(axis=2) - np.log(spread).sum(axis=1), axis=1)
print(f"the Bayes rule, on the same rows: {(best == label)[-5000:].mean():.3f}")
```

```text
classed right, out-of-sample: 0.857
the Bayes rule, on the same rows: 0.860
```

Online QDA reaches `85.7%` out-of-sample accuracy versus `86.0%` for the oracle Bayes rule.

#### See also

Guides and related models:

- Choose `covariance_type`, `window_size`, and `embargo` in [Choose a covariance type](how-to/choose-a-covariance-type.md).
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): single-population running moments backing each class.
- [`hmm`](#hmm--which-regime-are-we-in): unsupervised Gaussian regimes with state transitions.
- [`kmeans`](#kmeans--exponentially-weighted-k-means): unsupervised spherical clustering.

#### Notes

**Bayes-rate convergence and calibration.** On `200,000` rows of three `6`-dimensional Gaussian classes (shares `0.5`, `0.3`, `0.2`, distinct covariances), second-half accuracy stays within `0.01` of the Bayes rate and every probability bin calibrates within `0.03` of observed class frequency.

### `hoeffding_tree_classifier` — incremental classification tree

*API:* [`rheon.spec.hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier) — *Rust:* [`hoeffding_tree_classifier.rs`](../crates/rheon-core/src/hoeffding_tree_classifier.rs) — *Outputs:* [fields](OUTPUTS.md#hoeffding_tree_classifier)

Incremental decision tree classifier (Domingos and Hulten's Very Fast Decision Tree, VFDT) growing axis-aligned splits from per-feature Gaussian observers under a fixed memory cap.

Use `hoeffding_tree_classifier` on a `label` column with declared `classes` when decision boundaries are nonlinear or piecewise. Use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) when classes are well modeled by Gaussian moments or require exponential forgetting.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier), and output fields in [OUTPUTS.md](OUTPUTS.md#hoeffding_tree_classifier). It takes `label` instead of `targets`, refuses decay and hard windows, and interprets row weights as frequency weights.

#### The update

Each row routes from root (`x[f] <= threshold` left) to a leaf and predicts `class` and `p_<label>` strictly before learning. Each leaf tracks class weights `n_c` plus active Gaussian observers `(W, mean, S, min, max)` per `(feature, class)`. Leaf prediction uses class shares `n_c / Σ n` (`"majority"`), Gaussian naive Bayes once leaf weight reaches `nb_threshold` (`"naive_bayes"`), or whichever has higher prior leaf accuracy (`"adaptive"`, default). Every `grace_period` learned weight, each feature evaluates `n_splits` evenly spaced thresholds between observed min and max via Gaussian CDF splits under `"info_gain"`, `"gini"`, or `"hellinger"` (binary only):

```text
eps = sqrt(R^2 ln(1 / delta) / (2 W))        R = 1 ("gini"), log2(max(classes seen, 2)) (otherwise)
split when  G(best) - G(second) > eps   or   eps < tau
```

Setting `merit_preprune = True` includes a null split at merit `0.0`. All transcendentals (`erf`, `log`, `log2`, `exp`) route through pure-Rust `libm` for cross-platform bit-identical trees and saved states.

#### Example

**Separate a checkerboard boundary that linear and Gaussian classifiers miss.** Class `"a"` occupies opposite quadrants of `(x0, x1)` and class `"b"` occupies the remaining two:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a 2D quadrant checkerboard boundary over Gaussian features.
rng = np.random.default_rng(12)
n = 4_000
x0, x1 = rng.standard_normal((2, n))
kind = np.where((x0 > 0.35) == (x1 > 0.35), "a", "b")
df = pl.DataFrame({"x0": x0, "x1": x1, "kind": kind})

# Fit an incremental Hoeffding tree and measure accuracy on the last 1,000 rows.
tree = rp.spec.hoeffding_tree_classifier(
    "tree", features=["x0", "x1"], label="kind", classes=["a", "b"],
    grace_period=50.0, delta=1e-4,
)
scored = rp.ModelBank([tree]).fit_predict(df).unnest("tree").tail(1_000)
print(f"classed right, out-of-sample: {(scored['class'] == scored['kind']).mean():.3f}")
```

```text
classed right, out-of-sample: 0.994
```

#### Notes

**Memory cap and leaf observer management.** `max_state_bytes` defaults to `256 KB` (ceiling `64 MiB`). Splits pause whenever the tree structure alone would exceed the cap. After every split—and every `ceil(grace_period) * max(1, active_leaves)` learned rows while capped—eligible leaves rank by majority-class error weight (`total - max(counts)`). Only the highest-promise leaves keep Gaussian observers within the remaining budget. Leaves stopped by `max_share_to_split` or a winning null split stay permanently inactive. Cap-deactivated leaves keep stepping class counts and reactivate with fresh observers if their promise rises back into budget.

## Sequential tests and regimes

Five models monitor structural properties of a stream without fitting a regression target: testing a target's sign anytime, detecting correlation breaks, dating changepoints, inferring hidden regimes, and estimating self-exciting event intensities.

### `seqtest` — a sequential test of a sign, by betting

*API:* [`rheon.spec.seqtest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest) — *Rust:* [`seqtest.rs`](../crates/rheon-core/src/seqtest.rs) — *Outputs:* [fields](OUTPUTS.md#seqtest)

Anytime-valid sequential sign test by betting, accumulating evidence that remains calibrated whenever you stop and inspect it.

Use `seqtest` to monitor evidence continuously—for example, whether a column leans positive or whether one model beats another—and act the first time it crosses a threshold. Repeatedly peeking at a p-value inflates false positives, whereas the *e-process* maintained by `seqtest` stays valid at every row. Use [`rp.eval.seqtest`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.seqtest) for the same test on an in-memory frame, and [`rp.eval.compare_specs`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.compare_specs) to compare several specs in one table.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest), and output fields in [OUTPUTS.md](OUTPUTS.md#seqtest). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `weight`, `half_life`, and `lam` (all refused). Every non-zero row counts as one trial. Set a target to null to skip a row.

#### The update

Each target tracks the log-wealth of two gamblers betting on positive and negative signs respectively, staking the Krichevsky-Trofimov fraction implied by prior counts (and staking `0` whenever prior counts do not favor that side). Zero or null targets place no bet and increment no count:

```
s = sign(y)                    n⁺, n⁻: the signs counted before this row,  n = n⁺ + n⁻
b⁺ = max(0, (n⁺ − n⁻) / (n + 1))          b⁻ = max(0, (n⁻ − n⁺) / (n + 1))     the stakes
ln E⁺ ← ln E⁺ + ln(1 + b⁺ s)              ln E⁻ ← ln E⁻ + ln(1 − b⁻ s)
```

#### Example

**Cross the 5% threshold when a sign bias exists, and stay below when none exists.** Simulate a `54%`-positive column alongside a symmetric `50/50` column and print the first row where log-evidence reaches `ln 20`:

```python
import math

import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate one column with a small positive drift (54% positive) and one symmetric null column.
rng = np.random.default_rng(9)
n = 3000
pl.DataFrame({
    "edge": rng.normal(0.1, 1.0, n),                           # positive ~54% of rows
    "none": rng.normal(0.0, 1.0, n),                           # symmetric around zero
}).write_parquet("signs.parquet")

# Run seqtest and locate the first row where each column crosses log(20) (alpha = 0.05).
sign = rp.spec.seqtest("sign", targets=["edge", "none"])
out = pl.scan_parquet("signs.parquet").rheon.fit_predict([sign]).collect().unnest("sign")
for col in ("edge", "none"):
    passed = out.with_row_index("row").filter(pl.col(f"log_e_pos_{col}") >= math.log(20))
    when = f"at row {passed['row'][0]}" if passed.height else "never"
    print(f"{col}: the evidence first passes the 5% level {when}")
```

```text
edge: the evidence first passes the 5% level at row 324
none: the evidence first passes the 5% level never
```

#### See also

Guides and related tools:

- Interpret log-wealth thresholds in [Read a sequential test](how-to/read-a-sequential-test.md).
- Compare two bank specs row by row with `a` and `b` in [Compare two models](how-to/compare-two-models.md#read-the-comparison-on-every-row).
- [`rp.eval.seqtest`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.seqtest): bit-identical Polars expression over an in-memory frame.
- [`rp.eval.compare_specs`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.compare_specs): multi-spec evaluation table.

#### Notes

**Closed-form parity.** Whenever `max(0, …)` never binds on a side, wealth equals the Beta(½, ½) mixture `2ⁿ B(n⁺+½, n⁻+½) / π`, verified directly in the test suite alongside bit-for-bit parity with `rp.eval.seqtest`.

### `corrchange` — has the correlation structure changed?

*API:* [`rheon.spec.corrchange`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.corrchange) — *Rust:* [`corrchange.rs`](../crates/rheon-core/src/corrchange.rs) — *Outputs:* [fields](OUTPUTS.md#corrchange)

Structural-break tests for changes in pairwise feature correlations across three test designs (`"monitor"`, `"sequential"`, `"window"`).

Use `corrchange` to test whether correlations among feature columns shifted, selecting the test regime with `kind`. Use [`bocpd`](#bocpd--how-long-has-this-regime-lasted) to estimate regime run length for levels and spreads, and [`deco`](#deco--one-correlation-for-the-whole-matrix) to track a smoothly varying average equicorrelation.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.corrchange), and output fields in [OUTPUTS.md](OUTPUTS.md#corrchange). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `half_life` and `lam` (accepted only when `scalar=True`).

#### The update

Each `kind` answers a distinct structural-break question:

| `kind` | the question | reports | against | a change is found |
|---|---|---|---|---|
| `"monitor"` | was the correlation constant over a span? | on a span's last row | the span's own correlation | at the span's end, up to `window_rows` rows late, and reliably only where it falls well inside a span |
| `"sequential"` | has it left the level a stable history set? | on each row tested against the history, from the fourth on | a history of `window_rows` rows | as soon as it crosses a boundary |
| `"window"` | how big is the change? | on every row once both windows are full, `2·window_rows` rows in | the window before | as soon as the two windows differ |

Under `"monitor"` and `"sequential"`, the test statistic is the maximum over all feature pairs, adjusting `alpha` (`0.05` default) via `"bonferroni"` (`alpha / npairs`), `"holm"` (Holm-Bonferroni step-down), or `"none"`. Set `emit_n_flagged=True` to emit `n_flagged`, the count of pairs flagged at the adjusted level.

`kind="monitor"` implements the linearized closed-sample constancy test of Wied, Krämer, and Dehling (2012) over spans of `T = window_rows` rows. Standardizing each span to `x̃`, `ỹ` with correlation `ρ̂` and Bartlett long-run standard deviation `D̂` of `ξ`, each span's final row reports per pair:

```
ξ_t  = x̃_t ỹ_t − (ρ̂/2)(x̃_t² + ỹ_t²)
Q    = max_{1≤j≤T} |Σ_{t≤j} ξ_t| / (√T·D̂)
crit = the 1 − α quantile of Q's own law at T rows and bandwidth L
```

`crit` reads a pre-simulated Gaussian finite-sample table (correlation-invariant): the asymptotic Kolmogorov quantile minus `0.5826/√T` failed at `T ≤ 200` (flagging `20%` of stable spans when bandwidth reached half the span). Linearized partial sums of `ξ` share the same limit without the paper's raw `max_j (j/√T)·|ρ̂_j − ρ̂_T| / D̂`. That raw form fluctuates near `±1` at two rows and flagged `26%` of stable `100`-row spans at `ρ = 0.9`. A pair flags only if the matching CUSUM of `x̃² − ỹ²` (scale-ratio stability) stays below `crit`. Otherwise the flag is withheld as `scale_ratio_moved`.

`kind="sequential"` implements Wied and Galeano (2013). Each cycle treats `window_rows` rows as stable history (estimating `ρ̂_h` and `D̂`), then monitors up to `monitor_rows` subsequent rows before beginning a new history on a flag or cycle completion. On monitored row `k`, Fisher-transformed deviations use exact finite-sample variances:

```
V_k  = ((k−3)/√(m−3))·|atanh ρ̂_k − atanh ρ̂_h|·(1 − ρ̂_h²) / D̂     m = window_rows
stat = max over pairs of V_k / w((k−3)/(m−3))
w(b) = (1 + b)·(b/(1 + b))^γ               γ = boundary_gamma, 0 ≤ γ ≤ 0.49
```

Rows flag when `stat` exceeds `crit`. Whereas the paper's raw detector `(k/√m)·|ρ̂_k − ρ̂_h| / D̂` flagged `25%`–`33%` of null cycles immediately at `γ = 0.45`, this Fisher-scaled form holds empirical size at `0.05`–`0.07` across every `γ`.

Every `kind` accepts clock spans via `window_size` (and `monitor_span`) in place of row counts, testing each span at its actual row count and rescaling the window critical value to the current two window sizes.

`kind="window"` computes `‖vech(R_pre − R_post)‖₁` (or max absolute entry under `norm="linf"`) across two adjacent windows of `window_rows` rows, where `vech` stacks upper-triangle correlations of `R_pre` and `R_post`. It flags against either a permutation quantile or an explicit `crit`.

See *The long-run deviation*, *The monitor test*, *The sequential test*, and *The window test* in the docstring's Notes for critical values, `D̂`, and break dating.

#### Example

**Detect a correlation break soon after it starts.** Two series stay uncorrelated until row `2,200`, then jump to correlation `0.7`. `kind="sequential"` flags the break `86` rows later with zero false alarms beforehand:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two series switching from correlation 0.0 to 0.7 at row 2,200.
rng = np.random.default_rng(10)
n = 4000
rho = np.where(np.arange(n) < 2200, 0.0, 0.7)                 # correlation step at row 2,200
a, e = rng.standard_normal((2, n))
pl.DataFrame({"a": a, "b": rho * a + np.sqrt(1 - rho**2) * e}).write_parquet("break.parquet")

# Monitor sequentially (500 history rows + up to 1,000 monitored rows per cycle).
watch = rp.spec.corrchange(
    "watch", features=["a", "b"],
    kind="sequential",           # test each incoming row against stable history
    window_rows=500,             # 500-row baseline history
    monitor_rows=1000,           # up to 1,000 monitored rows per 1,500-row cycle
)
out = pl.scan_parquet("break.parquet").rheon.fit_predict([watch]).collect().unnest("watch")
for r in out.with_row_index("row").filter(pl.col("flag")).iter_rows(named=True):
    print(f"flag at row {r['row']}: stat {r['stat']:.2f} past crit {r['crit']:.2f}")
```

```text
flag at row 2286: stat 1.85 past crit 1.83
```

The break occurs inside the second cycle's monitoring phase (starting at row `2,000`) and triggers at row `2,286`, with zero flags in the first cycle or before the break.

#### See also

Guides and related models:

- Tune `boundary_gamma` (`γ` in `w(b)`) and group consecutive window flags in [Detect a break](how-to/detect-a-break.md#watch-the-features-correlations-with-corrchange).
- [`bocpd`](#bocpd--how-long-has-this-regime-lasted): posterior over regime run length.
- [`deco`](#deco--one-correlation-for-the-whole-matrix): continuously tracked matrix equicorrelation.
- [REGIMES.md](REGIMES.md): size and power benchmarks against the original papers.

#### Notes

**Exact diffusion critical values for `"sequential"`.** Rather than simulating quantile `q` for `γ > 0`, `corrchange` solves an absorbing-boundary diffusion PDE ([`boundary.rs`](../crates/rheon-core/src/boundary.rs)). Because solver time scales as `1/(1/2 − γ)` (seconds at `0.49`, hours near `1/2`), `boundary_gamma > 0.49` is refused.

**O(1)-in-window block merging and permutation cadence.** `kind="window"` merges exact block summaries (count, offset mean, and centered co-moments) via pairwise steps, reading only ~`p/2 + 3` boundary rows for `p` features with zero exit-subtraction drift. Storing each block's mean relative to an internal anchor preserves full precision even at level `1e8` with unit spread. Permutation redraws shuffle `2 * window_rows` pooled rows `n_perm` times every `permute_every_rows` reports (default `window_rows`), amortizing work to `n_perm * p**2` per row. Each quantile serves up to `permute_every_rows − 1` subsequent reports.

**Size and power benchmarks.** `"monitor"` stays at or below nominal `5%` size across spans and correlations ([Is the monitor the size its paper says?](REGIMES.md#2-is-the-monitor-the-size-its-paper-says), [And is it the power its paper says?](REGIMES.md#3-and-is-it-the-power-its-paper-says)). `"sequential"` holds `0.05`–`0.07` size across `boundary_gamma` on Wied and Galeano's design (where their Table 2 reached `0.174` at `0.45`) with critical values within `0.03` of Table 1 ([The sequential detector against its paper](REGIMES.md#9-the-sequential-detector-against-its-paper)). `"window"` flags at rate `alpha` per report, with a full window-length stretch containing a flag roughly one-third of the time (see *The window test* in the docstring's Notes).

### `bocpd` — how long has this regime lasted?

*API:* [`rheon.spec.bocpd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd) — *Rust:* [`bocpd.rs`](../crates/rheon-core/src/bocpd.rs) — *Outputs:* [fields](OUTPUTS.md#bocpd)

Bayesian online changepoint detection maintaining a full posterior distribution over current regime run length.

Use `bocpd` (Adams and MacKay 2007) to estimate how many rows have elapsed since the last structural break—answering "we are 40 rows into a new regime" rather than just firing a binary alert. Use [`corrchange`](#corrchange--has-the-correlation-structure-changed) for formal correlation-break tests, and a regression model's `emit_breaks` for breaks in linear coefficients.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd), and output fields in [OUTPUTS.md](OUTPUTS.md#bocpd). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `half_life` and `lam` (refused because the run-length posterior handles forgetting, controlled by expected run length `hazard_rows` or clock-time `hazard`).

#### The update

With constant per-row break hazard `H = 1/hazard_rows` and posterior predictive density `π_r` for run length `r`, `bocpd` runs Adams and MacKay's Algorithm 1:

```
growth:      P(r_t = r+1, x_{1:t}) = P(r_{t−1} = r, x_{1:t−1})·π_r·(1 − H)
changepoint: P(r_t = 0,   x_{1:t}) = Σ_r P(r_{t−1} = r, x_{1:t−1})·π_r·H
```

With clock-based `hazard` (`τ` in clock units, rows without a clock, or a duration like `"1h"` on temporal clocks), elapsed gap `d` introduces pre-row break probability `h = 1 − exp(−d/τ)`. Before reading the row, fraction `h` of every run's mass shifts to run length `0`, and Algorithm 1 then steps with `H = 0`. Thus `hazard_rows` assumes breaks occur per observation regardless of gap size, whereas `hazard` models breaks in continuous clock time. Under `hazard`, long gaps make breaks near certain and duplicate timestamps cannot start a run. On unit-spaced steps, the two match at `hazard_rows = 1/(1 − e^{−1/τ})` on every field except `p_change`, related by `p_rows = H + (1 − H)·p_clock`.

Setting `hazard_kind="neg_binomial"` models run length as negative binomial on `{k, k + 1, ...}` with shape `hazard_k >= 1` and per-row probability `hazard_p` in `(0, 1]`. Its hazard `H(r) = P(L = r + 1) / P(L >= r + 1)` equals `0` while `r + 1 < hazard_k` and approaches `hazard_p` as a regime ages. This reduces early false alarms, with `hazard_k = 1` recovering constant hazard `1 / hazard_p`.

Supplying `obs_var` (scalar or per-feature known variance) selects a per-feature normal-normal conjugate model using `mean_prior` and `covariance_prior` as the unknown mean's prior. When priors are omitted, `warm_rows` defaults to `2` regardless of dimension `d`. Without `obs_var`, unknown-covariance warm-up defaults to Kish count `9` (variance relative standard error `1/2`), plus more than `d + 1` rows under `covariance_type="full"` for positive definiteness. Mean-only warm-up defaults to `d + 2` rows.

Active runs are bounded by `max_state_bytes` (default `256 KB`, ceiling `64 MiB`) per group. Whenever pruning and folding leave more runs than the cap allows, lowest-mass runs are dropped (preserving run `0` and the heaviest run), matching the `prune_below` approximation.

#### Example

**Date a volatility regime shift via `run_mode`.** Spread quadruples at row `1,000`. `run_mode` pins the break to row `1,001` nine rows later even though `p_change` barely rises:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a series whose standard deviation jumps from 1.0 to 4.0 at row 1,000.
rng = np.random.default_rng(11)
n = 2000
scale = np.where(np.arange(n) < 1000, 1.0, 4.0)               # 4x spread jump at row 1,000
pl.DataFrame({"x": rng.standard_normal(n) * scale}).write_parquet("spread.parquet")

# Fit BOCPD and compute the inferred regime start index (row - run_mode).
runs = rp.spec.bocpd("runs", features=["x"], hazard_rows=500.0)    # expected run length 500 rows
out = pl.scan_parquet("spread.parquet").rheon.fit_predict([runs]).collect().unnest("runs")
out = out.with_row_index("row").with_columns(began=pl.col("row") - pl.col("run_mode"))   # inferred regime start
# Compare inferred break date against peak p_change right after the break.
found = out.filter((pl.col("row") >= 1000) & (pl.col("began") >= 1000)).row(0, named=True)
print(f"first row whose run began after the break: {found['row']}, dated to row {found['began']}")
for row in (1050, 1999):
    print(f"row {row}: the regime began at row {out['began'][row]}")
print(f"largest p_change on rows 1000 to 1049: {out['p_change'][1000:1050].max():.2f}")
```

```text
first row whose run began after the break: 1009, dated to row 1001
row 1050: the regime began at row 1001
row 1999: the regime began at row 1001
largest p_change on rows 1000 to 1049: 0.02
```

By row `1,009`, the posterior locks onto the new regime and dates its origin within one row of truth. Because no single wide-regime draw spikes `p_change`, read regime age from `run_mode`.

#### See also

Guides and related models:

- Tune `hazard`, priors, and `robust_beta` in [Choose a changepoint hazard](how-to/choose-a-changepoint-hazard.md).
- Read `run_mode` versus `p_change` in [Detect a break](how-to/detect-a-break.md#date-a-regime-with-bocpd).
- [`corrchange`](#corrchange--has-the-correlation-structure-changed): formal tests for correlation breaks.
- [`hmm`](#hmm--which-regime-are-we-in): fixed set of recurring latent regimes.
- [Two changepoint detectors on the same break](REGIMES.md#5-two-changepoint-detectors-on-the-same-break): side-by-side comparison of `bocpd` and `corrchange`.

#### Notes

**Reference parity.** At default `prune_below=1e-6` and `max_run=10,000`, the pruned run-length posterior and `p_change` match the unpruned `bayesian_changepoint_detection` package within the pruned-mass bound.

**Block-log optimization under `covariance_type="diag"`.** For two or more features, Student's t scale (`ln ψₙ`) and distance (`ln(1 + z²/νₙ)`) logarithms group into `8`-feature products, falling back per feature near overflow while caching `ln(π(κₙ+1)/κₙ)`. Output differs from elementwise sums only by floating-point rounding, within `8·2⁻⁵²·(1 + Σ|terms|)` of the log density. Single-feature and `"full"` specs are unaffected.

**Asymmetric step behavior.** On Adams and MacKay's finance benchmark (`a = 1, b = 1e-4, hazard = 250`, using `degrees_of_freedom_prior=2.0`, `covariance_prior=[2e-4]`, `hazard_rows=250.0`, `max_run=600`), a `10×` spread jump lifts `p_change > 0.5` within `10` rows. `run_mode` dates both step-up and step-down breaks within one row.

### `hmm` — which regime are we in

*API:* [`rheon.spec.hmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm) — *Rust:* [`hmm.rs`](../crates/rheon-core/src/hmm.rs) — *Outputs:* [fields](OUTPUTS.md#hmm)

Online Gaussian hidden Markov model filtering latent regime probabilities and stepping state moments and transitions one row at a time.

Use `hmm` to infer recurring latent regimes whose sequence persists across time via a learned transition matrix. Use [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments) when a column provides explicit class values. `hmm` runs the same Gaussian emission arithmetic unsupervised over hidden states.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm), and output fields in [OUTPUTS.md](OUTPUTS.md#hmm). Shared spec settings live in [What every spec takes](#what-every-spec-takes).

#### The update

Here *hidden state* means one of `n_components` regimes (distinct from bank state). `hmm` runs Hamilton's forward filter row by row from prior filtered probabilities `p`, emitting all fields except `coef` before learning the row. With state means `μ_l`, covariances `Σ_l`, and transition matrix `Π`:

```
p1_l   = Σ_k p_k·Π_kl                      the predicted state
f_l    = N(x | μ_l, Σ_l)                   the state's density
loglik = ln Σ_l p1_l·f_l                   the row's log-likelihood
p_l   ← p1_l·f_l / Σ                       the filtered state
```

Each row distributes weight `w·p_l` across states (summing to `w`). Transitions learn from decayed pairwise counts `N_kl` smoothed by Dirichlet pseudo-counts `τ_kl` (`transition_prior`, or `transition_prior · n_components · transition_kl` when `transition` is supplied so the prior centers on it):

```
N_kl ← λ N_kl                                    before the row reads Π
Π_kl = (N_kl + τ_kl) / Σ_l (N_kl + τ_kl)
ξ_kl = p_k(t−1)·Π_kl·f_l / Σ                     N_kl ← N_kl + w·ξ_kl
```

Each state tracks weight `W_l`, mean `μ_l`, and mean-form co-moments `M_l` using `ew_cov`'s Welford step (`δ = x − μ_l`, `a = W_l / (W_l + w·p_l)`, `b = w·p_l / (W_l + w·p_l)`):

```
M_l ← a·M_l + a·b·δδᵀ                            W_l ← W_l + w·p_l
```

Under `"tied"` or `learn = False`, `Σ_l = M_l + ω_l·I` using fading ridge `ω_l` from `precision_prior`. Under `"spherical"`, each state keeps a single isotropic variance `s_l` forgetting toward a scalar pooled prior via `prior_rows`.

**Partial learning and conjugate priors.** `params` accepts any subset of `"tmc"` (`"t"` transitions, `"m"` means, `"c"` covariances, or `""` to freeze all parameters). `'s'` is refused because initial state probabilities are uniform `1 / n_components`. With supplied `means` and `covs`, `means_weight` sets prior weight in rows (`1.0` default), and `covariance_prior`/`covariance_weight` specify conjugate covariance priors (mutually exclusive with `prior_rows`).

**Fixed-lag smoothing.** Setting `smooth_lag = L` (`≥ 1` learned row) buffers `L` likelihood vectors and emits `smoothed_state0 .. smoothed_state{K-1}` alongside `smoothed_for` (clock dtype) once `L` rows arrive. Under `embargo`, a single arriving row can release `0`, `1`, or many held rows, switching `smoothed_state<j>` to `List(Float64)` and `smoothed_for` to `List(<clock>)` (null when zero rows release). Smoothed posteriors never feed back into filtering. Backward steps use each lagged row's own `Π(z)` under `tvtp_coef` (stored in the ring) or the current learned matrix otherwise, anchored at the filter's forward posterior. Ring size (`8·K·(2·L + 2) + 16·L` bytes, plus `8·K²·L` under `tvtp_coef`) is validated upfront against `max_state_bytes` (`256 KB` default, `64 MiB` ceiling, bounding the smoother alone).

**Stabilized covariance forgetting (`"full"`, `"diag"`, `"spherical"` with `learn = True`).** Plain exponential forgetting lets an unvisited state's covariance collapse onto its next single observation, preventing returning regimes from being recognized. Instead, `hmm` uses stabilized forgetting (Kulhavý and Zarrop, "On a general concept of forgetting", Int. J. Control 58(4), 1993) toward a prior target `Ψ` worth `P₀ = prior_rows` rows (default equal to feature count):

```
W_l ← λ·W_l                                      the row's decay, before the read
Σ_l = (W_l·M_l + P₀·Ψ) / (W_l + P₀)
```

As `W_l → 0`, the state smoothly reverts to broad prior `Ψ` (matching scikit-learn QDA's `reg_param = P₀ / (W_l + P₀)` without decay). Under `"full"`, `Ψ = diag(√ψ)·R·diag(√ψ)` is the pooled within-state covariance (Friedman's 1989 regularized discriminant analysis, matching `"tied"` and `BayesianGaussianMixture`'s `covariance_prior`), preserving shared cross-feature correlations that a diagonal target shrinks away. Under `"diag"` the target is `diag(ψ)`, and under `"spherical"` it is `ψ·I`.

The shared scale `ψ` and pooled correlation `R` track Huber-winsorized deviations (clipped at `√(c·ψ_i)`) at `10×` the model half-life from the seeded pooled covariances:

```
e_i  = Σ_l p_l·(x_i − μ_li)²,   E_ij = Σ_l p_l·(x_i − μ_li)·(x_j − μ_lj)
r_i  = min(1, √(c·ψ_i / e_i))                     c = 5.646
V   ← λ^(1/10)·V + w
s_i ← s_i + (w/V)·(r_i²·e_i / κ − s_i)            κ = 0.96862
S_ij ← S_ij + (w/V)·(r_i·r_j·E_ij / κ − S_ij)     under "full"
ψ_i  = max(s_i, 2⁻¹⁰⁰·max_j s_j)                 precision_prior where every s_i is 0
R_ij = V/(V + P₀)·S_ij / √(ψ_i·ψ_j)
```

With clip `c = a²` (`a = 2.3761`, retaining `95%` Gaussian efficiency) and consistency factor `κ = E[min(Z², c)]`, `rᵢ·(xᵢ − μᵢ)` limits single-row influence to `c·ψ` per feature. Winsorized correlation stays within `0.0015` of normal, slowing genuine scale shifts to at most `1 + (c/κ − 1)·w/V` per row. Factor `V/(V + P₀)` keeps `R` strictly positive definite (minimum eigenvalue at least `P₀/(V + P₀)`) even after gaps empty `V`. Reading `V` from the last learned row keeps zero-weight rows from distorting `R`.

Accuracy across `10` seeds of `4,000` rows (two regimes, `d` features equicorrelated at `0.8`, contrast `(1, −1, 1, …)`, true-state seed, mean and worst accuracy):

| stream | `h` | decaying ridge | `diag(ψ)` | pooled `Ψ` |
|---|---|---|---|---|
| `d` 8, separation 0.2 | 30 | 0.548 (0.466) | 0.510 (0.428) | 0.926 (0.915) |
| `d` 8, separation 0.2 | 60 | 0.867 (0.588) | 0.621 (0.554) | 0.940 (0.930) |
| `d` 16, separation 0.15 | 60 | 0.591 (0.556) | 0.521 (0.427) | 0.926 (0.915) |
| `d` 4, correlation 0 | 30 | 0.764 (0.587) | 0.899 (0.872) | 0.899 (0.869) |

On steady streams (`h = 400`), all three agree within `0.004`. For a regime returning for `300` rows after `20` half-lives absent (`d = 4`, separation `0.35`), recovery hit `0.16` (ridge), `0.38` (`diag(ψ)`), and `0.97` (pooled) at `h = 30`. At `h = 100`, those reached `0.02`, `0.94`, and `0.98`. A single `(1000, 1000)` outlier on unit-variance data pushed unclipped `ψ` to `500` versus `0.95` with clipping.

**Supplied `means` and `covs` as per-state priors.** When covariances `G_l` are provided, each state forgets toward its own rescaled matrix:

```
Σ_l  = (W_l·M_l + P₀·diag(√ψ)·G_l·diag(√ψ)) / (W_l + P₀)
e_i  = Σ_l p_l·(x_i − μ_li)² / G_l,ii             in units of the given variances
```

Starting `s` at `1` reads `G_l` verbatim on row `1` while letting `ψ` adapt to global variance drift. On zero-mean regimes differing only in correlation (`0.1` vs `0.8`), learning accuracy rose from `0.79` under `diag(ψ)` to `0.98` with per-state `G_l` ([REGIMES.md](REGIMES.md#1-does-hmm-recover-the-stream-that-made-it)). Because `G_l` carries weight `prior_rows` permanently, swapped wrong-shape priors hurt recovery (`14/24` vs `24/24` returns, `9%` worse steady-state posteriors). Identical scalar-multiple identity matrices fall back to the pooled target, while distinct diagonal variances keep their shape. Measuring in given-variance units protects tiny variances where a plain `2^-100` `psi` floor would lift entries `2^100` below the largest. Across `144` returning-regime runs (`20`–`500` half-lives absent, checked against hmmlearn's oracle forward filter), stabilized priors recovered `136/144` under `"full"` (vs `60/144` for decaying ridge) and `136/144` under `"diag"` (vs `108/144`).

**Cholesky-factor fast path (`d ≥ 13`, `covariance_type = "full"`).** Below `13` features, each state stores co-moments and re-factors in `d³` time. At `13` or more features, each state stores its Cholesky factor `s·L·Lᵀ` (`s ∈ [1/4, 1]`), stepping via `O(d²)` plane rotations against cached prior `F = diag(√f)·R_f·diag(√f)`. Here `R_f` equals `I` for `diag(ψ)` or `G_l`'s shape when given. States refactor whenever any `f_i` drifts past `1/16` from its target or cumulative `w/V` moves reach `1/64`:

```
Σ_l    = s·L·Lᵀ = (W_l·M_l + F) / (W_l + P₀)
f_i   ← λ·f_i                                     every row, with W_l
f_i   ← (1 + 1/32)·P₀·ψ_i, R_f ← R                when any f_i leaves [15/16, 17/16]·P₀·ψ_i
s'     = s·(W_l + P₀) / (W' + P₀)                 the row learned
L'L'ᵀ  = L·Lᵀ + (a·w·p_l) / ((W' + P₀)·s')·δδᵀ    by plane rotations
```

Under `diag(ψ)`, quadratic forms stay within factor `16/15` of the exact recursion. Under the pooled target, feature scales stay within `√(1 ± 1/16)`. On `a·aᵀ + 0.3·I` correlated states (`13`–`20` features, `h = 30`), posteriors differed up to `0.27` over `200` rows (`0.33` nats log-density, vs `0.050` under `diag(ψ)`), shrinking to `0.009` by `2,000` rows. Refactors fire roughly every `1.5·(1/16)·h / ln 2` rows (`7` at `h = 50`, `68` at `h = 500`). On arm64 (`2` states, `13`–`32` features), the factor form runs at `1.12`–`1.26×` exact-form time at `h = 20`, `0.84`–`0.97×` at `h = 50`, and `0.57`–`0.83×` at `h = 500`–`1,000`. Relative to the older decaying ridge, stabilized priors take `0.95`–`1.2×` runtime, and pooled targets plus winsorized scale add `1.11×` (`d = 4`), `1.15×` (`d = 12`), and `1.12`–`1.19×` in factor form (`h = 1,000`).

#### Example

**Beat an oracle nearest-center rule by learning regime persistence.** Two overlapping blobs switch with probability `0.005` per row. `hmm` achieves `92%` state accuracy versus `85%` for the nearest true center:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a sticky two-state Markov chain (0.5% switch chance) over two overlapping blobs.
rng = np.random.default_rng(12)
n = 6000
state = np.zeros(n, dtype=int)
for i in range(1, n):                                         # 0.5% per-row regime switch probability
    state[i] = 1 - state[i - 1] if rng.random() < 0.005 else state[i - 1]
centers = np.array([[-0.75, -0.75], [0.75, 0.75]])            # overlapping unit-variance blobs
xy = centers[state] + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "truth": state}).write_parquet("states.parquet")

# Filter online and compare against an oracle nearest-center rule over the last 5,000 rows.
hidden = rp.spec.hmm("hidden", features=["x", "y"], n_components=2, precision_prior=1e-2,
                     warm_rows=500, half_life=float("inf"))
rows = pl.scan_parquet("states.parquet").rheon.fit_predict([hidden]).collect().unnest("hidden").tail(5000)
right = (rows["state"] == rows["truth"]).mean()               # account for arbitrary state numbering
nearest = ((rows["x"] + rows["y"] > 0).cast(pl.Int64) == rows["truth"]).mean()   # oracle nearest true center
print(f"rows in their true state: the filter {max(right, 1 - right):.2f}, the nearest true center {nearest:.2f}")
```

```text
rows in their true state: the filter 0.92, the nearest true center 0.85
```

Because `hmm` carries prior evidence through its learned transition matrix, isolated draws landing closer to the other cluster do not flip the inferred state.

#### See also

Guides and related models:

- Set sticky transition priors and guard against outliers in [Keep `hmm` states on their regimes](how-to/keep-hmm-states-on-their-regimes.md).
- [`ew_class`](#ew_class--gaussian-classification-on-ew_cov-moments): supervised Gaussian classes with explicit class values.
- [`kmeans`](#kmeans--exponentially-weighted-k-means): seeding initialization (`init`) shared with `hmm`.
- [`bocpd`](#bocpd--how-long-has-this-regime-lasted): posterior over regime duration rather than recurring states.

#### Notes

**Reference parity.** Per-row filtered posteriors and consecutive-state joints match an independent reference built from hmmlearn's `GaussianHMM` and scipy Gaussian densities, and seeding matches scikit-learn as in `kmeans`. See [Does `hmm` recover the stream that made it?](REGIMES.md#1-does-hmm-recover-the-stream-that-made-it) for recovery rates under both data seeding and supplied covariances.

### `hawkes` — how much does each event excite the next?

*API:* [`rheon.spec.hawkes`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes) — *Rust:* [`hawkes.rs`](../crates/rheon-core/src/hawkes.rs) — *Outputs:* [fields](OUTPUTS.md#hawkes)

Multivariate self-exciting Hawkes point process estimating each node's base rate and cross-excitation kernel weights in closed form.

Use `hawkes` on bursty event streams—trades, messages, failures—where arrivals temporarily boost subsequent arrival rates. Each target column represents a node, and positive values mark events of that magnitude (`1` for a single event, or a count/mark). Every row emits each node's expected intensity (events per clock unit) evaluated immediately before the row's events from prior history.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes), and output fields in [OUTPUTS.md](OUTPUTS.md#hawkes). Shared spec settings live in [What every spec takes](#what-every-spec-takes), except `features` (refused). Row weight acts strictly as an inclusion indicator (`> 0` learns, `0` skips): zero-weight rows do not advance clocks, enter windows, or add to `weight_sum`, while still reading pre-row intensity.

#### The update

Let `R_ju` be node `j`'s decayed excitation at kernel decay `β_u`, `φ = (1, R)`, and `λ_i = θ_iᵀ φ`. Over clock step `d`, `f = λ` is the decay factor (`γ = ln 2 / half_life`):

```
R_ju ← e^(−β_u d) R_ju      b ← f b      Q ← f Q      G₀₀ ← f G₀₀ + (1 − f) / γ
each node j with an event of mark m_j, from R before the row's events:
b_j ← b_j + m_j φ           Q_jl ← Q_jl + m_j m_l       R_ju ← R_ju + m_j β_u
G₀ₐ = (β_a b_j(a)[0] − R_a) / (β_a − γ)
Gₐᵦ = (β_a b_j(a)[b] + β_b b_j(b)[a] + β_a β_b Q_j(a)j(b) − R_a R_b) / (β_a + β_b − γ)
θ_i = G⁻¹ b_i
```

`θ_i` solves the exponentially weighted least-squares contrast `Σ_i ∫ λ_i² dt − 2 ∫ λ_i dN_i`. Because `G` reconstructs from `b` and `Q`, state stores `8 (k + D (1 + k) + D (D + 1) / 2 + 2)` bytes for `D` nodes and `k = D U` kernels. That totals `64` bytes for `1` node and `2` decays, or `200` bytes for `2` nodes and `3` decays.

#### The kernels, and a temporal clock

Specify kernels either as decay rates per clock unit (`kernel_decays=[1.0, 5.0]`) or half-lives (`kernel_half_lives=[0.5, 2.0]`, where `β = ln 2 / half-life`). On temporal clocks, pass half-lives as durations alongside `window_size` and `gap_cap` (for example, `kernel_half_lives=["500ms", "2s"]`, `window_size="5m"`, `gap_cap="1h"`). Temporal clocks convert nanosecond differences to seconds, agreeing bit-for-bit with an equivalent numeric-second clock on exact binary fractions (like quarter seconds) and within `1e-13` otherwise. **On temporal clocks, output rates are always per second** (matching `holt`'s trend): `intensity` and `mu` are events per second, while branching ratios `alpha` are dimensionless counts. Term names preserve the input convention (`alpha_<j>_beta2` for decays, `alpha_<j>_h500ms` for half-lives).

#### Example

**Recover true Hawkes base rate and branching ratio online.** Simulate one node via Ogata's thinning (`mu = 0.5`, `α = 0.6`, `β = 2`) and compare fitted coefficients to truth:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a 1-node Hawkes process (mu=0.5, alpha=0.6, beta=2.0) by Ogata thinning.
rng = np.random.default_rng(3)
t, excite, times = 0.0, 0.0, []
while t < 5_000.0:
    # Draw next candidate arrival from current upper-bound intensity.
    bound = 0.5 + excite
    step = rng.exponential(1 / bound)
    excite *= np.exp(-2.0 * step)
    t += step
    # Accept candidate proportional to exact decayed intensity.
    if rng.uniform() * bound <= 0.5 + excite:
        times.append(t)
        excite += 0.6 * 2.0
pl.DataFrame({"t": times, "event": 1.0}).write_parquet("events.parquet")

# Fit least-squares Hawkes with known kernel decay and no forgetting.
model = rp.spec.hawkes(
    "h", targets=["event"], kernel_decays=[2.0], clock="t", half_life=float("inf"), gap_cap=1e9
)
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("events.parquet"))

# Compare learned base rate (mu) and branching ratio (alpha) against ground truth.
coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
print(f"mu: true 0.50, found {coef['mu']:.2f}")
print(f"alpha: true 0.60, found {coef['alpha_event_beta2']:.2f}")
```

```text
mu: true 0.50, found 0.51
alpha: true 0.60, found 0.59
```

#### See also

Related event and regime models:

- [`bocpd`](#bocpd--how-long-has-this-regime-lasted): posterior age of the current regime.
- [`seqtest`](#seqtest--a-sequential-test-of-a-sign-by-betting): anytime-valid evidence comparing event rates or signs.

#### Notes

**Parity with `tick`.** `hawkes` minimizes `tick`'s `ModelHawkesSumExpKernLeastSq` contrast (up to division by event count). Coefficients agree within `4e-14` of the largest term across `1`–`3` nodes and `1`–`3` decays on full-history and hard-window fits. Decayed fits (absent from `tick`) are verified directly against explicit pairwise event sums.

**Identification gate (`not_identified`).** Identical-timestamp nodes make `G` ill-conditioned (near `1e14`), and unexcited nodes yield zero columns in `G`. Intensities withhold as `withheld_reason = "not_identified"` whenever a diagonally scaled pivot of `G` falls below `1e-10`. Under hard windows, intensities withhold identically whenever a node holds zero prior events (tracked via exact event counts, zeroing cleared sums on last-event exit).

**Event windows and clock windows.** `window_events = W` keeps the last `W` event rows, and `window_size = D` keeps events in `(T − D, T]` (mutually exclusive). `window_size` accepts numeric clock units, row counts without a clock, or durations, observing quiet intervals without distorting exposure. Exiting rows reverse their exact contribution via two-block excitation sums without growing-exponential rescaling. Subtracting a mark rounds near `ε` times its square, so sums rebuild from the ring whenever an exiting squared mark exceeds `2^25` times the node's remaining sum. That removes all drift from a `1e8` mark (which otherwise skewed intensities up to `6.9×`). Storing inter-row gaps rather than cumulative float timestamps preserves small `0.25` steps even past `1e16` (`1e16 + 0.25` rounds to `1e16`). Hard-window fits match `tick` within `1e-14`.

**Window boundary (`closed`).** Eviction uses exact raw timestamps matching Polars' `rolling_*_by(closed=)`: `closed = "right"` (default) keeps `(T − D, T]` (dropping age `D`), `closed = "both"` keeps `[T − D, T]`, and `"left"`/`"none"` are refused.

**Window weights.** Under a window, `weight_sum` and `min_weight` reflect event-row weights prior to the current row's eviction (matching pre-decay weights). Non-event rows are neither stored nor counted. Ensure `min_weight` does not exceed the maximum weight a window can hold.

**Memory bounds (`max_state_bytes`).** Window rows take `8 (2 + D + k)` bytes (`40` bytes for `1` node, `2` decays), plus `32` bytes per timestamp under `window_size`. With `window_events`, state validates upfront against `max_state_bytes` (`256 KB` default, `64 MiB` ceiling), warning past half and refusing past the cap. Default `256 KB` holds ~`6,551` rows (`1` node, `2` decays) or `3,273` (`2` nodes, `3` decays). With `window_size`, live bytes are checked per row: warning once past half and stopping with an error before exceeding the cap. Specs exceeding the cap with zero events are refused upfront.

## Bandits and anomaly detection

Three models recommend contextual actions or evaluate how anomalous each incoming row looks relative to recent history. Randomized policies and tree ensembles draw from a counter-based Philox4x64-10 PRNG keyed by `(seed, group)`, guaranteeing identical draws across chunking boundaries, save and resume, and operating systems.

### `bandit` — linear contextual bandits

*API:* [`rheon.spec.bandit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit) — *Rust:* [`bandit.rs`](../crates/rheon-core/src/bandit.rs) — *Outputs:* [fields](OUTPUTS.md#bandit)

Disjoint linear contextual bandit over a logged `(arm, reward)` stream supporting LinUCB (`policy="linucb"`), linear Thompson sampling (`policy="lints"`), and linear epsilon-greedy (`policy="epsilon_greedy"`). Every row is predicted strictly before learning its logged `(arm, reward)`. Rows with null `arm`, null `reward`, or weight `0` still emit recommendations without modifying any arm's fit.

#### Update rule

Each arm `a` maintains exponentially decayed Gram moments beside a non-decaying ridge prior (discounted LinUCB, Russac, Vernade, and Cappé 2019). With context `z = [1, x]` (or `x` when `fit_intercept=False`), decay `λ`, and `g_a` the accumulated decay since arm `a` was last logged:

```text
A_a = ridge · I + g_a · D_a,     theta_a = A_a⁻¹ (g_a · d_a)
width_a = √(zᵀ A_a⁻¹ z)                      at most ‖z‖ / √ridge
LinUCB:          score_a = zᵀ theta_a + alpha · width_a
LinTS:           score_a = zᵀ theta~_a,   theta~_a ~ N(theta_a, alpha² · A_a⁻¹)
epsilon_greedy:  score_a = zᵀ theta_a
```

Each row reads `g_a` decayed across the incoming step so clock gaps widen exploration before choosing an arm. Afterward, every arm decays `g_a ← λ · g_a`, and any positive-weight row with logged `(arm, reward) = (a*, r)` updates its arm:

```text
D_a* ← g_a* · D_a* + w · z zᵀ,   d_a* ← g_a* · d_a* + w · r · z,   g_a* ← 1
weight_sum ← λ · weight_sum + w
```

#### Notes

**Prior reversion under forgetting.** Unlogged arms decay smoothly back to their fresh prior (mean `0`, width `‖z‖ / √ridge`). Decaying the ridge prior alongside data would double unlogged arm widths every two half-lives until overflow. Each arm's Cholesky factor of `A_a` is cached while `g_a` is unchanged and rebuilt from `(D_a, d_a, g_a)` on load for bit-identical resume, taking `O(d³)` per arm under decay and `O(d²)` without decay. Widths exceeding `‖z‖ / √ridge` from near-singular rounding clamp to that bound. Because `ridge` sits on the unnormalized sum scale, rescaling row weights changes effective regularization just like `rls`.

**Random draw indexing.** `"lints"` and `"epsilon_greedy"` index Philox draws by prior positive-weight learned rows plus preceding unlearned positive-weight evaluation rows (in `predict` or under `embargo`). That guarantees fresh draws per decision and exact `p_arm`, while zero-weight rows share the next row's draw.

**Weights and warm-up.** `weight_sum` tracks decayed weight across all positive-weight rows, whereas `min_weight` checks only decayed weight from rows with observed rewards that actually stepped an arm.

**Cross-platform determinism.** With no decay, IEEE arithmetic and `sqrt` produce bit-identical outputs on every platform. Under decay, platform `λ` math keeps results identical to the last bits.

**Outputs.** Emits `arm` (`Enum` of `arms`), `score`, per-arm `score_<arm>` in `arms` order, `p_arm` (only for `policy="epsilon_greedy"`), `weight_sum`, `settled_frac`, `withheld_reason`, and flattened per-arm `coef` (`[intercept] + features`, indexed by `(arm, term)` in `rp.spec.coef_index`).

**State budget.** `max_state_bytes` (`256 KiB` default, `64 MiB` ceiling) is checked upfront against per-group state, storing each arm's upper triangle of `D_a`, `d_a`, `g_a`, plus its cached factor upper triangle, `R⁻ᵀ g_a d_a`, and cached `g_a`.

### `half_space_trees` — streaming Half-Space Trees anomaly detection

*API:* [`rheon.spec.half_space_trees`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.half_space_trees) — *Rust:* [`hst.rs`](../crates/rheon-core/src/hst.rs) — *Outputs:* [fields](OUTPUTS.md#half_space_trees)

Unsupervised streaming Half-Space Trees anomaly detector (Tan, Ting, and Liu 2011) over bounded numeric features. An ensemble of `n_trees` full binary trees of depth `height` is drawn once from Philox over feature `limits` (defaulting unspecified features to `(0.0, 1.0)`).

#### Update rule

Each node tracks reference-window mass `r` and latest-window mass `l`. On row `x`, every tree `t` descends to the first node with `r < 0.1 · r_root` or depth `height`, contributing `r · 2^depth` to the raw mass score:

```text
score(x) = 1 - (sum_t r_t(x) · 2^{depth_t(x)}) / (n_trees · r_root · (2^{height+1} - 1))
```

Positive-weight rows add `w` to `l` along every root-to-leaf path. Every `window_rows` positive-weight rows, the latest mass profile replaces the reference profile (`r ← l`, `l ← 0`).

#### Notes

**First tumbling window.** Until the first `window_rows` learned rows finish, no reference mass profile exists and scores emit null with `withheld_reason = "below_warm_rows"`.

**Weight-scale invariance and River parity.** Because both the threshold `0.1 · r_root` and denominator `n_trees · r_root · (2^{height+1} - 1)` scale with `r_root`, uniform weight scaling leaves `score` invariant. At unit weights, scores match River's `HalfSpaceTrees` bit-for-bit on identical trees.

**Compact saved state.** Split features and thresholds reconstruct deterministically from `(seed, group, spec name, limits)` on restore, storing only mass arrays `l`/`r` and counters. `max_state_bytes` defaults to `256 KiB` (ceiling `64 MiB`). The default `10`-tree, height-`8` forest takes `81,785` bytes, while taller forests need a larger cap.

### `random_cut_forest` — Robust Random Cut Forest anomaly detection

*API:* [`rheon.spec.random_cut_forest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.random_cut_forest) — *Rust:* [`rcf.rs`](../crates/rheon-core/src/rcf.rs) — *Outputs:* [fields](OUTPUTS.md#random_cut_forest)

Unsupervised streaming Robust Random Cut Forest anomaly detector (Guha et al. 2016) with optional shingling (`shingle_size >= 1`). Unlike Half-Space Trees, it needs no prior feature bounds: each tree keeps a FIFO ring of up to `tree_size` points partitioned by bounding-box-proportional random cuts.

#### Update rule

Every internal node enforces strict cut separation (`left <= cut < right`). Before mutating the forest, each query `x` computes the collusive displacement (CoDisp) that inserting `x` would induce:

```text
CoDisp_t(x) = max_{u on path from x to root}  mass(sibling(u)) / mass(u)
score(x)    = (1 / n_trees) · sum_t CoDisp_t(x)
```

On rows of weight `1`, each tree then inserts `x` via counter-based Philox cuts and evicts its oldest point once size exceeds `tree_size`.

#### Notes

**Evict-after-score and 0/1 weights.** Evaluating CoDisp prior to eviction guarantees `ModelBank.predict` matches the next `fit_predict` row identically and zero-weight rows leave forest state byte-identical. Because trees count discrete points rather than continuous weights, usable row weights must be `0` or `1`, and any other weight is refused naming the row.

**Shingling and memory cap.** Setting `shingle_size > 1` concatenates the last `shingle_size` consecutive rows into a `(k · shingle_size)`-dimensional vector. Session boundaries and gaps past `gap_cap` clear the shingle buffer and withhold scores with `withheld_reason = "below_warm_rows"` until `shingle_size` consecutive rows accumulate. `max_state_bytes` defaults to the larger of `256 KiB` and the default forest footprint at the spec's width (ceiling `64 MiB`), so the default forest always builds.
