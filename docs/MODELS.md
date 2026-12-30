<!-- kind: reference -->
# Models

This page indexes all sixty-six models a spec can name across seven family pages: [Regression models](models/regression.md), [Forecasting, kernels, and trees](models/forecasting-and-trees.md), [Covariance, moments, and dependence](models/covariance-and-moments.md), [Volatility, distributions, and sketches](models/volatility-and-distributions.md), [Clustering and classification](models/clustering.md), [Sequential tests and regimes](models/regimes.md), and [Bandits and anomaly detection](models/bandits-anomalies.md). Use it for shared notation, stream parameters, warm-up gates, and memory caps. Each model's keyword arguments, defaults, and input refusals live in its docstring, and its output fields are listed in [OUTPUTS.md](OUTPUTS.md).

**All model equations share one notation.** A symbol in this table keeps the same meaning in every entry listed under *used by*. Each model entry defines any extra symbols right beside its own equations:

| symbol | what it is | used by |
|---|---|---|
| $z$ | feature vector $[1, x]$ when `fit_intercept=True`, or $x$ without an intercept | the linear models |
| $w$, $W$ | the current row's weight ($w$) and the decayed weight accumulated before the row ($W$) | every model |
| $`\lambda`$ | the per-row decay factor $`0.5^{\Delta\text{clock} / \text{half\_life}}`$, or $`\text{lam}^{\Delta\text{clock}}`$ when the spec gives `lam=`. Here $`\Delta\text{clock}`$ is the clock step since the previous row that counted (not skipped and with weight above `0`), capped at `gap_cap` or replaced by `session_gap` at a session boundary ([Time and decay](explanation/time-and-decay.md)) | every model that decays |
| $S_j$, $\eta_j$ | running weighted means of $z z^\top$ and $z y_j$ for target $j$, from which least-squares models solve their coefficients | `ewridge`, `huber`, `quantile`, `ar` |
| $e$ | the row's out-of-sample residual: $y$ minus the prediction made before learning the row | `huber`, `quantile` |
| $\omega$ | a fading ridge (`precision_prior`) added to a covariance, fading like `ew_cov`'s prior so the model can predict classes or states from the first row | `ew_class`, `hmm` under `"tied"` or `learn = False` |
| $P_0$, $\psi$ | a non-fading prior that a covariance decays toward: `prior_rows` rows of weight at the pooled within-state covariance under `"full"`, or pooled variances $\psi$ under `"diag"` and `"spherical"` (or each state's given covariance when `covs` is supplied) | `hmm` under `"full"`, `"diag"`, and `"spherical"` with `learn = True` |

Without a `clock` column, each row advances the clock by one unit. Models store their running sums as decayed means, decayed sums, or centered second moments. See [The running sums that decay](explanation/time-and-decay.md#the-running-sums-that-decay) for which form each model keeps and why.

## The models at a glance

rheon's sixty-six models fall into seven families, each answering a different question about a stream. Each model name links to its builder's API reference (keywords and defaults), and *entry* jumps to its full entry on its family page. For guidance on picking a starting model, see [Choose a model](how-to/choose-a-model.md).

| model | learns by | what it is |
|---|---|---|
| **[Regression models](models/regression.md)** | | predict a numeric target from features using least squares, filtering, robust losses, gradient steps, GLMs, or monotone calibration |
| [`ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) · [entry](models/regression.md#ewridge--exponentially-weighted-ridge-regression) | solve | exponentially weighted ridge regression; solves grids of ridge values and feature sets from shared running sums at minimal extra work |
| [`rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls) · [entry](models/regression.md#rls--recursive-least-squares) | solve | recursive least squares in numerically stable square-root form |
| [`lasso`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso) · [entry](models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) | solve | lasso and elastic-net regularization path with online penalty selection |
| [`kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) · [entry](models/regression.md#kalman--random-walk-β-dynamic-linear-model) | filter | Kalman filter whose coefficients drift as random walks, with EKF/UKF nonlinear observations and fixed-lag smoothing |
| [`huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber) · [entry](models/regression.md#huber--robust-regression) | reweight | robust Huber regression that down-weights rows with large residuals |
| [`quantile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile) · [entry](models/regression.md#quantile--robust-regression) | reweight | quantile regression targeting the conditional `tau` quantile of each target |
| [`expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile) · [entry](models/regression.md#expectile--expectile-regression) | reweight | asymmetric least-squares expectile regression weighting positive residuals by `tau` and negative ones by `1 - tau`, exact over a row or clock window |
| [`sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd) · [entry](models/regression.md#sgd--stochastic-gradient-descent) | step | stochastic gradient descent supporting squared, Huber, quantile, ε-insensitive, Poisson, and logistic losses |
| [`pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa) · [entry](models/regression.md#pa--passive-aggressive-regression) | step | passive-aggressive regression with closed-form per-row steps and no learning rate to tune |
| [`ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl) · [entry](models/regression.md#ftrl--online-logistic-regression) | step | FTRL-proximal regression (logistic by default) with an L1 penalty that drives weak coefficients to exact zero |
| [`fm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.fm) · [entry](models/regression.md#fm--factorization-machines) | step | factorization machine, plain or field-aware: a linear fit plus a weight for every pair of features from their latent vectors, by one gradient step a row |
| [`glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm) · [entry](models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) | step | online Poisson, Gamma, binomial (logit, probit, complementary log-log), Tweedie, negative binomial and inverse Gaussian regression via per-row Newton steps on the likelihood for counts, positive amounts, proportions, and zero-inflated totals |
| [`tobit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tobit) · [entry](models/regression.md#tobit--censored-regression) | step | censored regression of a target recorded only up to a lower limit, an upper one, or both, at given values or per-row limit columns, fitted in one pass on the Tobit likelihood's sums; predicts the recorded mean and reports the latent mean and the probability of a limit |
| [`isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic) · [entry](models/regression.md#isotonic--a-monotone-function-of-one-feature) | solve | monotone isotonic regression of each target on one feature maintained by local pool-adjacent-violators repair; matches scikit-learn's `IsotonicRegression` on identical rows (scikit-learn pools values within `1e-15`, whereas this model pools equal values only) |
| **[Forecasting, kernels, and trees](models/forecasting-and-trees.md)** | | forecast a target from its own past or fit nonlinear curves and threshold splits |
| [`holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt) · [entry](models/forecasting-and-trees.md#holt--holts-linear-trend) | step | Holt's linear trend and seasonal Holt-Winters baseline using no external features |
| [`ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar) · [entry](models/forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past) | solve | AR(p) autoregression per target solved by least squares over internal lags plus optional features, matching `AutoReg` without decay |
| [`sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima) · [entry](models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) | step | online seasonal ARIMA with exogenous features (SARIMAX): exact differencing, conditional-likelihood initialization held until standard errors shrink, then recursive prediction error |
| [`vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar) · [entry](models/forecasting-and-trees.md#vector_ar--a-vector-autoregression-with-granger-tests) | solve | joint VAR(p) vector autoregression across multiple targets with per-row Granger causality tests and bank-level impulse responses; matches statsmodels' `VAR` without decay |
| [`krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) · [entry](models/forecasting-and-trees.md#krls--online-kernel-regression) | solve | online kernel ridge regression (RBF, Laplacian, polynomial, or linear) using ALD sparsification or an exact sliding window matching scikit-learn's `KernelRidge` |
| [`knn_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.knn_regressor) · [entry](models/forecasting-and-trees.md#knn_regressor--nearest-neighbors-over-a-window) | solve | k nearest neighbors regression over a row or clock window, each feature at the window's own scale, by a weighted mean or a radial basis interpolant through the neighbors; matches scikit-learn's `KNeighborsRegressor` on the window's rows and scipy's `RBFInterpolator(neighbors=k)` |
| [`hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor) · [entry](models/forecasting-and-trees.md#hoeffding_tree_regressor--incremental-regression-tree) | step | incremental regression tree per target splitting by variance reduction on bounded quantization observers under a Hoeffding bound and per-group byte cap |
| [`amf_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_regressor) · [entry](models/forecasting-and-trees.md#amf_regressor--aggregated-mondrian-forest-regression) | step | forest of Mondrian trees per target, each prediction an exact average over every pruning of each tree, with a step scaled to the forest's own error, within a per-group byte cap |
| [`hat_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hat_regressor) · [entry](models/forecasting-and-trees.md#hat_regressor--hoeffding-adaptive-tree-regression) | step | Hoeffding tree per target whose branches each watch their error with ADWIN, grow an alternate subtree when it rises, and swap it in when a test finds it better, within a per-group byte cap |
| [`sgt_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgt_regressor) · [entry](models/forecasting-and-trees.md#sgt_regressor--stochastic-gradient-tree-regression) | step | tree of Newton steps on the squared error per target, whose leaves split, or move their value, once an F-test finds the step lowers the loss, within a per-group byte cap |
| [`amrules`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amrules) · [entry](models/forecasting-and-trees.md#amrules--adaptive-model-rules) | step | set of conjunctive rules per target, each with its own mean or linear model, grown by a Hoeffding test on variance reduction; a rule whose error rises past ADWIN is dropped and rows that look anomalous to a rule do not teach it, within a per-group byte cap |
| [`arf_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.arf_regressor) · [entry](models/forecasting-and-trees.md#arf_regressor--adaptive-random-forest-regression) | step | forest of Hoeffding regression trees per target, each on its own Poisson resample of the rows and a random subset of the features at each leaf, replaced by a background tree when its ADWIN detector finds its error has risen; predicts the median or mean of the trees, within a per-group byte cap |
| [`online_bagging_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_bagging_regressor) · [entry](models/forecasting-and-trees.md#online_bagging_regressor--online-bagging-of-a-regression-model) | step | online bagging of a base regression model (`ewridge`, `rls`, single-penalty `lasso`, non-logistic `ftrl` or `sgd`, non-binomial `glm`, `pa`, `huber`, `quantile`, `expectile`, `isotonic`, `krls`, `amrules`, `hoeffding_tree_regressor`, `hat_regressor`, or `sgt_regressor`): each copy learns a Poisson resample of the rows, the worst replaced when its ADWIN detector finds its error has risen; predicts the copies' mean or median, within a per-group byte cap |
| [`dynamic_factor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dynamic_factor) · [entry](models/forecasting-and-trees.md#dynamic_factor--a-dynamic-factor-model) | step | many series on a few common factors of a VAR(p): an exact Kalman filter collapsed to the factors, a fixed-lag smoother, and online EM on decayed statistics, the factors measured from their own mean, after a batch EM start held until it converges and its predictions of the rows after it beat independent series'; matches statsmodels' `DynamicFactor` at given parameters |
| **[Covariance, moments, and dependence](models/covariance-and-moments.md)** | | track running covariance, principal components, higher-order moments, screening tables, spectra, data audits, and nonlinear dependence |
| [`ew_cov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov) · [entry](models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) | accumulate | running mean, variance, covariance, correlation, partial correlation, Mahalanobis distance, and principal components |
| [`pca`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca) · [entry](models/covariance-and-moments.md#pca--streaming-principal-components) | step | streaming principal components (incremental SVD, CCIPCA, or Oja's rule) with state proportional to components times columns rather than columns squared, withholding each component until it separates from its neighbors |
| [`ewm_moments`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments) · [entry](models/covariance-and-moments.md#ewm_moments--moments-to-any-order-lagged-or-not) | accumulate | arbitrary-order moments, cross-moments, and lagged terms (skewness, kurtosis, cumulants, co-skewness, autocovariances, autocorrelations), decayed or over a hard window, unbiased through order 4 with standard errors |
| [`marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal) · [entry](models/covariance-and-moments.md#marginal--every-pairs-moments-kept-in-the-state) | accumulate | pairwise running mean, variance, covariance, correlation, slope, and t-statistic for every `(feature, target)` pair (with optional lags and binned nonlinear target profiles), kept in state and read as a table |
| [`deco`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco) · [entry](models/covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix) | accumulate | Engle & Kelly's dynamic equicorrelation, summarizing the whole matrix as one correlation or one per block and block pair |
| [`rcov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov) · [entry](models/covariance-and-moments.md#rcov--a-blocks-realized-covariance-robust-to-noise) | accumulate | noise-robust realized covariance per block using the Barndorff-Nielsen–Hansen–Lunde–Shephard kernel or Christensen–Kinnebrock–Podolskij pre-averaging, reported when each group closes, and with `spot_bandwidth` a noise-robust covariance at every row |
| [`audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit) · [entry](models/covariance-and-moments.md#audit--what-a-streams-columns-hold) | accumulate | single-pass column profiler counting nulls, NaNs, infinities, repeated values, constant runs, persistence, heavy tails, duplicated columns, and clock duplicates or gaps; read as a table or via `bank.check()` |
| [`spectral`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral) · [entry](models/covariance-and-moments.md#spectral--how-strong-is-each-cycle) | accumulate | power of each target at chosen cycle periods from an exponentially weighted Fourier transform on the clock, normalized like scipy's periodogram |
| [`dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence) · [entry](models/covariance-and-moments.md#dependence--nonlinear-dependence-mutual-information-and-rank-correlations) | accumulate | nonlinear dependence for every `(feature, target)` pair: binned mutual information, Miller-Madow bias-corrected MI, Spearman's rho, Kendall's tau-b, and Chatterjee's xi, emitted per row and readable via `ModelBank.dependence` |
| **[Volatility, distributions, and sketches](models/volatility-and-distributions.md)** | | track conditional volatility, dynamic correlations, realized jumps, parametric densities, and streaming quantiles |
| [`garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch) · [entry](models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be) | step | conditional variance models (GARCH(1,1), GJR, EGARCH, and FIGARCH) with normal, Student-t, or skewed-t innovations, initialized by likelihood and refined row by row |
| [`dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) · [entry](models/volatility-and-distributions.md#dcc--how-do-the-correlations-move-from-row-to-row) | step | symmetric or asymmetric dynamic conditional correlation over GARCH-standardized return series, with parameters fixed or learned online after quasi-likelihood initialization |
| [`realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized) · [entry](models/volatility-and-distributions.md#realized--how-much-did-it-move-and-did-it-jump) | accumulate | realized variance, bipower and tripower variation, tripower quarticity, Barndorff-Nielsen and Shephard's ratio jump test, and per-return Lee–Mykland jump statistics and flags |
| [`power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation) · [entry](models/volatility-and-distributions.md#power_variation--power-variation-and-kernel-weighted-autocovariance) | accumulate | multipower variation terms, kernel-weighted autocovariance sums (Bartlett, Parzen, Tukey-Hanning, rectangular; flat-top or centered), and subsampled scales with return counts |
| [`dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit) · [entry](models/volatility-and-distributions.md#dist_fit--what-values-will-the-target-take) | accumulate | exponentially weighted distribution fit (normal, Student's t, Hansen's skewed t, generalized error, Johnson's SU, normal inverse Gaussian, lognormal, gamma, or Weibull; a continuous density, or an interval likelihood on a lattice under `resolution`) emitting out-of-sample quantiles, lower-tail expected shortfall, probability integral transform, and log score |
| [`tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest) · [entry](models/volatility-and-distributions.md#tdigest--where-do-this-columns-quantiles-stand) | accumulate | merging t-digest tracking chosen quantiles per column with rank-uniform accuracy, withholding any quantile level until enough rows identify it |
| [`ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch) · [entry](models/volatility-and-distributions.md#ddsketch--how-large-are-this-columns-quantiles-and-tails) | accumulate | DDSketch tracking quantiles and tail means within relative value error `relative_accuracy`, across all rows or a hard row or clock window |
| **[Clustering and classification](models/clustering.md)** | | assign rows to clusters or discrete classes |
| [`kmeans`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kmeans) · [entry](models/clustering.md#kmeans--exponentially-weighted-k-means) | step | exponentially weighted k-means assigning out-of-sample cluster IDs, with split–merge moves that capture clusters appearing after seeding |
| [`gmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.gmm) · [entry](models/clustering.md#gmm--a-gaussian-mixture-by-online-em) | step | online EM Gaussian mixture emitting out-of-sample component responsibilities, log-density, and top component after offline EM initialization confirms component separation |
| [`micro`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.micro) · [entry](models/clustering.md#micro--density-based-clustering-any-shape) | step | DenStream density-based clustering linking micro-clusters into clusters of arbitrary shape and count while flagging noise rows |
| [`ew_class`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_class) · [entry](models/clustering.md#ew_class--gaussian-classification-on-ew_cov-moments) | accumulate | supervised classification maintaining per-class running moments or counts from a discrete `label` column: posterior predictive Student-t Gaussian QDA, LDA, or Gaussian naive Bayes (or plug-in Gaussian), plus multinomial, Bernoulli, complement, and categorical naive Bayes |
| [`hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier) · [entry](models/clustering.md#hoeffding_tree_classifier--incremental-classification-tree) | step | incremental classification tree splitting by information gain, Gini, or Hellinger distance on Gaussian observers under a Hoeffding bound and per-group byte cap |
| [`amf_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_classifier) · [entry](models/clustering.md#amf_classifier--aggregated-mondrian-forest-classification) | step | forest of Mondrian trees whose class probabilities are smoothed counts averaged exactly over every pruning of each tree, within a per-group byte cap |
| [`hat_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hat_classifier) · [entry](models/clustering.md#hat_classifier--hoeffding-adaptive-tree-classification) | step | Hoeffding tree whose branches each watch their error rate with ADWIN, grow an alternate subtree when it rises, and swap it in when a test finds it better, within a per-group byte cap |
| [`sgt_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgt_classifier) · [entry](models/clustering.md#sgt_classifier--stochastic-gradient-tree-classification) | step | tree of Newton steps on the log-loss (one of logits for two classes, one a class under a softmax for more), whose leaves split, or move their value, once an F-test finds the step lowers the loss, within a per-group byte cap |
| [`arf_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.arf_classifier) · [entry](models/clustering.md#arf_classifier--adaptive-random-forest-classification) | step | forest of Hoeffding classification trees, each on its own Poisson resample of the rows and a random subset of the features at each leaf, replaced by a background tree when its ADWIN detector finds its error has risen; votes weighted by each tree's accuracy, within a per-group byte cap |
| [`knn_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.knn_classifier) · [entry](models/clustering.md#knn_classifier--nearest-neighbors-over-a-window) | solve | k nearest neighbors classification over a row or clock window, each class's share of the neighbors' weight at the window's own feature scales; matches scikit-learn's `KNeighborsClassifier` on the window's rows |
| [`multinomial`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.multinomial) · [entry](models/clustering.md#multinomial--softmax-logistic-regression) | step | multinomial (softmax) logistic regression, one Newton step a row on the full decayed information after a start fitted to convergence on its first rows; matches statsmodels' `MNLogit` and scikit-learn's `LogisticRegression` at the decayed weights |
| [`ordinal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ordinal) · [entry](models/clustering.md#ordinal--ordered-classes-by-a-cumulative-link) | step | cumulative-link regression of ordered classes (logit, probit or complementary log-log): one set of slopes and ordered thresholds, each class's probability by one Fisher step a row; matches statsmodels' `OrderedModel` on the same rows |
| [`online_bagging_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_bagging_classifier) · [entry](models/clustering.md#online_bagging_classifier--online-bagging-of-a-classifier) | step | online bagging of a base classifier (`ew_class`, `hoeffding_tree_classifier`, `hat_classifier`, `sgt_classifier`, or on two classes logistic `sgd`/`ftrl` or binomial `glm`): each copy learns a Poisson resample of the rows, the worst replaced when its ADWIN detector finds its error has risen; the copies' mean, calibrated, within a per-group byte cap |
| [`online_boosting_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_boosting_classifier) · [entry](models/clustering.md#online_boosting_classifier--online-boosting-of-a-classifier) | step | online boosting of the same allowed base classifiers (`ew_class`, `hoeffding_tree_classifier`, `hat_classifier`, `sgt_classifier`, or on two classes logistic `sgd`/`ftrl` or binomial `glm`): each copy learns the rows the copies before it missed, weighted up, and votes by its accuracy; the vote, calibrated, within a per-group byte cap |
| **[Sequential tests and regimes](models/regimes.md)** | | test whether a property holds or has shifted, and identify the active regime |
| [`seqtest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest) · [entry](models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) | test | anytime-valid sequential sign test by betting, testing a single column's sign or comparing two specs (`a` and `b`) in the same bank |
| [`corrchange`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.corrchange) · [entry](models/regimes.md#corrchange--has-the-correlation-structure-changed) | test | correlation-structure change detection: Wied–Krämer–Dehling span constancy test, Wied–Galeano sequential monitor, or two-window permutation test |
| [`bocpd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd) · [entry](models/regimes.md#bocpd--how-long-has-this-regime-lasted) | filter | Adams & MacKay Bayesian online changepoint detection tracking the posterior distribution over regime run length |
| [`hmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm) · [entry](models/regimes.md#hmm--which-regime-are-we-in) | filter | online Gaussian hidden Markov model filtering latent regime probabilities (like unlabeled `ew_class`) with optional online transition-matrix learning; given a target, a Markov-switching regression or intercept autoregression fitted by online EM |
| [`hawkes`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes) · [entry](models/regimes.md#hawkes--how-much-does-each-event-excite-the-next) | solve | multivariate self-exciting point process emitting pre-event intensities and cross-excitation weights, solved exactly by least squares over exponential kernels |
| **[Bandits and anomaly detection](models/bandits-anomalies.md)** | | select actions from context or score how anomalous each row is |
| [`bandit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit) · [entry](models/bandits-anomalies.md#bandit--linear-contextual-bandits) | solve | disjoint linear contextual bandit (LinUCB, linear Thompson sampling, or linear epsilon-greedy) on logged arm and reward streams, decaying each arm's data separately from its ridge prior |
| [`half_space_trees`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.half_space_trees) · [entry](models/bandits-anomalies.md#half_space_trees--streaming-half-space-trees-anomaly-detection) | accumulate | unsupervised streaming Half-Space Trees anomaly detector producing weight-scale-invariant `[0, 1]` mass-profile scores over tumbling windows |
| [`random_cut_forest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.random_cut_forest) · [entry](models/bandits-anomalies.md#random_cut_forest--robust-random-cut-forest-anomaly-detection) | step | unsupervised Robust Random Cut Forest anomaly detector computing collusive displacement (CoDisp) over bounded FIFO cut trees with optional shingling |

**A model's learning mechanism determines whether row order affects its final result when decay is off:**

| learns by | what the model does with a row | with decay off | order-dependent cases |
|---|---|---|---|
| **solve** | accumulates running sums and solves coefficients from them | matches the full-sample fit in any row order | `lasso`'s `penalty_selected` ranks penalties by out-of-sample error, though the full regularization path matches in any order |
| **accumulate** | accumulates running sums and reports statistics from them | matches the full-sample statistic in any row order | lagged terms in `ew_cov`, `marginal`, or `ewm_moments` (which count learned rows); per-block `rcov` and per-row `deco` estimates; and in `audit`, constant runs, smallest change, lag pairs, clock steps, plus sketch-approximated fields past `distinct_cap` (`median`, `mad`, `robust_z`, `top_value`, `top_count`, `second_count`, and `equal_by_chance`, each within its error bound) |
| **reweight** | solves from running sums, using the pre-row fit to weight each incoming row | depends on row order | |
| **step** | nudges parameters incrementally on each row | depends on row order | |
| **filter** | propagates a posterior belief forward from row to row | depends on row order | |
| **test** | accumulates sequential evidence as rows arrive | depends on row order | |

## Comparing overlapping models

Several models answer closely related questions with different speed, state, or statistical assumptions. Start with the first model listed in each group and switch when your data or runtime constraints match the right column.

| models | pick the first when | switch to the alternative when |
|---|---|---|
| [`ewridge`](models/regression.md#ewridge--exponentially-weighted-ridge-regression) vs [`rls`](models/regression.md#rls--recursive-least-squares) vs [`kalman`](models/regression.md#kalman--random-walk-β-dynamic-linear-model) | you want exponentially weighted ridge solved on a schedule, or a grid of `ridge` and `half_life` settings solved from shared running sums | coefficients must solve exactly on every row (`rls`), or slopes drift as random walks and you need posterior uncertainty or fixed-lag smoothing (`kalman`) |
| [`huber`](models/regression.md#huber--robust-regression) vs [`quantile`](models/regression.md#quantile--robust-regression) vs [`expectile`](models/regression.md#expectile--expectile-regression) | you want a conditional mean estimate that resists target outliers and heavy tails | you need a conditional percentile such as the median or 95th percentile (`quantile`), or an asymmetric tail level weighted by distance past the cut (`expectile`) |
| [`lasso`](models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) vs [`ftrl`](models/regression.md#ftrl--online-logistic-regression) vs [`rheon.gram.lars_path`](GRAM.md#choosing-columns-on-the-lasso-path) | you have moderate feature counts and want an exact online L1 or elastic-net path with automatic out-of-sample penalty selection | you have sparse high-dimensional inputs or 0/1 classification needing O(k) steps (`ftrl`), or you want offline stability selection and exact breakpoint paths across pooled block Grams (`rheon.gram.lars_path`) |
| [`glm`](models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) vs [`sgd`](models/regression.md#sgd--stochastic-gradient-descent) (`loss="poisson"` / `"logistic"`) vs [`kalman`](models/regression.md#kalman--random-walk-β-dynamic-linear-model) (`family=...`) | targets are counts, positive amounts, proportions, or Tweedie totals and you want second-order Newton steps matching batch IRLS | you need O(k) per-row steps across wide features (`sgd` with `loss="poisson"` or `"logistic"`), or non-Gaussian counts or probabilities whose coefficients drift as a state-space filter (`kalman` with `family=`) |
| [`holt`](models/forecasting-and-trees.md#holt--holts-linear-trend) vs [`ar`](models/forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past) vs [`sarima`](models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) vs [`vector_ar`](models/forecasting-and-trees.md#vector_ar--a-vector-autoregression-with-granger-tests) | you want a fast feature-free level, trend, or Holt-Winters seasonal baseline | the target follows its own recent lags plus optional features (`ar`), needs differencing, moving-average residuals, and repeating seasons (`sarima`), or several series mutually lead each other with Granger causality tests (`vector_ar`) |
| [`krls`](models/forecasting-and-trees.md#krls--online-kernel-regression) vs [`hoeffding_tree_regressor`](models/forecasting-and-trees.md#hoeffding_tree_regressor--incremental-regression-tree) vs [`ewridge`](models/regression.md#ewridge--exponentially-weighted-ridge-regression) + [`rp.ops.natural_spline`](WINDOWS.md#basis-expansions-splines-hinges-and-interactions) | the target is a smooth nonlinear function of a few continuous features suited to RBF, Laplacian, or polynomial kernels | the target has sharp threshold splits and feature interactions (`hoeffding_tree_regressor`), or you know which columns bend and want fast spline basis columns with linear coefficients (`ewridge` + `rp.ops.natural_spline`) |
| [`ew_cov`](models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) vs [`ewm_moments`](models/covariance-and-moments.md#ewm_moments--moments-to-any-order-lagged-or-not) vs [`marginal`](models/covariance-and-moments.md#marginal--every-pairs-moments-kept-in-the-state) vs [`pca`](models/covariance-and-moments.md#pca--streaming-principal-components) | you want running means, variances, full covariances, correlations, partial correlations, or Mahalanobis distances across a manageable feature count | you need skew, kurtosis, cumulants, or lagged cross-moments (`ewm_moments`), thousands of `(feature, target)` pairs screened without a full covariance matrix (`marginal`), or top principal components with O(r·k) state (`pca`) |
| [`garch`](models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be) vs [`dcc`](models/volatility-and-distributions.md#dcc--how-do-the-correlations-move-from-row-to-row) vs [`realized`](models/volatility-and-distributions.md#realized--how-much-did-it-move-and-did-it-jump) vs [`power_variation`](models/volatility-and-distributions.md#power_variation--power-variation-and-kernel-weighted-autocovariance) vs [`rcov`](models/covariance-and-moments.md#rcov--a-blocks-realized-covariance-robust-to-noise) | you want row-by-row conditional variance predictions for a single return series | you need time-varying correlations across standardized series (`dcc`), intraday realized variance and jump tests (`realized`), multipower variation or kernel autocovariances (`power_variation`), or noise-robust block covariance from asynchronous ticks (`rcov`) |
| [`tdigest`](models/volatility-and-distributions.md#tdigest--where-do-this-columns-quantiles-stand) vs [`ddsketch`](models/volatility-and-distributions.md#ddsketch--how-large-are-this-columns-quantiles-and-tails) vs [`dist_fit`](models/volatility-and-distributions.md#dist_fit--what-values-will-the-target-take) | you want nonparametric streaming quantiles with rank-uniform accuracy across all magnitudes, including values near zero | you need bounded relative value error or a hard row or clock window (`ddsketch`), or a parametric density giving expected shortfall, PIT values, and log scores (`dist_fit`) |
| [`kmeans`](models/clustering.md#kmeans--exponentially-weighted-k-means) vs [`gmm`](models/clustering.md#gmm--a-gaussian-mixture-by-online-em) vs [`micro`](models/clustering.md#micro--density-based-clustering-any-shape) | clusters are roughly spherical with similar spread and you want fast nearest-centroid assignment with split–merge recovery | clusters differ in spread, orientation, or mixing weight and you need soft probabilities (`gmm`), or clusters have arbitrary shapes and unknown count with noise rows (`micro`) |
| [`bocpd`](models/regimes.md#bocpd--how-long-has-this-regime-lasted) vs [`hmm`](models/regimes.md#hmm--which-regime-are-we-in) vs [`corrchange`](models/regimes.md#corrchange--has-the-correlation-structure-changed) vs [`seqtest`](models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) | you want regime run length and abrupt distribution-shift detection without fixing a finite set of states | the stream cycles among a known number of recurring latent regimes (`hmm`), you specifically test whether a correlation matrix shifted (`corrchange`), or you want an anytime-valid sign test on one column or two specs (`seqtest`) |
| [`ew_cov`](models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) (`mahal`) vs [`half_space_trees`](models/bandits-anomalies.md#half_space_trees--streaming-half-space-trees-anomaly-detection) vs [`random_cut_forest`](models/bandits-anomalies.md#random_cut_forest--robust-random-cut-forest-anomaly-detection) | normal rows follow an approximately elliptical unimodal distribution and you want Mahalanobis distances or log-likelihoods | normal data is multimodal or ringed (`half_space_trees` learns feature bounds from the withheld first window when `limits` is omitted, or accepts explicit bounds), or anomalies span shingled multi-row sequences or drifting unbounded ranges (`random_cut_forest`) |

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
| initial warm-up seeding | `warm_span`, `bin_warm_span` | `warm_rows` in `kmeans`, `hmm`, and `bocpd`; `bin_warm_rows` in `marginal` and `dependence` |
| initial refit window | `refit_span`, `huber_refit_span`, `quantile_refit_span`, `bin_refit_span` | `refit_rows` in `glm` and `expectile`; `huber_refit_rows` and `quantile_refit_rows` in `huber` and `quantile`; `bin_refit_rows` in `marginal` |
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

Setting `window_size` drops every row older than that span so its weight becomes exact zero ([Forget rows past a window](how-to/forget-rows-past-a-window.md)). Eight models (`ewridge`, `lasso`, `ar`, `vector_ar`, `ew_cov`, `ew_class`, `marginal`, and `spectral`) enforce a hard window by subtracting periodic stored copies of their running sums, governed by `snapshot_every`, `max_rows_between_snapshots`, and `window_budget`. Twelve other models (`expectile`, `isotonic`, `krls`, `knn_regressor`, `knn_classifier`, `hawkes`, `realized`, `power_variation`, `ddsketch`, `ewm_moments`, `corrchange`, and `dependence`) maintain their own exact window structures without stored sum copies, detailed in each model's entry. `half_space_trees` takes `window_size` too, but as the period at which its two mass profiles swap, not as a window that drops rows: its state does not change size. Keep five behaviors in mind when using a subtraction-based hard window:

| property | behavior |
|---|---|
| **decayed clock age** | a row's age accumulates clock steps after `gap_cap` and `session_gap` are applied |
| **stepwise edge** | when a row ages past `window_size`, its remaining weight drops to zero at once, creating small steps absent from plain exponential decay |
| **subtraction precision** | numerical precision drops as the discarded weight share grows; errors are negligible when `window_size` is at least three half-lives, and increase as the window approaches one half-life; at `half_life=inf`, a value about `1e8` spreads off costs its own column's variance for good, even after its row has left ([why, and which outputs](explanation/time-and-decay.md#a-hard-window)) |
| **`weight_sum` ceiling** | `weight_sum` reflects only weight inside the window, so `min_weight` tests a quantity that plateaus once the window fills |
| **empty window on large gaps** | a single step longer than `window_size` (after `gap_cap`) empties the window so subsequent rows return nulls rather than stale estimates; keeping `gap_cap` shorter than `window_size` prevents accidental emptying |

#### Warm-up gates

A model should withhold predictions until it has learned enough data to produce reliable numbers. Every decaying model shares two warm-up gates (`min_weight` and `min_settled_frac`), and nine models (`ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, `kalman`, `lasso`, `glm`, and `tobit`) add a third (`max_error_inflation`). Gates withhold output only. The model still learns from every row during warm-up. See [Warm-up and readiness](explanation/warm-up-and-readiness.md) for the theory behind each gate and [Decide when a model is ready](how-to/decide-when-a-model-is-ready.md) for choosing thresholds.

| setting | default | withholds a prediction while | read from |
|---|---|---|---|
| `min_weight` | by model, as the table of defaults gives | `weight_sum` is below it, or under the default its Kish size `(Σw)²/Σw²` | the weight behind the state |
| `min_settled_frac` | `0`, off | the model has progressed less than this fraction toward its steady state under decay | $`\text{settled\_frac} = 1 - 2^{-T / \text{half\_life}}`$, with $`T`$ the total decayed clock seen (`0.5` at one half-life, `0.75` at two, regardless of row rate) |
| `max_error_inflation` | `sqrt(2)` on `ewridge`, `ar`, `vector_ar`, `hawkes`, `rls`, linear-Gaussian `kalman`, and `tobit`; off on `lasso` and `glm` | estimation error would inflate prediction error above the noise floor by more than this factor (on `rls` and `kalman`, until it first does not) | $`\text{error\_inflation} = \sqrt{1 + \text{edf} / (n_{\text{kish}} - \text{edf} - 1)}`$ on the first six, $`\sqrt{1 + \max(q/(n_{\text{eff,gate}} - q - 1),\, 2 R_{\text{Tobit}})}`$ on `tobit`, and $`\sqrt{1 + \text{edf} / n_{\text{kish}}}`$ on `lasso` and `glm` |

**`weight_sum` has the same definition in every model, so one `min_weight` threshold behaves consistently across a bank.** It records the accumulated weight left by prior rows before the current row's decay or learning step. That count starts at `0` on row `1` and reflects the state behind each prediction ([`weight_sum`: the weight behind a prediction](explanation/warm-up-and-readiness.md#weight_sum-the-weight-behind-a-prediction)).

**Predictions stay null until accumulated weight reaches `min_weight`, along with most fields derived from the fit ([OUTPUTS.md](OUTPUTS.md)).** Readiness fields such as `weight_sum` and `withheld_reason` remain populated. Regression models test each target against that target's own learned weight (rows where that target was non-null), so a sparse target becomes ready later than a dense one. In `rls`, which learns a row only when all targets are present, every target shares that joint learned weight. Either way, `weight_sum` reports the shared weight. Pass a list to `min_weight` to set a separate threshold per target. A default floor counts rows (one per unknown, or the feature count plus one), so it is compared with Kish's effective size of the same rows, $(\sum w)^2 / \sum w^2$. A constant factor on every weight does not move that size, so it moves no `min_weight` gate, and with unit weights and no decay it is the row count. Nor does it move `glm`'s fit or its identification gate, which read the weights, and the `ridge`, at the weights' own mean. A `min_weight` you pass is compared with the weight, in its units.

**Enable `emit_target_weight=True` to emit each target's own gate weight as `weight_sum_<target>` alongside `weight_sum`.** Rows where a target is null add to `weight_sum` without adding to that target's learned weight. As a result, a row can show `weight_sum` above `min_weight` while `withheld_reason = "below_min_weight"` because `weight_sum_<target>` has not yet cleared the floor. Like `weight_sum`, `weight_sum_<target>` reports pre-decay weight before learning the current row (or the in-window weight under a hard window). Every target-bearing model tracks per-target weights except `seqtest`, `hawkes`, and `dcc`, which gate all targets on the shared weight so their `weight_sum_<target>` equals `weight_sum`. Models without targets (and `marginal`, which emits no predictions to withhold) refuse `emit_target_weight=True`. To predict a row without learning from it, pass weight `0` in the `weight` column. That row is predicted, and the model learns nothing.

The default depends on the model:

| default | models |
|---|---|
| one per unknown: the features, and the intercept when there is one | `rls`, `lasso`, `huber`, `quantile`, `expectile`, `sgd`, `pa`, `ftrl`, `glm`, `fm` |
| the feature count plus one (1 for `holt`) | `ew_cov`, `ew_class`, `kmeans`, `micro`, `holt` |
| 3 | `marginal`, `deco` |
| 1 | `bocpd` |
| 0, each having a gate of its own or nothing to gate | `ewridge`, `kalman`, `ewm_moments`, `seqtest`, `rcov`, `hmm`, `corrchange`, `audit`, `hawkes`, `garch`, `dcc`, `realized`, `pca`, `power_variation`, `tdigest`, `ddsketch`, `ar`, `spectral`, `sarima`, `gmm`, `isotonic`, `krls`, `knn_regressor`, `knn_classifier`, `multinomial`, `vector_ar`, `dependence`, `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `amf_classifier`, `amf_regressor`, `hat_classifier`, `hat_regressor`, `sgt_classifier`, `sgt_regressor`, `amrules`, `arf_classifier`, `arf_regressor`, `bandit`, `dist_fit`, `half_space_trees`, `random_cut_forest`, `dynamic_factor`, `tobit`, `ordinal` |
| the base's own, which the wrapper holds (its members hold none) | `online_bagging_classifier`, `online_bagging_regressor`, `online_boosting_classifier` |

`rls` keeps the floor beside its default noise gate because the two watch different things. The gate counts the rows since the fit started and stays open once passed. The floor reads the weight the fit still holds, so it can withhold some rows again after a gap of many half-lives, which leaves a quarter row a coefficient. A linear-Gaussian `kalman` sets no floor under the same gate. Its weight fades at `half_life`, the memory of its noise estimate, while its coefficients fade at `coef_half_life`, so the weight says nothing of the fit. At 20 features and `half_life=5` a floor of a row a coefficient is never met, though the filter's squared error at `coef_half_life=20` is under half the noise's variance. With the gate off, under `"per_row"`, or on a nonlinear filter, `kalman` takes the floor of one per unknown. `tobit` sets no floor because its noise gate stands in for it, opening only past $2q + 1$ effective rows between the limits, $q$ its unknowns with $\sigma$; with the gate off its start still withholds until its rows identify and fit the likelihood.

When `ewridge` constrains slopes with `coef_min`, `coef_max`, or `coef_sum`, it keeps its default `min_weight` of `0` and applies `max_error_inflation` from the unconstrained fit on the same moments, with the same prior where a `coef_prior` column or a `prior_from` parent gives one. Because the constrained estimate projects onto a convex set containing the true coefficients, its estimation error cannot exceed the unconstrained error, making the unconstrained gate conservative.

**`min_settled_frac` is off by default.** Enable it when your `half_life` spans regimes or seasonal cycles that a shorter warm-up history cannot represent ([`settled_frac`: how near the steady state](explanation/warm-up-and-readiness.md#settled_frac-how-near-the-steady-state)).

**`max_error_inflation` scales automatically with model complexity.** Adding features holds predictions back longer until enough data supports them. Each model that supports this gate computes its own estimation variance ([The noise gate](explanation/warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise)), while unsupported models refuse the parameter with a descriptive error:

| model | `error_inflation` | default and behavior |
|---|---|---|
| `ewridge`, `ar`, `vector_ar`, `hawkes` | $\sqrt{1 + \text{edf} / (n_{\text{kish}} - \text{edf} - 1)}$ under default `error_inflation_form="bound"`, or $\sqrt{1 + \text{edf} / n_{\text{kish}}}$ under `error_inflation_form="in_sample"` | on by default at $\sqrt{2}$ (first solve waits on Kish size under `"bound"`); under `coef_min`, `coef_max`, or `coef_sum` on `ewridge`, read from the unconstrained fit on the same moments |
| `rls` | a start gate under default `error_inflation_form="bound"`: $\sqrt{1 + e / (N - e - 1)}$ at the $N$ rows learned since the fit started, $e$ the coefficients they have determined (at most $k$); or $\sqrt{1 + k / n_{\text{kish}}}$ under `"in_sample"`, at the fit's own memory | on by default at $\sqrt{2}$, beside the `min_weight` floor; stays open once passed |
| `lasso` | $\sqrt{1 + \text{df} / n_{\text{kish}}}$ per penalty, where $\text{df}$ counts active coefficients plus any intercept | off unless set |
| `kalman` | the same start gate under default `error_inflation_form="bound"`, per target, $e$ leaving out the share of each slope that its prior `p0` accounts for; or $\sqrt{1 + z^\top P^- z / R}$ per row under `"per_row"`, the prior covariance over the observation noise, which counts the coefficients' drift too | on by default at $\sqrt{2}$ on a linear-Gaussian filter, in place of a `min_weight` floor; stays open once passed; off on nonlinear filters |
| `glm` | $`\sqrt{1 + W(\hat{\eta}(x)) \rho\, \tilde{x}^\top (G + P)^{-1} \tilde{x}}`$ per row, using the row's Fisher weight, Kish variance share $`\rho`$ (decay and the weights' own mean), and inverse penalized Fisher information | off unless set; evaluated per row (the family's dispersion cancels; `summary()` reports the stream average $`\sqrt{1 + \text{edf} / n_{\text{kish}}}`$) |
| `tobit` | $`\sqrt{1 + \max\bigl(q / (n_{\text{eff,gate}} - q - 1),\; 2 R_{\text{Tobit}}\bigr)}`$ combining the Fisher-equivalent count on $`\sigma`$ with the expected predictive KL divergence across the row's limits | on by default at $\sqrt{2}$, in place of a `min_weight` floor; `emit_error_inflation` writes $`\sqrt{1 + 2 R_{\text{Tobit}}}`$ |

**`rls`'s and `kalman`'s gate is a start gate: it counts rows since the fit started and stays open once passed.** It opens at the first row where $N > 2e + 1$ at the default $\sqrt{2}$. A row counts for its weight over the decayed mean weight, and for one row at most, so $N$ is the count of learned rows at equal weights. Rows far lighter than those that follow them stop counting. Where Kish's size of the rows the fit holds is larger, as at weights that rise row by row, the gate reads that. Rows of weight 0 and rows whose target is null count for nothing, and each `kalman` target counts its own rows, under `share_p` too. The decay does not age $N$, so a short `half_life` or `coef_half_life` waits no longer than a long one. A session reset, a drift reset, or a covariance `kalman` has to size again closes the gate and counts from 0. A `max_error_inflation` you pass sets the limit of the same gate. See [the noise gate](explanation/warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise) for why.

**Every output row reports model readiness and why any prediction was withheld.** Gates are checked in fixed precedence order, and `withheld_reason` records the first active reason (see [Three gates on one spec](#three-gates-on-one-spec) for a working example):

| field | on | what it holds |
|---|---|---|
| `settled_frac` | every model except `marginal`, `audit`, and `rcov` without `spot_bandwidth` | how far the model has progressed toward its steady state under decay |
| `withheld_reason` | every model except `marginal`, `audit`, and `rcov` without `spot_bandwidth` | why `pred_y` is null, or null when ready, typed as `Categorical` with one shared twenty-code list across every spec, checked in precedence order: `below_min_settled_frac`, `below_min_weight`, `above_max_error_inflation`, `below_warm_rows` (seeding or warm-up rows for `kmeans`, `hmm`, `bocpd`, `half_space_trees` with learned bounds, Hoeffding trees, and Mondrian forests; startup buffers for `garch`, `dcc`, `dist_fit`, and heuristic `holt`; `kalman` standardized target prior without an intercept; `deco`'s standardizer, or fewer rows in a `knn_regressor` or `knn_classifier` window than its `n_neighbors`), `ill_conditioned` (near-singular normal equations, kernel systems, or `gmm` covariances that fail factorization), `unstable_rate` (an `sgd` target whose step exceeded its stability bound in a legacy saved state prior to per-step capping), `not_identified` (an unidentifiable `garch` start, out-of-range `isotonic` query, empty or unlearned `krls` or tree/forest query, `knn_regressor` RBF system with no single solution, a `quantile` target with fewer than about two rows a coefficient by Kish's size, an `rcov` row whose past returns leave a variance as uncertain as it is large, a `multinomial` fit whose rows do not place every class's share or a class contrast at the row, or `glm` linear index with excessive standard error), `scale_ratio_moved` (`corrchange` flag withheld after scale-ratio drift), `not_separated` (`pca` component not yet separated, or `gmm` start failing `delta_bic`), `level_beyond_sample` (`tdigest` or `ddsketch` quantile beyond observed rows), `feature_negative` (negative input on GARCH or GJR `garch`, or a negative count under `ew_class`'s multinomial or complement likelihood), `feature_not_a_category` (an `ew_class` categorical feature that is not one of its declared codes), `target_not_positive` (non-positive multiplicative `holt` season row; prediction still emits without learning), `series_fitted_exactly` (a `dynamic_factor` start whose factors fit one series exactly, such as a total beside its parts), `not_converged` (`gmm` or `dist_fit` start still moving), `above_max_state_bytes` (startup buffer hitting its byte cap), `outside_link_range` (`glm` prediction outside its link domain, or crossed `tobit` limits), `on_bound` (`sarima` boundary parameter or unstable `dynamic_factor` start VAR), `level_collapsed` (`ddsketch` quantile landing in a collapsed bucket), and `inherited_label_window` (a windowed model under `label_clock` loaded from a state saved by an earlier version whose window still holds rows kept by their label time) |
| `error_inflation_y` | `ewridge`, `rls`, `kalman`, `glm`, `tobit` under `emit_error_inflation` | per-row estimation variance relative to noise; spikes when a row relies on poorly observed feature directions (one triangular solve per row) |
| `support_coef` | `ewridge`, `huber`, `quantile` alongside `coef` | each coefficient's data share, $1 - \text{ridge} \cdot (S^{-1})_{jj}$ on the inverted system; an exact pair of duplicate features reads `0.5` each |
| `se_coef` | `ewridge`, `rls`, `kalman`, `ar`, and unpenalized `vector_ar` under `emit_se_coef` alongside `coef` | each coefficient's standard error in its own units: on `ewridge` and `ar` under default `error_inflation_form="bound"`, multiplies fit covariance by the deflated noise standard deviation $\sqrt{S}$ rather than the predictive scale $\varepsilon \sqrt{S}$; on `rls`, multiplies by `sigma`; on `kalman` and `vector_ar`, reports direct posterior or least-squares standard errors |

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

A bank maintains an independent state per spec and per group, so total memory is the sum of those group states. `max_state_bytes` caps one group's combined state within a spec (default `256 KiB`, at most `max_total_bytes`, so a larger total lets a group hold more). `max_total_bytes` caps the entire bank across all specs and groups (default `1 GiB`, or `inf` for unbounded). At the defaults, a bank fits `4,096` groups at full group capacity. Because an unbounded group key (such as order IDs or dates) can create arbitrarily many groups regardless of per-group size, `max_total_bytes` is the cap that bounds total RAM.

Both caps sum the logical byte size of the numeric state each component stores. Empty groups count their fixed arrays, and settings-sized structures count their maximum capacity. Data-grown structures count what they currently hold: embargo buffers, clock windows, formula-target windows, tree leaves, forest points, sketch centroids, active changepoint runs, and startup or refit buffers. This logical count differs from both saved file size and process heap usage. Measured on arm64 at peak state, saved files (serializing field names beside values) took `0.7` to `2.5` times the logical count on data-grown models. Live heap took `1.1` to `2.2` times the count from allocator overhead and spare capacity. Leave headroom above `max_total_bytes` for heap overhead, and provision disk space from actual state file sizes rather than logical counts.

Every part of a group's state falls into one of three accounting categories:

| kind of part | its size is set by | checked | at the cap |
|---|---|---|---|
| settings-sized | spec parameters alone (row windows, lags, smoother lags, trees and points, states, arms) | at spec construction and when loading state | spec is refused, naming the offending setting and byte count |
| data-sized | incoming rows (rows inside a clock span, held target buffers, buckets, distinct values, tree nodes) | before accepting each row, warning once past half the cap | window buffers refuse the entire chunk before learning anything so bank state stays intact; bounded summaries trade accuracy using model-specific eviction or merging rules |
| per-group | the total number of active groups | whenever a new group is created | checked against `max_total_bytes`: warns past half, and refuses new groups when `max_total_bytes` is enforced |

When a spec sets `max_state_bytes`, that budget covers the entire group. Fixed settings-sized diagnostics (`emit_robust_se`, feature KS rings, `emit_arch_lm`, `emit_white`) and count-sized structures (lags in `ew_cov` and `marginal`, `rcov` rings, `lasso` penalties, `micro` clusters, ridge grids, diagnostic lags) are reserved first. The parts that refuse at the cap share the remaining bytes through one count per group: model instances' clock windows and refit buffers, conformal p-value rings (row-counted and clocked), calibration clock rings, and embargoed target buffers. A row is accepted while their combined bytes after it stay within the remainder. One long half-life's window can therefore use the room seven short ones leave idle, and an eight-half-life grid fits inside `max_state_bytes` rather than multiplying it by eight.

Each instance's settings-sized state is checked with overflow-safe byte math before allocation against the remainder divided among the instances alone (including checked sizing on `half_space_trees`, `vector_ar`, and liftable `corrchange` caps above `64 MiB`). Allocations that would exceed host physical memory are refused cleanly before allocating, and `half_space_trees` refuses group caps past `1 GiB` unless `max_total_bytes` permits them. Parts whose cap changes what they compute keep a fixed even share set at construction, so another part's rows never move their outputs. These include startup buffers that fill to their room (`dist_fit`, `garch`, `dcc`, `gmm`, and a `glm` or `expectile` refit without `refit_rows`), `bocpd` runs, `dependence` bins, `ddsketch` buckets, and tree leaves. A refusal names each counted part, reports their sum at the refused row, and gives the smallest `max_state_bytes` that accepts it. Each group warns once when the count passes half. Setting `max_held_rows` converts the embargo buffer into a fixed settings-sized reserve (`max_held_rows` times the worst-case bytes per row), leaving the rest of the budget to the other parts. When `max_state_bytes` is omitted, each part defaults to `256 KiB` — apart from `amf_regressor` and `amf_classifier`, whose forests default to `64 MiB` per group so trees can grow deep enough to match batch accuracy on long streams.

How each model and feature bounds its state beyond fixed parameters:

| model | what grows | kind | bound |
|---|---|---|---|
| `ewridge`, `lasso`, `ew_cov`, `ew_class`, `marginal`, `ar`, `spectral`, `vector_ar` | stored hard-window sum copies | data | `window_budget` (`256 MiB` per instance): refuses chunk or thins stored copies |
| `marginal` | feature-target histogram bins | settings | `bin_budget` |
| `huber`, `quantile`, `sgd` under `loss="huber"`, `glm`, `expectile`, `marginal` | initial refit row buffer | settings | `refit_budget` shared across a spec's groups; new groups past the budget skip the refit |
| `ordinal` | its start's buffer of first rows | settings | `max_state_bytes`: at the cap the start ends on the batch fit of the rows it holds |
| same models under a clock refit span (`*_refit_span`) | rows buffered inside the span | data | `max_state_bytes` |
| `hawkes`, `expectile`, `realized`, `power_variation`, `isotonic`, `krls`, `knn_regressor`, `knn_classifier`, `dependence`, `corrchange`, `ddsketch`, `ewm_moments` | rows inside a clock window | data | `max_state_bytes` |
| `garch`, `dcc` | startup estimation buffer | data | `max_state_bytes` |
| `multinomial` | start's row buffer | data | `max_state_bytes`; at the cap the start freezes its oldest rows into sums |
| `tobit` | startup estimation buffer, held through its refits | data | `max_state_bytes`; once full, its oldest quarter is folded into fixed sums and buffering goes on |
| `dist_fit` under likelihood-fitted families | startup estimation buffer | data | its share of `max_state_bytes`; once full, the oldest row is evicted |
| `kmeans`, `hmm`, `bocpd` | warm-up buffer under `warm_span` (and `kmeans` row warm-up, bounded under `256 MiB` with `O(1)` lazy ageing past 512 rows) | data | `max_state_bytes` |
| `bocpd` | active run-length hypotheses | data | `max_run` and `max_state_bytes` |
| `isotonic` | distinct feature values | data | `max_state_bytes` (refuses the run if exceeded) |
| Hoeffding trees, `krls`, `micro`, `audit`, `tdigest`, `ddsketch` | leaves, kernel atoms, micro-clusters, distinct values, centroids, buckets | data | model-specific degradation: stop splitting, stop admitting, evict lightest, merge centroids, or collapse smallest magnitudes (queries hitting a collapsed bucket return null with `level_collapsed`) |
| `gmm` | startup EM buffer | data | `max_state_bytes` (stops buffering at the cap) |
| `kalman`, `hmm` | fixed-lag smoother ring | settings | `max_state_bytes` |
| `hmm` | state transition matrices and emission moments (with a target, each regime's coefficients and online EM statistics, and the lag ring) | settings | `max_state_bytes` |
| `holt`, `pca`, `bandit`, `half_space_trees`, `random_cut_forest`, `rcov`, `ar`, `spectral`, `vector_ar`, `realized`, `power_variation` | internal rings, components, arms, trees, and moment sums | settings | `max_state_bytes`, or the default settings' own footprint when larger |
| any spec under `embargo`, `label_clock`, or a formula target | rows held awaiting known targets | data | `max_state_bytes` when set (warns past default otherwise); under `max_held_rows`, counted as settings-sized and refuses chunks past the limit |
| any spec with `emit_conformal_p` (row-counted or on a clock), or `emit_calibration` under a clock `embargo` | residuals inside the active window | data | `max_state_bytes`, counted with the group's other parts that refuse at it |

Streaming operators (`rp.stream.bars`, `refresh_time`, `merge`, and `with_windows`) maintain per-group state and accept `max_total_bytes` with the same `1 GiB` default. For strictly increasing group keys such as dates, `group_close="monotone"` in `bars` and `refresh_time` keeps only one active group in memory at a time. Memory caps are runtime settings rather than model parameters and are never written into saved state files. You can load a saved state under a larger cap, while loading one that exceeds the caller's cap fails immediately.

### Cross-model parameter naming

Shared stream controls (`clock`, `half_life`, `gap_cap`, `group`, `weight`, `embargo`, `max_state_bytes`) keep one spelling across every spec. Model-specific settings intentionally preserve the standard names of their reference libraries (`scikit-learn`, `statsmodels`, `river`, and `rrcf`) so a parameter matches the math it implements rather than forcing unrelated concepts under one word:

| concept | parameter names | where each applies and how they differ |
|---|---|---|
| ensemble size | `n_models`, `n_estimators`, `n_trees` | `n_models` in `arf_*`, `online_bagging_*`, and `online_boosting_classifier` (matching river); `n_estimators` in `amf_*` (matching scikit-learn and river's Mondrian forest); `n_trees` in `half_space_trees` and `random_cut_forest` (unsupervised anomaly forests) |
| L2 / diagonal regularization | `ridge`, `delta`, `l2`, `precision_prior`, `reg_covar`, `smoothing`, `lambda_value` | `ridge` in least-squares, robust, kernel, and GLM/multinomial/ordinal fits (`ewridge`, `huber`, `quantile`, `expectile`, `glm`, `ar`, `vector_ar`, `krls`, `multinomial`, `ordinal`, `bandit`); `delta` in `rls` (fading initial precision); `l2` in gradient models (`sgd`, `ftrl`, `fm`); `precision_prior` / `reg_covar` in covariance models (`ew_cov`, `ew_class`, `hmm`, `gmm`); `smoothing` in `knn_regressor` RBF interpolation; `lambda_value` in `sgt_*` (leaf Newton L2 penalty) |
| overloaded `lambda_value` | `lambda_value` | leaf L2 penalty in `sgt_classifier` and `sgt_regressor` (matching river's `SGT*`), versus Poisson resampling intensity in `arf_*` and `online_bagging_*` (matching river's `ARF*` and bagging wrappers) |
| overloaded `delta` | `delta` | fading initial precision in `rls`, versus Hoeffding or F-test split significance in `hoeffding_tree_*`, `hat_*`, `sgt_*`, `arf_*`, and `amrules` |
| tree / rule leaf model | `leaf_prediction` / `leaf_model`, `pred_type` / `pred_model` | `leaf_prediction` (`"majority"`, `"naive_bayes"`, `"adaptive"` on classifiers; `"mean"`, `"model"`, `"adaptive"` on regression trees) and `leaf_model` (`"perceptron"`, `"ridge"`) in `hoeffding_tree_*`, `hat_*`, and `arf_*`; `pred_type` (`"mean"`, `"model"`, `"adaptive"`) and `pred_model` (`"perceptron"`, `"ridge"`) in `amrules` (matching river's `AMRules`) |
| window length | `window_size`, `window_rows`, `tree_size` | `window_size` is a clock span (or row count without a clock) across every windowed model; `window_rows` is an exact row count in `expectile`, `knn_*`, `dependence`, `corrchange`, `ddsketch`, `ewm_moments`, `realized`, `power_variation`, `isotonic`, `krls`, and `half_space_trees`; `tree_size` is the FIFO sample cap per tree in `random_cut_forest` |
| split-observer capacity | `bins`, `max_bins`, `max_slots`, `n_splits` | `bins` in `marginal` and `dependence` (histogram bins); `max_bins` in `sgt_*` (quantization bins); `max_slots` in `hoeffding_tree_regressor`, `hat_regressor`, `arf_regressor`, and `amrules` (quantile observer slots); `n_splits` in `hoeffding_tree_classifier`, `hat_classifier`, and `arf_classifier` (Gaussian splitter candidate cut points) |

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
above_max_error_inflation: 25 rows
below_min_settled_frac: 4 rows
below_min_weight: 5 rows
predicted: 366 rows
first prediction at t = 34: weight_sum 30.40, settled_frac 0.204
```
