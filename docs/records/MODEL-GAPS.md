<!-- kind: record -->
# Model gaps: what river, statsmodels, scikit-learn and Vowpal Wabbit offer that rheon lacks

*Status, 2026-12-19: the user's answer was "All". Ranks 1 to 10 became PLAN tasks 803 to
813 (rank 1's offset 803 and its links and families 805, rank 2's how-to 804, then ranks 3 to
10 as 806 to 813); rank 11, online matrix factorization, stays out for the reason in its
row and in section 8. Filed from the coordinator's scan, text unchanged below but for the pipes inside table
cells, escaped so the tables render.*

*Scan of 2026-12-19, read-only, at `main` 399da1c56. Libraries read from slot 5's venv:
river 0.26.1, statsmodels 0.15.0, scikit-learn 1.9.1, vowpalwabbit 9.11.9 (its reduction
list read from `pyvw.Workspace.get_config()`). The user's question (2026-12-19): which
models is rheon missing.*

Constraints applied throughout (CLAUDE.md): one pass; state bounded by the model's shape
or a window, never by the stream's length; the default group cap `max_state_bytes` is
256 KiB (raisable per spec up to `max_total_bytes`, 1 GiB by default); predictions before
the row's update; a third-party oracle wherever a library computes the quantity; no
fixed row counts as early-data guards.

Classes used: **exact** (a recursion equal to the batch answer on the same rows, decayed
weights included), **approximate** (converges; what it gives up is stated), **embargo**
(exact after a stated delay), **not online** (why).

## Summary, ranked by value against cost

FP = a first-principles call (the scan settles it); T = a taste or scope question for the user.

| rank | item | verdict | shape of the work | class | state | FP / T |
|---|---|---|---|---|---|---|
| 1 | **`glm` offset / exposure**, then links `cloglog`, `probit`, `identity`, `sqrt` and families negative binomial (NB2, given alpha) and inverse Gaussian | build | extend `glm` | approximate, as `glm` today (one-pass Newton after a refit) | unchanged, O(k²) | **FP** for the offset: `glm`'s own docstring says a rate over exposure `w` passed as a weight gets standard errors about `sqrt(u)` too wide, and statsmodels' `GLM(offset=, exposure=)` is the definition. The new links and families are small once the offset lands (T only on how many) |
| 2 | **Survival through `glm`**: piecewise-exponential (Poisson with a log-exposure offset) and discrete-time hazard (binomial, `cloglog`) | build, as a how-to on rank 1, not a model | none past rank 1 | as `glm` | O((k+J)²), J intervals | **FP**: the piecewise-exponential likelihood equals a Poisson GLM's (Holford 1980; Laird and Olivier 1981), so it is rank 1's offset. **Cox partial likelihood: not online in bounded state (FP)**, its risk-set sums need every at-risk subject's features |
| 3 | **Markov-switching regression** (statsmodels `MarkovRegression`), then **Markov-switching AR** (`MarkovAutoregression`) | build | extend `hmm`: a target regressed on features within each regime | filter exact at fixed parameters; parameters approximate (online EM); smoothed probabilities with an embargo (`smooth_lag`, as today) | O(K²·k²) with Cappé's online EM; MS-AR O(K^(p+1)) more | **T** whether to build (rheon's regime users are the case); **FP** that it is `hmm`'s extension, not a new model, and that the filter is held to statsmodels `.filter()` as `exog_tvtp` already is |
| 4 | **Multinomial (softmax) logistic regression** (river `SoftmaxRegression`, statsmodels `MNLogit`, sklearn `LogisticRegression`, VW `--oaa`) | build | new model, `glm`'s machinery with Böhning's bound | approximate (bound-Newton, monotone in batch) | O(k² + C·k) with the bound; O((C−1)²k²) with a full Newton | **T**: reopens ENHANCEMENTS' "classification is binary" scope, a premise `ew_class`, the Hoeffding classifier and AMF have since left behind. FP that the bound keeps state at one k×k Gram |
| 5 | **Naive Bayes: multinomial, Bernoulli, complement, categorical** | build, cheap | extend `ew_class` (`likelihood=`) | **exact** (decayed counts) | O(C·p) | **T** on use (count and indicator features); **FP** that Gaussian NB is already `ew_class(covariance_type="diag")`, so this is an axis on `ew_class` |
| 6 | **Ordinal regression** (statsmodels `OrderedModel`: probit, logit, cloglog; offset) | build if wanted | new model on `glm`'s Newton and refit machinery | approximate (concave log-likelihood, as `glm`) | O((k+C−1)²) | **T** |
| 7 | **Streaming k-NN in a clock window** (river `KNNRegressor`/`KNNClassifier`, `LazySearch`, `SWINN`) | build if wanted; fold in PLAN 743 | new model | **exact** on the window | O(W·(p+t+2)), bounded by the window | **T**: reopens BEYOND-O-STATE's scope rejection ("river-and-MOA territory"). **FP** that it is admissible: the state is bounded by a window, which the bounded-state rule allows, and that rejection was on scope, not measurement |
| 8 | **Dynamic factor model** (statsmodels `DynamicFactor`, `DynamicFactorMQ`) | later; the two-step form is there today | new model on `kalman`'s filter | filter exact at fixed parameters; parameters approximate (online EM); smoother with an embargo | O(n·r + (r·p)²) collapsed | **T** (cost high). FP that the Doz-Giannone-Reichlin two-step estimator is `pca` scores into `vector_ar` |
| 9 | **Tobit / censored regression** | build if wanted | new model | approximate (Newton in Olsen's reparametrisation, concave) | O((k+2)²) | **T**. No Python library fits a Tobit: the oracle is the likelihood written by hand plus `scipy.optimize` |
| 10 | **Factorization machines** (river `facto`: FM, FFM, FwFM, HOFM; VW `--lrq`, `--lrqfa`) | low | new model, `sgd`'s step | approximate (SGD on a nonconvex loss; no batch answer to equal) | O(p·k) dense; O(p·F·k) field-aware | **T**. Bounded on rheon's dense feature columns; ENHANCEMENTS' objection holds only for one-hot ids |
| 11 | **Online matrix factorization** (river `reco`: `Baseline`, `BiasedMF`, `FunkMF`; VW `new_mf`) | do not build | — | approximate (SGD, nonconvex) | O((U+I)·(k+1)), grows with distinct users and items | **FP: out.** The state grows with the stream's distinct ids, and the item factors are shared across users, which a bank's independent groups cannot hold. Building it would need bank-wide shared state, an architecture change (the user's call if ever wanted) |

Beyond the eight candidates (section 9): online MLPs (sklearn `MLP*.partial_fit`, VW `--nn`),
linear one-class SVM and LODA, VARMA (an extension of `vector_ar`), structural
time-series components (an extension of `kalman`), VW's normalized and parameter-free
updates (an extension of `sgd`), SquareCB-style bandit exploration (an extension of
`bandit`), partial pooling across groups (an architecture question), and the families
that are out of scope (topic models, NMF, RBMs, dictionary learning, samplers).

Already planned, not a gap: Adaptive Random Forest (615), Hoeffding Adaptive Tree (616),
bagging and boosting wrappers (618), SGT (619) and AMRules (620) have their `rheon-core`
models built and wait on wiring. Kriging (701) and the neighbour-only RBF (743) overlap
item 7. Online-EM imputation (230) shares its machinery with item 8's missing-data
handling. 776 (decayed `half_space_trees`), 789 (`rcov` spot covariance) and 790 (robust
scatter) overlap no candidate.

---

## Overlap check

| candidate | what rheon has | prior record | the call |
|---|---|---|---|
| 1 Markov switching | `hmm` (Hamilton filter over Gaussian emissions on `features`; `exog_tvtp` held to statsmodels `MarkovRegression.filter()`, ORACLE-COVERAGE row 8; `smooth_lag`; `params`; priors), `bocpd`, `ar` | ENHANCEMENTS E60 (`hmm`); PLAN 522 | extend `hmm` with a target: emission `y \| x, s ~ N(x'β_s, σ_s²)` |
| 2 Dynamic factors | `pca` (svd, ccipca, oja), `vector_ar`, `kalman` (random-walk β, EKF/UKF, fixed-lag smoother) | none: no record names a DFM | the two-step form composes today; a full DFM is a new model on `kalman`'s filter |
| 3 FM / FFM | `rp.ops.interactions` + `ewridge` (exact but O(p⁴) Gram), `krls` (`poly` kernel) | ENHANCEMENTS §4: excluded 2026-09-10, "per-feature-value state ... O(data)" | that objection is about one-hot ids; on dense columns the state is O(p·k) |
| 4 Naive Bayes | `ew_class(covariance_type="diag")` is Gaussian NB, `var_smoothing` as sklearn's; the Hoeffding classifier's leaves have Gaussian NB, and a Bernoulli/hurdle part with Laplace's prior | ENHANCEMENTS E39 (done) | multinomial, Bernoulli, complement and categorical go on `ew_class` |
| 5 k-NN | `krls` (sliding-window kernel ridge), PLAN 743 (neighbour-only RBF, an idea), 701 (kriging study) | ENHANCEMENTS §4 and BEYOND-O-STATE §5.1: kNN excluded on scope | new model, beside 743; 743's neighbour search is the same code |
| 6 Survival | `glm` (Poisson, Gamma, binomial-logit, Tweedie; no offset), `bocpd`'s hazards (run-length, not covariate) | none | the bounded route is `glm` with an offset (rank 1); Cox is out |
| 7 Censored, ordinal | `glm`, `ew_class` (unordered classes), `quantile`, `expectile` | none (DIAGNOSTICS' "censored" is Page-Hinkley's cap) | two new models on `glm`'s Newton and refit machinery |
| 8 Matrix factorization | `bandit` (per-arm ridge) | ENHANCEMENTS §4: excluded 2026-09-10 | stays out |

---

## 1. Markov-switching regression and autoregression

| | |
|---|---|
| **Library surface** | statsmodels `MarkovRegression(endog, k_regimes, trend='c', exog=None, order=0, exog_tvtp=None, switching_trend=True, switching_exog=True, switching_variance=False)`; `MarkovAutoregression(endog, k_regimes, order, trend='c', exog=None, exog_tvtp=None, switching_ar=True, switching_trend=True, switching_exog=False, switching_variance=False)`. Fit by EM (`em_iter`) then BFGS. Outputs: filtered, predicted and smoothed (Kim) marginal probabilities, `expected_durations`, regime transition matrix, `loglikelihood`, the predictive mean. |
| **What rheon has** | `hmm`: K Gaussian regimes on `features` (full, tied, diag, spherical), Hamilton's filter, `exog_tvtp`/`tvtp_coef` (already held to `MarkovRegression.filter()` at fixed parameters, 3.4e-14 over 50 seeds), fixed-lag smoothing, partial learning (`params`), conjugate priors. It has no target: it is `MarkovRegression` with `exog=None` and switching intercept and variance only. |
| **The extension** | A `targets` argument on `hmm` (or a mode): the emission becomes `y \| x, s ~ N(x'β_s, σ_s²)`, `switching_exog` choosing which coefficients switch and `switching_variance` whether σ does. MS-AR in Hamilton's form `y_t − μ_{s_t} = Σφ_i (y_{t−i} − μ_{s_{t−i}})` filters over the joint state `(s_t, …, s_{t−p})`, K^(p+1) of them; `switching_ar` lets φ switch. The lag ring and its clock-break rule are `ar`'s. |
| **Class** | Filter at given parameters: **exact** (Hamilton's recursion; statsmodels' filtered and predicted probabilities and log-likelihood to ~1e-12, as the TVTP test). Parameters: **approximate**, online EM (Cappé 2011, "Online EM algorithm for hidden Markov models"): each regime's decayed sufficient statistics (Σγ x xᵀ, Σγ x y, Σγ y²) carried through an auxiliary recursion over K² pairs. Gives up: the batch MLE's use of smoothed probabilities over the whole sample, a global optimum (EM's local optima; label switching), and speed at the start. The start is guarded by condition (each regime's Gram conditioning and a likelihood-ratio test against K = 1, as `garch`'s start), never a row count. Smoothed probabilities: **embargo** (`smooth_lag` rows, as today). |
| **State** | K regimes, k regressors (intercept included), one target. Filter: 8K; transition counts: 8K²; per-regime statistics: 8K(k² + k + 2); Cappé's auxiliary statistics: 8K²(k² + k + 2). K = 3, k = 10: about 9 KB. MS-AR adds 8·K^(p+1) for the joint filter and p lags: K = 2, p = 4 is 256 B; K = 3, p = 4 is 1.9 KB; K = 4, p = 6 is 131 KB, near the cap. Bounded by shape. |
| **Prediction** | Before the update: `pred = Σ_l p̃_l x'β_l` from the predicted probabilities `p̃ = Πᵀp`; the predictive density is the mixture, so intervals read from its quantiles; `p̃`, `argmax p̃` and the row's log-likelihood as today. |
| **Oracle** | statsmodels `MarkovRegression` / `MarkovAutoregression` `.filter(params)` at given parameters (exact, tight tolerance); `.smooth(params)` for the embargoed smoother at the lag's horizon; `.fit()` at no decay for the estimated parameters, held statistically after the start, up to regime permutation; simulation with true parameters for recovery. |
| **Value / cost** | Value high for rheon's regime users (the regime-dependent beta is the question `hmm` cannot answer today). Cost medium-high: a new emission in `hmm`, a schema change, online EM written and proved. |

## 2. Dynamic factor models

| | |
|---|---|
| **Library surface** | statsmodels `DynamicFactor(endog, k_factors, factor_order, exog=None, error_order=0, error_var=False, error_cov_type='diagonal', enforce_stationarity=True)`, by MLE through the Kalman filter. `DynamicFactorMQ(endog, k_endog_monthly, factors, factor_orders, factor_multiplicities, idiosyncratic_ar1=True, standardize=True, endog_quarterly, obs_cov_diag)`, by EM (Bańbura and Modugno 2014): block factors, mixed monthly/quarterly frequency (Mariano-Murasawa aggregation), missing data, news decomposition. Outputs: filtered and smoothed factors, loadings, the common component, forecasts, nowcasts. |
| **What rheon has** | `pca` (the factors as principal components), `vector_ar` (a VAR on any columns), `kalman` (no general state-space form with given matrices). The Doz-Giannone-Reichlin (2011) two-step estimator is `pca`'s scores fed to `vector_ar`, in a second spec or a second bank over the first's output. |
| **Class** | Filter at given parameters: **exact** against `DynamicFactor.filter(params)`. Parameters: **approximate**, online EM for linear Gaussian state space (the factors' sufficient statistics Σ E[f fᵀ], Σ E[f_t f_{t−1}ᵀ], Σ y E[f]ᵀ, decayed). Gives up: the smoothed expectations batch EM uses (online EM uses filtered or fixed-lag ones), identification up to rotation. Smoother: **embargo**. |
| **State** | n series, r factors, p factor lags, idiosyncratic AR(1). With the idiosyncratic AR quasi-differenced out and the observation collapsed to r dimensions (Jungbacker and Koopman 2015): filter 8(rp)², loadings 8nr, idiosyncratic variance and AR 16n, EM statistics 8(2(rp)² + nr + n). n = 100, r = 3, p = 2: about 8 KB; n = 1,000: about 80 KB; within the cap to n ≈ 3,000. With the idiosyncratic terms in the state (as statsmodels does), the covariance is 8(rp + n)²: over 256 KiB from n ≈ 175. Bounded by shape either way. |
| **Prediction** | Before the update: `ŷ_t = Λ f_{t\|t−1}` plus the idiosyncratic AR forecast; a null series in a row is a missing observation the filter skips, so the ragged edge of a nowcast needs nothing special. |
| **Oracle** | statsmodels `DynamicFactor(...).filter(params)` and `.smooth(params)` at given parameters; `DynamicFactorMQ.fit()` (EM) at no decay for the estimated model, compared on the common component `Λf`, which is rotation-invariant. |
| **Value / cost** | Value medium-high for macro and cross-asset users, low elsewhere. Cost high (a general state-space filter, collapsing, online EM, mixed frequency). The two-step form covers the common case now; say so in the docs first. |

## 3. Factorization machines and field-aware FM

| | |
|---|---|
| **Library surface** | river `facto.FMRegressor/Classifier(n_factors=10, weight_optimizer, latent_optimizer, loss, sample_normalization, l1_weight, l2_weight, l1_latent, l2_latent, intercept, intercept_lr, weight_initializer, latent_initializer, clip_gradient, seed)`; `FFM*` (field-aware), `FwFM*` (field-weighted, adds `int_weight_optimizer`), `HOFM*` (higher order, `degree`). VW `--lrq` (low-rank quadratic between namespaces), `--lrqfa` (field-aware), `--lrqdropout`. |
| **Class** | **Approximate**: SGD (or AdaGrad, FTRL) on a nonconvex loss. There is no batch answer to equal; the fit depends on the seed and the row order. Gives up: any global-optimum guarantee. Deterministic and chunk-invariant with Philox draws for the initial latents. Coefficients do not decay on the clock (as `sgd` and `pa`); `n_eff` does (rule 8). |
| **State** | Dense numeric features p, factors k: FM 8(1 + p + pk), doubled with AdaGrad accumulators. p = 50, k = 8: 3.6 KB. FFM with F fields: 8·pFk (p = 50, F = 10, k = 4: 16 KB). HOFM of degree d: 8·pk(d − 1). Bounded on rheon's columns. It grows only with one-hot encoded ids (river's dict features), which is ENHANCEMENTS' objection; VW's hashing bounds that at 2^b slots, with collisions. |
| **Prediction** | Before the step: `ŷ = w₀ + Σ w_j x_j + ½ Σ_f [(Σ_j v_jf x_j)² − Σ_j v_jf² x_j²]`, O(pk). |
| **Oracle** | river `FMRegressor` / `FMClassifier` row for row, with river's latents pre-filled from rheon's initial draws and the same optimizer (exact to the order of sums); VW `--lrq` as a statistical second opinion (its normalized updates differ). |
| **Value / cost** | Low to medium. Its niche: pairwise interactions with p ≥ 20, where `interactions` + `ewridge` needs p²/2 columns and a Gram past the cap (p = 20: 210 columns, 350 KB). `krls`' `poly` kernel already fits exact degree-2 interactions within its atom budget. Cost medium; tuning-heavy for users. |

## 4. Naive Bayes

| | |
|---|---|
| **Library surface** | river `naive_bayes.GaussianNB()`, `MultinomialNB(alpha=1.0)`, `BernoulliNB(alpha=1.0, true_threshold=0.0)`, `ComplementNB(alpha=1.0)`. sklearn (`partial_fit`, `sample_weight`): `GaussianNB(var_smoothing)`, `MultinomialNB(alpha, force_alpha, fit_prior, class_prior)`, `BernoulliNB(+ binarize)`, `ComplementNB(+ norm)`, `CategoricalNB(+ min_categories)`. |
| **What rheon has** | Gaussian NB: `ew_class(covariance_type="diag", var_smoothing=)`, exact against sklearn. |
| **The extension** | `ew_class(likelihood="multinomial" \| "bernoulli" \| "complement" \| "categorical")` beside the Gaussian forms, reusing the label, `classes`, class prior, decay and window. |
| **Class** | **Exact**: every form's sufficient statistics are weighted counts, so the decayed counts equal sklearn's fit with `sample_weight = w·λ^age`; a window by subtraction, as `ew_class` does. |
| **State** | C classes, p features. Multinomial and Bernoulli: 8(Cp + C); complement adds the feature totals, 8p; categorical with m_j categories for feature j: 8(C·Σm_j + C), the categories declared up front as `classes` are. C = 5, p = 1,000: 40 KB. |
| **Prediction** | Before the update: the class posterior `log P(c) + Σ_j x_j log θ_cj` normalised (complement: the weights of the complement counts, sklearn's `norm` optional). |
| **Oracle** | sklearn `MultinomialNB`, `BernoulliNB`, `ComplementNB`, `CategoricalNB` with `sample_weight` (exact); river `naive_bayes` row for row at no decay. |
| **Value / cost** | Value low to medium: count and indicator features (event counts, flags) rather than rheon's usual continuous columns. Cost low. |

## 5. Streaming nearest neighbours

| | |
|---|---|
| **Library surface** | river `neighbors.KNNRegressor(n_neighbors=5, engine=None, aggregation_method="mean" \| "median" \| "weighted_mean")`, `KNNClassifier(n_neighbors, engine, weighted, cleanup_every, softmax)`; engines `LazySearch(window_size=50, min_distance_keep=0.0, dist_func)` (exact over a window) and `SWINN(graph_k=20, dist_func, maxlen=1000, warm_up=500, max_candidates, delta, prune_prob, n_iters, seed)` (an approximate neighbour graph); `anomaly.LocalOutlierFactor(n_neighbors, engine)`. sklearn's `KNeighbors*` has no `partial_fit`. |
| **Class** | Over a clock window: **exact** (the k nearest learned rows in the window, the same as sklearn fitted on the window's rows; ties broken by arrival order). SWINN: **approximate** (it misses some true neighbours; randomised, so Philox). |
| **State** | W window rows, p features, t targets: 8W(p + t + 2) (the stamp and the weight). p = 10, t = 1, W = 2,000: 208 KB; the default cap holds W ≈ 2,500 at p = 10. SWINN's graph adds about 16·W·graph_k (160 KB at W = 1,000), so under this cap a brute-force scan, O(Wp) a row, is the better design. Bounded by the window, which the bounded-state rule allows. |
| **Prediction** | Before the update, from learned rows only (time rule 1): the mean, median or weighted mean of the k neighbours' targets (class shares for a classifier); with a decay, each neighbour's weight is `w·0.5^(age/half_life)` times the distance weight. Distances need scaled features: given scales, or the window's own moments read at the row (still exact against sklearn on the window standardised the same way). |
| **Oracle** | sklearn `KNeighborsRegressor` / `KNeighborsClassifier` (`weights="uniform"` or `"distance"`) fitted on the window's rows; `NearestNeighbors` indices plus the decayed weights written from the definition; river `KNNRegressor(engine=LazySearch(window_size=W))` row for row on a row window. |
| **Value / cost** | Medium: a nonparametric baseline and an anomaly score (LOF) come with it. Cost medium; the per-row cost is the real limit (O(Wp)). Fold PLAN 743's neighbour-only RBF in: same window, same search. |

## 6. Online survival and hazard models

| | |
|---|---|
| **Library surface** | statsmodels `PHReg(endog, exog, status, entry, strata, offset, ties='breslow' \| 'efron')` (Cox; baseline cumulative hazard), `SurvfuncRight(time, status, entry, freq_weights)` (Kaplan-Meier), `GLM(..., family=Poisson(), offset=, exposure=)` (piecewise exponential), `GLM(family=Binomial(link=CLogLog()))` (discrete-time proportional hazards, Prentice and Gloeckler 1978). lifelines (MIT, not installed; a test-only dependency is allowed): `CoxPHFitter`, `CoxTimeVaryingFitter`, `PiecewiseExponentialRegressionFitter`, `WeibullAFTFitter`. river, sklearn and VW have none. |
| **Class** | **Cox: not online in bounded state.** Its partial likelihood's risk-set sums `Σ_{i at risk} exp(x_i'β)` move with β, so an exact pass needs every subject still at risk: state grows with the at-risk population. Stochastic forms with windowed risk sets (Tarkhan and Simon 2022) give up the partial likelihood itself. **Piecewise exponential: as `glm`** (approximate, converging to the batch MLE): its likelihood is a Poisson GLM's with offset `log(exposure)` and interval indicators. **Discrete-time hazard: as `glm`**, binomial with `cloglog` (or logit). **Kaplan-Meier / Nelson-Aalen on a fixed time grid: exact** (decayed event and at-risk counts per bin). |
| **State** | Piecewise exponential with J intervals and k covariates: `glm`'s O((k + J)²) Gram and refit buffer. Grid Nelson-Aalen: 16J. Cox: unbounded. |
| **Prediction** | Counting-process rows (one per subject and interval, prepared upstream in Polars): the hazard and the expected events `exposure·exp(x'β)` of the interval before its outcome is learned. The outcome is known at the interval's end, so `label_clock` = the interval end, and time rule 1 holds by the existing machinery. |
| **Oracle** | statsmodels `GLM(Poisson, offset=log t, var_weights=)` (the decayed weights) for the piecewise-exponential fit; `GLM(Binomial(link=CLogLog()))` for the discrete-time hazard; lifelines `PiecewiseExponentialRegressionFitter` and `CoxPHFitter` as second opinions on a no-decay window. |
| **Value / cost** | Value medium (churn, default, time-to-fill). Cost low once `glm` has an offset and `cloglog` (rank 1): a how-to, not a model. |

## 7. Censored and ordinal targets

| | |
|---|---|
| **Library surface** | Ordinal: statsmodels `OrderedModel(endog, exog, offset=None, distr='probit' \| 'logit' \| a scipy distribution)`, thresholds parametrised as the first plus `exp` increments; no weights argument. Censored: no Tobit in statsmodels (only truncated count models: `TruncatedLFPoisson`, `HurdleCountModel`); none in river, sklearn or VW. |
| **Class** | Ordinal (cumulative link): **approximate**, as `glm`: the log-likelihood is concave in (β, thresholds) for log-concave links (Pratt 1981), so `glm`'s refit-then-Newton recursion carries over, with the thresholds kept ordered. Tobit (left, right or interval censoring at given limits or limit columns): **approximate**, Newton in Olsen's (1978) reparametrisation `(γ, θ) = (β/σ, 1/σ)`, in which the log-likelihood is concave. Gives up, both: the batch MLE before the refit converges; the start guarded by the information matrix's conditioning, as `glm`. |
| **State** | Ordinal, C categories, k features: 8(k + C − 1)² plus `glm`'s refit buffer. Tobit: 8(k + 2)² plus the buffer. Bounded by shape. |
| **Prediction** | Ordinal: the category probabilities `F(θ_c − x'β) − F(θ_{c−1} − x'β)` and the modal category, before the update. Tobit: the latent mean `x'β`, the censored mean `E[y \| x]`, and `P(censored)`, before the update. |
| **Oracle** | `OrderedModel` fitted on the window (no decay), and a `GenericLikelihoodModel` subclass with weights written from the definition for the decayed fit; Tobit: the likelihood written from Amemiya (1973) and fitted by `scipy.optimize`, plus simulation with true parameters (the DCC precedent). |
| **Value / cost** | Ordinal: medium-low (ratings, credit grades, binned moves). Tobit: low to medium (fills, capped quantities). Cost medium each; they share `glm`'s refit and Newton code. |

## 8. Online matrix factorization for recommendation

| | |
|---|---|
| **Library surface** | river `reco.Baseline(optimizer, loss, l2, initializer, clip_gradient, seed)`, `BiasedMF(n_factors=10, bias_optimizer, latent_optimizer, loss, l2_bias, l2_latent, weight_initializer, latent_initializer, clip_gradient, seed)`, `FunkMF(n_factors, optimizer, loss, l2, initializer, clip_gradient, seed)`, `RandomNormal`; VW `--new_mf`, `--rank`. |
| **Class** | **Approximate**: SGD on a nonconvex loss, order- and seed-dependent. |
| **State** | 8(U + I)(k + 1) for U users and I items: U = 100,000, I = 10,000, k = 16 is 15 MB, and it grows with every new id in the stream. A group per user does not help: the item factors are shared by every user, and a bank's groups share no state. Hashing ids into B buckets bounds it at 8B(k + 1) but collides, and still needs one shared state. |
| **Prediction** | `μ + b_u + b_i + p_uᵀq_i` before the step. |
| **Oracle** | river `reco.BiasedMF` / `FunkMF` row for row. |
| **Value / cost** | Out: it fails the bounded-state rule, and fits only with a bank-wide shared state, an architecture change. |

## 9. Other families the libraries offer that rheon lacks

| family | libraries | what it would be in rheon | class | state | value / cost | FP / T |
|---|---|---|---|---|---|---|
| Multinomial logistic | river `SoftmaxRegression(optimizer, loss, l2)`, sklearn `LogisticRegression`, `SGDClassifier(loss="log_loss")` (one-vs-rest), statsmodels `MNLogit`, VW `--oaa`, `--csoaa`, `--ect`, `--log_multi`, `--plt` | new model on `glm`'s machinery; Böhning's (1992) bound `H ≤ ½(I − 11ᵀ/C) ⊗ Σxxᵀ` needs one k×k Gram | approximate (monotone bound-Newton in batch) | 8(k² + Ck) with the bound; 8(C−1)²k² with a full Newton (C = 10, k = 20: 286 KB, over the cap) | medium-high / medium (ranked 4 above) | T (scope) |
| GLM families and links | statsmodels families `NegativeBinomial(alpha)`, `InverseGaussian`; links `CLogLog`, `LogLog`, `Probit`, `Cauchy`, `Identity`, `Sqrt`, `Power`, `InverseSquared`; `offset`, `exposure`; `discrete.NegativeBinomial` (alpha estimated), `ZeroInflatedPoisson`, `HurdleCountModel` | `family.rs` objects for the given-alpha NB and inverse Gaussian, the links, an `offset` column; zero-inflated and hurdle models are two-part mixtures (a binomial and a count part, online EM) | as `glm`; alpha estimated and the zero-inflated mixtures approximate | unchanged | high / low (ranked 1) | FP for the offset; T on the list |
| Online neural nets | sklearn `MLPRegressor`/`MLPClassifier.partial_fit`, VW `--nn` | new model | approximate, nonconvex | 8(p·h + h·t), bounded by shape | low / medium-high (tuning, no oracle beyond row-for-row sklearn at a fixed seed) | T |
| One-class and projection anomaly scores | sklearn `SGDOneClassSVM`, river `OneClassSVM(nu, …)`, river `LODA(n_bins, n_random_cuts, seed)`, `LocalOutlierFactor` | a `sgd` loss (one-class hinge with ν); LODA a new model with Philox projections; LOF arrives with item 5's window | approximate (SVM); LODA exact given its projections and bins | O(p); LODA 8·n_cuts·(n_bins + p) | low; `half_space_trees`, `random_cut_forest` and `ew_cov`'s `mahal` cover the need | T |
| VARMA | statsmodels `VARMAX(order=(p, q), trend, error_cov_type, measurement_error)` | `vector_ar` plus MA terms by the pseudo-linear regression `sarima` uses | approximate (as `sarima`) | O((d(p+q))²) | low / medium | T |
| Structural time series | statsmodels `UnobservedComponents(level, trend, seasonal, freq_seasonal, cycle, autoregressive, irregular, stochastic_*, damped_cycle)` | `kalman` state forms (local level is today's intercept-only random walk; trend, cycle and seasonal are new) | filter exact at given variances; variances approximate | O(m²), m the state size | medium-low; `holt` (ETS), `stl` and `kalman` overlap | T |
| Student-t regression | statsmodels `miscmodels.TLinearModel` | `huber`'s reweighting with t weights (EM) | approximate | O(k²) | low; `huber`'s redescending norms cover it | T |
| `sgd` update rules | VW default normalized, adaptive, invariant updates (Ross, Mineiro and Langford 2013), `--coin` and `--freegrad` (parameter-free, Orabona and Pál 2016), `--OjaNewton` (sketched online Newton), `--svrg` | `sgd` schedules | approximate | O(k) more per target | medium (no learning rate to tune) / low-medium; ENHANCEMENTS declined momentum optimizers for want of a clock-decay meaning, and these need the same answer, which AdaGrad already has | T |
| Bandit exploration | VW `--cb_explore_adf` with `squarecb`, `regcb`, `cover`, `softmax`, `rnd`, `synthcover` | `bandit` policies | as `bandit` | as `bandit` | low-medium / low | T |
| Partial pooling across groups | statsmodels `MixedLM` | a shrinkage of each group's fit toward the bank's pooled fit | needs state shared across groups | — | medium / high: an architecture question, like item 8 | T |
| Multi-output and multiclass reductions | river `RegressorChain`, `ClassifierChain`, `OneVsRest`, `OutputCode`; sklearn `MultiOutput*`, `OneVsOne*` | composition of specs | — | — | low | T |
| Representation learning | sklearn `LatentDirichletAllocation`, `MiniBatchNMF`, `MiniBatchDictionaryLearning`, `BernoulliRBM`; VW `--lda` | — | — | topic models hold topics × vocabulary | out of scope (text and representation, not prediction on ordered streams) | T |
| Already covered | sklearn `Birch`, `MiniBatchKMeans`, `IncrementalPCA`, `SGDRegressor`, `PassiveAggressive*`, `Perceptron`; river `CluStream`, `DBSTREAM`, `DenStream`, `STREAMKMeans`, `BayesianLinearRegression`, `SNARIMAX`, `HoltWinters`, `stats.*`, `covariance.*`; VW `--ftrl`, `--cb`, `--bootstrap`, `--boosting`, `--quantile` loss | `kmeans`, `micro`, `gmm`, `pca`, `sgd`, `pa`, `ewridge(evidence=True)`, `kalman`, `sarima`, `holt`, `ewm_moments`, `ew_cov`, `ftrl`, `bandit`, PLAN 618, `quantile` | — | — | — | Perceptron, `PAClassifier`, `ALMAClassifier` and `AdPredictor` were declined in ENHANCEMENTS E28/E29 |

## Notes for whoever builds any of these

- Each is a new `ModelState` variant or a layout change: rule 5's fixtures, a loader from
  1.0, and the measured memory and speed cost (the budgets rule).
- The extensions keep every existing default and output: a new option defaults off.
- Starts and warm-ups are guarded by condition (conditioning, a likelihood-ratio test,
  the Newton decrement), never by a row count.
- The oracles above that run at given parameters (statsmodels `.filter(params)`) are the
  tight tests; the estimated-parameter comparisons are statistical bands after the start,
  as `glm`'s and `gmm`'s are today.
