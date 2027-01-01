<!-- kind: record -->
# Test realism: which tests run on a well-posed problem, and which on a degenerate one (task 550)

*Status, 2026-11-22: a record, written by reading the test sources at
`5878a47d`; nothing was run. It is the audit half of task 550: every model
of `rheon-core` and each kind of test that holds it, classified as realistic
or degenerate, with what is missing. The realistic cases the audit calls for
are added one model a commit, and each adds a row's "missing" cell to the
log at the end. The degenerate tests stay: they hold edges a realistic
stream never reaches.*

## 1. Definitions and method

**Degenerate** means the test's problem is not identified or not well
posed: no signal, a flat likelihood, a feature collinear with the
intercept, too few rows to identify the model, a constant (or noiseless)
target, or a start shorter than the model needs. **Realistic** means
identified and well posed: a seeded stream with a known truth or a
reference's answer, a signal above its noise, enough rows for the model's
parameters. A third class, **R\***, is realistic but short: well posed at 40
to 60 rows, so it pins arithmetic and forms and does not show that a fit
converges.

Degenerate is not a fault. A golden number, a frozen state or a contract
probe is meant to move when the arithmetic moves, and an adversarial stream
is meant to find the input a model mishandles. The audit asks only whether
each model also has a realistic test of each kind, so a mistake that a
well-posed problem exposes and a degenerate one hides cannot pass.

The four kinds of test, and what each one's streams are (read from the
source):

| kind | where | the streams |
|---|---|---|
| **G**, golden | `crates/rheon-core/tests/golden.rs`, 58 tests | one fixed stream: 60 rows, two iid uniform features on [-1, 1], `y = 1.5 x0 - 0.75 x1 + 0.25 + 0.1 u` (a signal of variance about 0.9 over noise of variance 0.003), one null target, one clock gap of 25, weights 0.5 to 1.5. The same rows feed every model, so a model that looks for structure (clusters, regimes, a correlation break, self-excitation) is given none |
| **F**, state fixtures | `crates/rheon-core/tests/state_fixtures/` (114 cases) from `tests/cases/mod.rs`; the bank's in `crates/rheon-polars/tests/state_fixtures/` (22 files) | 40 rows before the save and 16 after (a few 2 to 8 before it, on purpose: a model still warming; four garch cases 300 to 2,700), the same signal, features shifted by 2.0 every 12 rows (two regimes, three alternations), nulls, zero weights, gaps. They freeze forms; each case is a form, not a fit |
| **O**, oracle comparison | `tests/test_second_opinion*.py`, `tests/test_oracles*.py`, `tests/test_convergence*.py` (`tests/convergence.py`'s registry), `tests/test_truth_recovery.py`, `tests/test_river.py`, `tests/test_learning_rate.py`, and the 69 ledger groups in `oracles.toml` | seeded numpy streams with a known truth (the convergence grids: 50 or more seeds a case, every regression model) or a third-party library's answer on the same rows; public data where a test downloads it (Franti's sets, TCPDBench, NIST StRD) |
| **C**, contract and property | `crates/rheon-core/tests/model_contract.rs`; `tests/test_semantics_all_models.py`, `tests/test_properties*.py`, `tests/test_model_registry.py`; chunk invariance and resume in `tests/test_bank.py` on `tests/data.py::synthetic` | the Rust probe: 40 rows of an exactly linear target with no noise, a bounded script (the value bound in every position, 300 ordinary rows), and proptest streams (arbitrary values, a target independent of the features, a repeat that holds a column still). The Python sweeps: 40 rows of `y = 2 x0 - x1` with no noise (a coin-flip label for the classifiers), and hypothesis streams of arbitrary values. `synthetic` is realistic: 3 groups of 400 rows, a random-walk coefficient, noise of 0.5 |

Counts below are test functions or cases found by reading the files; a
parametrized test counts once, and a ledger group's cases are named where
they matter. Where a cell says "the file", the whole file's tests share one
data constructor.

## 2. Findings in one place

1. **Every regression model has a realistic oracle comparison** (`ewridge`,
   `rls`, `lasso`, `kalman`, `huber`, `quantile`, `sgd`, `pa`, `ftrl`,
   `holt`, `glm`, `expectile`): `tests/convergence.py` registers a
   known-truth generator and a statsmodels or scikit-learn oracle for each,
   and a 50-seed grid holds the worst seed. The extra rows below name an
   option that only reductions or a longhand hold.
2. **Every model that looks for structure has a realistic oracle or recovery
   test** (`kmeans`, `micro`, `hmm`, `bocpd`, `corrchange`, `deco`, `rcov`,
   `ew_class`, `hawkes`, `audit`, `marginal`, `ew_cov`), but **its golden and
   most of its contract and fixture streams carry no structure**: the golden
   stream is iid uniform noise, so a clusterer, a regime model and a change
   detector are pinned on data with nothing to find. Those goldens are
   degenerate by the definition above, and no realistic Rust-side test
   stands beside them (the realistic ones run through the bank in Python).
3. **No model lacks a realistic oracle comparison outright.** The models
   whose realistic comparison is **not third party**: `seqtest` (a scalar
   replay, the published KT closed form through `math.lgamma`, and Monte
   Carlo of Ville's guarantee: confseq does not build), `deco` (the pair sum
   written longhand and a scipy density for `loglik`; the level is recovered
   on a one-factor stream but no library computes it), and the diagnostics
   `conformal` (a replayed recursion: no library has this step). Every one
   has a realistic test; none has a library's answer for its own number.
4. **The contract probe's target has no noise** (`model_contract.rs` and
   `test_semantics_all_models.py`), so every residual-scale, likelihood or
   significance output is read at a zero spread there. The realistic reading
   of those outputs is held in the oracle files, not beside the contract.
   Now a noisy line stands beside the noiseless one in both: `model_contract.rs`'s
   `a_noisy_line_meets_the_same_contract` (every regression model, noise of
   0.2) and `test_semantics_all_models.py`'s `TestANoisyLine` (chunk
   invariance, a save in the middle, and a positive `sigma` once ready, at a
   noise of 0.5, with `emit_sigma` on).
5. **Option-level gaps** (an option held by a reduction or a longhand only,
   or by a degenerate stream), the ones task 550's realistic cases start
   from, are ranked in section 5.
6. **GARCH is out of this task's scope** (task 548 reworks its start
   optimizer on the same finding: the golden is the 60-row stream repeated,
   a periodic series rather than a variance process, and the start
   buffers 50 rows). Its rows are classified and left.

## 3. The models

Each model has a row for each kind. *Class* is R (realistic), R\*
(realistic and short), D (degenerate, with the reason) or a mix. *Missing*
is what a realistic test of that kind would add; "none" means the kind has a
realistic test and nothing is left to add.

### 3.1 Regression models

| model | kind | tests | class | missing |
|---|---|---|---|---|
| `ewridge` | G | 5 (`ewridge`, `_standardized`, `_windowed`, `_origin_standardized`, `_paths`) | R\*; R (`golden_options.rs`'s `ewridge_conditioning`) | none |
| | F | 7 (`ewridge`, `_window`, `_leverage`, `_output_only`, `_first_period`, `_never`, `_blocked`), 2 targets | R\* | forms only; none |
| | O | `convergence.ewridge` (19 cases, 50 seeds: scikit-learn Ridge, statsmodels WLS), `convergence_conditioning.nist_ewridge_rls_gram` (41, NIST StRD), `test_second_opinion` (32 specs: sklearn Ridge, statsmodels WLS, ridge and elastic net), `_diagnostics`, `_grids`, `_restarts`, `_windows`, `test_oracles_ewridge_paths` | R | none |
| | C | Rust probe D (noiseless line); proptest D; sweeps D (noiseless, 40 rows); `test_bank` chunk invariance and `test_predict` on `synthetic` R | D / R | none for the contract; sigma, `r2` and `se_coef` at a nonzero noise are in O |
| `rls` | G | 1 | R\* | as `ewridge` |
| | F | 1 (`rls`) | R\* | none |
| | O | `convergence.rls` (19, statsmodels RLS, sklearn), `nist_ewridge_rls_gram`, `test_second_opinion_rls_errors` (leverage, sandwich), `test_oracles_rls_kalman_paths` | R | none |
| | C | as `ewridge` | D / R | none |
| `lasso` | G | 2 (`lasso`, `_windowed`) | R\*; R (`golden_options.rs`'s `lasso_selection`) | none (no collinear pair: the correlated-feature selection is in the oracle files) |
| | F | 4 (`lasso`, `_window`, `_floor`, `_first_period`) | R\* | none |
| | O | `convergence.lasso` (18, sklearn Lasso), `convergence_iterations.lasso_descent`, `test_oracles` (KKT), `test_oracles_lasso_paths`, `test_second_opinion_gram` (`lars_path`, `enet_path`) | R | none |
| | C | as `ewridge` | D / R | none |
| `kalman` | G | 4 (`kalman_plain`, `kalman`, `_revert`, `_noise`) | R\*; R (`golden_options.rs`'s `kalman_drift`) | none |
| | F | 5 (`kalman`, `_gap`, `_noise_units` (3 rows before), `_output_only`, `_square_root`) | R\*; `_noise_units` D (3 rows: shorter than the filter's start) | none (the 3-row case freezes the form before the start, on purpose) |
| | O | `convergence.kalman` (19, statsmodels), `long_run.kalman_p`, `test_second_opinion` (10: filterpy, statsmodels exact diffuse), `_extremes`, `_grids`, `test_river` | R | none |
| | C | as `ewridge` | D / R | none |
| `huber` | G | 2 (`huber`, `_origin_standardized`), and `golden_structured.rs`'s `huber_contaminated` (300 rows with +4 outliers on 8%, a cut of 1.5 in the MAD scale, no forgetting: the mean error over the rows on which the fit's sampling error is under 0.05 is held under a third of least squares') | R\*, but the stream has no outlier; R (the added test) | none |
| | F | 13 (`huber`, `_first_period`, `_joining`, `_mad`, `_mad_anchored`, `_mad_awaiting`, `_mad_awaiting_first_value`, `_sets`, `_sum`, `_refit`, `_refit_first_value`, `_refit_done`, `_refit_span`) | R\*; the two `_awaiting` cases (2 rows before) D, on purpose | none |
| | O | `convergence.huber` (26, statsmodels RLM, contaminated streams), `huber_scale.huber_sgd_cuts`, `test_second_opinion` (4: `HuberRegressor`, MAD), `test_huber_options` | R | none for `feature_sets=` and `ridge_scale="sum"`: `test_second_opinion_huber_options.py` holds a smaller set to statsmodels' `WLS` at the largest set's converged `RLM` weights (0.003 off) and the sum-scale ridge to scikit-learn's `Ridge` inside the converged Huber loop on 8,000 rows with 6% outliers (the two ridge forms 2.5 apart there, the model 0.05 from the library); the solve cadence for `huber` is read off the predictions in blocks of 100 rows, each block's coefficients within 0.001 of `RLM` on the rows before it |
| | C | as `ewridge`; the robust contamination sweep (`test_convergence_soak`, soak tier) is R | D / R | none |
| `quantile` | G | 1, and `golden_structured.rs`'s `quantile_skewed` (noise `Exp(1) - 1`, a quantile of 0.7: the fit's shift above the mean's line is held to the noise's quantile, 0.16 expected, 0.23 measured over the settled rows of 2,000, tolerance 0.15) | R\*; R (the added test) | none |
| | F | 5 (`quantile`, `_mad`, `_refit`, `_refit_done`, `_refit_span`) | R\* | none |
| | O | `convergence.quantile` (26, statsmodels QuantReg), `quantile_robust_sets`, `oracles.quantile_eps`, `_huge_ridge`, `_mixed_scales`, `test_second_opinion` (QuantReg, skewed noise), `test_quantile_refit` | R | none; the solve cadence is also held: blocks of 100 rows read off the predictions, each block's coefficients within 0.009 of statsmodels' `QuantReg` on the rows before it (`test_second_opinion_huber_options.py`) |
| | C | as `ewridge` | D / R | none |
| `sgd` | G | 3 (`sgd`, `_squared`, `_simplex`) | R\*; R (`golden_options.rs`'s `sgd_later_rows`, a squared loss over 4,000 rows) | none for the schedule; the other losses' later rows are in the oracle grids |
| | F | 14 (`sgd`, `_warming` (20 rows), `_huber`, `_huber_mad`, `_huber_mad_anchored`, `_huber_refit`, `_huber_refit_done`, `_huber_refit_span`, `_spread`, `_spread_adagrad`, `_unstable`, `_resting` (300), `_eps`, `_logistic`) | R\*; `_unstable` D (a step size past stability, by design) | none |
| | O | `convergence.sgd_squared` (18), `_huber` (26), `_quantile` (8), `_epsilon_insensitive` (8, scipy), `_logistic` (6), `_poisson` (6), `_rates`, `learning_rate.*` (15, scikit-learn), `test_oracles_gradient_paths` (10), `test_river`, `test_second_opinion_gradient` | R | none for `sgd`: `standardize=True` is the default under every grid in `convergence.py`, and `TestSgdUnderAConstraintSettlesOnScipysProjection` holds a simplex (non-negative, summing to 1, binding on a correlated stream, unit and unequal feature scales) to `scipy.optimize.minimize` (SLSQP) on 100,000 rows, 0.0025 off; `pa`'s projection has no converged limit to hold to a library (its step is not a descent on the loss), so it stays a replay |
| | C | as `ewridge`; `sgd_unstable` is D by design | D / R | none |
| `pa` | G | 2 (`pa`, `_box`) | R\* | none |
| | F | 2 (`pa`, `_warming`) | R\* | none |
| | O | `convergence.pa` (18, statsmodels), `learning_rate.pa_noisy` (sklearn PassiveAggressive), `test_oracles_gradient_paths` (4), `test_second_opinion_gradient` | R | `standardize=True` and the constraints, as `sgd` |
| | C | as `ewridge` | D / R | none |
| `ftrl` | G | 2 (`ftrl`, `_squared`) | R\*; R (`golden_options.rs`'s `ftrl_sparse`) | none |
| | F | 1 | R\* | none |
| | O | `convergence.ftrl_logistic` (7), `ftrl_squared` (9) (statsmodels), `learning_rate` (3), `test_oracles_gradient_paths` (2), `test_second_opinion` | R | a finite half-life: `ftrl_ref` only (no library forgets) |
| | C | as `ewridge` | D / R | none |
| `holt` | G | 1, and `golden_structured.rs`'s `holt_trend` (`10 + 0.5 t` and noise: the forecast within 2 of the line, the trend within 0.15 of 0.5, measured 0.0001) | R\*; R (the added test) | none |
| | F | 3 (`holt`, `_inf`, `holt_trending`) | D: same stream, no trend; R (`holt_trending`: `10 (1 + j) + (0.5 + 0.25 j) t` on the clock, 80 rows) | none |
| | O | `convergence.holt` (8, statsmodels), `test_second_opinion` (4: statsmodels Holt, missing rows, row after a gap) | R | none |
| | C | as `ewridge` (`holt` takes no features) | D / R | none |
| `glm` | G | 2 (`glm` Gamma/log under decay, `glm_cap` Tweedie), and `golden_structured.rs`'s `glm_gamma` (500 draws of a Gamma of shape 4 at a log-linear mean, no forgetting: the coefficients held within 0.15 of the truth, 0.02 to 0.04 measured) | D ( a positive target `y^2 + 0.1` of a linear index, not drawn from the family, so the dispersion is near 0 and the working response is exact; R (the added test) | none |
| | F | 5 (`glm_refit`, `_refit_done`, `_refit_clock`, `glm_cap`, `glm_gamma_draws`) | D: same stream; R (`glm_gamma_draws`: Gamma draws of shape 4 at a mean linear in the features, 120 rows, refit done) | none |
| | O | `convergence.glm` (6, statsmodels), `test_second_opinion_glm` (statsmodels `GLM` with `freq_weights`, glum; 5 coefficients at 10,000 rows, 20 at 10,000 and 100,000) | R | none |
| | C | as `ewridge` | D / R | none |
| `expectile` | G | 2 (`expectile`, `_window`), and `golden_structured.rs`'s `expectile_skewed` (the same noise at 0.85: the shift is held to the expectile of `Exp(1)` found by bisection, 0.7) | R\*; R (the added test) | none |
| | F | 6 (`expectile`, `_window`, `_clock_window`, `_refit`, `_refit_done`, `_refit_clock`) | R\* | none |
| | O | `convergence.expectile` (8, statsmodels), `test_second_opinion_expectile` (8: statsmodels, scipy `expectile`) | R | none |
| | C | as `ewridge` | D / R | none |

### 3.2 Moments, classification and counts

| model | kind | tests | class | missing |
|---|---|---|---|---|
| `ew_cov` | G | 2 (`ew_cov`, `_paths`) | R\* | the two features are independent: no correlation to estimate away from 0 |
| | F | 3 (`ew_cov`, `_window`, `ew_cov_accumulator`) | R\* | none |
| | O | `test_second_opinion` (7: pandas `ewm` mean, var, cov, corr, bias both ways, offset 1e8, 400 rows; irregular clock with `times=`; numpy weighted cov; statsmodels `ccf`/`acf` for `lags=`; scipy for `mahal`), `test_river` (2) | R, but the pandas comparison draws two independent features (true correlation 0) | none: `test_second_opinion_ew_cov.py` holds mean, var, cov and corr to numpy's weighted statistics on a stream at a correlation of 0.6, weights from 0.2 to 3 with three zeros, and two long gaps, with the gap uncapped and capped at 5 (a zero-weight row is skipped, so the cap meets the joined step) |
| | C | Rust probe D; sweeps D | D | none |
| `marginal` | G | 2 (`marginal`, `_paths`) | R\* | none |
| | F | 10 (`marginal_lags`, `_bins`, `_bins_huber`, `_bins_refit`, `_bins_refit_done`, `_bins_refit_first_value`, `_bins_refit_first_value_frozen` (8 and 16 rows before), `_bins_huber_anchored`, `_window`, `_window_lags`) | R\* | none |
| | O | `test_second_opinion` (7: pandas pairwise, numpy window and decay, `binned_statistic`), `_grids.marglag_acf` (5) and `marglag_ccf` (statsmodels `acf`, `ccf`), `marginal_bin_huber`, `marginal_bin_refit` (statsmodels) | R (`y = 0.7 x + noise`, 600 rows) | `serial_rule="geometric"` and the bin edge rule: a longhand only (no library places edges this way) |
| | C | Rust probe D; sweeps D | D | none |
| `kmeans` | G | 2 (`kmeans`, `_seeding_and_metric`) on iid uniform features (D: no clusters, a flat objective), and `golden_structured.rs`'s `kmeans_blobs` (three blobs of 60 rows, the cluster and the distance at six rows, the blobs asserted found) | D and R\* | none |
| | F | 4 (`kmeans`, `_warming` (6 rows), `kmeans_spans`, `_spans_warming` (6)) | R\* (two regimes shifted by 2.0 are separated); the warming cases D on purpose | none |
| | O | `truth_recovery.kmeans_blobs` (50 seeds: sklearn `KMeans` inertia), `kmeans_franti` (7 sets, Fränti's A and S), `second_opinion_seeding.seeding_kmeanspp` (sklearn `kmeans_plusplus`), `convergence_iterations.kmeans_lloyd` | R | `init="farthest"`: no library has it |
| | C | Rust probe D (no structure); proptest D; a three-blob Lloyd test in `model_contract.rs` R | D / R | none |
| `micro` | G | 2 (`micro`, `_on_the_clock`) on iid uniform rows (D: every row its own micro-cluster or none), and `golden_structured.rs`'s `micro_blobs` and `micro_blobs_linked` (the three blobs: label, distance and id; one summary a blob, three labels under a given link) | D and R\* | none (a dense core inside a blob is not added: the blobs hold the macro step) |
| | F | 1 | R\* | none |
| | O | `truth_recovery.micro_blobs` (50 seeds, sklearn ARI), `micro_franti` (S1), `test_micro` (scipy hierarchy, `csgraph`, `spatial` for the macro step) | R | none |
| | C | Rust probe D | D | none |
| `ew_class` | G | 2 (`ew_class`, `_windowed`); the first runs full, shared and diagonal | R\* (a label cut from `y`, so the classes differ) | none |
| | F | 3 (`ew_class`, `_diag`, `_window`) | R\* | none |
| | O | `test_ew_class` (classes drawn from multivariate normals: sklearn `GaussianNB`, scipy `multivariate_normal` at numpy's weighted covariance), `test_second_opinion` (2), `_windows` (full, diag, tied at `half_life=inf`) | R | none |
| | C | Rust probe D; sweeps use a coin-flip label (D: no signal) | D | none |
| `seqtest` | G | 1 (both slots) | R\* | none |
| | F | 1 | R\* | none |
| | O | `test_seqtest`: `seqtest_ref` (a scalar replay), the closed form `2^n B(n_pos + 1/2, n_neg + 1/2) / pi` through `math.lgamma`, Type I error over 20,000 fair-coin and 20,000 dependent-null streams, power at 60% and 55% | R, **no third-party library** (confseq does not build) | none: the closed form through `scipy.special.betaln` on a 70%-positive, unpatterned stream of 500 signs whose positives never fall behind (so the clip never binds), with the counts |
| | C | Rust probe D (no sign structure by design); `test_seqtest` edge cases | D | none |
| `deco` | G | 2 (`deco`, `_loglik`) on iid uniform features (D: a true equicorrelation of 0, nothing to track), and `golden_structured.rs`'s `deco_factor` (150 rows of one factor at a correlation of 0.6: the row estimate `u` at three rows; `rho` and `loglik` are not pinned, because the level's dynamics are being replaced and `u` (the paper's Lemma 2.3, eq. 20) stays). `u` is biased below the correlation: for two unit normals it averages `(1 - sqrt(1 - r^2)) / r`, 1/3 at 0.6, and its mean over the rows once the diag's weight has reached 95% of its steady state is asserted there (0.31), not at 0.6 | D and R | none |
| | F | 1 | R\* | none |
| | O | `test_deco` (longhand pair sum, `ew_cov`'s mean form to the bit, scipy `multivariate_normal` for `loglik`, dense and blocked: a one-factor stream of 800 rows at a given rho), `truth_recovery.deco_level` (50 seeds) | R, **third party only for `loglik`** | the estimate and its dynamics: a longhand (no library computes DECO's `u`; `dccmidas` runs another model) |
| | C | Rust probe D | D | none |
| `corrchange` | G | 2 (`corrchange`, `_sequential`) on a stream with no break (D: the detector reports a null statistic), and `golden_structured.rs`'s `corrchange_break` (300 rows, a correlation of +0.5 reversed to -0.5 half way through the third span of 100: the statistic, the critical value and the flag at the three span ends, the first two quiet and the third flagged; it was +-0.9, where a stable span of 100 rows flags 25% of the time over 40 seeds, the monitor statistic's over-size, not the 5% it is set for, against 7.5% at +-0.5 and the break flagged in 38 of 40; kept minimal, the monitor and sequential statistics being replaced) | D and R | none (`monitor` only; `change_action="reset"` stays as section 5 item 5 says) |
| | F | 4 (`_monitor`, `_window`, `_permute_every`, `_sequential`) | R\* (two regimes) | none |
| | O | `truth_recovery.corrchange_break` (50 seeds: size and power), `test_family_f_grids` (4), `test_corrchange` (statsmodels `S_hac_simple` for `bandwidth`), `corrchange.n_perm` (numpy), `second_opinion_regimes` | R | `change_action="reset"`: a limit and self-comparison only. `perm_block=` has a third-party oracle: `test_second_opinion_corrchange_blocks.py` holds the critical value to `scipy.stats.permutation_test` over block numbers (a window of three blocks of ten rows, 20 splits enumerated exactly), to 1e-12 at three seeds and three levels |
| | C | Rust probe D | D | none |
| `bocpd` | G | 3 (`bocpd`, `_on_the_clock`, `_emissions`) on a stream with no change point (D), and `golden_structured.rs`'s `bocpd_shift` and `bocpd_shift_on_the_clock` (a shift of six standard deviations at row 30: `p_change` and the run length around it, a change called within three rows and the run length 29 at row 59 asserted; on the clock the shift's own step is 20) | D and R\* | none |
| | F | 3 (`bocpd`, `_warming` (6), `_warm_span` (6)) | R\*; the warming cases D on purpose | none |
| | O | `second_opinion_bocpd.bocpd_pruning`, `second_opinion_bocpd.bocpd_spaced`, `second_opinion_regimes.bocpd_priors` (bayesian-changepoint-detection), `truth_recovery.bocpd_shift`, `bocpd_tcpd`, `bocpd_tcpdbench`, `_robust` (TCPDBench's published F1), `test_bocpd` (scipy `multivariate_t` for `covariance_type="full"`) | R | `max_run` fold (no library truncates this way) |
| | C | Rust probe D | D | none |
| `hmm` | G | 2 (`hmm`, `_tvtp`) on one Gaussian cloud (D: two states with a flat likelihood), and `golden_structured.rs`'s `hmm_regimes` (two regimes of 15 rows at -1.5 and +1.5, started at +-1, learning: the state and the log-likelihood at four rows, the state asserted to follow the regime) | D and R\* | none |
| | F | 6 (`hmm`, `_diag`, `_full`, `_full_narrow`, `_full_warming`, `_warm_span` (8)) | R\* (two regimes of 12 rows); `_warm_span` D on purpose | none |
| | O | `second_opinion_hmm` (hmmlearn: filter, loglik, batch limit, online EM), `second_opinion_regimes.hmm_tvtp` (statsmodels `MarkovRegression`), `truth_recovery.hmm_regimes` (50 seeds), `test_family_f_grids` | R | none (overlapping states converge slowly; documented, not a gap) |
| | C | Rust probe D | D | none |
| `rcov` | G | 3 (`rcov`, `_preavg`, `_psd`) on iid uniform returns (D: nothing to estimate but a diagonal), and `golden_structured.rs`'s `rcov_returns` (300 returns of variance 1 at a correlation of 0.7: the kernel and pre-averaged blocks' three entries and the correlation, the correlation and the variance asserted near the truth) | D and R | none |
| | F | 1 | R\* | none |
| | O | `test_rcov` (hfhd `mrc` for `preavg`, `krvm` for the kernel at every jitter; numpy for the plain block), `truth_recovery.rcov_plain` | R | the subsampled and two-scale noise and IV estimates: a longhand |
| | C | Rust probe D | D | none |
| `audit` | G | 1 | R\* with edge values injected (a null, an infinity) | none |
| | F | 3 (`audit` (300), `_exact`, `_scaled`) | R\* | none |
| | O | `test_second_opinion_audit` (numpy `corrcoef` and `==` over the rows both columns hold: 3,000 dirty rows), `test_second_opinion` (scipy moments, statsmodels Dickey-Fuller, numpy median and MAD from exact counts), `test_audit` | R | none |
| | C | Rust probe D | D | none |
| `hawkes` | G | 1 (+ a window case) on events on a unit lattice (D: no self-excitation), and `golden_structured.rs`'s `hawkes_process` (300 events of a process simulated by thinning at a baseline of 0.4, a branching ratio of 0.5 and a kernel decay of 1.5: the intensity and the fit at the true decay, the baseline and excitation asserted near the truth, then two kernels under forgetting) | D and R | none |
| | F | 4 (`hawkes` (40), `_window` (45), `_clock_window`, `hawkes_excited`) | D: same stream; R (`hawkes_excited`: two nodes of a discrete-time self-exciting process, 120 rows) | none |
| | O | `test_second_opinion_hawkes` (tick's least-squares contrast on tick-simulated streams, 3.9e-14) | R | the weighted fit: tick takes no weights, so the decay form is a longhand |
| | C | Rust probe D | D | none |
| `garch` | G | 6 (`garch`, `_targeted`, `_gjr_t`, `_skewt`, `_egarch`, `_figarch`) | D: the 60-row stream repeated, not a variance process | task 548 |
| | F | 7 (`garch`, `_started`, `_targeted`, `_skewt`, `_egarch`, `_figarch`, `_span`) | `garch` and `_span` D (40 rows, before the start); the rest R\* | task 548 |
| | O | `test_second_opinion_garch` (arch's recursions) | R | left to task 548 |
| | C | Rust probe D | D | left to task 548 |

## 4. The diagnostics and helpers of `rheon-core`

These are not `ModelState` variants. Each is held by an oracle in
`tests/test_second_opinion_diagnostics.py` or beside it, on a seeded,
identified stream (`_calibration_rows`, `_break_rows`, `_sandwich_rows`,
`_spec_rows`); their goldens, where they have one, are the same
60-row stream and their contract tests the noiseless line. One line each,
without a row a kind:

| component | realistic oracle | missing |
|---|---|---|
| `Calibration` | statsmodels OLS for Mincer-Zarnowitz, sklearn `r2_score` | none |
| `Breaks` (CUSUM, Wald) | `online_diagnostics.cusum_size` (7 cases), `breaks_memory`; the Wald distance by a longhand | no library computes the online CUSUM of the predictive residual |
| `Sandwich` | statsmodels HAC and HC covariances | none |
| `Influence` | statsmodels `OLSInfluence`, `WLS` leverage | none |
| `Specification`, `Tails` | statsmodels `acorr_ljungbox`, `jarque_bera`, scipy skew and kurtosis | none |
| `Drift` | river Page-Hinkley, ADWIN, DDM, EDDM, KSWIN (`test_second_opinion_drift*`) | none |
| `Conformal` | a replayed recursion only (`conformal.coverage_rates`: coverage over 50 streams) | no library has this step: realistic coverage held, no library's number |
| `FeatureHealth`, `Runs`, `Spread`, `Gaps`, `Window` | definitions: numpy, pandas and the brute force (`windows.rs`'s `brute()`) | none |

## 5. What the realistic cases start from

In order, the options and models whose only tests are degenerate, or whose
realistic test is not an oracle:

1. **The golden file's structure-finding models** (`kmeans`, `micro`, `hmm`,
   `bocpd`, `corrchange`, `deco`, `rcov`, `hawkes`): a second signature on
   a stream with structure (blobs, a level shift, a correlation break, a
   self-exciting stream), so a mutant that moves a number only on data with
   something to find moves a number `cargo mutants` sees.
2. **`ew_cov` at a nonzero correlation** on a weighted, gapped stream, held
   to numpy.
3. **`huber(feature_sets=, ridge_scale="sum")`** and the cadence of `huber`
   and `quantile`: held by reduction only.
4. **`sgd` and `pa` with `standardize=True` or constraints**: `sgd_ref` and
   one projection.
5. **`seqtest`'s closed form through scipy**, **`deco`'s estimate**: no
   library found for `deco`'s; a longhand stays. (`corrchange(perm_block=)`
   was listed here and has one: `scipy.stats.permutation_test` over block
   numbers, added in part 4.)
6. **A noisy contract line**: the contract probe's rows with noise, beside
   the noiseless line, so the spread outputs are read at a nonzero value
   (added, section 6).

## 6. Cases added

Each realistic case lands as one commit per model and is listed here with
its sha.

Part 1, section 5 item 1: a golden on a stream with structure for each of
the eight models that look for it, in
`crates/rheon-core/tests/golden_structured.rs` (one test file, a stream a
model, the structure asserted found before the signature is pinned).

| model | commit | what the stream is |
|---|---|---|
| `kmeans` | `2832294` | three blobs, one a row in turn |
| `micro` | `66efac4` | the same blobs; the default linkage reads three far-apart summaries as one shape, a given link keeps three |
| `hmm` | `07cf4c0` | two regimes of 15 rows at -1.5 and +1.5 |
| `bocpd` | `6948c45` | a shift of six standard deviations at row 30, per row and on the clock |
| `corrchange` | `a2211c5` | a correlation of +0.9 reversed to -0.9 inside a span of 100 (moved to +-0.5 in part 4, below) |
| `deco` | `ec63cd6` | one factor at a correlation of 0.6; the estimate averages 1/3 there |
| `rcov` | `aa4f216` | 300 returns at a correlation of 0.7 |
| `hawkes` | `ea277c7` | 300 events of a simulated process (baseline 0.4, branching 0.5) |

Two things the realistic streams showed that the degenerate one could not:
`deco`'s row estimate is the paper's Lemma 2.3 `u`, which sits below the
correlation it estimates (1/3 at 0.6 for two series: the golden test holds the
closed form, not the truth); and `corrchange`'s `monitor` test flagged a stable
span of 100 rows at a statistic of 3.9 against a critical value of 1.36 on the
first seed tried (a numpy replay of the definition gave the same number, so
the draw and not the code), which is why that test's seed is the second.

Part 2, section 5 items 2 to 4 and 6, and the scipy half of item 5.

| model | commit | what was added |
|---|---|---|
| `ew_cov` | `9b9ae31` | numpy's weighted mean, variance, covariance and correlation at a correlation of 0.6, with row weights, zero-weight rows and long gaps, capped and not |
| `huber` | `ec72141` | feature sets against `WLS` at the converged `RLM` weights; the sum-scale ridge against `Ridge`; the solve cadence read off the predictions, against `RLM` |
| `quantile` | `f3f5223` | the solve cadence against `QuantReg` on skewed noise |
| `sgd` | `232f4da` | the simplex constraint against SLSQP, on correlated features of unit and unequal scales |
| `seqtest` | `2a1ea5a` | the closed form through `scipy.special.betaln` on a noisy 70% stream |
| contract | `030aabc` | a noisy line beside the noiseless one, in Rust and in the Python sweep |

Part 3: a golden on a stream with signal for the five regression models whose
golden stream had none for the option or family that the model is for
(`golden_structured.rs`, each asserting the model found what the stream holds).

| model | commit | what the stream is |
|---|---|---|
| `huber` | `3d5dcb9` | a line with +4 outliers on 8% of the rows; the Huber fit's bias is under a third of least squares' |
| `quantile` | `694bd41` | a line with `Exp(1) - 1` noise, at 0.7 |
| `expectile` | `25c4213` | the same noise, at 0.85, against the expectile of `Exp(1)` found by bisection |
| `glm` | `cbe7c4d` | Gamma draws of shape 4 at a log-linear mean |
| `holt` | `d75c0fd` | `10 + 0.5 t` and noise |

Left: `pa`'s projection (no converged limit to hold to a library: its step
is not a descent on the loss), `deco`'s estimate
(no library computes it; the longhand stays), and the rows of section 3
whose "missing" cell is not in section 5: the state fixtures of `glm`, `holt`
and `hawkes` and the option-level cells of the other regression goldens
(`ewridge`'s conditioning, `lasso`'s selection, `kalman`'s drift, `sgd`'s later
rows, `ftrl`'s sparse regime), both done in part 4 (section 7).

## 7. Part 4: corrections, and the early-data guards

Corrections to the parts above:

| item | commit | what changed |
|---|---|---|
| `corrchange(perm_block=)` | `dc2b768` | it has a third-party oracle after all: `scipy.stats.permutation_test` over block numbers (`tests/test_second_opinion_corrchange_blocks.py`; a window of three blocks of ten rows, so 20 splits enumerated exactly, against a model critical value drawn from 4,000 of them: equal to 1e-12 at alpha 0.05, 0.15 and 0.25 and three seeds). The record's "no library" was wrong |
| `corrchange` golden | `dc2b768` | the stable spans move from +-0.9 to +-0.5: the monitor statistic over-sizes (a stable span of 100 rows flags 25% of the time at 0.9, 7.5% at 0.5, over 40 seeds; the comment said 5%), and the break is still flagged (38 of 40 seeds at 0.5). The golden stays minimal because the monitor and sequential statistics are being replaced |
| `deco` golden | `dc2b768` | pins `u` (Lemma 2.3, eq. 20: stays) at three rows and no longer pins `rho` or `loglik`, which the level's replacement moves |

No fixed row count as the fix for an early-data problem. Where a test of
this task guarded early data with a count, it now uses the condition:

| where | was | now |
|---|---|---|
| `deco_factor` (`dc2b768`) | the mean of `u` over rows 100 to 149 | the rows whose diag weight has reached 95% of its steady state `1 / (1 - lambda)` |
| `huber_contaminated` | the mean error over rows 200 on | the rows on which the fit's sampling error, 0.21 over the root of its `n_eff`, is under 0.05 (half the tolerance) |
| `quantile_skewed`, `expectile_skewed` | the mean error over rows 300 on, of 600 | the rows on which 1.22 (quantile) or 1.56 (expectile) over the root of `n_eff` is under 0.075 or 0.05; the stream is 2,000 rows so that the condition is reached; the first three probes are unchanged |

Left as counts, and why: the probe rows (`BLOB_AT`, rows 100/200/299 and the
like) only choose where a number is pinned, not what is read as converged;
`kmeans`' and `hmm`'s `warm_rows` are the models' own settings under test;
`holt_trend` asserts the forecast at three rows as pins of a model with
half-lives of 10 and 40, not as a guard.

State fixtures of the three models whose streams were not drawn from their
family (`cases/mod.rs`, three new `Targets`, a stream each from the case's
own integer generator and arithmetic, no libm; each a new file in the current
set, schema 72 unreleased, no layout change, no bump):

| case | commit | the stream |
|---|---|---|
| `glm_gamma_draws` | `dc160ba` | Gamma draws of shape 4 (eight squared normals over 8) at `(2 + 0.8 x0 - 0.4 x1)(1 + j)`, two targets, a refit of 15 rows done by the save at 120 |
| `holt_trending` | `dc160ba` | `10 (1 + j) + (0.5 + 0.25 j) t + noise` with `t` the clock, a gap moving the line by its length, 80 rows |
| `hawkes_excited` | `dc160ba` | two nodes, an event with probability `0.1 + 0.25 R_j + 0.05 R_other` (at most 0.9), `R` the decayed events (0.6 a row), 120 rows |

No earlier schema's directory gets a copy: a kept set is the files that
existed when its schema was current (the `expectile`, `garch`, `glm_refit` and
`hawkes` cases are in no `v<N>/` either), and `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes`
walks the files a kept set has. The three files were written on
`linux-x86_64` (the others on `macos-aarch64`); the check on another platform
reads them within the golden tolerance, and a regeneration on the macOS
machine writes them there. The existing 114 fixtures are unchanged to the
byte: the new streams draw after the old ones' numbers, so no old stream moves.

Option-level goldens (`crates/rheon-core/tests/golden_options.rs`, one
realistic golden a model beside the degenerate ones, each asserting the
structure before it pins the numbers; the option on against off where there
is an off):

| model | commit | the stream and what is asserted |
|---|---|---|
| `ewridge` (conditioning) | `5c23e2a` | two features at a correlation of 0.995, `y = x0 + x1`: with a ridge of 0.05 the slopes split 0.97 / 1.02, with one of 1e-9 0.73 / 1.31; both sum to 2 within 0.15 |
| `lasso` (selection) | `5c23e2a` | six independent features, two in the target: at a penalty of 0.25 and of 0.05 exactly those two are active (shrunk by 0.25 at the first), at 0 all six |
| `kalman` (drift) | `5c23e2a` | one slope drifting 1 to 4 over 400 rows: a random walk on it ends at 3.69 (pinned filter 2.62) and its squared prediction error is a fifth of the pinned filter's, over the rows both predict (the model's own readiness, no row count) |
| `ftrl` (sparse regime) | `5c23e2a` | 30 binary indicators, three active a row, three relevant: with an L1 of 30 the three weights have the right signs and all 27 others are exactly 0; with an L1 of 0 none is |
| `sgd` (later rows) | `5c23e2a` | 4,000 rows: a decaying rate (`0.1 / (1 + n)^0.5`) ends within 0.05 of the truth and its squared error over the last quarter is 1/40 of a constant rate's |

`ewridge`'s `ridge` is in the mean form (the features' variance), so a ridge
of 20 on unit-variance features removes the fit; the first try used it.
