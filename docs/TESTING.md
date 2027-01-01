<!-- kind: reference -->
# The test suite

This page is the reference, for a contributor changing the library, on
what the test suite proves and which tests hold each guarantee. [How the library is
tested](explanation/how-the-library-is-tested.md) explains the same
guarantees for a user deciding whether to trust the numbers.

**The suite has 14,323 Rust tests and 35,638 pytest cases, counted on
2026-12-26.** The Rust count is the `#[test]` attributes across `crates/`.
The pytest count is what `uv run pytest --collect-only -q -m "not soak"`
collects outside the soak tests (29,330 local cases and 6,308 `oracle_grid`
cases). Each model is held to a reference it cannot share a bug with. The
bank is held to its core invariants: identical numbers across one chunk or
many, one thread or eight, and mid-stream save and resume. The suite runs on
Linux and Windows at every push to `main` and every pull request, and weekly
on macOS ([Where the suite runs](#where-the-suite-runs)). The coverage
figures are from 2026-09-27 ([Measured coverage](#measured-coverage)).

**The 39 opt-in soak tests are outside every count.** They include two
10M-row soak cases (`tests/test_soak.py`) and eight 1e8-row long-run
stability cases (`tests/test_long_run_soak.py`, about ten minutes). They
also include nine robust-model contamination sweeps
(`tests/test_convergence_soak.py`) and 20 worst-seed grids for clustering
and changepoint parameters (`tests/test_family_f_grids.py`, about 15
seconds, alongside cheap cases in the essentials). Run them with
`pytest -m soak`, and the weekly leak-check workflow runs them automatically.

Common local test commands:

| goal | command |
|---|---|
| Run mapped tests for files changed on your branch | `./scripts/quick.sh` |
| Run the pre-commit essentials gate | `./scripts/gate.sh` |
| Run the full pre-push gate (everything except soak and oracle grids) | `./scripts/gate.sh --extended` |
| Run the opt-in soak suite (10M / 1e8 rows and sweeps) | `uv run pytest -m soak` |
| Run the CI oracle grids locally | `uv run pytest -m oracle_grid` |
| Mutate only lines changed against `main` | `./scripts/mutants.sh --in-diff <(git diff main...)` |

| section | what it holds |
|---|---|
| [Terminology](#terminology) | the words this page uses |
| [What the suite proves](#what-the-suite-proves) | [the eight test classes](#the-eight-test-classes) · [against reference implementations](#against-reference-implementations) · [an oracle, not a golden number](#an-oracle-not-a-golden-number) · [libraries the package does not depend on](#libraries-the-package-does-not-depend-on) · [the window operators and formula targets](#the-window-operators-and-formula-targets) · [resuming a run](#resuming-a-run) · [what the README's guarantees are held to](#what-the-readmes-guarantees-are-held-to) |
| [How the suite runs](#how-the-suite-runs) | [two tiers](#two-tiers) · [iterating](#iterating) · [worktree slots](#worktree-slots) · [caches](#caches-and-when-to-clear-them) · [where the suite runs](#where-the-suite-runs) · [downloaded data in CI](#downloaded-data-in-ci) · [the machines and the CPU paths](#the-machines-and-the-cpu-paths) |
| [Numbers that only tighten](#numbers-that-only-tighten) | [the oracle ledger](#the-oracle-ledger) · [budgets that only tighten](#budgets-that-only-tighten) |
| [Where it is thin, and what is left](#where-it-is-thin-and-what-is-left) | [what is left](#what-is-left) · [measured coverage](#measured-coverage) · [mutation survivors](#mutation-survivors) · [python bindings mutation testing](#python-bindings-mutation-testing) |

## Terminology

**Each word in this table has one meaning on this page,** and the
[glossary](GLOSSARY.md) defines the library's own words, such as bank,
spec and clock:

| word | what it means here |
|---|---|
| oracle | a reference a model cannot share a bug with; its four forms are in [An oracle, not a golden number](#an-oracle-not-a-golden-number) |
| golden number | an exact expected output from a fixed stream, embedded in a test. It pins the arithmetic against any change, but it is not an oracle |
| second opinion | another library's computation of the same quantity, held beside the model's in `tests/test_second_opinion.py` (the diagnostics' in `tests/test_second_opinion_diagnostics.py`, split from it when it grew past 250 KB) or `tests/test_river.py` |
| mutant | one small change `cargo mutants` makes to the source, such as a flipped operator or a function body replaced with a constant, before it reruns the tests. A mutant is *caught* when some test fails, and *missed*, a survivor, when every test still passes (`scripts/mutants.sh`) |
| equivalent mutant | a mutant that no test can kill: on every input the code can receive, the mutated line computes what the original does |
| tolerated mutant | a mutant that differs from the original only at an exact tie or by less than the computation's own error, so no test a correct implementation passes can kill it; listed apart, not as equivalent ([Mutation survivors](#mutation-survivors)) |
| IC | the correlation of prediction with target, `rp.eval`'s `ic` |
| hard rule N | the numbered hard rules in `CLAUDE.md` |
| a model kind | one of the model types a spec can name, one builder each in `rheon.spec`; `MINIMAL` in `tests/test_model_registry.py` holds one spec of each |
| the regression models | the models the per-model sweeps run: `ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `sgd`, `pa`, `ftrl`, `glm`, `expectile`, `holt` and `ar`, which `REGRESSIONS` in `tests/test_model_registry.py` lists |
| the window operators | exponentially weighted means, variances, sums, rates and quantiles of a column along the clock, with or without a hard window, which `rp.stream.with_windows` runs over a stream: `rp.ops.ewm_mean`, `rp.ops.ewm_sum`, `rp.ops.ewm_rate`, `rp.ops.ewm_quantile`, `rp.ops.ewm_var` and `rp.ops.ewm_std` look back, and the first four look ahead under `reverse=True` |
| a formula target | a spec's target written as an expression over a window operator that looks ahead, such as `rp.ops.ewm_mean("mid", ...) - pl.col("mid")`, which the bank resolves once the window has closed |
| the column form | the same window expression written as a column by `with_windows(like=spec)` and fed back as a plain target under the same `embargo`: what a formula target is held to |
| the brute force | `brute()` in `crates/rheon-polars/src/windows.rs`, which computes each row's window from the definition by scanning every row of its stretch, with no running sums |
| the time-reversal identity | a forward window over a stream is a backward one over the same stream reversed in time, with the row itself left out, so a forward `closed="right"` is a backward `"left"` |
| the mean form | running sums kept as weighted means, such as `S = Σ w zz' / W`, rather than weighted sums, so a factor common to every weight cancels |
| the slow twin | `ewridge`'s second set of running sums, at `long_half_life`, which `session_shrink` blends toward on a session change |
| the pending delta | the clock step of a skipped row, held and folded into the next accepted row's decay |
| the test gate | `scripts/gate.sh`, which runs the lints and the tests of one tier; the essentials test gate is its default tier, and `--extended` runs the full suite |
| the lints | the test gate's checks other than its tests: `cargo fmt`, `clippy -D warnings`, `uv lock --check`, `ruff`, `mypy` and Sphinx with `-W` |
| a worktree slot | a git worktree kept between tasks under `.claude/slots/<n>`, with its own builds, which a task takes with `scripts/slot.sh take` and gives back once its branch is merged; not the glossary's *slot*, a prediction a spec writes per row |
| a wave | the finished branches merged together onto `main` behind one essentials test gate; a wave of one branch skips it, and runs only the full suite before its push |

## What the suite proves

**The suite holds each model to a reference it cannot share a bug with, and
the bank to the invariants it promises.** The suite has eight classes
of test, from agreement with an oracle to a benchmark. The window operators
and resumed runs came after the classes, and are held the same way. Other
tests hold the library at its edges, and hold the files the repository
promises, such as the API snapshot and the examples. The essentials gate
each commit, and everything runs before a push and in CI on three operating
systems.

### The eight test classes

**Each of the eight classes holds, apart from the sixth, which the Arrow
path replaces.** Each class is a property every model, or the bank,
must have:

| class | what holds it |
|---|---|
| 1. Oracle agreement | each model against a reference it cannot share a bug with, in [Against reference implementations](#against-reference-implementations); each window operator against its definition, Polars and the time-reversal identity ([The window operators and formula targets](#the-window-operators-and-formula-targets)), and the lasso's *pred* path against a numpy `lasso_ref` |
| 2. Chunk invariance | bitwise at the bank (1/7/100 chunks) and command-line (`chunk_size` sweep) levels, in the window core at chunks of 1, 2, 3, 7, 50 and 499 rows, and for formula targets at 1, 7 and 600 chunks; save/load mid-stream identical. Which rows carry `coef`, and `support_coef` and `se_coef` beside it, is excluded: a reporting cadence, chunk-dependent by design |
| 3. Out-of-sample by construction | IC ≈ 0 on pure-noise targets asserted for ewridge, kalman, huber, ftrl; lasso selection prefers the all-zero penalty on noise; robust reweighting proven to use the *prior* residual |
| 4. Clock semantics | cap, a step back (refused, or a reset past `restart_after_step_back`), session gap and reset, first row, row-count clock, skipped-row decay folding, per-group independence |
| 5. Null policy & warm-up | feature/target/weight nulls and `min_weight`, for every regression model |
| 6. Arrow ≡ Polars output, retired and replaced | the Arrow path, after the table |
| 6b. `predict` ≡ `fit_predict` of the next row | `tests/test_predict.py`; `crates/rheon-core/tests/model_contract.rs` |
| 6c. Runner ≡ bank, every source and format | `crates/rheon-polars/tests/runner.rs`; `run_online` in `tests/conftest.py`; `tests/test_bank_ergonomics.py` |
| 7. Cross-platform state | the macOS→Windows/Linux artifact hand-off in `release.yml`, run at every release since 0.1.0 and at no push: a bank of every kind, with a `Datetime` clock, a window, an embargo, a closed group and a formula target beside them, and a `refresh_time` and a `with_windows` state, each loaded, continued and re-saved to its own bytes (`crates/rheon-polars/tests/state_portability.rs`). At every push `ci.yml` saves and loads states on Linux and Windows (and on macOS in its weekly run), each reading its own |
| 7a. Frozen states | one state of every `ModelState` variant mid-stream, with what it keeps (a window, lags, bins, a warm-up buffer, far rows, the clusterers' held start), and a bank file, a `with_windows` state and a `refresh_time` state, embedded as bytes with the rows that follow and what they reported; each loads, goes on to the bit on the platform that wrote it (to the golden tolerance elsewhere, libm's last bit) and saves its bytes again (`crates/rheon-core/tests/state_fixtures.rs`, `crates/rheon-polars/tests/state_fixtures.rs`). `SCHEMA_VERSION` and every schema a release carried from the minimum on (`RELEASED_SCHEMA_VERSIONS`) must have its set, so a layout change cannot land without one. A layout change from schema `N` copies the current set to `v<N>/` only if a release shipped `N`; otherwise it regenerates the current set alone, and a state of `N`, which only development builds wrote, is refused by its number (the user, 2026-12-18). The window run's own state version follows the same rule: a state of a version no release wrote (`RELEASED_WINDOWS_VERSIONS` in `windows_frame.rs`) is refused by its number; `PRINT_STATE_FIXTURES=1` regenerates them |
| 7b. Every saved state loads | `tests/test_state_loads_at_every_row.py`: each kind on random streams (nulls, weights of 0, late labels, groups that come and go, values at the input bound) under random settings, saved after every row, loaded, saved again to the same bytes and stepped beside the bank never saved |
| 8. Benchmark | `scripts/benchmark.py`, numbers in README; `benchmark.yml` reports them on every push to `main` that can move them, never gating |

**6. Arrow ≡ Polars output: retired, and replaced.** The class compared a
form of the library that no longer exists, so the Arrow path holds its
place. `tests/test_arrow_capsule.py` holds
`fit_predict_arrow`'s struct to `fit_predict`'s output column, field for
field and null for null. The nested `coef` list is included, and nulls are
compared rather than skipped. `crates/rheon-polars/tests/arrow_chunk.rs`
feeds a chunk built by hand from Arrow arrays, with no frame anywhere, and
holds it to the same output.

**6b. `predict` ≡ `fit_predict` of the next row.**
`tests/test_predict.py` holds row `i` of `predict(df)` to row 0 of
`fit_predict(df.slice(i, 1))` on a fresh clone, field for field. It does so
for every regression model with every diagnostic on, and across every
session and clock policy. `crates/rheon-core/tests/model_contract.rs` holds
each model's `predict` to its `step`, row by row.

**6c. Runner ≡ bank, every source and format.**
`crates/rheon-polars/tests/runner.rs` holds every input format (parquet,
ipc, csv, ndjson), every output format, `Input::Batches` ≡ a query, and the
failure paths to the numbers `ModelBank` gives on the same rows. CSV's
flattened columns and JSON-text `coef` decode bit-exact. The `rheon` command
line is held to the same numbers through `run_online` in `tests/conftest.py`
(`test_closed_groups`, `test_hardening`, `test_predict`, `test_no_output`,
`test_label_delay`), and every `sh` block of `docs/RUNNER.md` runs. What a
`ModelBank` takes is held
in `tests/test_bank_ergonomics.py`: `fit`, `fit_predict_batches`, over a
query, a frame or an iterator, and `chunk_size`. A format is bound in the
tests, never in the API.

### Against reference implementations

**Each model is held to a reference it cannot share a bug with, edge cases
included.** The numpy references in `tests/reference.py` replay each model's
documented recursion, with clock semantics, null policy and warm-up. Those in
`tests/reference_paths.py` recompute every statistic from the raw rows at
each solve, so they share neither the core's recursions nor its schedule. The
lasso is also checked against its own optimality conditions. Wherever another
library computes the same quantity, that library is a second opinion: river
in `tests/test_river.py`, and the rest
in `tests/test_second_opinion.py`, Vowpal Wabbit among them.

| model | held against | agreement |
|---|---|---|
| `ewridge`, `rls` | `tests/reference.py`, incl. multi-target, standardize, `lam` decay, row-count clock | 1e-9 |
| `ewridge` | every solve against scikit-learn's `Ridge` (`TestEwRidgeIsSklearnsRidge`, 20 cases), and in Rust against its closed form solved by `faer` (`every_solve_is_its_closed_form_across_targets_and_ridges`) | 1e-8, relative; 1e-9 |
| `ewridge`'s grids, windows, sessions and `session_shrink`, schedule, no intercept | `reference_paths.ewridge_paths_ref` (`tests/test_oracles_ewridge_paths.py`), recomputing every statistic from the raw rows at each solve, as `lasso_paths_ref` does | pred 1.1e-14 |
| `rls` | `rls ≡ ewridge(ridge_scale="sum", solve_every=1)` | <1e-9 at weights all equal; 1e-3 at uneven weights, the prior's lazy re-size |
| `rls` across long gaps, null targets among them | statsmodels' `WLS` on the rows at the weights the rule for a long step gives them, every prediction (`tests/test_second_opinion_long_gap.py`), and in Rust `faer`'s LU (`rls/floor_tests.rs`) | 1e-7 |
| `rls` with several targets, `coef_prior`, no intercept; `kalman` with several targets and nulls | `rls_paths_ref`; `kalman_ref` (`tests/test_oracles_rls_kalman_paths.py`) | pred 5.8e-15; 6.1e-15 |
| Kalman | `kalman_ref`, across every configuration | ~1e-15 |
| `kalman` | filterpy's `KalmanFilter`, across a zero-weight row (`TestKalmanZeroWeightRow`) and with a mean-reverting transition (`TestAMeanRevertingKalmanIsFilterpy`) | 1e-9 |
| `kalman` standardized, the default | filterpy's `KalmanFilter` fed the rows standardized in numpy from the documented pre-row moments (`TestAStandardizedKalmanIsFilterpy`), and `coef[t]·x[t+1] = pred[t+1]` asserted directly | 1e-9; 1e-12 |
| `kalman` whose `coef_half_life`s differ, across a gap | the discount step from its definition in mpmath, in as many digits as the gap needs (`tests/reference_kalman_discount.py`): in Rust as literals (`kalman/discount/eigen_tests/rates.rs`), and end to end over nights and weekends on a minute clock (`tests/test_kalman_unequal_half_lives.py`). No solver in doubles serves: an eigendecomposition's error is the rounding of the largest eigenvalue, which is what failed | 2e-15 of the two standard deviations; 5e-15 end to end |
| Kalman(q=0, fixed `obs_var`, `standardize=False`) | `river.linear_model.BayesianLinearRegression` | 3.6e-15 |
| the lasso | its KKT conditions, rather than a ported solver; and `lasso_ref`, a coordinate descent from zero on the documented schedule, for every row's *pred* | the conditions hold; pred ~1e-14 |
| the lasso's targets, `target_gaps`, window, selection, no intercept | `reference_paths.lasso_paths_ref` (`tests/test_oracles_lasso_paths.py`): every statistic recomputed from the raw rows at each solve, so independent of the core's recursions; `penalty_selected` under a window and with a `min_weight` list, and a window down to one row of a target | pred 4.5e-14 |
| `rls` at its default, with no prior | statsmodels' `WLS` over the rows learned, in units from 1e-6 to 1e4 and at levels up to 1e5; beside a feature that never moves or repeats others, the fit without it, its standard and robust errors with it (`tests/test_rls.py`) | 1e-6; 1e-9 |
| Huber, quantile | `robust_ref` | ~1e-13 |
| `huber` | scikit-learn's `LinearRegression` at `huber_delta = 1e9`, where no row is down-weighted; `HuberRegressor`, a batch fit of the same objective, with one row in fifty a gross error, and one in ten | 1e-9; 0.03 (0.0016 measured, at most 0.011 over eight seeds, at the default `huber_delta = 1.345` and `huber_scale = "mad"` against scikit-learn's 1.35), where least squares is 0.38 to 0.45 off; 0.15 at one in ten (0.031 to 0.092), where the RMS scale is 0.84 to 1.0 off |
| `huber`'s MAD scale | statsmodels' `RLM(HuberT(1.345))` with `scale_est=mad`, iterated to 1e-10, on a stream at a level of 1,000 with no decay and one-sided outliers on 1% and 5% of the rows (`TestHuberMadAgainstStatsmodels`); `robust_ref` with the sketch's buckets written from their definition (`EwMedian`), both scales, a scale memory of its own | 0.01 on the slope (0.0022 and 0.0065 measured, seeds 0-4), where the RMS scale is 0.05 and 0.64 off; ~1e-13 |
| `quantile` | statsmodels' `QuantReg`, a batch fit of the same objective, after 20,000 rows (`TestQuantileIsQuantReg`) | 0.05 at the median and 0.08 at τ = 0.9 (0.005 and 0.006 measured) |
| `quantile`'s every fit | the stationarity condition of the smoothed check loss it solves, rebuilt from the rows by the module doc's rules, band and nudge rows alike (`TestTheQuantileFitsDefinition`) | 1e-10 of the gradient's scale (1e-15 measured) |
| Huber | `river.linear_model.LinearRegression(loss=optim.losses.Huber)` | statistical |
| quantile | `river.stats.Quantile` | statistical |
| `PSquared`, the core's P² estimate | `river.stats.Quantile`, every read after every value, at three levels on four seeded streams (`TestPSquaredIsRivers`) | bit for bit |
| FTRL | `ftrl_ref` | ~1e-16 |
| `ftrl`'s targets and decay, `pa`, `sgd`, `holt` | `ftrl_ref`; the docstrings' update equations, written out (`pa_ref`, `sgd_ref`, `holt_ref`), in `tests/test_oracles_gradient_paths.py` | pred 8.2e-16 |
| FTRL | `river.optim.FTRLProximal`, row for row | 1e-12 |
| FTRL end to end: both losses, the intercept, row weights with zeros, null targets, two targets, `l1` with `l2` | Vowpal Wabbit's `--ftrl`, `pred` and `coef` on every row | 1e-5, its single precision (measured 2.6e-6) |
| `pa` | river's `PARegressor`, without an intercept, at unit weight and at `eps = 0`, river's tube being in the target's units and ours in the target's own EW std (`TestPassiveAggressiveIsRivers`) | 1e-12 |
| `sgd` | scikit-learn's `SGDRegressor`, one per group (`tests/test_sgd.py`) | R² within 0.03 |
| `sgd`'s first rows under `quantile` and `epsilon_insensitive`, the intercept at their center | at whole-number weights, ties and wild targets among them, `scipy.stats.trim_mean` of the rows repeated by their weights for the two medians and `statsmodels.robust.norms.Hampel` for the weights, at `start_outlier_threshold` of 0.8, 2, 4 and `inf`, after each of the first rows (`tests/test_sgd_level_start.py`; the same values fixed in `crates/rheon-core/src/sgd/start_tests.rs`, to 1e-14) | 1e-8, absolute, at targets of 1e7 |
| `sgd`'s `l2` and `clip_gradient` | `sgd_ref` with the ridge on the slopes and the per-coordinate clip, on a case where the clip binds on more than 1,000 coordinates under every schedule (`test_the_clip_and_the_ridge_bind`) | 1e-12, relative |
| `holt` | statsmodels' `Holt` once the weight saturates, and its state-space `ExponentialSmoothing` across a missing observation (`TestHoltAcrossAMissingObservation`); under `start="known"`, statsmodels' `ExponentialSmoothing` recursion and seasonal starts (`tests/test_holt_seasonal_start.py`), and under `start="heuristic"`, statsmodels' initial states and first forecast with weight-scale invariance; without decay, statsmodels' `WLS` on `(1, t)` before every row (`TestHoltWithoutDecayIsTheWeightedLineFit`); without a trend, statsmodels' `DescrStatsW` and pandas' `ewm(times=)` (`TestALevelOnlyHoltIsAnEwMean`); on uneven steps, the error against statsmodels' `KalmanFilter` given the true variances (`tests/test_holt_uneven_clock.py`) | 1e-12 and 1e-9; bit-exact under `start="known"` on Linux x86-64; 1e-12; 1e-12 and 1e-8; within 5% of its error |
| the plain `sigma` and `zscore` | the weighted EW root mean square of the residuals before the row (`tests/test_oracles_sigma.py`) | 8.1e-16 |
| `EwCov` | `river.stats.Mean` / `Var` / `Cov` / `PearsonCorr` | 1e-9 |
| `ew_cov`'s `mean`, `var`, `cov` and `corr` | pandas' `ewm` on a row-count clock, at offsets up to 1e8 (`TestTheEwMomentsArePandas`) | 1e-12 |
| EW mean/var | `river.stats.EWMean` / `EWVar` | in the limit |
| `ew_cov`'s lagged co-moments | the unrolled sum over the raw rows at the last row, AR(1) data with zero weights (`test_the_last_row_is_the_unrolled_sum_over_the_raw_rows`) | 1e-9 |
| `ew_class`; `ew_cov`'s `mahal` and components, under a window | default posterior predictive Student-t probabilities against `scipy.stats.multivariate_t` (`tests/test_ew_class_predictive.py`); plug-in Gaussian (`reg_param` / `var_smoothing`) against scikit-learn's `QuadraticDiscriminantAnalysis` / `GaussianNB` and scipy's `multivariate_normal` (`tests/test_ew_class.py`, `TestWindowedGaussian`); discrete `likelihood=` modes against scikit-learn's `MultinomialNB`, `BernoulliNB`, `ComplementNB`, and `CategoricalNB` (`tests/test_second_opinion_naive_bayes.py`); `ew_cov`'s `mahal` and components against scipy's `mahalanobis` and numpy's `eigh` | 1e-9 (predictive Student-t, plug-in Gaussian, and discrete naive Bayes) |
| `marginal`'s bins and best split | scipy's `binned_statistic`; a scikit-learn `DecisionTreeRegressor` stump, whose gain bounds the split's from above (`TestTheBinsAgainstScipyAndAStump`) | 1e-9 |
| `marginal`'s serial count | statsmodels' `acf` and `weights_bartlett` (`TestTheBartlettSerialFactor`) | 0.02 |
| `bocpd` | the `bayesian_changepoint_detection` package, at levels up to 1e8 (`TestBocpdAtALevel`) | 1e-9, and `run_mode` exactly |
| `bocpd`'s kept runs under `max_break_date_error` | the same package's posterior over every break: each run kept holds the sum of it over the breaks the run stands for, and `run_mode` is the package's on every row the dropped mass cannot decide (`tests/test_second_opinion_bocpd.py`, `TestDefaultPruningIsThePackagesPosteriorByCells`) | 2e-11 |
| the prior `bocpd`'s first rows set | scikit-learn's Ledoit and Wolf intensity with scipy's `kurtosis`, numpy's weighted `quantile` and `cov`; then what the model predicts from that prior against `bayesian_changepoint_detection` at one feature and a recursion on scipy's `multivariate_t` at 3 and 8 (`tests/test_bocpd_start.py`) | 1e-11; `loglik` 1e-8 and `run_mode` exactly |
| `audit`'s column statistics | scipy's `skew` and `kurtosis`, statsmodels' `adfuller` with no lags and a constant, numpy's lag-1 `corrcoef`, `median` and median absolute deviation (`TestAuditIsScipyAndStatsmodels`) | 1e-8; the median and MAD exact from exact counts, and within ranks 49% to 51% (48% to 52% for the MAD) from the digest |
| `kmeans`, `micro` | `tests/reference_cluster.py`, a transcription of the Rust held bit for bit: a regression check, which can share a mistake with the code | bit for bit |
| `kmeans`, `micro`, independently | `TestDefinitions` in `tests/test_kmeans.py` and `tests/test_micro.py`, from the module docs: at each check, the centers, weights and radii recomputed from the raw rows assigned to them at their decayed weights; `kmeans`' far, merge and dead decisions and `micro`'s admission, row by row against the exported state; scikit-learn's `KMeans` on 100,000 rows without decay | 1e-9; the partition at ARI 0.99995 and the centers to 5.4e-4 |
| `deco`, `hmm`, `corrchange`, `bocpd`, `rcov` | a longhand oracle written from each paper ([An oracle, not a golden number](#an-oracle-not-a-golden-number)) | 1e-12 to 1e-9: `deco`'s pair sum, `hmm`'s probabilities, `corrchange`'s statistic and `bocpd`'s posterior to 1e-12; `hmm`'s log-likelihood and `rcov`'s three estimators to 1e-9, relative |
| a target with gaps | numpy's `lstsq` on the target's own rows, pandas' pairwise `cov`, and statsmodels' `WLS`, ridge and elastic net (`TestATargetWithGaps`) | 1e-10 to 1e-8; the elastic net 1e-7 |
| `kalman`'s explicit `q`, `obs_var` with `p0`, a `coef_half_life` per coefficient with `inf` pinning, and no intercept under `standardize` | filterpy's `KalmanFilter`, the last on rows scaled by each feature's EW root mean square from numpy (`TestKalmanSettingsAreFilterpy`) | 1e-11 (1.0e-14 measured) |
| `sgd`'s squared, epsilon-insensitive (at `eps = 0`, its tube being in the target's own EW std) and logistic losses under `"constant"`, weighted or not; `"inv_scaling"` at unit weights; the Huber cut is `sgd_ref`'s | scikit-learn's `SGDRegressor` and `SGDClassifier(loss="log_loss")`, `partial_fit` one row at a time (`TestSgdIsScikitLearnsSgd`) | 1e-12 (1.0e-15 measured) |
| `hmm` at fixed parameters (Gaussian and Markov-switching regression) | hmmlearn's `GaussianHMM` (`TestHmmIsHmmlearns`) and statsmodels' `MarkovRegression.filter` for switching regressions with `targets=` (including `exog_tvtp`) | 1e-10 (1.4e-13 measured); 1e-14 (2.3e-12 under `exog_tvtp`) |
| `rls` | padasip's `FilterRLS`, at unit weights on a row clock (`TestRlsIsPadasips`) | 1e-11 (1.6e-14 measured) |
| `realized` | the papers' estimators in numpy (`tests/reference_realized.py`) on simulated days and Binance's data; `hfvol` on RV, BV and the jump variation; R's `highfrequency` (`rRVar`, `rBPCov`, `rMPVar`, `rTPQuar`, `BNSjumpTest`, `intradayJumpTest`) and `yuima` (`bns.test`) in `tests/r_oracle/`, their small-sample factors divided out | a few ulps (RV, BV, `lm`), 64 ulps (TV, TQ), 64 units of `cond · ε` (the ratio test) |
| `power_variation` | the definitions in numpy (`tests/reference_power_variation.py`) on simulated returns with a bid-ask bounce and ETCUSDT's trades; `arch`'s kernel long-run covariances (plain and centered) and `hfhd`'s `krvm` (flat-top Parzen) and `tsrc` (two scales, composed in Polars); R's `yuima` (`mpv`, any powers), `highfrequency` (`rMPVar`, `rKernelCov`) and `sandwich` (`kernHAC`) in `tests/r_oracle/`, their conventions divided out | 16 ulps (one pass, windows), 256 under a decay; 9 ulps (`mpv`, `rMPVar`); 3 ulps (`krvm`, `tsrc`); 4 to 8 ε of a kernel sum's scale `(2H + 1) Σ r²` (`arch`, `rKernelCov`, `kernHAC`) |
| `ar` | statsmodels' `AutoReg` on the same rows with no decay, and fitted on the rows before each prediction; `WLS` on `lagmat`'s design under decay (`tests/test_ar.py`) | 1e-9 |
| `glm` | the recursion written longhand with statsmodels' own family objects, after every row; the converged fit against statsmodels' `GLM(freq_weights=)` and glum with the ridge matched (`tests/test_second_opinion_glm.py`) | row by row exact; 0.20 to 0.25 of the batch fit's standard error at 5 coefficients and 10,000 rows |
| `expectile` | statsmodels' `RLM` with `MQuantileNorm` on the refit's rows and on every window's, `WLS` at `tau = 0.5`, and `scipy.stats.expectile` for a constant (`tests/test_second_opinion_expectile.py`) | 1e-12, relative; 4 ulps for the constant |
| `garch` | `arch`'s batch maximum likelihood on the same rows: each parameter's gap in `arch`'s standard errors, the likelihood-ratio gap and the out-of-sample excess (`tests/test_second_opinion_garch.py`) | statistical |
| `dcc` | Engle's (2002) second-stage quasi-likelihood written by hand, maximized by scipy's SLSQP and certified row by row by `multivariate_normal.logpdf` (`tests/test_second_opinion_dcc.py`) | statistical; the likelihood 1e-10 |
| `hawkes` | tick's least-squares Hawkes contrast, its exact minimizer read from tick's own gradient (`tests/test_second_opinion_hawkes.py`) | 1e-12 to 1e-10 |
| `pca` | scikit-learn's `IncrementalPCA` after every row and `PCA` on the decay-weighted rows; scipy's `eigh` of the weighted covariance; CCIPCA and Oja's rule by `subspace_angles` (`tests/test_second_opinion_pca.py`) | 1e-11; the two approximate rules statistical |
| `spectral` | scipy's `periodogram` with the decay's amplitudes as the window, and `lombscargle` with them as weights, over every row or a window's (`tests/test_spectral.py`) | 1e-9 |
| `tdigest` | the `tdigest` package and exact ranks, at compression 100 and 200 (`tests/test_tdigest.py`) | 3.8e-3 and 1.8e-3 in rank |
| `ddsketch` | the `ddsketch` package's buckets and reads, `crick`, and the exact quantiles within the sketch's `relative_accuracy` (`tests/test_ddsketch.py`) | every bucket exactly; reads within 2 ulps |
| `hoeffding_tree_classifier` | `river`'s `HoeffdingTreeClassifier` across binary and multiclass streams, information gain and Gini, majority / naive Bayes / adaptive naive Bayes leaf predictions, plus a 50-seed oracle-ledger grid (`tests/test_hoeffding_tree_classifier.py`) | ~1e-12 on standard non-capping streams (pure-Rust `libm::erf` vs platform `math.erf`) |
| `hoeffding_tree_regressor` | independent longhand bounded-QO reference, `river`'s `VarianceReductionSplitCriterion` component parity, and a 50-seed oracle-ledger tail-MAE grid against `river`'s `HoeffdingTreeRegressor(splitter=TEBSTSplitter())` (`tests/test_hoeffding_tree_regressor.py`) | 1e-13 against the fixed-QO definition; beats or stays within band of unbounded TE-BST |
| `amf_classifier`, `amf_regressor` | Context Tree Weighting brute-force sum over all prunings in `crates/rheon-core/tests/amf_oracle.rs`, plus paired 50-seed grids against `river`'s `forest.AMFClassifier` and `forest.AMFRegressor` (`tests/test_second_opinion_amf.py`, `tests/test_amf_classifier.py`) | exact against brute-force CTW; paired tail log-loss / error band against river |
| `hat_classifier`, `hat_regressor` | `crates/rheon-core/tests/hat_oracle.rs` plus 50-seed drifting-stream oracle-ledger grids against `river`'s `HoeffdingAdaptiveTreeClassifier` and `HoeffdingAdaptiveTreeRegressor` (`tests/test_hat_classifier.py`, `tests/test_hat_regressor.py`) | paired tail accuracy and relative MAE bands against river |
| `sgt_classifier`, `sgt_regressor` | longhand gradient/Hessian statistics and F-test loss reduction (`crates/rheon-core/tests/sgt_oracle.rs`), scipy's one-sample t-test on leaf updates, and second opinions against `river`'s `SGTClassifier` and `SGTRegressor` (`tests/test_sgt_classifier.py`, `tests/test_sgt_regressor.py`) | exact test-threshold parity; statistical band against river and scikit-learn trees |
| `amrules` | longhand Cantelli anomaly score and variance-ratio equations (`crates/rheon-core/tests/amrules_oracle.rs`) and 50-seed oracle-ledger grids beside `river`'s `AMRules` (`tests/test_amrules.py`) | exact against equations; tail MAE band beside river |
| `arf_classifier`, `arf_regressor` | `crates/rheon-core/tests/arf_oracle.rs` plus 50-seed drifting-concept oracle-ledger grids beside `river`'s `ARFClassifier` and `ARFRegressor` (`tests/test_arf_classifier.py`, `tests/test_arf_regressor.py`) | paired tail error band beside river |
| `online_bagging_classifier`, `online_bagging_regressor`, `online_boosting_classifier` | paired 50-stream log-loss checks against `river`'s `BaggingClassifier`, `ADWINBaggingClassifier`, `LeveragingBaggingClassifier`, `AdaBoostClassifier`, and `BOLEClassifier` (`tests/test_second_opinion_ensembles.py`), closed-form calibration (`crates/rheon-core/tests/ensemble_calibration.rs`), and bit-exact `weight_sum` parity with standalone base specs | within 3 paired standard errors of river; bit-exact `weight_sum` |
| `fm` | longhand pairwise interaction equations in numpy (`tests/test_fm.py`), `river`'s factorization-machine score, and scipy's minimizer (`tests/test_second_opinion.py`) | exact step parity; reaches noise floor on user-item interactions |
| `tobit` | Amemiya (1973) censored and interval log-likelihood maximized by `scipy.optimize` (undecayed and decayed, one- and two-limit, limit columns, brackets), `scipy.stats.norm.fit` on `CensoredData`, and a seeded oracle-ledger grid (`tests/test_tobit.py`) | within 0.013 standard errors of scipy's optimum |
| `multinomial` | statsmodels' `MNLogit` (undecayed), scikit-learn's `LogisticRegression` and statsmodels' `GenericLikelihoodModel` at decayed weights, plus `river`'s `SoftmaxRegression` (`tests/test_second_opinion_multinomial.py`, `tests/test_multinomial.py`) | within stated standard-error bands of batch MLE; matches or beats river log-loss |
| `ordinal` | statsmodels' `OrderedModel` across logit, probit, and complementary log-log links (undecayed) and statsmodels' `GenericLikelihoodModel` for penalized decayed likelihoods (`tests/test_second_opinion_ordinal.py`, `tests/test_ordinal.py`) | within 0.1 standard errors of batch optimum |
| `dynamic_factor` | statsmodels' `DynamicFactor(...).filter(params)` and `.smooth(params)` at given parameters, plus `DynamicFactorMQ.fit()` and oracle-ledger grids across fast and persistent factors (`tests/test_second_opinion_dynamic_factor.py`, `tests/test_dynamic_factor.py`) | 1.3e-15 (filter), 4.4e-16 (smoother); within 0.3% MSE of `DynamicFactorMQ.fit()` |
| `sarima` | statsmodels' `SARIMAX`: its filter at given parameters to the last bits (`test_sarima_filter.py`), and the estimator against `SARIMAX.fit` over fifty seeds (`test_sarima.py::test_fifty_seeds_are_sarimax_fit_within_the_gates_bound`) | 0 ulps (the filter); the start gate's bound |
| `gmm` | scikit-learn's `GaussianMixture` after one pass of online EM (`test_second_opinion_gmm.py`) and over fifty seeds (`test_gmm.py::test_fifty_seeds_end_within_the_bands_of_scikit_learns_fit`); the weighted EM step under decay written out | 0.02 on weights, 0.06 on means, 0.08 on covariances |
| `dist_fit` | scipy's weighted maxima and densities of `t`, `johnsonsu`, `norminvgauss`, `gennorm`, and arch's `SkewStudent` (`test_second_opinion_nig.py`, `test_second_opinion_skewt.py`); each field's definition at the fit (`test_dist_fit.py`) | within the start's stated bound (0.3 to 3 times χ²) |
| `vector_ar` | statsmodels' `VAR` with no decay, its impulse responses, variance decomposition and Granger tests (`test_vector_ar.py`, `test_second_opinion_vector_ar_irf.py`) | 1e-8 |
| `krls` | scikit-learn's `KernelRidge` on a window, and `Nystroem` plus ridge where the dictionary is capped (`test_krls.py`) | 1e-10 |
| `knn_regressor`, `knn_classifier` | scikit-learn's `KNeighborsRegressor` and `KNeighborsClassifier` fitted on each row's window, river's `KNNRegressor` over a `LazySearch` of the same rows, row for row, and scipy's `RBFInterpolator(neighbors=k)` over five kernels (`test_second_opinion_knn.py`); the definition written out on clock windows, under a decay and `label_clock` (`test_knn.py`) | 1e-12 (4.5e-14 measured); 1e-12 (1.7e-15); 1e-10 (1.3e-12) |
| `isotonic` | the longhand fit of the rows before each row, to the bit, and scikit-learn's `IsotonicRegression` within its fused rounding (`test_isotonic.py`) | 0 ulps; 1e-14 |
| `dependence` | scikit-learn's `mutual_info_score`, scipy's `entropy`, `spearmanr` and `kendalltau`, Chatterjee's xi from its definition (`test_dependence.py`) | 1e-14 |
| `bandit` | `mabwiser`'s `MAB` for LinUCB and epsilon-greedy, row by row (`test_bandit.py`) | 1e-11 |
| `half_space_trees` | river's `anomaly.HalfSpaceTrees` on shared uniforms, mass and score to the bit, and its ROC-AUC on planted anomalies (`test_half_space_trees.py`, ledger `half_space_trees.river`) | 0 ulps |
| `random_cut_forest` | CoDisp against its closed form in three unequal spans, and against `rrcf`'s batch-built trees within Monte Carlo error (`test_random_cut_forest.py`) | exact; Monte Carlo error |
| `rp.ops.stl`, `rp.ops.mstl` | the method in 50-digit arithmetic (`tests/reference_stl.py`), with `B`, the first-order bound of a double evaluation's rounding, read off the run by reverse differentiation; statsmodels' `STL` and `MSTL` as a second opinion, whose build for arm64 fuses some multiply-adds (`tests/test_stl.py`) | `B` (0.12 of it measured); statsmodels within `2B` |
| `ewm_moments` | scipy, statsmodels and Polars' rolling moments, through the numpy reference the core is held to (`tests/test_reference_ewm_moments.py`) | 1e-13 |
| `seqtest` | `reference.seqtest_ref`, the paper's betting recursion in scalar code, and its closed form where the clip never binds (`tests/test_seqtest.py`) | 1e-12, relative |
| `emit_drift` | river's `PageHinkley` at `half_life = inf` (`TestAZeroWeightRowIsNotSeen`) | flag for flag |
| `emit_drift` under `drift_kind` | river's `drift.ADWIN`, `drift.binary.DDM` and `drift.binary.EDDM`; `scipy.stats.ks_2samp(method="exact")` on the samples KSWIN compares; Page's (1954) recursion written out for the CUSUM (`tests/test_second_opinion_drift_kinds.py`) | flag for flag |
| a prediction under `embargo` | river's progressive validation with `delay` (`TestLabelDelayFoldsWhatWasScored`) | 1e-12 |
| `r2` and `coverage` under `embargo` | scikit-learn's `r2_score` over the matured rows; the share of matured rows inside their interval | 1e-9 |
| `emit_metrics` and `emit_autocorr` | a row's own target moved across zero, which moves none of the row's own fields, to the bit; on a logistic fit, scikit-learn's `accuracy_score` and `brier_score_loss` and scipy's `pointbiserialr` (`TestStreamingMetrics`) | to the bit; 1e-9 |
| `resid_quantiles`, `mahal_quantiles` | the EW quantile by its definition, within the sketch's `tanh(1/128)` (`tests/test_diagnostics.py`); numpy's `quantile` of the past `mahal` scores (`TestMahalQuantiles`) | 3% (1.4e-3 measured); 10% |
| the `session_shrink` blend | numpy's `cov(aweights=)` of the rows at their blended weights (`TestSessionShrinkBlend`) | 1e-12 |
| `conformal` | **definition only**: a longhand replay of the recursion over the bank's own `pred`, `resid` and `sigma`, and the telescoped coverage bound (`tests/test_conformal.py`); no library computes an adaptive conformal radius | bit for bit |
| `huber` and `quantile` under a finite half-life, with nulls, several targets, `standardize` or zero weights; `ftrl` under a half-life; `sgd`'s Poisson loss and AdaGrad schedule; `ew_class` under decay; `EwQuantile` | **definition only**: `robust_ref`, `ftrl_ref`, `sgd_ref` and the definitions in `tests/test_diagnostics.py` and `tests/test_ew_class.py`. No library checked forgets as a half-life does, and scikit-learn's SGD has neither the Poisson loss nor AdaGrad | as each such model's row of the table gives |
| `deco`'s level | scipy's weighted Gaussian likelihood of the equicorrelation, `multivariate_normal.logpdf` maximized by `optimize.minimize` over the weighted window, for `"ew"`; for `"linear"`, the DCC recursion on the full `n × n` matrix, averaged, and the paper's own level read from it (`tests/test_second_opinion_deco.py`) | 1e-7 (6.6e-9 measured, the optimizer's stop); 1e-11; the paper's level within 5e-3 on average (2.7e-3 measured) |
| `micro`, `seqtest`, `corrchange`, `rcov`, `deco`'s row estimate | **definition only**: the longhand oracles of [An oracle, not a golden number](#an-oracle-not-a-golden-number), each written from its paper. river's `DenStream` takes another macro step, so it could agree only statistically, and no Python library computes the other four | as each such model's row of the table gives |
| the window operators | the brute force; the time-reversal identity; Polars' `ewm_mean_by` and `ewm_sum_by`; Polars' `rolling_sum_by`, for which rows a window holds ([The window operators and formula targets](#the-window-operators-and-formula-targets)) | 1e-9; 1e-9; 1e-9; exactly |
| `rp.ops.ewm_quantile`, looking back with and without a window, and looking ahead | numpy's weighted quantile, `np.quantile(..., weights=, method="inverted_cdf")`, over the rows each window holds at the weights `rp.ops.ewm_sum` gives them; under even weights, statsmodels' MAD about 0 of the last 101 rows (`tests/test_ewm_quantile.py`) | `tanh(1/128)`, relative, the sketch's accuracy |
| a formula target | its column form | bit for bit, every prediction |

### An oracle, not a golden number

**An oracle is written from the paper or the definition, never from the
code it checks.** An oracle written *from the implementation* agrees with it
by construction, so it cannot find a defect in it. An oracle written from
the paper is allowed to disagree, and where it does, either the code or the
oracle is wrong, and the test says which to look at.

**A test adds an oracle rather than a golden number.** The tests that close
[mutation survivors](#mutation-survivors) follow the same rule, and so do
the window operators' tests. An oracle takes one of four forms:

| form | example |
|---|---|
| the recursion written out longhand beside the implementation | Holt, Page-Hinkley, `sigma2` |
| an equivalent model configured a different way | the slow twin against a standalone model at `long_half_life`; the standardized solve against the plain one at zero penalty; a forward window against a backward one over the reversed stream |
| the optimality conditions of the problem being solved | the lasso's KKT conditions |
| the definition of the statistic | `read` against a recomputation from the raw rows; each window operator against the brute force |

### Libraries the package does not depend on

**A test may use any library the package does not depend on, when the test
needs it.** A test's libraries are installed only where the tests run, so
a user of the package never installs them. The package depends on polars alone,
with numpy as an extra, and that does not change. What a test needs is a
separate question, and three kinds of need have come up:

| need | libraries | example |
|---|---|---|
| an oracle, computed independently of this library | numpy, pandas, scipy, bar-forge | pandas' `ewm(times=)` against the temporal clock; bar-forge's bars against `rp.stream.bars` |
| a second opinion from another implementation | river, statsmodels, filterpy, bayesian-changepoint-detection, scikit-learn, Vowpal Wabbit, hmmlearn, padasip | `river.optim.FTRLProximal`, row for row; `HuberRegressor` beside `huber`; `GaussianHMM` beside `hmm` |
| interop, the other library reading a bank's output or feeding one | pyarrow, duckdb, the ADBC SQLite driver | `pa.table(s)` on `fit_predict_arrow`'s output |

**An oracle comes from a third-party library wherever one computes the
thing checked.** An oracle written here can share a mistake with the code it
checks, and a library's cannot. So before writing a longhand, look for a
library that computes the same quantity. Write by hand only the definition,
from the paper, such as the normal equations a fit must solve.

| where the test is | library oracles | example |
|---|---|---|
| Rust, which `cargo mutants` runs | `faer`, already an `rheon-core` dependency, through `crates/rheon-core/src/oracle.rs`: its LU and eigensolver, never the model's own Cholesky in `solve.rs` | `every_solve_is_its_closed_form_across_targets_and_ridges` solves the normal equations with `oracle::solve`, `faer`'s LU |
| Python | scikit-learn, scipy, statsmodels, pandas, numpy, bar-forge | `TestEwRidgeIsSklearnsRidge` holds every `ewridge` solve to `sklearn.linear_model.Ridge`, 20 cases to 1e-8 |

**bar-forge is the bars' oracle** (MIT, on PyPI, NumPy its one
dependency). Of the bar libraries checked, it is the one that computes the
same bars and installs beside the tests' NumPy, and its three bar rules are
three configurations of `rp.stream.bars`. Its tick bars are `kind="count"`.
Its volume and dollar bars reset the running sum to 0 at each bar, so they
are `kind="imbalance"` of a quantity that is never negative. Its
fixed-threshold imbalance bars close at `|θ| >= threshold` and reset, as
`kind="imbalance"` does. It signs trades by the tick rule, and its
`tick_rule_signs` is `rp.ops.tick_sign`'s oracle, with its first trade's +1
filled in. Its sums are plain doubles in row order, exact on a dyadic grid
of prices and sizes, so `tests/test_stream_bars.py` and
`tests/test_tick_sign.py` hold the bars, their aggregates and the signs to
it bit for bit.

**A mutant can be killed only from Rust**, because `cargo mutants` runs
`cargo test` and never the pytest suite. Where a library oracle exists only
in Python, write both: the Rust test with `faer` doing the linear algebra,
and the library's second opinion in `tests/test_second_opinion.py`. Where no
library computes the quantity, the oracle is written from the paper, never
from the code it checks.

Four rules govern such a library:

| rule | why | checked by |
|---|---|---|
| **1. Declare it in the dev group, by name, under an open license.** | A library that arrives through another package's dependencies breaks tests that never name it when that package goes, as pandas and scipy would if they came in only through statsmodels. A library under source-available or commercial terms is parked, not used, so that running the tests asks no contributor to accept terms beyond an open license | `tests/test_dependency_policy.py`: every library a test imports is declared in the dev group, and every library of the dev and docs groups, and every Rust crate's dev-dependency, names an open license in its metadata; the test gate checks the lock with `uv lock --check` |
| **2. Import it plainly.** | The dev group is installed wherever the suite runs, so `pytest.importorskip` could only turn a broken environment into a skip. A missing library fails the test | the same file: no test calls `importorskip`, nor skips behind `except ImportError` |
| **3. Keep it out of the package's reach when its presence changes other libraries.** | pyarrow is the case: pandas and duckdb take other paths when it is importable, and a use of it inside the package would pass the suite | `tests/conftest.py` makes it unimportable; `test_this_session_runs_without_pyarrow` and `test_child_interpreters_run_without_pyarrow_too` check that it is |
| **4. Never add it to the package's own dependencies.** | Those stay `polars` | `tests/test_dependency_policy.py`: the package depends on polars alone, and its one extra on numpy alone |

**Rule 1 counts a license as open when the Open Source Initiative
approves it, or it is CC0,** named in the metadata as an SPDX expression or an "OSI Approved" classifier.
A library whose metadata names none is listed with the license read at its
source and where: `bayesian-changepoint-detection`'s wheel declares none,
and its repository's `LICENSE` is MIT.

**A library that must not be in every contributor's environment, for its
platforms, gets a group of its own and a CI job of its own.** R's `highfrequency` and `yuima`, the reference
implementations of the realized measures and the jump tests, and
`sandwich`'s HAC long-run variance are such:
they need R. So rpy2 is the `r-oracles` group, and `tests/r_oracle/` is
collected only under `-m r_oracle` (`tests/conftest.py`).
`.github/workflows/oracles.yml`'s `r-oracles` job installs R, its packages
and the group on Linux and runs them. `tests/test_dependency_policy.py`
holds their imports to that group and the dev group.

**Rule 3 reaches the child interpreters a test spawns.** `tests/child.py`
puts `tests/_site/sitecustomize.py`, which installs the same finder, on the
path of every child interpreter a test spawns, so an example run in a child
cannot see pyarrow either. Only `tests/test_pyarrow_interop.py`'s children
see pyarrow.

**Each library a second opinion takes holds what no other oracle reaches:**

| library | what it holds | where |
|---|---|---|
| scikit-learn | `sgd` against `SGDRegressor`, live; `huber` against `LinearRegression` at `huber_delta = 1e9`, the limit at which no row is down-weighted, and against `HuberRegressor` under outliers; `marginal`'s best split against a `DecisionTreeRegressor` stump; every `ewridge` solve against `Ridge`; `sgd`'s losses one row at a time against `SGDRegressor` and `SGDClassifier` | `tests/test_sgd.py`, `tests/test_second_opinion.py` |
| Vowpal Wabbit | `ftrl`'s `pred` and `coef` on every row, to 1e-5, since VW computes in single precision. Its `--ftrl` runs the recursion `ftrl.rs` states, and reaches options river's comparison does not: the squared loss, row weights, the intercept and the model's own predictions. Its wheel has no dependencies and ships for Python 3.12 to 3.14 on all three operating systems | `TestFtrlIsVowpalWabbits` |
| hmmlearn | `hmm`'s filter at fixed parameters, row by row. It ships wheels up to CPython 3.13, so the 3.14 legs build its sdist, a small C++ extension | `TestHmmIsHmmlearns` |
| padasip | `rls`, through its `FilterRLS`; pure Python | `TestRlsIsPadasips` |
| filterpy | the `kalman` settings, through its `KalmanFilter` | `TestKalmanSettingsAreFilterpy` |
| glum | `glm`'s converged fit against a ridge-penalized batch fit beside statsmodels' `GLM`, the ridge matched | `tests/test_second_opinion_glm.py` |
| arch | `garch` against its batch maximum likelihood of every kind and error distribution; `dcc`'s margins; `power_variation`'s kernel long-run covariances | `tests/test_second_opinion_garch.py`, `tests/test_second_opinion_dcc.py`, `tests/test_second_opinion_power_variation.py` |
| tick | `hawkes` against its least-squares Hawkes contrast, on tick's own simulated events | `tests/test_second_opinion_hawkes.py` |
| tdigest | `tdigest` against Dunning's 2013 t-digest, in rank | `tests/test_tdigest.py` |
| ddsketch, crick | `ddsketch`'s buckets and reads against Datadog's package, and the same streams through `crick` | `tests/test_ddsketch.py` |
| hfhd | `rcov`'s realized kernel (with numba for its kernel weights), `refresh_time`'s grid, and `power_variation`'s flat-top realized kernel and two-scales estimator | `tests/test_rcov.py`, `tests/test_refresh_time.py`, `tests/test_second_opinion_power_variation.py` |
| Pathway, parked | it would run the Pathway half of `examples/pathway_integration.py`, but it is under the Business Source License, which rule 1 parks | `test_pathway_is_not_a_dependency` keeps it out of `pyproject.toml` until the maintainer decides |

None of the libraries checked forgets as a half-life does (river, VW, and
Keras's `Ftrl`), so `ftrl` under a finite half-life stays with `ftrl_ref`.

### The window operators and formula targets

No library computes a windowed or forward form, so the oracles here are
the definition and an identity, with Polars where it has the same operator.

**Each window operator is held three ways: to the definition, to Polars'
own functions where Polars has the operator, and to the time-reversal
identity.** The definition is computed twice over, in doubles on every
stream and at 80 digits where a window is read far from its values.

| oracle | what it checks | held by |
|---|---|---|
| the brute force | every operator, a mean, a sum and a rate, on nine kernels: each direction, every `closed`, finite and infinite half-lives. Five streams of 400 rows carry gaps, repeated stamps, sessions, nulls and groups. An interval's mass is the integral itself, by Gauss-Legendre quadrature of the decay, which shares no closed form with the core. To 1e-9 | `windows.rs::every_operator_matches_its_definition` |
| a loop from the definition, in Python | the mean, the sum and the rate, each looking back and looking ahead, under each `closed`, to 1e-9 | `test_windows.py::test_each_operator_matches_the_definition` |
| the definition at 80 digits | the mean looking back and looking ahead, the variance and its root, where the window's values are far from the reading row: two values up to 663 half-lives away, then 1,000, and streams with runs of 40 null rows, under each `closed`, with and without decay. `tests/reference_windows.py` takes every mass and every power of the decay in `decimal`, so it has no rounding of its own to share with the core. To 30 doubles next to 1 (100 at 1,000 half-lives) | `test_windows.py::test_a_mean_read_far_from_its_values_is_the_definition`, `::test_a_mean_a_thousand_half_lives_from_its_values_is_the_definition`, `::test_windows_across_null_runs_are_the_definition` |
| Polars' own functions | the backward mean and sum, with no window, against `ewm_mean_by` and `ewm_sum_by` (1.44.1 on) on a `Datetime` clock, to 1e-9; which rows a window holds under each `closed`, against `rolling_sum_by`, exactly | `test_polars_computes_the_same_mean_and_sum`; `test_which_rows_a_window_holds_is_polars_rolling` |
| the time-reversal identity | a forward window against a backward one over the reversed stream, to 1e-9 | `windows.rs::a_forward_window_is_a_backward_one_over_the_reversed_stream`, and `test_windows.py`'s test of the same name |
| chunking | chunks of 1, 2, 3, 7, 50 and 499 rows give one chunk's bits | `windows.rs::chunking_changes_no_bit` |
| a public day of data | one symbol-day of Binance futures quotes and trades through four formulas, chunked; two recipes for one VWAP agree to 1e-6 | `test_the_real_day_runs_and_the_recipes_agree_where_they_should` |

**Each oracle reaches what the others cannot.** The brute force and the
identity check every row against the definition, so a forward window that
counts a row from outside its stretch fails both. The definition at 80
digits reaches the rounding. A mass taken as the difference of two masses
from the reading row loses a bit a half-life. A loop that took the same
difference agreed with it to 1e-9 until the window was read 30 half-lives
from its values. The day of
data is ETCUSDT on 2024-01-02, from data.binance.vision.
`tests/data.py::public_quotes_and_trades` downloads it once and caches it
under `.cache/microstructure`, and offline that one test skips.

**A formula target is held to its column form, bit for bit on every
prediction.** The same window expression, written as a column and fed back
as a plain target under the same `embargo`, gives the same prediction on
every row:

| case | held by |
|---|---|
| chunked and whole: 1, 7 and 600 chunks in Rust, and `chunk_size` of 1 and 97 in Python | `formula_targets.rs::a_formula_target_is_the_column_form_fed_back_under_the_embargo`; `test_formula_targets.py::test_a_formula_target_is_the_column_form_fed_back` |
| through every clock event: a gap past the cap, a session change, a step back the policy resets on, groups resetting together, rows at one stamp, a row exactly one window later, a run of skipped rows longer than the cap, and the input ending inside a window | `test_parity_through_every_clock_event` |

### Resuming a run

**A run resumed from its state gives the output of the run that never
stopped, and a state refuses an input or a version it does not belong to.**
A bank's state and a window run's can each be saved to a file and loaded
back. A window run saved under a slice, such as `head(n)`, also records how
much of its input it consumed. Each test's docstring states the case it
holds:

| what is resumed | the claim | held by |
|---|---|---|
| a bank of any kind | saved mid-stream and loaded, it goes on exactly as the one that was not | `tests/test_every_kind.py`; `model_contract.rs`'s generated streams, at any row; a `quantile` fit holding a moved band factor, at 101 save points (`robust.rs`) and at every row from 990 to 1010 through the bank (`test_robust.py::TestTheBandFactorIsState`) |
| a bank under any named choice | each value a builder's own signature names, alone and two together at its other defaults: saved, loaded and continued to the bit | `tests/test_every_choice.py`; a choice that needs a setting beside it is given one in `BESIDE`, and fails until it is |
| a bank on input that overlaps its state | `ModelBank.skip_learned` drops a row a spec has before its group's last clock and keeps one that a spec has after it, so the rerun learns each row once | `tests/test_skip_learned.py` |
| a formula target with a window open | a state saved mid-window resumes as one run | `a_state_saved_mid_window_resumes_as_one_run`, in `formula_targets.rs` and in `test_formula_targets.py` |
| a window run, saved at a row | a save and load at row 1, 2, 17, 33 or 59 is one run | `test_a_save_and_load_at_every_row_is_one_run` |
| a chain of window runs under a slice | six sliced runs, each resumed from the last state and saved again, then the rest, give one run's output, at `chunk_size` of 1, 7 and 100,000 | `test_a_state_saved_under_a_slice_resumes_on_the_same_input`, and its Rust twin in `windows_frame.rs` |
| a window state and another input | the state knows its input. Another input is refused by name, and the next file goes on: with a clock column and without one, and from a state that holds no rows | the identity tests in `test_windows.py` and `windows_frame.rs`, such as `test_a_state_saved_under_a_slice_refuses_another_input` and `test_without_a_clock_the_next_file_begins_with_a_new_session` |
| a state of another version | refused by its version, never misread; a window state loads only at a version a release wrote (`RELEASED_WINDOWS_VERSIONS`: 9, 10, 15, 16) or the current one, and 11 to 14, which only development builds wrote, are refused by their number | `windows_frame.rs::a_windows_state_version_moves_the_banks_schema_with_it`; `windows_frame.rs::only_a_released_window_version_or_the_current_one_loads`; `test_a_windows_state_of_another_version_is_refused_by_its_version`; `tests/test_released_state.py`, on the files each release wrote, every 1.x release read from PyPI |

The first test of the last row is a tripwire. It asserts the windows state's
version and the bank's schema version together, because a bank file embeds a
window core for each formula target. So neither can move without the other.

### What the README's guarantees are held to

**Each guarantee in the README's [What you can rely
on](../README.md#what-you-can-rely-on) is held by a reference, an
invariant, generated streams, fixed numbers, a deliberate attack or a file
the repository promises.** Each model's references, with the agreement each
reaches, are in [Against reference
implementations](#against-reference-implementations). In the Rust tests the
core's hand-written solves are held to `faer`'s ([Libraries the package
does not depend on](#libraries-the-package-does-not-depend-on)).

**Invariants, for every model**, checked at the bank and, where they apply,
at the command line:

| invariant | checked as |
|---|---|
| chunk invariance | one chunk, seven, a hundred, one row at a time, and with a save and load in the middle ([class 2](#the-eight-test-classes)) |
| thread invariance | 1 thread against 8, bit for bit (`tests/test_portability.py`, `tests/test_hardening.py`) |
| group independence | a group's numbers do not depend on what else is in the bank ([class 4](#the-eight-test-classes)) |
| the paths agree | runner ≡ bank for every input source and format; the Arrow output ≡ the Polars one, field for field and null for null ([classes 6 and 6c](#the-eight-test-classes)) |
| `predict` ≡ `fit_predict` | of the next row, field for field, with every diagnostic on ([class 6b](#the-eight-test-classes)) |
| stream semantics | the null policy, warm-up, and the clock ([classes 4 and 5](#the-eight-test-classes)) |
| `weight_sum` | the same recursion in every model (`crates/rheon-core/tests/model_contract.rs`) |
| a window run resumed | a chain of runs saved under a slice and resumed gives one run's output, at chunks of 1, 7 and 100,000 rows, and another input is refused ([Resuming a run](#resuming-a-run)) |

**Generated streams.** In the Rust tests, `proptest` drives generated
streams through every model against the same contract. Hypothesis
generates adversarial streams with mixed nulls, duplicate and long-gap
clocks, values at ±1e8, zero weights, and tiny groups. It asserts the
strongest invariant: changing a row's own target never changes that row's
own prediction. An information coefficient (IC) near 0 on pure-noise
targets checks the same rule from the opposite side ([class
3](#the-eight-test-classes)). The Hypothesis properties live in
`tests/test_properties.py`.

**Fixed numbers.** Each model has one golden stream in the Rust core
(`crates/rheon-core/tests/golden.rs`). Models that look for structure have
a second golden stream containing that structure in `golden_structured.rs`.
The whole pipeline, from reading the columns through the models and
the diagnostics to assembling each spec's output, is pinned to fixed output
and compared on every operating system (`tests/test_golden_pipeline.py`). So a divergence in Polars'
vectorized paths on another CPU would show.

**Hardening.** What the suite does to a bank on purpose, held in
`tests/test_production_hardening.py`, `tests/test_hardening.py` and, across
the boundary with Polars, `tests/test_ffi_memory.py` and
`scripts/leakcheck.sh`:

| attack | what must hold |
|---|---|
| everything at once | a 30k-row stream with every output switched on, compared by digest across chunkings, a mid-stream save and load, and thread counts |
| weight scale | all weights ×1e±6, with `min_weight` scaled alike, change nothing but `weight_sum` |
| parameter edges | `half_life` from `1e-3` to `inf` |
| a corrupt state file | any byte flipped fails cleanly, and never panics |
| concurrent misuse | two threads calling `fit_predict` at once get a clean error |
| copying a bank | `pickle` and `copy.deepcopy` resume bit-exactly |
| across the FFI | memory safety where two copies of Polars share one process |
| sustained load | a 10M-row soak, and 1e8-row stability cases against recomputations from scratch, opt-in with `pytest -m soak` |

**Contracts that are files.** What is held to a file, and how:

| contract | how it is held |
|---|---|
| the public API: every name, default and signature, and every output field name | a checked-in snapshot (`tests/api_surface.txt`), so a change is a reviewable diff (`tests/test_api_surface.py`) |
| every python block in the README, and every example in the API reference | each one runs |
| some docstring text | pinned where a test reads it |
| everything under `examples/` | runs unmodified: the TOML through the real command line, the Pathway example's operator over plain batches, and the cursor examples against real DuckDB and SQLite databases (`tests/test_examples.py`) |
| the state files every release from 0.10.0 on wrote | a 0.x release's refused by their schema, and a 1.x release's loaded and continued, as the CHANGELOG says; an online wrapper's over each base, saved early, while its members wait for a refit and late, at the default cap and the least (`tests/test_released_state.py`) |
| `docs/VALIDATION.md`, where the defaults were chosen | regenerated and compared, so the numbers behind them cannot silently stop being true (`tests/test_validation_doc.py`) |
| no data files in the repository | tests generate or download their own data, and a data file, a large file or generated output that gets tracked fails a test (`tests/test_repo_hygiene.py`) |

### Traps the suite has already fallen into

Each of these failed a run once, on a platform the author had not tested.

- **A skip must be true.** Generate only valid cases instead of skipping
  invalid ones. A Hypothesis `assume` acts as a skip, and too many fail
  the run on `filter_too_much`. Skip only as a platform guard, with the
  reason in the marker.
- **Docstrings on Python 3.13+ lose their common indentation when
  compiled**, and CI's newest-Python legs run 3.14. A test that parses a
  docstring calls `inspect.cleandoc` first.
- **Opening a directory as a file raises `PermissionError` on Windows** and
  `IsADirectoryError` elsewhere. A test pins `OSError`, never one
  platform's subclass.
- **Run each platform's branch over every input.** A check that compared
  bytes on the Mac hid a tolerance branch that only Linux took, where
  `inf - inf` gave NaN. A branch taken on another platform gets a test that
  forces it here, and its results are checked finite.
- **`cargo mutants` cannot see the Python tests.** A Rust line that only
  pytest exercises survives mutation, so it needs a Rust test of its own.
  Restore a hand-mutated file by copying the original back rather than
  editing with `sed`, where `*` is a pattern.
- **A replay to the bit calls the math library as the model does.** From
  opt-level 1, LLVM rewrites a `powf` whose exponent is a compile-time
  constant: `powf(x, 0.5)` becomes correctly rounded `sqrt(x)`, whereas
  Apple's `pow` is not always correctly rounded. A test replaying a formula
  with constant exponents got `sqrt` while the model read its config and
  called `pow`. The two differed by one ULP at opt-level 1 and in release,
  never at opt-level 0. At opt-level 1, LLVM folds constant calls like
  `Decay::Halflife(5.0).factor(1.0)` to correctly rounded `exp2(-0.2)` at
  compile time, while the model calls platform `exp2` at run time. Windows
  Server 2022's `ucrtbase.dll` differs by one ULP there, failing five tests
  on Windows alone. Pass replay constants through `std::hint::black_box` so
  the optimizer sees what the model sees.
- **Chunk invariance is about the numbers.** Compare every float field
  across chunkings. `coef` on each group's last row of each chunk differs
  by design.

## How the suite runs

**The essentials gate every commit, the full suite runs before every push,
and CI runs on Linux and Windows for every push to `main` and pull
request.** CI adds macOS in its weekly run and on manual dispatch. The
test gate is `scripts/gate.sh`, which runs the lints and tests for one
tier. When several branches are in flight, each task works in a worktree
slot (a git worktree kept between tasks with its own builds) and runs only
the mapped tests for its diff. Build caches are cleared after each push
wave. The suite fetches its test data from the network (cached in CI), and
its last bits depend on the host CPU and math library.

### Two tiers

**The essentials gate each commit while a task is in progress, and the
full suite runs before every push, always.** A contributor working alone
runs the essentials test gate, `scripts/gate.sh`, on each commit. Where
several branches are in flight in worktree slots, each task runs
`scripts/quick.sh` instead, and one essentials test gate runs on each wave
of two or more merged branches ([Iterate on a
change](contributing/iterate-on-a-change.md)). The essentials exist to make
iterating over many steps fast, not to stand in for the full suite. A push
never rides on the essentials, whatever they said.

| when | what runs | tier |
|---|---|---|
| each commit while a task is in progress, working alone | `./scripts/gate.sh` | the essentials |
| each change inside a task, with other branches in flight | `./scripts/quick.sh`, then one `./scripts/gate.sh` on each wave of two or more merged branches | the tests mapped to the changed paths; then the essentials |
| before every push, always | `./scripts/gate.sh --extended` | every test but the soak tests and the oracle grids |
| every push to `main` and every pull request | `ci.yml` on Linux and Windows | every test but the soak tests and the oracle grids, and the essentials nowhere |
| weekly, on dispatch, and on the push of a version with no tag yet | `ci.yml` on Linux, macOS and Windows | the same suite; macOS is not in an ordinary push's run, since its runners are scarce and bill at ten times Linux's rate, and the whole suite has passed on macOS arm64 locally before the push |
| every push to `main` and every pull request | `mutants.yml`, its pass over the changed lines | the mutants selection ([Mutation runs test a selection](#mutation-runs-test-a-selection)): every Rust test, the ignored ones included, but those 66 the `mutants` profile names, against each mutant of the changed lines |
| every push to `main` and every pull request | `budgets.yml`, on Linux | the instruction counts, against `budgets.toml` ([Budgets that only tighten](#budgets-that-only-tighten)) |
| every push to `main`, weekly, and on dispatch | `oracles.yml`, sharded across parallel jobs on Linux | the oracle grids (`-m oracle_grid`), each case held to the oracle ledger ([The oracle ledger](#the-oracle-ledger)) |
| before a release | `release.yml`, which runs `ci.yml`, `suites.yml`, `budgets.yml` and `oracles.yml`, or takes the runs of them that passed on its commit | as those four, and the sign-off on the budgets' and the oracle ledger's drift since the last release |
| on their schedules | `polars-canary.yml`; `mutants.yml`'s monthly pass | every test but the soak tests, the oracle grids and the `pins` tests; every Rust test, the ignored ones included, against each mutant of all of `rheon-core`, monthly, and the mutants selection or the full set on a dispatch |

**A test is in the essentials unless it is slow, reaches the network, or
sweeps.** The essentials cover every hard rule, every golden, the contract
tests, refusals and renames, the API snapshot, document-structure checks,
and each module's unit tests in their fastest failing form. A test moves
to the extended tier when it takes a second or more or needs network data.
Tests that re-run document experiments ([REGIMES.md](REGIMES.md),
[VALIDATION.md](VALIDATION.md)), measure memory or threads, sweep a grid,
or run a third-party oracle over a long stream move there as well. The
sole test of a hard rule never leaves the essentials whole: a smaller form
stays in the essentials while the full version moves. A golden stays whole
however slow, since fewer rows produce different numbers. The `soak` tests
stay opt-in.

**A statistical test runs in the extended tier or the oracle grids with
all of its original seeds and draws** (decided 2026-12-07). A test
checking a rate or spread across simulated streams depends on sample size
for power. Examples include 2,000 simulated standard-normal streams, 50
seeds for a bound, or 1,500 draws for a gate size. Each moves out of the
essentials whole rather than shrinking its seed count. In Rust it carries
`#[ignore = "extended: a statistical test, ..."]`, which the mutants
selection skips. In Python the essentials keep one representative stream
shape while the remaining seeds run as `oracle_grid` on every push in
`oracles.yml`. That split covers `test_common_parameters.py`'s 50-seed
bounds, `test_tdigest.py`'s seeds 1 to 19 against `tdigest`, and
`test_windows.py`'s seeds 2 and 3. A deterministic case list whose dropped
cases add no new coverage region is a duplicate and is deleted instead.

**The oracle grids run on CI instead of in the local test gate.** Any grid
comparing a model against a third-party oracle over 50 seeds or orders,
using batch fits on long streams or downloaded datasets, is marked
`@pytest.mark.oracle_grid(reason="...")`. Keeping them out prevents the
local test gate from growing even longer. The convergence grids alone took
22 minutes in four processes, exceeding the rest of `gate.sh --extended`
combined. Both `addopts` and both tiers of `gate.sh` omit them locally.
`.github/workflows/oracles.yml` runs them on every push to `main` across
twelve parallel shards, each taking every twelfth test in order. CI
minutes are free on a public repository, subject to limits of 20
concurrent jobs and six hours per job. Read its conclusion after each push
beside the other workflows. Run them locally with `uv run pytest -m
oracle_grid`, or narrow to one model with `pytest -m oracle_grid
tests/test_convergence.py -k quantile`. Each module keeps one cheap
representative cell per class in the essentials so local runs preserve
code-path coverage.

**How a test says its tier:**

| where | extended | essentials |
|---|---|---|
| a pytest test | `@pytest.mark.extended(reason="...")` on the test, on one of its parameters, or as its module's `pytestmark` | no mark |
| a pytest module | `TIER = "extended"`, or `TIER = "mixed"` when only some of its tests are (or are `oracle_grid`); `TIER = "oracle_grid"` when its `pytestmark` is | `TIER = "essential"` |
| a Rust test | `#[ignore = "extended: <reason>"]` under its `#[test]` | no `#[ignore]` |
| a Hypothesis property | the `extended` profile: the count its file names, 30 by default | the `essential` profile: at most 10 examples, or the smaller count its file names |
| a proptest property | proptest's own 256 scaled by each property: 128 to 2,048 | `PROPTEST_CASES=32`, an eighth: 16 to 256 |

**A plain `pytest` runs both tiers, whereas a plain `cargo test` runs only
the essentials.** `uv run pytest` is the full local run. Its `addopts`
exclude soak tests and oracle grids, and Hypothesis uses the `extended`
profile unless `HYPOTHESIS_PROFILE=essential` is set (`tests/tiers.py`).
Cargo skips ignored tests by default, so `cargo test` runs the Rust
essentials and `cargo test -- --include-ignored` runs the full Rust suite.
`gate.sh --extended`, CI, the release workflow, the canary, and
`scripts/coverage.sh` all pass `--include-ignored`. CI mutation runs test
each mutant under `cargo-nextest` with `--cargo-test-arg=--run-ignored=all`.
`scripts/mutants.sh` passes `-- -- --include-ignored` to `cargo test`, so
a mutant caught only by an extended test never counts as a survivor. The
essentials test gate runs pytest with `-m "not extended and not soak and
not oracle_grid"`, the `essential` profile, and `PROPTEST_CASES=32`.

**Every hard rule a test can hold has tests in the essentials.**
`tests/test_tiers.py` reads this table and fails if a test it names is
missing or extended:

| hard rule | essentials tests |
|---|---|
| 1, no data files | `tests/test_repo_hygiene.py::test_no_data_files_are_tracked` |
| 2, out-of-sample | `tests/test_bank.py::TestOutOfSample::test_noise_target_has_no_ic`, `tests/test_properties.py::TestUniversalProperties::test_prediction_never_depends_on_the_current_target`, `crates/rheon-core/tests/model_contract/unusable_values.rs::ewridge_predict_is_the_step` and each model's beside it |
| 3, chunk invariance | `tests/test_bank.py::TestChunkInvariance::test_chunked_equals_single`, `tests/test_semantics_all_models.py::TestUniversalInvariants::test_chunk_invariance`, `crates/rheon-polars/tests/bank.rs::chunk_invariance`, `crates/rheon-polars/tests/summary.rs::chunking_cannot_move_a_bit` |
| 5, frozen fixtures | `crates/rheon-core/tests/state_fixtures.rs::every_fixture_goes_on_to_the_bit`, `crates/rheon-core/tests/state_fixtures.rs::every_fixture_saves_its_bytes_again`, `crates/rheon-polars/tests/state_fixtures.rs::every_fixture_loads_goes_on_to_the_bit_and_saves_its_bytes_again` |
| 8, `weight_sum` | `crates/rheon-core/tests/model_contract/models.rs::ewridge` and each model's probe beside it, which hold the accessor and the reported weight to the one recursion; `tests/test_semantics_all_models.py::TestWarmup::test_n_eff_is_reported_before_the_update`, `tests/test_semantics_all_models.py::TestWarmup::test_min_weight_reads_the_weight_before_the_rows_decay` |
| 9, a zero weight | `crates/rheon-core/tests/model_contract/models.rs::ewridge` and each model's probe beside it, which run `zero_weight_rows_leave_no_nan` (a row of weight 0 handed to a model directly); `crates/rheon-polars/tests/zero_weight.rs`, every kind at the bank on three clocks against the stream without such rows, to the bit (a row of weight 0 counts in no clock), and `rule_9s_cut_is_at_exactly_zero` on both sides of 0: a row at the smallest positive weight takes its step and its lag slot on a row clock; `tests/test_edge_cases.py::TestWeights` |

The build holds rule 4 and rule 6's ban on `unsafe`: `rheon-core`'s manifest has no Polars
dependency and forbids `unsafe_code`. Rule 7 is a practice.

**The budget is time, so the test gate prints it rather than a test checking
it.** The essentials aim at pytest under 90 s and `cargo test`'s run under
60 s at this machine's usual load. On 2026-10-08, at a load of 4 to 5 on 14
cores, pytest's essentials took 72 s against the full suite's 196 s, and
`cargo test`'s ran 29 s against 146 s. `gate.sh` names its tier on its
first and last lines and prints each step's time, so a slow test that
creeps into the essentials shows where they run. CI runs only the full tier,
which every push runs anyway, so it spends no minutes timing the
essentials. Each test
that moved gives its reason in its mark.

#### Mutation runs test a selection

**A mutant's run tests the selection rather than every test** (decided
2026-12-07). A mutant stops at the first failing test, while every
survivor (29% of mutants) runs the whole test set, so pass runtime is
dominated by survivors. In the baseline run of `rheon-core` and
`rheon-polars` on CI, the 20 slowest of 6,034 tests took 59% of total
per-test time and the 50 slowest took 74%. The nextest profile `mutants`
in `.config/nextest.toml` excludes four groups:

- Grids and studies whose code faster tests already cover. Instrumented
  with `cargo-llvm-cov` across their package, 45 tests cover no unique
  code region (five after moving their sole unique region into a retained
  test). None of the 1,257 mutants caught across seven CI runs was caught
  by those tests alone. A mutant that stays within a small test's
  tolerance while exceeding a grid's can survive the selection, and the
  full monthly set catches it.
- The 20 statistical tests placed whole in the extended tier.
- The single-spec corruption sweep
  `truncated_and_bit_flipped_files_are_refused_or_loaded_never_panic`
  (every prefix and a third of the bytes of one file). Its six unique
  regions (two lines of a visitor message and a length tag's `None` arm)
  are not mutation sites.
- Two slow simulations in the extended tier, `dynamic_factor`'s 2,000
  streams on two factors and `garch`'s 192 FIGARCH fits. They took 2,700 and
  2,359 s of the 4,498 s one pass of `rheon-core` took on CI, and reach no
  mutation site that the other tests of their modules miss.

The selection stops each mutant at its first failure and terminates
in-flight tests immediately (nextest's `max-fail = 1` and `terminate =
"immediate"`, overriding its default wait). It runs proptest at 32 cases
(`PROPTEST_CASES=32`), because killing a mutant needs one failing case
rather than the full input space. Every excluded test still runs in the
gate, in CI, and in the full pass. `tests/test_tiers.py` verifies every
name in the profile matches a `fn` in its binary so a rename cannot
silently re-enable a test, and keeps the profile clear of every test in
the hard-rule table.

**A mutant's own tests start first, and the slow ones last.** Among the 324
mutants one pass tested, a caught one spent a median 885 s in tests. The
tests that caught 393 mutants over four passes took a median 0.03 s, and in
86% of cases one was a unit test of the mutated file's own module. Tests start by their nextest priority, and the
default profile starts the slowest first, which suits a run that goes to its
end. So the `mutants` profile gives the tests over 20 s priority -100 and
those of 5 to 20 s priority -50, and each shard of the changed lines' pass
adds priority 100 for the modules it mutates (`scripts/mutants_order.py`).
The shards are dealt slices of the listing, so each has few modules. A
priority changes the order and never which tests run.

**A stage of its own for those tests would gain nothing.** With that order,
the 1,384 mutants caught in the pass from 2.3.0 of 2026-12-30 took a median
63 s to build and 1.3 s to test, and the builds were 81% of their time. A test
of the mutated file's own module caught 1,309 of them, 1,202 before any other
module's test had finished. The other 75, most of them in `solve.rs` and
`rheon-polars`, were caught by another module's or binary's test, which a first
stage would only delay.

**The changed lines' pass does not run a listed mutant.** No test is meant to
catch a mutant that `scripts/mutants_equivalent/` or
`scripts/mutants_tolerated/` names, so it runs the whole suite, or to the time
limit if it hangs, and the report then sets it apart. In the pass from 2.3.0
of 2026-12-30, 19 of them took 14.7 of the 100 hours its first 53 shards spent
on builds and tests. The listing job leaves them out by the report's own match
(`scripts/mutants_listed.py`), so an entry whose line has changed names
nothing and its mutant runs. The report counts each as "listed, not run",
with the entry's reason, and never as caught. `cargo-mutants` cannot leave out
a mutant that deletes a struct's field, so a listed one of those still runs.
The passes that continue over the backlog (`continue=true`) and the passes over
all of `rheon-core` run every listed mutant. Neither report says that a test now catches a
listed one: it is counted among the caught.

**One job runs the unmutated tree for every shard of the changed lines.**
Each shard ran its own baseline, 1.5 to 2.9 hours and 47% of all shard time.
Now the `baseline` job runs each crate's tests once, as its mutants run them,
and the shards start only if it passed. A mutant's time limit is five times
the slower crate's run, and at most 240 minutes, so that one that hangs ends
as a timeout inside its shard's 300. A shard's own baseline also showed that its runner
can pass the tests at all. In its place, each shard ends by running the tests
that caught its mutants on the unmutated tree, from the binaries the
`baseline` job built (`scripts/mutants_clean_check.py`), and a catch by a
test that does not pass there does not count. An unviable mutant counts only
where its log shows the compiler's own error, since a build killed for memory
says nothing of the mutant. The property tests draw from one fixed seed
(`PROPTEST_RNG_SEED`), so a failure is the mutant's and not a new draw's.

**What a shard does not reach runs again, alone.** A survivor in `rheon-core`
takes 34 to 64 minutes, so a shard dealt more than four can reach its
300-minute stop. In the pass from 2.3.0 of 2026-12-30 four did, and 64 mutants
had no outcome. After the shards, a second round gives each such mutant a
runner of its own (`scripts/mutants_rest.py`), up to 256 of them. The report
reads both rounds and fails on any mutant that still has no outcome.

**Progress is kept file by file.** A pass over a push tests the lines changed
since they were last tested. `refs/mutants/tested` names a commit whose every
line has been through a pass, and `refs/mutants/ledger` holds a later commit
for each file that is ahead of it (`scripts/mutants_ledger.py`). A pass takes
whole files, up to 1,440 mutants, and reports the rest as outstanding. A file
advances only when each of its mutants was tested and none survived or timed
out, so a survivor holds back its own file alone. While files are outstanding
that no pass has tried at the head of `main`, the last job starts the next
pass. When only tried files are left, that run fails and names them, and the
next push tries them again. To resume after canceling a run:
`gh workflow run mutants.yml --ref main -f continue=true`. To see the
backlog: `git fetch origin refs/mutants/ledger`, then `git show
FETCH_HEAD:ledger.json`.

**Mutants build at opt-level 1 with incremental compilation** (the cargo
profile `mutants` in `Cargo.toml`). On the development Mac, the selection
ran `rheon-core` in 37 s wall time at opt-level 1 versus 214 s at
opt-level 0. Rebuilding after a one-operator edit took 23 s incremental at
opt-level 1 versus 45 s at opt-level 0 (16 s incremental). On CI runners,
a core survivor drops from roughly 55 minutes (3,060 s of test time plus
a 200 to 300 s build, measured on run 47731520965) to roughly 4.5 minutes.
`mutants.yml` sets `CARGO_INCREMENTAL=1`, because the cache action's 0
would otherwise override the profile.

**A dispatched pass runs the selection over all of `rheon-core` in 96
shards; it has no schedule** (pushes already mutate their changed lines, and a
weekly pass held the account's twenty runners for a day). The full set runs
monthly and on dispatch (`-f tests=full`) in 192 shards. At opt-level 1 the full set takes roughly 5.5
runner hours per shard at 96 shards, right against the 325-minute stop.

**Gate and CI Rust tests build at opt-level 1 as well.** The cargo profile
`test-opt` is `dev` with workspace crates at opt-level 1 (dependencies are
already at 1 under `dev`), selected by `scripts/gate.sh`, `ci.yml`, and
`polars-canary.yml` via `--profile test-opt`. So does `scripts/quick.sh
--extended`, since its ignored tier holds Monte Carlos that run past 36
minutes at opt-level 0. Plain `scripts/quick.sh` stays on
`dev` because inner-loop time is dominated by rebuilds: 45 s on `dev`
versus 205 s non-incremental at opt-level 1. Measured on the Mac at four
threads, all `rheon-core` tests take 178 s wall time on `test-opt` (versus
a 2,529 s per-test sum on `dev`), and `rheon-polars` takes 222 s (versus
1,022 s). The cold build of `rheon-core`'s tests rises from 47 s to 241 s.
Overflow checks and debug assertions stay enabled, and Rust neither
reorders nor fuses floating-point operations. Test outputs therefore match
`dev`, differing at most by a final bit when inlining folds or lowers a
math-library call differently.

### Iterating

**[Iterate on a change](contributing/iterate-on-a-change.md) is the
how-to.** Working alone, a contributor runs the essentials test gate
(`scripts/gate.sh`) on each commit. With several branches in flight, each
task runs `scripts/quick.sh` after every edit, followed by
`scripts/quick.sh --extended` and the lints before committing. One
essentials test gate then runs on each wave of two or more merged branches
([Merge a wave of branches](contributing/merge-a-wave-of-branches.md)).
`scripts/gate.sh --extended` runs before every push. The development Mac
these figures come from has 14 cores, shared with another user's jobs.

#### What `scripts/quick.sh` runs

**`scripts/quick.sh` runs the tests that cover the paths a branch changed,
and nothing else.** It reads the paths from `git diff` against the
merge-base with `main`, with uncommitted edits and new files included. A
source change in a crate the extension links (`rheon-core`,
`rheon-polars`, `rheon-py`) rebuilds the extension before pytest, which
would otherwise test the old binary. That is read from the build, not
from the changed paths: each `quick.sh` build leaves a stamp in `.venv`, a
hash of the working tree's copy of the linked crates' sources and manifests
(uncommitted edits included). `quick.sh` builds when the stamp is missing,
differs from the tree's, or describes an extension file that something else
(the gate's `maturin develop`, another branch's build) has replaced since. A
slot reused for a new branch therefore rebuilds once, on its first run, and
says why; an unchanged tree is not built again. Without the stamp, a branch
that changed only scripts or docs ran its extension tests on whatever build
the slot's last branch had left, which failed 53 tests on a tree that was
right. The command-line binary has no stamp: the tests that run it build it with
`cargo`, whose own fingerprints follow the sources. A change in a crate with Rust tests
(`rheon-core`, `rheon-polars`, `rheon-cli`, `rheon-bench`) runs that
crate's `cargo test`. Any source change in `rheon-core` also runs
`rheon-polars`' state fixture and portability tests. A bank's frozen
fixture holds every model's state, and it moves with a model's arithmetic
while every `rheon-core` test passes. A Python module runs the test files
named after it, and any path runs the test files that name it. A model's
source and a test file that registers oracle groups also run [the oracle
ledger](#the-oracle-ledger)'s hash guard for the groups they can move,
which takes seconds. `quick.sh`'s verdict says it covers the mapped tests
only, because a change can break a test the map does not reach. It runs
[the static checks](#how-the-test-gate-runs) first, whatever the branch
changed, and leaves them out of its later runs.

**A model's or the plumbing's source also runs the cross-cutting files.**
Some contracts hold for every kind at once, such as a weight of `k` being
`k` copies of the row (`test_common_parameters.py`), and some pages print
what the models compute. No file name ties a change to `kalman.rs` to
either. A merge of six branches once found 75 such failures that every
branch's own run had passed. So a source change in a crate the extension
links, or in any `python/rheon` module, also runs the files that read
every kind or run a page. They are found by what they do. The sweeps take
their kinds from `test_model_registry.py`, are held to it, or load
`scripts/release_probe.py`'s spec of every kind. The pages run a page's
or a docstring's code, or a `scripts/*_experiments.py` whose figures a page
prints. Five more no rule finds are named in `ALSO_CROSS_CUTTING` in
`scripts/quick.py`. They add 54 seconds to a run, and 169 under `--extended` (51 files,
four workers, measured at a load of 11 to 16). A
`python/rheon/_spec_<kind>.py` also runs that kind's tests, and a file
`scripts/mutants_equivalent/` names runs `test_mutants_report.py`,
which checks that each entry still finds its line.

**Inside a task, the extension is built with the `dev-wheel` profile,
which takes seconds after an edit where `release` takes minutes.** The
profile is `release` with incremental compilation and 256 codegen units,
and without thin LTO, so a rebuild redoes only what changed. `quick.sh`
builds with it, and so can `uv run maturin develop --profile dev-wheel -m
crates/rheon-py/Cargo.toml`.

| the extension's build | `release` | `dev-wheel` |
|---|---|---|
| from nothing | 241 s (load 10) | 130 s (load 5 to 18) |
| after a new function in `ewridge.rs` | 189 s (load 8 to 11) | 4.5 s (load 14 to 24) |
| after an edit inside `solve()`, which every model's fit calls | 189 s | 37 s (load 9 to 15) |
| the Python essentials on it, one process | 116 s | 118 to 123 s |

**A `dev-wheel` build computes the same bits as a `release` build.** Rust
fuses no floating-point operations and reorders none unless the code asks,
so neither LTO nor the number of codegen units can move a result. That was
checked rather than assumed. `scripts/release_probe.py` runs every spec
over a stream built to reach every path. It gave 297 output columns over
400 rows identical in every bit under both builds, and its 31 saved states
were identical byte for byte. The whole Python suite passed on the dev
build, the goldens and the saved-state tests among them. The test gate, CI
and the shipped wheel still build `release`, because what ships is what a
push is tested on.

#### The test-impact map

**`scripts/quick.sh` also runs every test that ran the code a branch
changed, read from a map of which tests run which functions.** The name
rules above find a test by its file's name or by what it says it reads. A
test that reaches a function through three calls in another crate names
nothing a rule could match, so the name rules miss it, and a branch's own
run passes while the merged wave fails. The map closes that gap. It is
built from coverage: every Rust test in a process of its own under
`cargo llvm-cov`'s instrumentation, and every Python test under a
coverage.py context of its own, each Python file's process on an
instrumented build of the extension. It records, for every function of the
workspace and of `python/rheon`, the tests that ran it.

**A selection carries the changed lines to the map's commit, finds the
functions that hold them, and runs the tests that ran those.** The lines
come from `git diff` against the base, and `git diff` from the map's commit
to the base moves them to the map's numbering. A change outside every
function of a file (a struct's field, a constant, an import) runs every
test that ran any function of that file. The selection is united with the
name rules' plan, so it never runs fewer tests than they choose.

**Six cases run more than the map shows.**

- A change in a crate's source that touches serde, a `SCHEMA_VERSION` or
  `ModelState`, or falls outside every function, also runs the tests that
  read every model's saved bytes, since a layout change moves them
  wherever it is made.
- A file the tests read by path, not by running it (a config, a fixture,
  a page), runs the Python and Rust test files that name it: coverage sees
  code run, not files read.
- A central path runs every test: a manifest, `Cargo.lock`, a build
  script, the pytest configuration and its helpers, and the scripts that
  select or run the tests (`CENTRAL` in `scripts/test_impact.py`).
- A function that more than half of all tests run runs every test
  (`EVERYTHING_SHARE`). A change there reaches so much that a selection
  would save little.
- A map more than 20 commits touching the changed files away from the
  base runs every test (`STALE_COMMITS`), since its line numbers can no
  longer be carried with confidence.
- No reachable map, offline or before the first build, leaves the name
  rules alone, and `quick.sh` says so.

**The map is built in CI, never kept in the repository.** The `Test
impact` workflow builds it in sharded Rust and Python jobs (four and six
shards) after CI finishes on each push to `main` and nightly, after CI
rather than beside it so it never delays a push's verdict. A newer run cancels an older one. It keeps the map as an
artifact named `test-impact-map-<commit>`. `quick.sh` downloads the newest
one built on an ancestor of the base with `gh`, into
`.cache/test-impact/`. `uv run python scripts/test_impact.py show` prints
the map in use: its commit, its tests and functions, and its size.

**Every run logs what it chose, so the selection can be checked against
the full suite.** `quick.sh` appends one line to
`.claude/coord/test-impact/selections.jsonl` in the main checkout: the
base, the head, the changed paths, the crates, targets, tests and files it
ran, and the suite's size. `uv run python scripts/test_impact_misses.py
--run <id>` reads a CI run's failures, or `--junit <file>` a local
report's, and lists each failed test that no logged selection for that
commit ran. `quick.sh --dry-run` prints the plan with the reason for each
test.

#### How the test gate runs

**At most two test gates run at once on the development Mac.**
`scripts/gate.sh` takes one of `RHEON_GATES` (default 2) tokens,
directories in the repository's common git directory holding their test
gate's pid. It waits for one when all are held, prints that it waited and
for how long, and starts its timing when it has a token. A token whose
test gate has died is taken back. CI runs one test gate per job and takes
none.

**The static checks run first, and the test gate stops when one fails.**
A static check reads the repository's text and needs no build: the writing
rules, the test tiers, the source-size cap, the changelog's shape, the
dependency policy and the plan references, among others. `tests/static_checks.py`
lists their files, and the tests in them that need the build after all. They
run right after `uv lock --check`, before any Rust build or lint, with the
`static` mark, and every later pytest run of the test gate leaves the mark
out, so the gate runs the same set of tests as before, once each. Listed by
node id before and after the reordering, both tiers' sets were identical:
16,561 tests in the essentials and 22,472 in the extended tier, 875 and 881
of them static. The static checks took 26 s in four processes at a load of
8 to 15. Placed after the Rust tests, as they were, one of them failing
surfaced only after twelve minutes. While they run (`RHEON_STATIC_CHECKS=1`),
the extension cannot be imported, in the pytest process or in any
interpreter it starts (`tests/_site/static` first on the path), and no
binary is built. A static check that read the extension would read whatever
build the checkout held from before, and would never run against the new
one; under the block, such a check fails instead. `scripts/quick.sh` runs
the static checks first on every run.

**The test gate runs the tests in parallel.** cargo-nextest runs each Rust
test as a process of its own, and pytest-xdist runs the Python tests in
several processes. Both run every test that the serial run runs, with the
same results (measured on 2026-10-11):

| tests | one process | in parallel |
|---|---|---|
| the Rust essentials | 19 s, `cargo test` | 12 s: 9.5 s under nextest and 2.6 s for the 5 doctests |
| every Rust test | 182 s | 78 to 86 s under nextest, and the doctests |
| the Python essentials | 116 to 123 s | 30 s in 8 processes (39 s in 4) |
| every Python test | 302 to 318 s | 134 s: 59 s in 8 processes, then 75 s for the 20 `serial` tests of that day alone |

The two Rust rows are from 2026-10-11, at `dev`'s opt-level 0. On
2026-12-07, at opt-level 0 across 6,034 tests, per-test times summed to
967 s for `rheon-core`'s essentials and 206 s for `rheon-polars`. Running
every Rust test in `scripts/gate.sh --extended` took 1,263 s wall time at
four threads. The gate's tests now build with `test-opt` ([Mutation runs
test a selection](#mutation-runs-test-a-selection)), cutting `rheon-core`'s
essentials sum to 206 s at opt-level 1. On the merged tree at load 5 to 8,
the `mutants` profile ran 6,095 Rust tests (omitting 66) in 64 s across
six threads on `test-opt`, including ignored and `glm` tests. Including
the cached build from the slot, the full run took 10 min 15 s, with
`model_contract::dist_fit_recovers_from_bounded_extremes` slowest at 53 s.

**The test gate starts as many processes as the machine has cores free,
from 2 to 8.** It reads that as the core count less the last minute's load
average (`scripts/workers.py`), so it does not crowd out another user's
jobs, and `GATE_WORKERS=4` overrides it. Past 8, more processes add little
speed and crowd the machine: 12 took the Python essentials from 30 s to
27 s and the load average from 23 to 51. Because the load average reflects
a recently finished test gate, starting one gate immediately after another
runs with fewer workers. The test gate runs `cargo test --doc` beside
nextest, which runs no doctests. Where nextest is not installed, it runs
`cargo test`. `scripts/gate.sh --serial` runs every test in one process.

**The test gate builds the extension beside the Rust tests.** The release
build is a chain of three crates, each compiled whole under thin LTO and
one codegen unit, so it keeps about one core busy. Cold, it took 586 s of
wall time for 1,400 s of CPU (`--timings`, macOS arm64, 2026-12-11).
`rheon-core`, `rheon-polars` and `rheon-py` took 55, 291 and 216 s, one
after another. Run after the Rust tests, it added its whole length to
the gate. Beside them it costs one core. The two builds use separate
directories of `target/`: side by side, each waited only on cargo's
package cache, for a moment at the start. `--serial`
builds it after them, as before.

**A test that reads its process's memory runs alone, after the rest.** The
memory tests of `tests/test_ffi_memory.py`, `tests/test_gbdt.py` and
`tests/test_budgets_memory.py` carry the `serial` mark, 23 tests (counted
2026-11-08), and so do the timing tests of `tests/test_scaling.py`, which read 9.5 against an allowed 8.0 at a load of 27. Memory that other processes take can make macOS compress or
swap pages, which moves the resident size these tests read. The test
gate's parallel run leaves them out, and a second run takes them in one
process. Run that way, every leak check still catches planted leaks.
Retaining every bank output leaked 155 KB per call and retaining every
tree-model build leaked 1,505 KB per build, while the clean loop passed.
The leak checks run before the tests that read a 2 GB source. Those leave
the allocator so much freed memory that a planted leak of the tree-model
builds goes unseen after them.

**A test that writes outside its own temporary directory must write a whole
file in one step.** Several processes share `.cache/`, where the downloads
land. A download is written to a file named for the writing process and
renamed into place (`tests/data.py::write_atomically`), so a reader sees no
file or the whole one. The released versions' environments, which
`scripts/compare_release.py` builds, are built under a per-process name and
renamed the same way.

**A compiler cache does not speed up a new worktree, so it is off unless
asked for.** sccache, turned on with `RHEON_SCCACHE=1` in
`scripts/env.sh`, caches each crate rustc compiles, keyed by its inputs. In
a checkout whose path it had seen, a build from nothing took 33 s for the
Rust tests and 91 s for the `release` extension, against 66 s and 241 s
without it. A new worktree has a new path, and from a new path a third of
the crates missed. A crate that includes a file its build script wrote
names that file by its absolute path, which differs per checkout. Every
crate built on such a crate misses with it, serde and Polars among them.
The misses took longer than the hits saved: 92 s and 519 s, slower than no
cache. CI never turns it on (`tests/test_dev_loop.py`).

#### Keep the machine's load down

**At most two agents build at once on the development Mac, three while
the 1-minute load is under about 20, each held to six build jobs and four
test processes.** An agent here is any process that builds and tests a
checkout, a contributor's or an automated worker's. Each worktree has its
own `target/` and compiles Polars there, which takes 66 s for the Rust
tests and 130 s for the `dev-wheel` extension from nothing, at a load near
5. More builds at once do not finish sooner, and past a point they bring
the machine down. Five essentials test gates at once ran at a load of 78
on 14 cores, and took 500 to 2,000 s each where one alone takes about 300.
Four `cargo mutants --in-diff` runs at once held a load of 88 for hours,
and the kernel panicked (`watchdog timeout: no checkins from watchdogd in
90 seconds`), measured 2026-10-27 and 2026-10-28. A `cargo mutants` run
builds and tests every mutant, each time with every core, so two at once
already saturate the machine. So, on that machine:

- **Two agents at most, three while the load is low.** A load under about
  20 leaves room for a third build, so a third starts only then, and none
  starts above it. One at a time is the default when the agents' work is
  mostly builds and tests rather than reading and writing.
- **Each agent exports `CARGO_BUILD_JOBS=6`.** It runs pytest at `-n 4` at
  most, and the test gate at `GATE_WORKERS=4`.
- **A local `cargo mutants --in-diff` runs alone.** It takes the lock
  directory `.claude/coord/mutants.lock` (`mkdir` it, `rmdir` it after), and
  any other waits. CI's changed-lines pass on the push checks the same lines
  on GitHub's machines, so a local run is rare.
- **Check `uptime` before starting a build.** Wait while the 1-minute load is
  above about 20.
- **After a crash, look before resuming.** Read
  `/Library/Logs/DiagnosticReports/panic-full-*` for the cause, and remove a
  stale `mutants.lock` that a killed run left.

### Worktree slots

**A task works in a worktree slot, a git worktree kept between tasks with
its own builds, so it rebuilds only what it changes.** [Use a worktree slot](contributing/use-a-worktree-slot.md) is
the how-to: `scripts/slot.sh take`, `give`, `list` and `overlap`, and what
a warm worktree slot saves.

### Caches and when to clear them

**Clear the build caches after each push wave, or when free disk falls
below 100 GB, with `scripts/clear_caches.sh --worktrees`.** [Clear the
caches](contributing/clear-the-caches.md) is the how-to, with every cache
the builds and the tests fill, its size, and what deleting it means for the
next build.

### Where the suite runs

**Every push to `main` and every pull request runs the suite on Linux and
Windows, and the weekly run, a dispatch and the push of a new version add
macOS.** macOS is omitted from other push runs because its runners are
scarce, queue for hours, and bill at ten times Linux's rate. A version is
new while it has no tag, and [a release takes that push's
runs](RELEASE-READINESS.md#a-run-that-already-passed) in place of its own. Every push has already passed the full suite on
macOS arm64 locally before landing. Locally, the test gate runs the
essentials while a task is in progress and every test before every push
([Two tiers](#two-tiers)). Each workflow under `.github/workflows/` runs
on its own schedule:

| when | where | what runs |
|---|---|---|
| each commit while a task is in progress, working alone, and once on each wave of two or more merged branches | `./scripts/gate.sh` | `cargo fmt`, `clippy -D warnings`, `uv lock --check`, `ruff`, `mypy`, the Rust tests' essentials (under cargo-nextest where it is installed) with the extension's build beside them, `pytest`'s essentials in parallel, and Sphinx with `-W` |
| before every push, always | `./scripts/gate.sh --extended` | the same checks with every test but the soak tests and the oracle grids |
| every push to `main` and pull request | `ci.yml` | the suite on Linux at Python 3.12, 3.13 and 3.14, on two Windows builds, Server 2025 and Server 2022, at 3.12 and 3.14, and in the weekly run, on dispatch and on the push of a new version on macOS at 3.12 and 3.14, each leg in parts: the Rust tests once per OS, at 3.12, and pytest in shards dealt round-robin over the tests (`--shard`), four on macOS, three on Windows and two on Linux, so no job nears its time limit on a slow runner, each shard's tests in processes under pytest-xdist (two on Windows, one a core elsewhere) and then its `serial` tests alone, as the local gate runs them; on macOS and Windows the shards test one build of the extension, made by a job of its own for each image; each job first prints the machine it ran on ([The machines and the CPU paths](#the-machines-and-the-cpu-paths)); on Linux, the format, lint, type and documentation checks (`cargo fmt`, `clippy`, `ruff`, `mypy` and Sphinx); the release comparison's outputs against the newest release's, bit for bit, as a report; the Python coverage of the 3.12 Linux shards, combined, as a report |
| every push to `main` and pull request, but the push of a new version, whose lines the next pass takes | `mutants.yml` | mutation testing of the lines the change touched in `rheon-core` and `rheon-polars/src/span.rs`, against the mutants selection, in a shard for every thirty mutants, with one report. On `main` a pass takes at most 1,440 mutants, whole files, and starts another while files are left ([Mutation runs test a selection](#mutation-runs-test-a-selection)). The report fails on a mutant no test catches. A mutant `scripts/mutants_equivalent/` or `scripts/mutants_tolerated/` lists is not run, and is counted apart |
| every push to `main`, weekly, and by hand | `oracles.yml` | the oracle grids (`-m oracle_grid`): the convergence, learning-rate, truth-recovery and long-run grids against third-party batch fits and downloaded datasets, in twelve shards dealt round-robin over the tests (`--shard`), on Linux; no local run takes them ([Two tiers](#two-tiers)). A last job holds every case each shard recorded to the oracle ledger; the weekly run downloads the datasets afresh ([The oracle ledger](#the-oracle-ledger)) |
| every push to `main` and pull request, and by hand | `budgets.yml` | the instruction counts under Callgrind, against `budgets.toml` ([Budgets that only tighten](#budgets-that-only-tighten)) |
| every push to `main` but a docs-only one and that of a new version | `benchmark.yml` | throughput, into the job summary and an artifact, never gating |
| every release | `release.yml` | the whole of `ci.yml`, of `budgets.yml` and of `oracles.yml`; the sign-off on what the last two measured; a state written on macOS and continued on Windows and Linux; and the whole of `suites.yml`: the suite on the newest Polars the range admits, on the floor of the range and on the newest NumPy, all blocking; the suite on the next Polars major and on NumPy's next release candidate, both advisory. A full run of any of the four that already passed on the same commit may stand for the release's own ([A run that already passed](RELEASE-READINESS.md#a-run-that-already-passed)) |
| on the push of a new version, and on dispatch | `suites.yml` | the suite on those other versions of Polars and NumPy, before a release |
| weekly | `ci.yml`, `polars-canary.yml`, `leakcheck.yml`, `benchmark.yml`, `mutants.yml`, `msrv.yml`, `advisories.yml`, `cpu-paths.yml` | the suite again; the suite on the newest py-polars, release candidates included, and on NumPy's next release candidate; the leak check across the boundary with Polars, on Linux and macOS, its control included, and the soak tests; throughput; mutation testing of all of `rheon-core` (every test, monthly; the selection on a dispatch), as a report; `cargo check` of the workspace on the Rust its `rust-version` declares; both lock files against OSV's published advisories (`scripts/advisories.py`), failing on a vulnerability in a crate the wheel or the command line links and reporting the rest; on Windows, the numeric tests down each CPU path in turn, under Intel SDE and with OpenBLAS's and NumPy's paths pinned ([The machines and the CPU paths](#the-machines-and-the-cpu-paths)) |
| monthly | `polars-canary.yml` | the suite on the floor of the Polars range, the version `pyproject.toml` declares |

**The canary and the release's Polars and NumPy legs leave out the tests
marked `pins`.** Those assert this repo's own Polars and NumPy pins, so they cannot
pass on another version of either.

**On the floor of the Polars range, a test that needs a newer Polars
skips,** naming the version it needs and why (`tests/polars_version.py`).

**On a NumPy newer than numba allows, the tests that need numba skip**
(`tests/numba_version.py`). numba 0.68.1 declares `numpy<2.6` and refuses to
import past it. The legs on the newest NumPy and on its next release
candidate lift that cap to install the NumPy they are for. Every other job
runs on a NumPy numba allows, and skips none of these tests.

**Each of these legs checks the version it runs on** against PyPI's index,
or against the floor `pyproject.toml` declares, before its build and again
after its last test (`scripts/leg_version.py`).

**Tests generate or download their own data (hard rule 1),** as [Downloaded
data in CI](#downloaded-data-in-ci) describes.

#### The policy, as the test holds it

`tests/test_ci_cost_policy.py` parses every workflow, in 218 cases over
seventeen classes, counted on 2026-12-29:

| class | what it asserts |
|---|---|
| `TestEveryJobIsBounded` | every job in every workflow has a timeout of at most two hours, and every workflow a concurrency group; superseded runs are canceled, and releases queue instead. The test-impact workflow's Rust and Python builders run in bounded shards. The longer jobs are the mutation shards, on Linux; `cpu-paths.yml`'s SDE and oracle legs run at 240 minutes while the repository is public (five were cut at 120 in one run). The changed lines' run at 330 minutes on every push. The weekly pass's run at 350, and only while public or by hand. `ci.yml`'s test parts run at 355 minutes while the repository is public: each is sized for about two hours on the slowest runner seen, and a release waits for every part |
| `TestTheMatrixDefaultsToCheap` | lint stays on Linux and never builds the extension; the expensive runners are opt-in; the visibility test fails safe on a missing field; macOS is reachable only by a manual dispatch, or in a public repository by the weekly run or the push of a version with no tag yet, never by another push or a pull request; any other public push gets Linux and Windows, and the fallback is Linux alone; the expression is evaluated for each event |
| `TestAReleasesPush` | four workflows ask one script whether a push's version has a tag; on the push of one that has none, CI and the suites run what a dispatch of them does, and the mutation run and the benchmark start nothing; an answer that did not come is an ordinary push's, and skips no job on any event |
| `TestWindowsIsTwoImagesAndEveryJobNamesItsMachine` | the test matrix runs Windows Server 2022 beside the newest wherever it runs Windows, and every job that can land on Windows prints its machine first, so a failure names it |
| `TestStepOrderingThatHasAlreadyBrokenCI` | disk is freed before the cache is restored, rustflags are set before anything compiles, the cache survives a failing job, and the Rust part and the pytest shards, which build their dependencies under two profiles, keep a cache each |
| `TestDocOnlyPushesAreFree` | CI has no paths filter on a push or a pull request; the benchmark, which reports and never gates, skips doc-only pushes |
| `TestPythonVersions` | every Python the package declares runs on Linux, and the floor and the newest on every OS; the release comparison reports once and never gates; the coverage comes from the floor Linux leg's own shards, combined in a job that reports and never fails; the API reference is built and published once |
| `TestTheSuiteIsSplitIntoParts` | each OS and Python's work runs in parts: the Rust tests once per OS, at the floor Python, and pytest in shards, four on macOS, three on Windows and two on Linux; the matrices of the four jobs that hold the parts, expanded as GitHub expands them, give every OS and Python every shard; each step runs in its parts alone, and no `uv run` syncs; each shard runs its tests in processes and its `serial` ones alone after them; each shard's memory measurements reach the release's baseline |
| `TestOneBuildIsTestedByEveryShard` | on macOS and Windows a shard waits for its image's build, takes it from its own run, and has no step that builds, may be skipped or may fail quietly between the download and the tests; the build is made by the command the Linux shards use |
| `TestMutationTesting` | the mutation run over changed lines gates every push and pull request, with one report, in as many shards as its mutants need. A first job lists the mutants, with the scope, the diff and the pinned cargo-mutants the shards use, and chooses the files the pass takes. It takes a shard for every thirty, at most four-fifths of the slowest shard measured. One job runs the unmutated tree's tests for all the shards, which start only if it passed and take their time limit from it; the report runs and fails if it did not. Each shard stops at 300 minutes, and then runs the tests that caught its mutants on the unmutated tree. A mutant it did not reach runs in a second round, alone on a runner. Every run sits inside a memory scope whose cgroup the kernel holds to 12 GiB, so a runaway mutant is killed alone and cannot shut the runner down (a job proves it on every run). A mutant that the equivalents or the tolerated list names is left out of the count, the shards and the run alike, but where `continue` is given. Each mutant is tested under cargo-nextest with the extended tier, and the report expects an outcome for each. Push passes share one concurrency group that cancels nothing, so one runs at a time in at most fourteen runners, and the whole-crate pass takes at most fourteen (leaving six of twenty for CI on a normal push, since the whole-crate pass runs only monthly or by hand), and a waiting run replaced by a newer push loses nothing: each push's pass tests what the ledger says no pass has. One job writes the ledger, from the report's verdict on each file, and one, with no other permission, starts the next pass. A pull request's newer commit cancels its older. The whole-crate pass (every test monthly; the selection or the full set on dispatch) runs on its schedule only while public, and reports its survivors. Every run skips the doctests, stops a mutant at a multiple of the baseline (ten on the whole-crate pass, five on the changed lines), stops itself inside its job, and lists the mutants it was given. Its report fails on a run that tested fewer, or on a shard that sent nothing |
| `TestTheRustTestsLinkNoPython` | every workflow and the local test gate leave `rheon-py` out of `cargo test`, so no test binary links libpython |
| `TestTheLinuxPrepIsOneAction` | the step that frees the disk and swaps in `lld` is one composite action, called after the checkout and on Linux alone |
| `TestActionsArePinnedToCommits` | every external action is pinned to a commit, with the version it names in a comment |
| `TestTheToolsATestRunInstallsArePinned` | every tool a workflow installs to test with is held at one version: the cargo tools, the R packages, which come from their mirror as it stood on one day, and the packages `uv run --with` adds, but for Polars at its declared range; NumPy's version is the one `uv.lock` holds |
| `TestTheDeclaredRustVersionBuildsTheLock` | the workspace's `rust-version` covers every locked dependency's own |
| `TestTheDeclaredRustVersionCompiles` | a weekly Linux job, `msrv.yml`, checks the whole workspace on exactly the `rust-version` Cargo.toml declares, from the lock as committed |
| `TestEveryDeselectedMarkerRunsSomewhere` | each pytest marker the default run leaves out is asked for by some workflow |

### Downloaded data in CI

**No dataset is in the repository, and none is published anew.** The
public sets stay at their sources, and CI keeps a copy of each where only
this repository's workflows can read it. Downloads are cached under
`.cache/`, and a test that needs one skips offline: the public intraday
data (`tests/data.py::public_intraday`), the released wheels, the day of
quotes and trades, and the public benchmark sets. Three copies stand
between a CI run and a server that is down.

1. **The Actions cache**, keyed on the dataset list alone.
   `uv run python scripts/oracles.py datasets [--suite] --digest` hashes
   the sets named by ledger groups (plus `tests/public_benchmarks.py`'s
   `SUITE` when `--suite` is passed). The key does not hash `oracles.toml`,
   which every ledger `apply` rewrites, so a measured number moving leaves
   the key unchanged. Any loader that changes what it writes under
   `.cache/` must rename its file because neither CI nor a local checkout
   clears existing cache entries.
2. **The `oracle-datasets` artifact**, on a cache miss. The repository's
   caches sit at GitHub's 10 GB limit, most of it Rust's build caches, and
   GitHub then evicts the least recently used entry, which can be the
   datasets' entry. An artifact is kept for its retention period (90 days)
   whatever the cache does. `.github/actions/last-datasets` copies the
   newest unexpired one, from a run of this repository's `main`, into
   `.cache/`, file by file, leaving every file already there. It holds the
   ledger's sets, which the oracle job uploads every run. The action reads
   the artifact and publishes nothing.
3. **`oracles.py fetch`**, which downloads only what is still missing: a
   set already in `.cache/` is read there. Under CI (`CI` set) a download
   is tried five times, 5, 10, 20 and 40 seconds apart, so a server down
   for about a minute and a half is waited out. Elsewhere it is tried three times, 2
   and 4 seconds apart, so an offline run gives up within seconds
   (`tests/data.py::download_pauses`). Once a source has failed every
   round, a later set from it is named as missed without waiting again.

Where each runs:

| job | cache | on a miss | then | a set it cannot get |
|---|---|---|---|---|
| `oracles.yml`, `datasets`, a push or by hand | `oracle-data-<digest>`, the ledger's sets | the artifact | `fetch`, three rounds | fails the job by name, before any grid runs |
| `oracles.yml`, `datasets`, the weekly sweep | not read | — | `fetch` afresh first, so a set changed at its source is measured; a set an outage withholds is filled from the artifact, with a warning naming it, and fetched again | fails the job by name, before any grid runs (only when the artifact lacks it too) |
| `ci.yml`, `test`, every leg | `test-data-<OS>-<digest>`, the ledger's sets and `SUITE` (Binance's days and the day of quotes and trades, NIST's NumAcc sets) | the artifact | `fetch --suite`, one round | a warning naming it, and each test that reads it fails, naming it |

The cache is saved where it missed, and in `ci.yml` only once every set is
in hand, so an entry is never short of one. Binance's days and the quotes
are in no artifact (only the ledger's sets are published), so the CI cache
is their one copy: on a miss with Binance down, their tests fail. A test that reads a new public set adds it to
`SUITE` (or to its ledger group's `dataset`), or CI fetches it only when
the test runs and keeps no copy.

**Where the datasets were restored, a test skipped as offline fails.** A
test whose set cannot be downloaded skips, so a desk with no network still
runs the suite. In `ci.yml`'s `test` jobs and each oracle-grid shard, the
datasets are restored ahead of pytest, so an offline skip means the cache,
artifact, and `fetch` all failed. Among hundreds of tests a skip is easy
to miss, and the run would pass without its check. All of them set
`RHEON_DATASETS_RESTORED=1`. `tests/offline_skips.py` then converts any
skip starting with `offline: could not download ` into a failure naming
the dataset (or an error when raised inside a fixture). `CI` alone does
not enable that check. The canary, release dependency legs, and CPU-path
runs execute under `CI` without restoring datasets, so an upstream outage
skips cleanly there just as on a laptop. A released wheel or PyPI's list
of releases, of which no job keeps a copy, skips everywhere. An oracle
grid fails here only on a set its ledger group does not name, which the
`datasets` job never fetched. Naming the set in the group's `dataset`
mends it.

### The machines and the CPU paths

Two things a CI leg does not choose decide the last bits of a numeric test.

- **The math library.** On Windows, `exp`, `ln`, `exp2`, `powf` and
  `exp_m1` come from `ucrtbase.dll`, for Rust, CPython and NumPy alike. That
  DLL is part of the operating system and changes with the Windows build.
  glibc and Apple's library are fixed per runner image. A Rust bound
  measured at 0.9 of its limit on glibc and Apple's `exp` came out at 1.7 on
  Windows Server 2025.
- **The CPU.** A runner label is a pool of machines: `windows-latest` has
  handed out AMD EPYC 7763s without AVX-512 and Intel Xeons with it, each
  with its own L3. At startup, faer's x86-64 kernels (`private-gemm-x86`),
  OpenBLAS, and NumPy select code paths from the CPU's instruction sets.
  The product kernels choose cache blocking from the CPU's cache sizes as
  well. `private-gemm-x86` 0.1.20 gave wrong products at widths that
  depended on the L3, so only runners with that L3 failed.

So CI does three things about them.

| what | where | what it gives |
|---|---|---|
| two Windows builds | `ci.yml` runs every Windows leg on `windows-latest` (Server 2025) and `windows-2022` (Server 2022), at both Pythons | two `ucrtbase.dll`s for each bound to hold against |
| the machine, first | every job that can run on Windows, and every leg of `ci.yml`'s test job, starts with `.github/actions/machine-report` | the CPU model, its L2 and L3, whether it has AVX2, AVX-512F and FMA, the logical cores, the OS build and its math library (`ucrtbase.dll`'s file version, glibc's version), in the log and the job summary, so a failure names its machine |
| the CPU paths, forced | `cpu-paths.yml`, weekly and by hand, on `windows-latest` | each path in turn, instead of the ones the pool happens to hand out |

`cpu-paths.yml` has two jobs. Every leg first shows that the path it asked
for is the one in effect, and fails if not. Without that check, a green run
could be the runner's own path passing under another name.

**rheon-core under Intel SDE.** Intel's Software Development Emulator runs
a program as if on another chip: it answers the CPUID instruction as that
chip would and executes, or refuses, the instructions that chip has. Each
leg runs rheon-core's unit tests in every module whose tests run faer's
products and factorizations or compare against `crate::oracle`, the list in
the job's `SDE_TESTS`. `tests/test_cpu_paths.py` fails when a module that
does either is missing from it. The tests are a release build with the
debug build's assertions and overflow checks on, so the tests that expect an
assertion still pass. Natively the 910 tests took 6.1 seconds on 2026-10-24, on an Apple
M4 Pro at a load of 30 on its 14 cores. SDE runs code 10 to 100 times
slower, slowest where it emulates AVX-512 on a host without it.

| leg | what the tests see |
|---|---|
| Sandy Bridge (`-snb`) | AVX without AVX2 or FMA, so the product kernels fall back from `private-gemm-x86` to the `gemm` crate; a 6 MiB L3 |
| Haswell (`-hsw`) | AVX2 and FMA; a 6 MiB L3 |
| Ice Lake server (`-icx`) | AVX-512; a 38.5 MiB L3 |
| Sapphire Rapids (`-spr`) | AVX-512; a 105 MiB L3 |
| Haswell with a 2 MiB L3 | the Haswell CPUID with its L3 resized (`-cpuid_in`), the size at which `private-gemm-x86` 0.1.20 failed the order-1,500 solve test |
| Ice Lake server with a 2 MiB L3 | the same, with AVX-512 |

The proof is `scripts/cpu_probe.rs`, a one-file Rust program built in the
job. It prints what `is_x86_feature_detected!` says of SSE3, AVX, AVX2, FMA
and AVX-512F, and the cache sizes CPUID's leaf 4 reports, which is what
`private-gemm-x86` reads on Windows. `scripts/cpu_paths.py probe` runs it
on the host, then under SDE, and fails unless SDE's run reports the leg's
`expect`. SDE runs with `-update_cpuid_from_host 0`, so the cache sizes are
the definition file's, not the host's. The test run then counts its tests:
it lists them on the host, runs them under SDE, and fails unless every
listed test passed. A filter that matched nothing would otherwise pass.

SDE is free of charge for any use under the Intel Simplified Software
License, which allows it to be redistributed unmodified. The workflow takes
it through the `petarpetrovt/setup-sde` action, pinned to a commit, which
fetches Intel's kit from the action's own release. The job then checks the
tarball against the SHA-256 on Intel's download page, so what runs is
Intel's kit. The action's README says that using it means agreeing to SDE's
license, which the kit carries.

**The oracle tests with OpenBLAS's and NumPy's paths pinned.** The tests
marked `oracle` hold this library's numbers to another computation, and that
computation's last bits follow the CPU too: scipy, statsmodels,
scikit-learn, `numpy.linalg` (OpenBLAS) and the NumPy references in
`tests/reference*.py`. `tests/conftest.py` gives the mark to every test in a
module that imports one of those or calls `numpy.linalg`
(`tests/oracle_marks.py`), so the mark cannot fall behind the tests. It
leaves out a test that runs the command line, which compares the binary with
the bank rather than with an oracle. Each leg runs
`pytest -m "oracle and not soak and not oracle_grid"` with two variables set (the oracle grids run in `oracles.yml`):

| leg | `OPENBLAS_CORETYPE` | NumPy's loops |
|---|---|---|
| Prescott | SSE3 kernels | the baseline, X86_V2 (SSE4.2) |
| SandyBridge | AVX kernels | the baseline |
| Haswell, under SDE as an Intel Haswell | AVX2 and FMA kernels | up to X86_V3 (AVX2, FMA) |

`OPENBLAS_CORETYPE` picks the kernels in NumPy's copy of OpenBLAS and in
SciPy's. `NPY_DISABLE_CPU_FEATURES` takes NumPy's dispatch targets away.
NumPy 2.5 dispatches X86_V3, X86_V4, AVX512_ICL and AVX512_SPR above its
X86_V2 baseline. Because NumPy errors when disabling a baseline feature
and warns on unknown names, `scripts/cpu_paths.py` reads the wheel's
dispatch list and disables every target above the leg's level.
`scripts/cpu_paths.py check` then fails unless threadpoolctl reports
the named core in both copies of OpenBLAS and NumPy reports each disabled
target off, with that warning made an error.

One core reports another name. NumPy's and SciPy's OpenBLAS on Windows are
built with five cores of kernels: Prescott, Nehalem, Sandybridge, Haswell
and SkylakeX. In such a build OpenBLAS makes each core left out an alias of
one kept, Katmai of Prescott among them, and its name lookup tests Katmai
first, so forced Prescott kernels report "Katmai". A runner's own choice is
Haswell or SkylakeX, so the check still fails if the forced core did not
take effect.

The Haswell leg runs under Intel SDE posing as an Intel Haswell. OpenBLAS
0.3.34 (NumPy's copy) ends its parameter setup with a Zen 4 and 5 block.
On an AMD CPU with AVX-512, a 1 MiB L2, and an L3 multiple of 32 MiB,
that block increases the double-precision `k` step to 512 in any table,
including a forced one. The Haswell kernel copies its panel into a stack
buffer sized for `k = 128` under the Windows ABI. On such a host, a forced
Haswell table overruns the stack and dies with an access violation, as
`np.cov` of 2,000 rows did twice on an AMD EPYC 9V74. That defect in
OpenBLAS 0.3.34 is filed as OpenMathLib/OpenBLAS#6013 and #6021, unfixed
in a release as of 2026-10-25. The block attempts to read
`OPENBLAS_L2_SIZE` before overriding, but fails on Windows. There,
OpenBLAS's `readenv_atoi` returns 0 for every set variable because it
treats `GetEnvironmentVariable`'s nonzero length return as an error. Under
SDE the CPUID reports Intel on any host, so the Zen block never runs and
the forced table keeps its blocking everywhere. SDE traces child processes
including pytest workers. The leg's check verifies that NumPy sees AVX2
present and AVX-512 absent, proving the interpreter ran under SDE on an
AVX-512 host. Without a forced core OpenBLAS picks Cooperlake or SkylakeX
on those hosts, matching the block, so normal users and other suite runs
are unaffected.

The leg under SDE runs two pytest workers where the native legs run four.
Each process under SDE carries Pin's translated code for every library it
loads: NumPy, SciPy, Polars, numba's LLVM and the extension. Four of them
with the controller ran the 16 GB runner out of memory. NumPy refused
arrays of 392 MiB and up, Pin failed to allocate its own indirect-branch
table, and access violations came in a new place each week, never in the
extension.

No leg forces AVX-512 kernels. OpenBLAS runs a forced core type without
checking the CPU (`force_coretype` in its `driver/others/dynamic.c`), so
SkylakeX on one of the pool's AMD machines would stop at an illegal
instruction. Running these tests under SDE instead would make that leg
independent of the machine, but it has not been tried. Until then the pool's
Intel machines run those kernels in `ci.yml`, and the machine report says
when.

#### The math library's last bits

**No test takes a blanket tolerance for the platform: each kind of test
treats the math library's last bits its own way.** `exp`, `ln`, `exp2` and
`powf` differ in their last bits between Apple's library, glibc and each
Windows build's `ucrtbase.dll`. A pure-Rust copy, the `libm` crate, gives
the same bits everywhere, but measured 1.4 times as slow for `exp` and
`exp2` and 3.5 to 4.5 times for `powf`. On Windows, `powi` behaves the
same way when LLVM cannot see the exponent as a constant (including every
debug call). Because LLVM lacks `__powidf2` on Windows, it calls the C
library's `pow` instead of an exact multiplication chain. Write any square
or fourth power that must match bit-for-bit across platforms as an
explicit product.

**`rheon-core` calls the platform math library and falls back to `libm`
only in four narrow cases.** As decided on 2026-11-29, exact cross-platform
bit equality is rarely worth a slowdown unless the difference grows large
or triggers discrete forks. A last-bit difference is harmless when the
output varies continuously with it. It matters where:

| case | an example |
|---|---|
| a comparison at the rounding decides a discrete outcome | a convergence stop at an optimum, a choice between fits that tie, a split test |
| the difference accumulates with the rows | a phase that runs on with the stream |
| bytes are compared | rows held and compared by their bits |
| the function has no platform counterpart | a special function, such as `erf` or the gamma function |

`garch` is the first case (the user, 2026-11-22). Its start's optimizer,
on a short start whose likelihood is flat along a ridge, stops where its
last comparisons at the rounding left it. So another platform's last bits
gave another fit, up to 28% away, and its steps after the start carry a
difference through a nearly singular information matrix. It calls the
copy's `ln`, `exp` and `ln_1p`, its goldens and state fixtures are held to
the bit on every platform, and `no_platform_math_library_is_called` finds
a platform call in its code. Bit identity across platforms is not a case by itself. A module that calls
`libm` names its case in its module docs. Without one, it calls the
platform function unless a timing shows `libm` adds zero overhead there.
`crates/rheon-core/tests/libm_audit.rs` scans every production source file
in `rheon-core` and `rheon-polars`, checks each file's `libm::` function
list against its audit table, and checks that every kept module states its
case in its module docs.

**A test's own expected value has to come from the same call.** The compiler
may compute an `exp2` or `powf` of constants while it builds the test, with a
library of its own, and that can be an ulp from the function the model calls
as it runs. Take an expected decay from `Decay::factor_at_run_time`, or pass
the arguments through `std::hint::black_box`.

So a test is one of three kinds:

| kind | what it compares | how it is held |
|---|---|---|
| a build against itself | one chunk against many, one thread against eight, a state saved and continued | exactly: both sides call the same library on the same machine |
| a value pinned to its bits | a digest or a frozen number from a fixed stream | a stream that calls none of those functions, such as a decay given as a literal `lam` on a clock that steps by 1, so the pin holds on every platform |
| this library against an oracle | another library, or a definition computed another way | a bound derived from both computations' rounding: a few ulps for each call to one of those functions, times the formula's amplification, measured on all three platforms and written beside the test |

**Compare a state field that passed through one of those functions within
a stated tolerance across platforms, and every other field exactly.** A state saved on one OS and continued on another runs the
other OS's library on that field. So the state-fixture and continuation
tests compare that field, and only that field, within the smallest
tolerance that passes, given in ulps beside the test. A tolerance above a
few ulps is a design question, not a test setting. Every other field stays
exact on every platform.

**A Rust oracle comparison is held to a derived bound, from the helpers in
`crates/rheon-core/src/oracle.rs`.** A fixed tolerance such as `1e-9` is
too tight for an ill-conditioned case, or far too loose for a
well-conditioned one, where a kernel a hundred times past its rounding
still passes. The helpers are the standard results from Higham's
*Accuracy and Stability of Numerical Algorithms*:

| helper | the bound |
|---|---|
| `U`, `LIBM` | the unit roundoff `2⁻⁵³`, and the six units of it a call to the platform's `ln`, `exp`, `exp2`, `expm1` or `powf` may be off: three ulps. Apple's and glibc's are within one; `ucrtbase.dll`'s `expm1` was measured off by up to 3 ulps (in 17.7% of calls, both Windows builds) and sets the bound |
| `gamma(m)` | `γ_m = m·u / (1 − m·u)`, what `m` roundings in a row can move a result by, relative |
| `dot_error`, `running_dot` | the most a dot product's rounding can move it: a priori from the terms, or read off the run from its partial sums, which is smaller where the terms cancel |
| `condition` | the 2-norm condition number of a symmetric positive definite matrix, each eigenvalue moved by its own error bound the way that makes it larger |
| `forward_bound(κ, η)` | a backward-stable solve's normwise forward error, `2κη / (1 − κη)` |

**Each helper rounds its bound up, so it holds as computed.** The rounding is by
`up(m) = 1 + γ_{m+4}` for a bound evaluated in `m` roundings, so it is no
smaller than the exact bound. On a CPU without FMA, a 3 × 3 Hilbert solve
reached its exact-arithmetic error bound while the floating-point bound
evaluated 14 units of `u` below it.

Each test states which helpers it uses and how it counts its terms, with
the headroom it measured in a comment. About 32 comparisons sit at 0.01 to
0.31 of their bounds, or agree to the bit, so a kernel 100 times past its
rounding fails them. Eleven that a long accumulation dominates sit at 1e-4
to 1e-2 of their bounds: the worst case per step grows with the row count,
while the realized error grows with its square root. Even so, each is 10³
to 10⁶ times tighter than the fixed tolerance it replaced. A Python oracle
comparison whose two sides pass through those functions carries a bound of
the same kind, derived in a comment beside it.

## Numbers that only tighten

**Two files hold measured numbers that a change may lower but never
increase without a stated reason.** `oracles.toml` holds each oracle
grid's error against its oracle, and `budgets.toml` holds each hot path's
instruction count and output memory. Each number is compared with the file,
never with the previous run, so a run of small drifts adds up against one
number instead of each passing against the last. A third check holds
every output to the last release's bits, and moves only with a declaration
([Outputs against the last release, bit for
bit](#outputs-against-the-last-release-bit-for-bit)).

### The oracle ledger

**Each oracle grid's actual error is committed, and it only tightens.** A
grid's assertion is the measurement with headroom, often half as much
again. A change that moves a model's error against its oracle from 0.19 to
0.27 passes a bound of 0.3, and the next change's move from 0.27 to 0.29
passes it too. Each step looks harmless against the bound, and together
they drift far. So `oracles.toml`, the ledger, holds each case's error as
measured. Every run is held to those fixed numbers, never to the run
before, as `budgets.toml` holds the speed. The aim is that no model drifts
from its oracle or dataset, for any parameter a grid tests, without adding
long tests to the test gate.

| file | holds |
|---|---|
| `oracles.toml` | each case's worst value and 95th-percentile value, each group's oracle libraries at the versions measured, its tests and its dataset, and the `[[raised]]` entries |
| `oracle_hashes.toml` | a hash of this library's outputs on each group's inputs, with the platform it was written on |
| `tests/ledger.py` | `ledger.guard` and `ledger.record`, the two calls a grid makes, and the hash |
| `scripts/oracles.py` | `check`, `apply`, `raises` and `rerun` |
| `tests/test_oracle_ledger.py` | the hash guard, and the rules: the ledger well formed, every grid of a registered module recording, every module with a grid registered or listed as waiting |

**A grid registers in two calls,** `ledger.guard` at module level and
`ledger.record` in the test. [Register an oracle
grid](contributing/register-an-oracle-grid.md) shows both, and how a
group's id is formed. Every module with a grid
registers, but three (2026-12-07): the seeds that moved there from the
extended tier hold bounds fixed in their tests. A module that cannot yet is listed in `tests/ledger.py`'s
`PENDING` with the reason it waits, and the rules test fails when a module
with a grid is in neither. The rules test finds a grid by its mark on the
test, its class or a parameter, directly or through a module-level name
such as `marks=_GRID`.

**A test that records carries the `oracle_grid` mark.** `rerun` and CI run
nothing else, and a case of the ledger that CI's complete run did not
measure fails its check. So a single deterministic case whose bound has
room to drift in joins the grids' tier to be held. NIST's certified
regressions sit in that tier because their theoretical bounds lie up to
600 times above each solve's error. TCPD's annotated series sit there for
the same reason, with F1 bounds 0.05 below measured values. The test gate
holds their outputs by hash instead. Any single-seed second opinion in the
essentials with loose bounds and no covering grid keeps its cheap check
while gaining a recorded 50-seed twin in
`tests/test_second_opinion_grids.py`. Of the five single-seed bounds, two
were narrower than the seeds' spread, and their twins hold the measured
spread. A third twin holds `marginal`'s windowed lag correlations to their
definition, to rounding.

**A case is judged by its gap from its ideal.** The gap is `|value -
ideal|`: the ideal is 0 for an error and 1 for a score such as an ARI, a
share or an F1. The ledger keeps the value of the seed with the largest gap
and of the seed at the nearest-rank 95th percentile, both in the test's own
units. `check` fails on five things: a case past the ledger, one to
tighten, an oracle library at another version, a case not measured, and a
case measured over fewer values than the ledger's `n`. [Update the oracle
ledger](contributing/update-the-oracle-ledger.md#act-on-each-verdict) gives
each with its remedy.

A case fails as past the ledger when the test's `ideal` disagrees with the
ledger or when its `floor=` is wider than the ledger's. Only the ledger's
floor governs, so widening it counts as an increase. `apply` skips any
such case or any case with fewer values, writing a test's floor only when
adding a new case.

A case new to the ledger is reported and fails nothing. The grids are
deterministic, so one platform reads the same numbers on every run. A count
is held exactly: one row more of delay on the worst seed is a regression.
Two percent of a count under 50 is less than one, whereas two percent of a
333-row delay is six. Grids therefore record counts with `exact=True`,
giving the case a `tolerance` of 0. A case whose oracle agrees to
round-off carries a `floor`, the threshold below which differences count
as round-off. Gaps below the floor are judged at the floor itself. Each
floor is about four times the largest error measured on macOS arm64 and on
two CI Linux x86-64 runs. Two Linux runs are needed because GitHub runners
vary in CPU and faer selects its SIMD kernel at run time. On 2026-10-26
and 2026-10-27, the same code read several round-off cases up to 7 times
apart across two Linux runs. `check` and `apply` refuse any floor more
than eight times the largest gap measured on the ledger's platform, unless
the test declares a derived rounding bound (`ledger.record(...,
floor_derived="...")`). A loose decimal floor far above actual error lets
error grow a thousandfold unseen. The largest gap takes the maximum of the
current run and the worst previously recorded value in the ledger. A
runner reading a lower round-off value therefore never rejects a floor
justified by another runner's measurement. Legacy cases exceeding that cap
sit in `oracles.py`'s `LOOSE_FLOORS_PENDING`, which only shrinks.

**The numbers are CI's, measured on Linux x86-64.** `[meta] platform`
names the platform, and `check` judges every push there, so the whole 2%
is room for drift on the platform that judges. The two platforms part
by more than that. On one commit, measured 2026-10-26 on an M4 Pro and on
GitHub's x86-64 runners, every statistical case but one of 1,495 agreed
within 1.8%. That one, a quantile regression's distance from
statsmodels' `QuantReg` in its standard errors, agreed within 2.9%. The round-off
cases parted by up to 3.7 times: the regularized prior's fits, the NIST
Grams and Wampler's polynomials. So every number is CI's, and every floor
covers both platforms. A run on another platform (such as `rerun` on a
Mac) is checked against `tolerance_elsewhere` (5%) past the ledger. It
writes no numbers because the ledger stores only CI's Linux results. Any
local gain is reported instead of applied, and a new case gets an empty
table that `apply` fills from CI's next `measured.json`. A version of the
file that moves `platform` may move each number by up to the tolerance
under a `[[rebased]]` entry, which gives the reason and a CHANGELOG line.
A larger move, or a wider floor, still needs its own `[[raised]]` entry.

**An increase needs its reason and a CHANGELOG line.** `scripts/oracles.py
raises` walks every committed version of `oracles.toml` along `main`'s
first parents (making each merge commit one atomic version) and fails on
any number moving away from its ideal without a `[[raised]]` entry. A
wider `tolerance` or `floor` counts as an increase, because an omitted
`floor` defaults to 0 and an omitted `tolerance` defaults to the file's.
Moving a case's `ideal` or shrinking `n` counts as an increase too, since
moving the ideal toward the measurement would mask a regression. The entry
names the key, the old and new value, the date, the reason, and a
`changelog` text the CHANGELOG contains. A worse error against an oracle
is a *Changed* or *Fixed* matter, so any section serves. If a previously
recorded case or group is dropped or renamed, `raises` fails until a
`[[retired]]` entry names its key with the date and reason. `apply` never
writes a higher number.

**CI runs the grids and the check.** Each of `oracles.yml`'s twelve shards
records its cases and marks itself finished only when every test passed.
The last job, `the oracle ledger`, needs no project environment: the script
uses the standard library alone. It merges the shards and runs `raises`,
then `check` with `--expect-shards 12`. A missing case fails only when every
shard finished, since a failed shard already fails the run. It uploads
`measured.json` for `apply`. Every push to `main` runs every case, so a bump
of an oracle library in `uv.lock` is measured on the push that carries it.
The weekly run measures everything when nothing was pushed. It downloads
each dataset afresh rather than reading the cache, so a set that changed at
its source is measured too.

**A release has the grids run on its own sha and signs off their drift.**
`release.yml` runs `oracles.yml`, or takes a run of it that passed on the
commit, and publishing waits on it. Each number made worse had its own
`[[raised]]` entry, but nothing holds their total. So the release's
`sign-off` job also runs `oracles.py release-check VERSION`. A number worse than in the last release's `oracles.toml` by more
than `[meta] drift_signoff` (10%) fails it. Only a `[[signoff]]` entry
naming its key and the version, with the reason, lets it pass. A
committed version of the file that does not parse is skipped by `raises`
only when `UNPARSABLE_VERSIONS` names it with its reason.

**One job fetches every dataset before the grids run.** `oracles.py fetch`
downloads every set the ledger's groups name in their `dataset` (Rdatasets,
NIST StRD, LIBSVM, Fränti's clustering sets, TCPD), retrying each, and
fails naming any it cannot get. The shards read its files and download
nothing, so one shard's failed download cannot leave its grid skipped as
offline and its cases unmeasured. The shards also print each skip's reason (`-rfEsxX`).
How that job survives an outage at a source is
[Downloaded data in CI](#downloaded-data-in-ci).

**The test gate keeps a cheap guard instead of the grids.** For each group,
`tests/test_oracle_ledger.py` calls the group's callable and hashes this
library's outputs, with the source of the tests that record the group. Each
test brings with it every module-level helper and constant it reaches by
name, its docstrings dropped. The hash is compared with
`oracle_hashes.toml`, and the group's installed oracle versions with the
ledger's. While both hold, the comparison still holds: the oracle's answer
is fixed by its pinned version, the inputs by the hash, the test by its
source. When either moves, the test fails naming the groups and the
`scripts/oracles.py rerun` command that reruns them, which [Update the
oracle ledger](contributing/update-the-oracle-ledger.md) walks through. A
hash changes only after a passing run of its oracles. Sixty-seven groups in nineteen modules hold 777 cases (counted
2026-11-08). Rerunning 38 of them (including the convergence grids) took
10.6 minutes on 2026-10-26 across eight processes at load 5 to 35 on 14
cores. The original 21 groups took two minutes. A group whose callable is
cheap hashes every seed of its grid. One that is not hashes the first
seeds' or streams' every output field, which any change to the model's
arithmetic moves as it moves the rest. The convergence groups, one a
registration, run the first seed of each scenario its grids run, at 2,000
rows.

**The guard runs in seconds.** On 2026-10-26 at load 6 on 14 cores, all 54
group callables finished in 5.8 s serially (slowest 0.69 s), and the full
guard suite took 8.6 s including imports. The original 21 groups took
4.7 s and 6.0 s. The five second-opinion twins added 0.37 s of callables
and 0.9 s of imports. The test gate spreads them over its workers.

**The hash survives the last bits and catches a real change.** Each float
is rounded to 24 significant bits, a float32's mantissa, about 6e-8
relative. Values below 2^-40 of their array's maximum are zeroed ahead of
rounding because round-off near zero has no stable sign or exponent.
Swapping the platform math library for pure-Rust `libm` moved 102 of the
release comparison's 1,299 output fields by at most 1.7e-11 relative
(measured 2026-10-24, see [The math library's last
bits](#the-math-librarys-last-bits)). The probability of crossing a 24-bit
boundary is roughly 3e-4 at that worst case and 2e-8 at a typical 1e-15
shift. Across a hundred thousand values in a group, that triggers roughly
one hash mismatch in five hundred. Rounding in binary places boundaries at
odd multiples of 2^-25 relative, never at exact decimals like 1.0, 0.5, or
powers of ten. A statistical case's gap moves by its 2% only when the
outputs move by far more than the quantum. A group whose oracle agrees to
round-off cannot be hashed at a precision another platform shares, since
its errors are the last bits. It keeps every bit (`bits=52`), so a change
the ledger would see moves its hash. Increasing `hmm`'s ridge by 1e-6 on
2026-10-26 moved only the `bits=52` `hmm` group, because the 24-bit group's
states and means moved by less than its quantum. A ridge 1e-3 larger moved
both `hmm` groups and none of the other nineteen of the 21 groups then.

**The guard enforces where its hashes were written, off CI.** That is the
system and the processor, such as `darwin-arm64`. Python's version is not
part of it: on each of CI's systems, Python 3.12, 3.13 and 3.14 gave every
group the same hash. CI runs the grids themselves on every push, so there,
and on any other platform, a moved hash is a warning in the job summary.

**One set of hashes serves every platform for the 24-bit groups, and none
for the whole ones.** On the first push with the guard (2026-10-26), 41 of
the 42 groups hashed at 24 bits matched across Linux x86-64, Windows
Server 2022 and 2025, and GitHub's arm64 Macs across every Python version.
The sole mismatch was `online_diagnostics.cusum_size` on Windows Server
2022, where one value landed on a rounding boundary. The 17 full-precision
(`bits=52`) groups shifted across processors: 12 on Linux, 8 on Windows
Server 2025, 15 on Windows Server 2022, and 3 on GitHub's arm64 Macs
compared with the M4 Pro. Those 3 are the groups that solve a Gram through
`rheon.gram`. A per-platform set could not keep the guard's promise, that
a hash moves only after a passing run of its oracles on that platform,
since only Linux runs the grids, and only on CI. A coarser rounding would
hide what a whole hash is for, a change in the last bits a round-off
case's ledger sees. So a whole hash is compared only where the guard
enforces, and elsewhere only the 24-bit hashes are reported.

**`scripts/quick.sh` runs the guard for what a branch changed.** A model's
source moves the groups whose id names the module, or one of its aliases,
as a word: `kmeans.rs` the `kmeans_*` groups. A source module that names
none, such as `solve.rs`, moves every group. A test file moves its own
groups.

### Budgets that only tighten

**Every push to `main` and every pull request is held to a fixed number per
hot path and per output field, kept in `budgets.toml` at the repository's root.** Each
measurement is compared with its budget, never with the previous run, so a
run of small slowdowns adds up against one number instead of each passing
against the last. There are three kinds:

| kind | what is measured | where it runs | tolerance |
|---|---|---|---|
| `instructions` | the instructions one block of 1,000 rows executes, after 2,000 rows of warm-up, counted by Callgrind. The cases are the lists in `crates/rheon-bench/src/lib.rs`: a step of each of the 35 models at a standard width, and beside them the costlier options (`ewridge` at 200 features, `ewridge` at 50 features with 10 targets folded into a 64-row block's merge, the refit of the first rows of `huber`, `sgd`'s Huber loss and `quantile`, `huber`'s feature sets and `ridge_scale="sum"`, `sgd`'s Huber loss, `bocpd`'s full run, `ew_cov`'s lags, `rcov`'s covariance at each row at 4 and at 20 features, `marginal`'s Huber bins, and `corrchange`'s monitor and window); the clock's step on a float and on a nanosecond clock; `Bank::fit_predict` around `seqtest` and around `ewridge`, as one stream and as 1,000 groups of one row each, and around a window target that holds 1,000 rows back; five window cases through `WindowsRun::feed` (a mean, a sum and two quantiles, one within a window and one running, and a sum over 10,000 groups); and `Bank::fit_predict` of 8,192 rows of `ew_cov`'s 230 statistics on a pool of one thread | `.github/workflows/budgets.yml`, on Linux | 2% |
| `memory` | the bytes per row of every output field of every model with every output it has switched on, over 20,000 rows, from `estimated_size()` | `tests/test_budgets_memory.py`, on every CI leg | 2% |
| `rss` | the peak resident memory a standard run adds over its process's baseline, per platform, in MiB, for six runs: `ewridge` with ten targets over 200,000 rows; `ew_cov`'s 230 moments a row over 200,000; an eager `predict` of 1,000 features over 20,000 rows; a windowed `ewridge` (`window_size` 20,000) over 200,000; `bocpd` holding up to 200 runs over 50,000; and five million rows streamed from one parquet file to another. The streamed run has Polars reading one row group ahead on four threads, and the allocator giving freed pages back at once (`_RJEM_MALLOC_CONF=dirty_decay_ms:0,muzzy_decay_ms:0`, `MIMALLOC_PURGE_DELAY=0`), so its peak is the live memory. A control reads the same rows whole before the plan, and must exceed the streamed run's budget | the same file, in the extended tier: held on CI at each OS's floor Python, on Windows on `windows-latest` alone, and reported everywhere else. The interpreter alone moved macOS's peak 18-20% between 3.12 and 3.14, and the machine moved the streaming run's 23%. Windows Server 2022 and Server 2025 read the six runs up to 8% apart on one build, so the two images would each tighten the budget below the other | 30% over: two runs of one build on one CI runner read 14-18% apart; tightened at 7.5% under |

**An instruction count can gate where a timing cannot.** Two release builds
of one source measured up to 19% apart in wall time, from where the linker
placed the code alone, and a shared runner adds its load on top. Two runs
of one binary under Callgrind count the same instructions, so the workflow
runs every case twice and fails if the two differ by more than a quarter of
the tolerance. What the 2% absorbs is the inlining an unrelated change
moves. They count the same only under a stopped wall clock, which the
counting step alone runs under (libfaketime, preloaded). Polars' hash maps draw their seed once a
process from the time since the epoch and a few addresses. The seed decides where each key lands, and so the order in which
a table grows and frees and how far the allocator searches for a block. At the machine's clock, two runs counted a bank case up to 2% apart, and
disabling address randomization did not help. With the clock stopped, they
agree within 0.001%. The library keeps randomized seeds so chosen keys
cannot trigger hash collisions and slow a bank down. Only the Callgrind
counting process runs under the stopped clock. The stopped clock is a seed
like any other, so the counts it gives differ from the machine clock's
once, and the budgets were re-applied from its first run. A count does not
see a cache miss, so `scripts/benchmark.py` still measures throughput.
Each count depends on the compiler, runner image, and counting harness, so
`budgets.toml` records all three under `[meta]`. Changing one re-measures
every case.

**The rules, as `scripts/budgets.py` applies them:**

- A measurement over its budget by more than the tolerance fails. Find what
  made it slower or larger. If the trade-off is worth taking, record the
  higher budget in the same commit with a `[[raised]]` entry. Include the
  key, old and new numbers, date, reason, and a quoted CHANGELOG
  *Performance* entry. `scripts/budgets.py raises` holds every increase in
  the file's git history to such an entry, and a wider tolerance counts as
  an increase.
- A measurement under its budget by more than the tolerance fails and
  names the tightened value, keeping the gain in the commit that produced
  it. `scripts/budgets.py apply measured.json` writes the tightened
  budgets from a run's measurements. A resident-memory budget tightens at
  a quarter of its tolerance (7.5% under). Tightening only past the full
  30% could leave a budget 43% above its setting run and let a subsequent
  run pass at 86% above. Tightening at 7.5% caps that headroom at 41%.
- `scripts/budgets.py raises` checks every number against its last value
  in git history. Deleting a budget in one commit and restoring it higher
  in a subsequent commit still fails as an unrecorded increase.
- A case with no budget is reported with its measurement and fails nothing,
  which is how a new case gets its first budget. A measuring run, a dispatch
  of the workflow with `measure` or `RHEON_BUDGETS=measure` for the
  tests, reports everything and fails nothing.
- The last release's own measurements are the baseline every run's drift
  is read from. Each release merges its instruction counts and per-OS
  memory into `budgets-baseline.json` and attaches it as a GitHub release
  asset, avoiding post-release commits. Every run then reads the newest
  release's copy, by a URL that names no version
  (`https://github.com/rheon-dev/rheon/releases/latest/download/budgets-baseline.json`),
  and reports each case's drift since. A release fails on a case that
  moved more than 10% either way unless `budgets.toml` holds a
  `[[signoff]]` for it at that version. A push only warns of it, and only
  a sign-off for a release after the baseline's silences the warning. CI
  fails when it cannot fetch the baseline so a missing asset cannot
  silently disable drift checks. Outside CI, `scripts/budgets.py check`
  reports that no baseline was loaded and enforces the static budgets as
  usual. `--baseline` names a local copy: the asset, or the directory
  `gh release download --pattern budgets-baseline.json` left it in.

**Valgrind does not run on macOS on Apple silicon, so the counts come from
CI.** `cargo test -p rheon-bench` runs every case natively on any platform
and checks that each reaches the path it is named for. On Linux, `cargo
install gungraun-runner --version 0.20.0` (the version `Cargo.lock` holds)
and then `cargo bench -p rheon-bench --bench instructions` prints the
counts. Elsewhere, a Linux container with Valgrind installed runs the same
two commands. The workflow keeps each run's counts as an artifact.

**The counts are of the baseline x86-64 build, not of the `rheon`
wheel that runs on an x86-64 CPU with AVX2.** Valgrind counts the
`rheon-bench` cases built with no `target-feature` flag, which is the build
`rheon-compat` and every build from source are. The x86-64 wheels of
`rheon` are built for AVX2 and FMA, and execute fewer instructions (a
median 4.3% fewer, [What the x86-64 wheels
need](VERSIONS.md#what-the-x86-64-wheels-need)). No budget holds that build's
counts, so a change that costs instructions only there is not caught by them.
`.github/workflows/vm-checks.yml` builds the `v3` layout for a VM to time.

### Outputs against the last release, bit for bit

**Every push and pull request compares every output field with the newest
release's, bit for bit, and fails on a field that moved without a
declaration.** Most tests compare within a tolerance, so a change that
moves the last bits of a number passes them. CI's `bits` jobs, on Linux,
macOS and Windows, take a build of the checkout, install the newest release from
PyPI into a second environment, and run `scripts/compare_release.py`,
which runs the workload of `scripts/release_probe.py` under both builds.
Both run on one machine, so both call the same `exp` and `ln`, and a
difference is the code's, not the math library's.

**The workload reaches every model and every output, and each path that
can move numbers without a tolerance-held test seeing it.** Every spec runs
on a stream of 400 rows with groups, sessions, gaps past the cap, nulls and
zero weights. It runs three more times: with each group's first row at
weight 0, with that row null in every feature and target, and saved at row
137, loaded and continued. Beside the specs that switch every output on,
the workload holds `bocpd` with pruning and a length cap over a break, and
a temporal clock whose groups began a decade before their other rows. It
also holds a reset after a step back in every kind that reads a clock, and
sessions crossed by a numeric and a temporal clock. Each path is counted in the run, and a count of 0
fails the comparison, since a path no longer reached is no longer compared:

| path | what is counted |
|---|---|
| `bocpd` drops runs below `prune_below` | the run lengths missing below the longest in the final state, which holds every length without a prune |
| `bocpd` folds the runs at `max_run` | the rows whose `run_mode` is `max_run - 1`, a run only the fold makes |
| a compensated mean's low part, in `kmeans` and in `micro` | the non-zero `_lo` values of the final states |
| a numeric clock, and a temporal one, crosses a session | the summary's `session_changes` |
| a temporal clock at a decade's age | the groups whose state's clock has run ten years |
| a reset after a step back | the summary's `resets` |
| zero-weight first rows, and null first rows | the specs whose `weight_sum` is exactly 0 on each group's next row and ends finite and positive |
| a state saved mid-stream, loaded and continued | the loaded banks that report the rows fed before the save |
| `garch` predicts a variance | the `garch` rows whose variance forecast is finite |
| `dcc` predicts a correlation | the `dcc` rows whose correlation forecast is finite |

`tests/test_release_compare.py` runs each counter on a stream that does
not take its path, where it counts 0. The comparison covers each model's
`fit_predict` output fields and `closed_groups()`, and does not run the
helper modules (`rheon.gram`, `rheon.corr`, `rp.eval`, `rp.ops`,
`rp.stream`, `rp.sim`), non-`fit_predict` bank methods, `threads=`, or
`rheon-cli` and `rheon-bank`; moves in helpers are declared under
`Helpers move:` in the CHANGELOG.

**A move is declared in the CHANGELOG entry that makes it.** End the entry
with `Moves:` followed by backticked `model.field` patterns using builder
names and `*` or `?` wildcards, such as `ewridge.pred_*` or `*.weight_sum`
(see the CHANGELOG header for an example). The rest of the entry is its
reason, and an entry with none fails, as does a pattern that is not
`model.field` or names no model the workload runs. The comparison reads
the entries above the section of the release it compares against:
`[Unreleased]`, and while a release is cut, the new version's section. A
field that moved, vanished from output, or belongs to a refused spec fails
unless declared. Every declared move passes and appears in the job summary
beside its CHANGELOG entry. A field or a spec only the new build has is an
addition: listed, and passed.

## Where it is thin, and what is left

**Case-insensitive file names on Windows have no test, and the newest
code sits outside the mutation scope.** Two measures find where the tests are thin. Coverage counts the
code the tests reach, and mutation testing finds code no test would notice
breaking.

### What is left

Each thin spot, why it is thin, and where it stands:

| what | why it is thin | where it stands |
|---|---|---|
| case-insensitive file names on Windows | no test covers it; file locking on a state's rewrite and long paths (`\\?\`) are tested | open since 2026-09-25 |
| a network share path, `\\server\share\...` | out of a CI runner's reach | untested; drive letters, the `\\?\` extended-length form and paths with spaces pass on both Windows legs |
| `windows.rs`, `windows_frame.rs`, `formula.rs`, `resolvers.rs` and `targets.rs`, the newest code in `crates/rheon-polars/src/` | outside the mutation scope, which is `rheon-core` and `span.rs`, as the rest of `rheon-polars` is; the first four postdate the coverage run of 2026-09-27 | held by the oracles and resume tests of [The window operators and formula targets](#the-window-operators-and-formula-targets), each test's docstring stating the case it holds |
| the weekly mutation pass over all of `rheon-core` | a pass at too short a time limit counts most survivors as timeouts, so its count is a floor | the limit is ten times the baseline's test run; [Mutation survivors](#mutation-survivors) has the passes counted since |

Two runs are worth doing outside the test gate:

| run | when | what to watch for |
|---|---|---|
| **`./scripts/mutants.sh --in-diff <(git diff main...)`** | on a fix to a survivor, over that fix's diff alone, holding `.claude/coord/mutants.lock`; the pass over all of `rheon-core` is `mutants.yml`'s monthly run or a dispatch ([Mutation survivors](#mutation-survivors)) | a cluster of survivors in one function, which almost always means its only oracle lives in the Python suite. |
| **`./scripts/coverage.sh`** | periodically | reported and never gating |

### Measured coverage

Measured with `./scripts/coverage.sh` on 2026-09-27: **96% of the Python
package** (2,139 statements, 83 missed), and **93.9% region / 92.6% line**
of the Rust workspace. It
is reported, never gating, and Rust's figure is not in CI. It sees
`cargo test` alone, so it would read `rheon-py` at 0%, and it would add an
instrumented build to every run. The mutation jobs, on every push to `main`,
every pull request and monthly, are the sharper measure of the same thing.

**The Rust figure understates reality.** `cargo llvm-cov` only sees what
`cargo test` runs. `rheon-py` (0%) and much of `rheon-polars` are exercised
by the pytest suite through the compiled extension, which is invisible to the
Rust instrumentation. The thin spot it does reveal is
`rheon-cli/src/main.rs`, argument plumbing covered instead by the command line's
integration tests through `run_config`. `rheon-core/src/robust.rs` is at 98%.

### Mutation survivors

**The lines each change touches have been held to no unlisted survivor since
2026-09-24.** `mutants.yml` runs `cargo mutants` over the changed lines of
`rheon-core` and `rheon-polars/src/span.rs`, on every push to `main` and
every pull request. It fails on a survivor that
`scripts/mutants_equivalent/` does not list. Those files hold 2618
entries (2027-01-01), each an equivalent mutant -- a few
name two that share a line -- with the reason no input can tell it from
the original. The pass over all of `rheon-core`, 11,138 mutants on
2026-10-03, reports its survivors without failing on them: every test
monthly, the selection on a dispatch ([Mutation runs test a
selection](#mutation-runs-test-a-selection)).

The rest of `rheon-polars/src/` sits in the changed-lines scope as well,
with survivors reported separately without failing the job. Much of that
crate is exercised only by pytest, which `cargo-mutants` cannot run. A
timeout there still fails the report as everywhere else (decided
2026-12-05). A timeout proves a Rust test reached the mutated line and
hung or slowed tenfold, so the pytest-only rationale does not apply.

**A survivor a test could tell apart only by a difference no caller can act
on is tolerated, and listed apart** (2026-10-05).
`scripts/mutants_tolerated/`, a file a module, names 1005, in 959 entries, each
with its kind and the measured size of the difference, or the loop it makes endless. The report shows them by kind and
fails on none of them, in either job. The kinds:

| kind | what it is |
|---|---|
| rounding | a difference in the last bit |
| below the computation's own error | most are `boundary`'s solver stopping a solve that has converged, under 1e-7 where its grid error is 3e-5 |
| an exact tie | one no input can be built to reach |
| a release-only guard | a guard only a release build reaches, past a `debug_assert!` |
| past the input bound | a weight past the bound on what an input may be |
| too slow to test | a path one call of which costs 30 s in a debug build |
| an endless loop | a timeout, not a survivor: an iteration that changes nothing repeats for ever, so the test hangs at the time limit, and only a bound on the iterations in the code itself would make it fail |

An entry matches as an equivalent does. It may name the `columns` it covers
or take in the line before, so it cannot cover a twin that a test catches,
on the same line or in the same function.

**A tie or a difference below the computation's own error is tolerated,
never equivalent.** An equivalent mutant computes what the original does
on every input. A tie mutant does not: at `|r| = h` exactly, `<` and `<=`
send the row to different arms. Both arms agree in exact arithmetic
because the function is continuous at its breakpoint, making the arm
choice a convention instead of a mathematical property. Any test
separating them would lock the code to one side of an open specification
boundary. An equally valid implementation taking the other side would
fail that test. Moreover, the tie input requires exact equality of two
continuous statistics (a residual against a scaled width), which real
streams never hit. A below-error mutant is the same argument in size
rather than position. The original is only correct to within its own
rounding or stopping bound, so any test must allow that bound, and a
mutant that lands inside it passes every test the original passes. A test
tight enough to fail the mutant would fail a correct implementation that
rounded differently, such as the same code on another CPU's kernels. Each
entry records its `kind` and reason (plus measured difference against the
bound for `below-error`) so claims stay verifiable. The report lists
tolerated mutants by kind rather than hiding them.

**Equivalent mutants are left alone deliberately: no test can kill them.**
Flipping `Ftrl::weight_of`'s `zz < 0.0` sign test to `<=` matters only at
`zz == 0`. Because the preceding `|zz| <= l1` guard has already returned
there, `scripts/mutants_equivalent/` records it as equivalent.
`SlotMetrics::update_with`'s `denom > 0` against `>=` is another: a predicted
row's `w > 0` keeps `denom` positive.

**`lasso.rs`, `stats.rs` and `ewridge.rs`, the files that once held most
survivors, have every mutant caught or recorded with its reason.** The
tests that close them lean on third-party oracles where there is one. Every
`ewridge` solve is held to its closed form, solved by `faer` (already a
dependency, and not the model's own Cholesky). `tests/test_second_opinion.py`
checks 20 cases against scikit-learn's `Ridge` to 1e-8. `lasso`
without an intercept and no penalty is held to least squares through the
origin, again by `faer`. The rest hold a definition written out:

| quantity | held to |
|---|---|
| the row leverage, and each coefficient's support share | their definitions, per target and ridge |
| the window's Kish count and residual spread | the rows inside the window |
| the solve schedule | a count, row by row |
| a zero-weight copy of every row | no change, to the bit |
| a saved state | its bytes, since an in-memory `State` clones the kept factors and would hide their rebuild |
| `EwQuantile` | the exponentially weighted quantile's definition, row by row |
| `EwAutoCorr` | a regime switch, invariance under a shift and a scale, a zero co-moment before the first pair, and `same_shape`'s bounds |
| `SlotMetrics` | `weight_sum`'s definition and the strict 0.5 threshold |

### Python bindings mutation testing

**`crates/rheon-py` has no Rust unit tests, so its mutations are tested against the Python suite through `scripts/py_mutants.py`.** `cargo mutants` runs `cargo test` alone, which leaves the Python bindings untested. `scripts/py_mutants.py` lists mutants with `cargo mutants --list --json --diff -p rheon-py`, applies each diff to a scratch copy, rebuilds the extension under an incremental `pymut` profile, and runs the pytest files that enter the mutated code.

**A probe build records which tests reach each function into `target/py-mutants/tests.json`.** Before testing mutants, a baseline pass instruments each mutated function and innermost block, runs every non-soak, non-grid test file in its own session, and saves the reach map. Each mutant then runs its likeliest single tests first (prioritizing previous killers and files that name the function), followed by whole reaching files in timed groups, stopping after two confirmed failures on the mutant that pass on the unmutated build. Each build embeds a unique `RHEON_PYMUT_TAG` symbol that the pytest plugin verifies against `/proc/self/maps`, ensuring the loaded `_rheon.abi3.so` matches the mutant under test.

**Verdicts live in `scripts/py_mutants_verdicts/*.jsonl`, sharded and resumable.** Each completed mutant appends one JSON line keyed by `mutant` name and `src` (the 12-character SHA-256 prefix of the Rust source file). Using at least eight shards (`shard-I-of-N.jsonl`) keeps every file well below the repository's 260 KB source-file size cap and prevents merge conflicts across parallel runs. Later lines for a mutant override earlier ones, and any change to a `.rs` file invalidates prior verdicts whose `src` hash no longer matches so those mutants run again automatically.

**Equivalent and tolerated `rheon-py` entries come from `scripts/mutants_equivalent/` and `scripts/mutants_tolerated/`.** `scripts/py_mutants.py` matches recorded `missed` (and `loop`-kind `timeout`) verdicts against those lists by file, function, mutation, and source line (`scripts/mutants_equivalent/rheon-py-lib.toml` holds the provably Python-unreachable `kind_errno` arms and `run_err` guard/arm, and `scripts/mutants_tolerated/rheon-py-lib.toml` holds `save_checkpoint`'s platform-only `raw_os_error` guard). Matched mutants are reported as `equivalent` or `tolerated` rather than open `missed`, and `--again missed` skips them so only genuine survivors re-run.

**The runner requires Linux (`/proc`, POSIX process sessions, and `fcntl` locks).** Core commands:

| command | what it does |
|---|---|
| `.venv/bin/python scripts/py_mutants.py run --shard I/N` | run a resumable 1-based shard `I` of `N` (every `N`-th mutant) |
| `.venv/bin/python scripts/py_mutants.py run --pilot` | run the pilot subset (`gbdt.rs`, `gw_metrics.rs`, `class_metrics.rs`, and 40 drawn from `lib.rs`) |
| `.venv/bin/python scripts/py_mutants.py run --again missed,timeout` | re-run unsettled mutants and prior open `missed` or `timeout` verdicts, skipping `equivalent` / `tolerated` entries (with `--pilot` or `--shard I/N`) |
| `.venv/bin/python scripts/py_mutants.py report` | print per-file verdict counts (with `equivalent` and `tolerated` separated from `missed`), average build/test times, and remaining non-caught mutants |
| `.venv/bin/python scripts/py_mutants.py verify` | run known-outcome synthetic edits (`caught`, `unviable`, `missed`, `timeout`, crash, import error, stale tag) |
