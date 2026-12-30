<!-- kind: map -->
# Documentation directory

Every user-facing document in rheon is indexed by kind so you can jump straight to the right page. The [README](../README.md) is the landing page covering installation, a first fit, and a task-oriented map. [FEATURES.md](FEATURES.md) lists every public feature on a single line, [CHEATSHEET.md](CHEATSHEET.md) gives eighteen copy-paste streaming patterns, and [TROUBLESHOOTING.md](TROUBLESHOOTING.md) indexes errors and symptoms. The generated API reference lives at <https://rheon-dev.github.io/rheon/>, built from the Sphinx sources in [`reference/`](reference/). Per-family model references live in [`models/`](models/), contributor guides live in [`contributing/README.md`](contributing/README.md), and frozen historical records live in [`records/README.md`](records/README.md).

Pick a starting track by workflow:

| track | start with |
|---|---|
| **Streaming regression and panels** | [Stream from Parquet](tutorials/stream-from-parquet.md) · [Multi-asset panel pipeline](tutorials/multi-asset-panel-pipeline.md) · [Regression models](models/regression.md) · [CHEATSHEET.md](CHEATSHEET.md) |
| **Time series, volatility, and moments** | [Local fit with a clock](tutorials/local-fit-with-a-clock.md) · [Forecasting, kernels, and trees](models/forecasting-and-trees.md) · [Covariance, moments, and dependence](models/covariance-and-moments.md) · [Volatility, distributions, and sketches](models/volatility-and-distributions.md) |
| **Monitoring, diagnostics, and breaks** | [Monitor and diagnose a stream](tutorials/monitor-and-diagnose-a-stream.md) · [DIAGNOSTICS.md](DIAGNOSTICS.md) · [Sequential tests and regimes](models/regimes.md) · [Bandits and anomaly detection](models/bandits-anomalies.md) |
| **Quick lookup, migration, and debugging** | [FEATURES.md](FEATURES.md) · [CHEATSHEET.md](CHEATSHEET.md) · [TROUBLESHOOTING.md](TROUBLESHOOTING.md) · [Coming from other libraries](explanation/coming-from-other-libraries.md) |

## Guides

User-facing guides are grouped into four kinds. A **tutorial** walks from scratch to a working result, and a **how-to** solves one concrete task. A **reference** page documents a subsystem in full, and an **explanation** unpacks the design and trade-offs behind it.

| document | read it when |
|---|---|
| **Start here** | |
| [FEATURES.md](FEATURES.md) | you want a complete one-line catalog of every model, function, method, shared parameter, environment variable, and command-line flag, each linked to its API reference and guide |
| [HIGHLIGHTS.md](HIGHLIGHTS.md) | you want four end-to-end streaming workflows on planted ground truth (multi-spec model selection, forward-looking signals with exact process resume, delay-aware conformal intervals, and refresh-time tick correlations) plus a capability index |
| [CHEATSHEET.md](CHEATSHEET.md) | you want a copy-paste reference of the eighteen most common rheon streaming patterns plus a top-ten gotchas lookup |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | you hit an error, warning, memory spike, null prediction, or silent statistical trap and want a verbatim lookup with immediate fixes |
| [GLOSSARY.md](GLOSSARY.md) | you encounter an unfamiliar term or write docs, docstrings, or messages — defines every canonical term, retired words, kept-out internals, and American spellings |
| **Tutorials** | |
| [tutorials/stream-from-parquet.md](tutorials/stream-from-parquet.md) | you are new to rheon and want to fit a model lazily over larger-than-memory Parquet files in a Polars query and write predictions to disk |
| [tutorials/local-fit-with-a-clock.md](tutorials/local-fit-with-a-clock.md) | you are new to rheon and want a time-decayed regression along a clock across intraday trading and an overnight open |
| [tutorials/fit-save-and-serve.md](tutorials/fit-save-and-serve.md) | you are new to rheon and want to fit a model, save its state, reload it in a fresh Python process, and serve predictions on new rows |
| [tutorials/multi-asset-panel-pipeline.md](tutorials/multi-asset-panel-pipeline.md) | you want an end-to-end multi-asset panel pipeline with causal window and cross-sectional features, hierarchical embargoed models, atomic checkpoints, resume checks, and live serving |
| [tutorials/monitor-and-diagnose-a-stream.md](tutorials/monitor-and-diagnose-a-stream.md) | you want to audit warm-up gates, heteroskedastic and HAC standard errors, online calibration, adaptive conformal intervals, and structural break detection against planted ground truth |
| **How-tos: running a bank** | |
| [how-to/run-a-bank-in-a-query.md](how-to/run-a-bank-in-a-query.md) | you run a bank inside a Polars lazy query — choose chunk size, unnest wide outputs before writing, filter after the bank, catch misnamed columns, and call standalone typed functions |
| [how-to/run-a-bank-in-a-python-loop.md](how-to/run-a-bank-in-a-python-loop.md) | you drive a bank from your own Python loop — inspect state between chunks, feed it from one thread, and drop idle groups |
| [how-to/run-a-bank-from-the-command-line.md](how-to/run-a-bank-from-the-command-line.md) | you run a bank as a standalone scheduled job with the `rheon` binary and a TOML file, with no Python required |
| [how-to/run-a-bank-from-rust.md](how-to/run-a-bank-from-rust.md) | you embed a bank directly in a Rust service with the `rheon-bank` crate — fit and serve on plain Rust columns, load Python-saved states byte for byte, monitor `total_bytes()`, and recover from a refused chunk with `is_broken` |
| [how-to/hand-the-output-to-arrow.md](how-to/hand-the-output-to-arrow.md) | you consume outputs outside Polars (such as pyarrow or DuckDB) — export single-use Arrow arrays via `fit_predict_arrow` |
| [how-to/feed-a-bank-from-a-database.md](how-to/feed-a-bank-from-a-database.md) | your rows live in DuckDB or behind an ADBC driver — stream database query results into a bank and avoid cursor traps |
| [how-to/stream-from-clickhouse.md](how-to/stream-from-clickhouse.md) | your rows live in ClickHouse — stream `ArrowStream` over HTTP, run `rheon` inside `executable()`, export ordered Parquet safely, and avoid ClickHouse's ordering and wire-type traps |
| [how-to/stream-from-kdb.md](how-to/stream-from-kdb.md) | your rows live in a kdb+ HDB or tick plant — stream date-partitioned Parquet or pipe Arrow IPC into `rheon`, and avoid kdb+'s ordering, epoch, null-sentinel and CSV traps |
| [how-to/run-a-bank-in-pathway.md](how-to/run-a-bank-in-pathway.md) | you run a Pathway pipeline — wrap a bank in a custom operator, feed chunks, and serialize state as bytes for persistence |
| [how-to/set-the-chunk-size.md](how-to/set-the-chunk-size.md) | you want to tune throughput versus memory via chunk size and verify that predictions remain bit-for-bit invariant |
| [how-to/use-more-cores.md](how-to/use-more-cores.md) | your bank uses fewer CPU cores than available and you want to expose more parallel work across specs, groups, and threads |
| [how-to/fit-hundreds-of-features.md](how-to/fit-hundreds-of-features.md) | your `ewridge` or `ew_cov` reads hundreds or thousands of features — group rows into Gram blocks with `gram_block_rows` and parallelize them with `gram_threads` |
| [how-to/bound-memory.md](how-to/bound-memory.md) | you need strict RAM limits — limit Polars read-ahead and threads, enforce bank-wide `max_total_bytes` (monitored via `total_bytes()`), cap per-group `max_state_bytes` and `max_held_rows`, bound robust-model `refit_budget`, and cap stream operators (`with_windows`, `bars`, `refresh_time`, `merge`) |
| [how-to/choose-a-forests-memory-cap.md](how-to/choose-a-forests-memory-cap.md) | you fit `amf_regressor` or `amf_classifier` on a long stream — size `max_state_bytes` and `n_estimators` to the stream's length and width, see when a forest has reached its cap, and bound a bank of many groups' forests |
| **How-tos: choosing a model and what it reads** | |
| [how-to/choose-a-model.md](how-to/choose-a-model.md) | you are starting a new spec and want to select the right family and model for your target, features, or change-detection task |
| [how-to/fit-one-model-per-group.md](how-to/fit-one-model-per-group.md) | you want an independent model per group key (such as one per stock) fitted together in one pass |
| [how-to/close-groups.md](how-to/close-groups.md) | your stream introduces unbounded group keys — configure `group_close`, read `closed_groups()`, and write closed rows as the run proceeds |
| [how-to/weight-rows.md](how-to/weight-rows.md) | you want rows weighted unevenly — pass a weight column, scale `min_weight`, and see how each model treats weights |
| [how-to/hold-a-row-back.md](how-to/hold-a-row-back.md) | you want predictions without learning on chosen rows — use null targets, weight 0, or `predict`, and see what nulls skip |
| [how-to/fit-targets-that-go-missing-on-different-rows.md](how-to/fit-targets-that-go-missing-on-different-rows.md) | you fit multiple targets on shared features whose nulls occur on different rows |
| [how-to/fit-a-count-target.md](how-to/fit-a-count-target.md) | your target is a non-negative event count — choose between fast per-row `sgd` (`loss="poisson"`) and exact IRLS `glm` (`family="poisson"`) |
| [how-to/fit-a-hazard-model.md](how-to/fit-a-hazard-model.md) | your target is the time to an event, with subjects that leave before it — fit hazard ratios as a Poisson `glm` with an `exposure`, or as a binomial `glm` under `link="cloglog"` |
| [how-to/fit-a-generalized-linear-model.md](how-to/fit-a-generalized-linear-model.md) | your target is a count, positive amount, 0/1 probability, zero-inflated total, or overdispersed count — fit online `glm` across six families with optional `offset` or `exposure` |
| [how-to/predict-an-expectile.md](how-to/predict-an-expectile.md) | you want an asymmetric conditional level sensitive to tail magnitude — fit `expectile` and contrast it with `quantile` |
| [how-to/filter-counts-or-probabilities-with-kalman.md](how-to/filter-counts-or-probabilities-with-kalman.md) | your target is a count, 0/1 binary target, or positive amount with drifting coefficients — fit `kalman` with a non-Gaussian `family` via EKF or UKF and tune `q` |
| [how-to/bound-the-coefficients.md](how-to/bound-the-coefficients.md) | you need regression slopes constrained to box bounds or a fixed sum using `coef_min`, `coef_max`, and `coef_sum` |
| [how-to/follow-a-level-that-moves.md](how-to/follow-a-level-that-moves.md) | you fit `pa` or `sgd` on a drifting target level and want step sizes that track the shift |
| [how-to/calibrate-a-score-with-isotonic-regression.md](how-to/calibrate-a-score-with-isotonic-regression.md) | your classifier ranks rows well but needs calibrated probabilities — fit monotone `isotonic`, bound state by rounding scores, and track drift with a window or half-life |
| [how-to/fit-a-curve-with-splines.md](how-to/fit-a-curve-with-splines.md) | your target bends nonlinearly with a feature — expand features via `rp.ops.natural_spline` or `bspline`, add slope breaks with `hinge`, and build products with `interactions` |
| [how-to/fit-a-nonlinear-relation-with-kernel-ridge.md](how-to/fit-a-nonlinear-relation-with-kernel-ridge.md) | your target follows an unknown smooth curve — fit `krls`, tune `gamma` and `max_atoms`, and adapt over time with decay or a window |
| [how-to/grow-a-decision-tree-on-the-stream.md](how-to/grow-a-decision-tree-on-the-stream.md) | your target or class depends on feature thresholds and interactions — grow `hoeffding_tree_classifier` or `hoeffding_tree_regressor`, tune `delta`, and configure adaptive or explicit `radius` |
| [how-to/choose-an-action-with-a-contextual-bandit.md](how-to/choose-an-action-with-a-contextual-bandit.md) | you observe rewards only for the chosen action — fit `bandit` to logged data, evaluate policies by replay, and query the fitted bank for actions |
| [how-to/measure-dependence-a-correlation-misses.md](how-to/measure-dependence-a-correlation-misses.md) | you screen features for nonlinear or cyclic relations — compute mutual information, rank correlations, and Chatterjee's xi with `dependence` and `bank.dependence()` |
| **How-tos: time, order and late targets** | |
| [how-to/handle-sessions-gaps-and-steps-back.md](how-to/handle-sessions-gaps-and-steps-back.md) | you fit a clocked model over session boundaries, quiet gaps, late rows, or replays — configure `gap_cap`, `session`, `session_gap`, `restart_after_step_back`, and `on_step_back="skip"` |
| [how-to/learn-only-during-fixed-hours.md](how-to/learn-only-during-fixed-hours.md) | your model should learn and decay only inside fixed daily trading hours — build an active-time clock with `rp.ops.active_time`, zero off-hours weights with `rp.ops.in_periods`, and measure half-lives in active hours |
| [how-to/put-rows-in-clock-order.md](how-to/put-rows-in-clock-order.md) | you feed a clocked stream to a bank — order each group's rows by clock, resolve ordering warnings, and diagnose a refused chunk |
| [how-to/forget-rows-past-a-window.md](how-to/forget-rows-past-a-window.md) | you want rows older than a hard age cutoff dropped completely via `window_size` |
| [how-to/fit-locally-along-a-feature.md](how-to/fit-locally-along-a-feature.md) | you want a local regression around each value of a feature — sort by the feature and use it as the clock with `half_life` as bandwidth |
| [how-to/learn-targets-known-late.md](how-to/learn-targets-known-late.md) | your targets arrive after prediction time — predict immediately and delay learning cleanly with `embargo`, `label_clock`, or `rp.stream.embargo` |
| [how-to/aggregate-ticks-into-bars.md](how-to/aggregate-ticks-into-bars.md) | you want tick, volume, dollar, or imbalance bars instead of fixed time bars — aggregate with `rp.stream.bars`, sign trades with `rp.ops.tick_sign`, and resume across files |
| **How-tos: features and targets** | |
| [how-to/make-window-features.md](how-to/make-window-features.md) | you build streaming backward features before the bank with `with_windows` and `rp.ops` — including VWAPs, causal tied-timestamp handling with `ties` (`"instant"` vs. `"prefix"`), and chained windows |
| [how-to/invert-a-window-formula.md](how-to/invert-a-window-formula.md) | you solve a monotonic per-row equation inside `with_windows` using `rp.ops.invert` and `rp.ops.unknown` (such as implied volatility via `rp.ops.norm_cdf`), smooth the root, and handle unbracketed nulls |
| [how-to/remove-splits-and-dividends.md](how-to/remove-splits-and-dividends.md) | you compute long-horizon means or windows over raw stock prices — remove split and ex-dividend jumps via a forward factor and total-return index carried across chunks |
| [how-to/make-a-target-that-looks-ahead.md](how-to/make-a-target-that-looks-ahead.md) | you construct a forward-looking target from future rows — as an embargoed formula target inside the bank or a precomputed column, including `ties` behavior on tied stamps |
| [how-to/scale-a-feature-by-its-spread.md](how-to/scale-a-feature-by-its-spread.md) | you want coefficients per current standard deviation of a feature by computing streaming z-scores against recent spread |
| [how-to/weight-rows-by-a-robust-scale.md](how-to/weight-rows-by-a-robust-scale.md) | you want to weight rows by a causal robust scale of the target without leaking future target values |
| [how-to/align-series-that-tick-at-their-own-times.md](how-to/align-series-that-tick-at-their-own-times.md) | you align asynchronous tick series onto a streaming refresh grid with `rp.stream.refresh_time`, measure staleness with `age=True`, bound growing groups with `group_close="monotone"`, and fit on aligned changes |
| [how-to/merge-streams-by-the-clock.md](how-to/merge-streams-by-the-clock.md) | you combine multiple clock-ordered streams (such as quotes and trades) into one ordered stream with `rp.stream.merge` and resume across files |
| [how-to/fit-on-factor-residuals.md](how-to/fit-on-factor-residuals.md) | you chain two stages by feeding a first-stage factor ridge's out-of-sample residuals as features into a second embargoed ridge |
| [how-to/make-seasonal-features.md](how-to/make-seasonal-features.md) | your target exhibits recurring cycles — add fixed-period `rp.ops.fourier` or calendar `rp.ops.calendar_fourier` terms, learn periodic profiles with `rp.ops.ewm_profile`, or extract streaming `rp.ops.stl` and `rp.ops.mstl` decompositions |
| [how-to/compare-each-group-with-the-others.md](how-to/compare-each-group-with-the-others.md) | you compare many groups sharing each timestamp — compute cross-sectional stats with `rp.ops.cross_mean`, `cross_std`, `cross_rank`, `cross_quantile`, `cross_min`, `cross_max`, and `cross_ref`, over each group's latest row with `carry=True`, keeping features causal with `closed="left"` |
| [how-to/watch-a-feeds-timing.md](how-to/watch-a-feeds-timing.md) | you monitor a live feed for lag, drift, cadence changes, or freezes — track `rp.ops.clock_lag`, `clock_drift`, `clock_step`, and `run_length` to flag rows to hold back |
| **How-tos: saving, resuming and serving** | |
| [how-to/save-a-state.md](how-to/save-a-state.md) | you want to persist everything a bank has learned from Python, a Polars query, or the command line and load it back later |
| [how-to/resume-from-a-saved-state.md](how-to/resume-from-a-saved-state.md) | you reload a saved state to continue learning in Python or on the command line, including skipping already-learned rows on overlapping input |
| [how-to/serve-from-a-saved-state.md](how-to/serve-from-a-saved-state.md) | you want to predict new rows from a saved state without learning from them |
| [how-to/read-a-state-without-this-library.md](how-to/read-a-state-without-this-library.md) | you need another program or language to inspect a bank's state — export to JSON and decode NaN and infinity safely |
| [how-to/reproduce-an-earlier-versions-fit.md](how-to/reproduce-an-earlier-versions-fit.md) | you need to reproduce numerical outputs from an earlier release and want the exact settings that restore prior defaults |
| [how-to/resume-a-window-run.md](how-to/resume-a-window-run.md) | you run `with_windows` over a stream arriving in parts — save window state between files, resume cleanly, and check input compatibility |
| [how-to/checkpoint-a-pipeline-of-stages.md](how-to/checkpoint-a-pipeline-of-stages.md) | you chain multiple stateful stages (such as window features and a bank) — save every stage atomically in one file with `rp.stream.save_checkpoint` and restore them together with `load_checkpoint` |
| **How-tos: reading a fit** | |
| [how-to/inspect-a-bank.md](how-to/inspect-a-bank.md) | you inspect a live or saved bank — read `repr`, `groups()`, `coef()`, `summary()`, `describe()`, `last_row()`, live state size via `total_bytes()`, and partial-failure status via `is_broken`, or stack tables across runs |
| [how-to/find-an-output-field.md](how-to/find-an-output-field.md) | you look up output fields or coefficient columns programmatically using `rheon.spec.output_index` and `coef_fields` |
| [how-to/read-the-coefficients.md](how-to/read-the-coefficients.md) | you extract regression coefficients at the end of a run, row by row, from saved outputs, as a matrix, or per grid point |
| [how-to/fit-weekly-grams-in-one-pass.md](how-to/fit-weekly-grams-in-one-pass.md) | you want many least-squares fits across time blocks and feature subsets from one scan — keep one Gram per block, pool blocks with optional aging or within-block levels, and score fits on held-out blocks |
| [how-to/fit-a-ridge-from-a-gram.md](how-to/fit-a-ridge-from-a-gram.md) | you fit regressions from saved Grams — solve ridge grids and read t-statistics, diagnose near-collinearity with Belsley condition indexes and VIFs, refit subsets, or run algorithm H Huber regression reusing one Gram |
| [how-to/select-columns-stably-over-weeks.md](how-to/select-columns-stably-over-weeks.md) | you test whether features hold across time — run stability selection with sign-flip null thresholds over weekly Grams, or fit each block alone and compare Fama-MacBeth t-statistics against pooled t-statistics |
| [how-to/read-grams-from-saved-files.md](how-to/read-grams-from-saved-files.md) | you save and reload Grams without rerunning models — write closed-group Grams to Parquet, reload via `rheon.gram.from_row`, `ModelBank.load`, or NumPy, and choose compact float32 or upper-triangular storage |
| [how-to/repair-and-score-a-correlation-matrix.md](how-to/repair-and-score-a-correlation-matrix.md) | you have an estimated or pairwise-assembled correlation matrix — repair, shrink, filter, and score it with `rheon.corr` |
| **How-tos: moments, correlations, clusters and regimes** | |
| [how-to/flag-joint-outliers.md](how-to/flag-joint-outliers.md) | you flag rows anomalous in combination across columns using `ew_cov`'s parametric `mahal` distance and adaptive `mahal_quantiles` thresholds |
| [how-to/detect-streaming-anomalies.md](how-to/detect-streaming-anomalies.md) | you score anomalies on multi-modal, non-Gaussian, or sequential streams without assuming elliptical spread — compare `half_space_trees` and `random_cut_forest` (including `shingle_size` for sequence anomalies) |
| [how-to/track-exponentially-weighted-moments.md](how-to/track-exponentially-weighted-moments.md) | you track higher-order central, raw, standardized, cumulant, cross-column, or lagged moments (`skew`, `kurt`, autocorrelations) with `ewm_moments`, read Kish delta-method standard errors, and compare decay against hard windows |
| [how-to/track-principal-components.md](how-to/track-principal-components.md) | you track the dominant directions along which columns co-move — read loadings, variance shares, and scores with `pca` or scheduled `ew_cov` |
| [how-to/find-which-series-leads.md](how-to/find-which-series-leads.md) | you test whether one column leads another and by how many rows using `ew_cov`'s bidirectional lagged correlations |
| [how-to/screen-features-against-a-target.md](how-to/screen-features-against-a-target.md) | you screen many features against a few targets in one pass with `marginal`, adjust rankings for serial correlation, and spot nonlinear relations |
| [how-to/track-the-average-correlation.md](how-to/track-the-average-correlation.md) | you track one average correlation across many series (or per block) with `deco` and compare its level against `ew_cov` |
| [how-to/estimate-a-blocks-covariance-from-ticks.md](how-to/estimate-a-blocks-covariance-from-ticks.md) | you estimate block covariances from noisy, asynchronous tick prices with `rcov` |
| [how-to/keep-kmeans-centers-on-the-data.md](how-to/keep-kmeans-centers-on-the-data.md) | you cluster evolving data — relocate `kmeans` centers with `dead_frac`, spot frozen-center drift, switch to `gmm` for unequal spreads, or choose `micro`'s `eps` for arbitrary-shape density clustering |
| [how-to/choose-a-covariance-type.md](how-to/choose-a-covariance-type.md) | you classify streaming rows with `ew_class` — pick `covariance_type`, add `window_size` for drifting classes, and add `embargo` for late targets |
| [how-to/keep-hmm-states-on-their-regimes.md](how-to/keep-hmm-states-on-their-regimes.md) | you identify regimes with `hmm` — set a sticky transition prior and prevent extreme rows from hijacking a state |
| [how-to/read-a-sequential-test.md](how-to/read-a-sequential-test.md) | you run anytime-valid `seqtest` — reject once log-wealth crosses ln 20, one- or two-sided, regardless of how often you peek |
| [how-to/cluster-with-a-gaussian-mixture.md](how-to/cluster-with-a-gaussian-mixture.md) | you cluster ellipsoidal groups differing in size or orientation — fit `gmm`, choose components and covariance shape by out-of-sample log-density, and flag low-density outliers |
| [how-to/find-the-periods-in-a-series.md](how-to/find-the-periods-in-a-series.md) | you discover hidden cycles in regular or irregular streams — scan a grid of periods with `spectral` using periodogram or Lomb-Scargle power |
| **How-tos: forecasting a series and its volatility** | |
| [how-to/forecast-a-series-from-its-own-past.md](how-to/forecast-a-series-from-its-own-past.md) | you predict a series from its own past values — fit `ar` and let `select` pick lag order online |
| [how-to/forecast-a-seasonal-series.md](how-to/forecast-a-seasonal-series.md) | your series follows a repeating cycle — compare seasonal ARIMA (`sarima`) against seasonal Holt-Winters (`holt` with `seasonal` and `damping_half_life`) |
| [how-to/forecast-several-series-together.md](how-to/forecast-several-series-together.md) | you predict mutually interacting series jointly — fit `vector_ar`, test per-row Granger causality, and inspect shock propagation via impulse responses |
| [how-to/forecast-a-returns-variance.md](how-to/forecast-a-returns-variance.md) | you size positions or risk limits from conditional volatility — fit `garch` (comparing `"garch"`, `"gjr"`, `"egarch"`, and `"figarch"`), emit multi-step `forecast_rows`, and include exogenous inputs |
| [how-to/forecast-the-correlation-between-returns.md](how-to/forecast-the-correlation-between-returns.md) | you hedge one series with another — predict time-varying pairwise correlations with `dcc` and test against constant correlation |
| [how-to/measure-realized-variance-and-jumps.md](how-to/measure-realized-variance-and-jumps.md) | you analyze intraday returns — separate continuous variance from jumps with `realized`, flag jumps, and handle microstructure noise with `power_variation` realized kernels |
| **How-tos: checking the data and the model** | |
| [how-to/check-data-quality.md](how-to/check-data-quality.md) | you inspect a stream for data problems using `bank.check()` and an `audit` spec, then apply targeted fixes |
| [how-to/decide-when-a-model-is-ready.md](how-to/decide-when-a-model-is-ready.md) | you serve predictions from early rows — inspect `withheld_reason`, pick readiness gates, and resolve readiness warnings |
| [how-to/check-the-scale.md](how-to/check-the-scale.md) | you verify whether predictions are properly scaled — read calibration diagnostics, rescale predictions, and fix over- or under-sized fits |
| [how-to/detect-a-break.md](how-to/detect-a-break.md) | you monitor for structural breaks — distinguish intercept, variance, and slope breaks, date breaks, track feature correlations with clocked `corrchange` (`window_size`, `monitor_span`, `alpha_adjust="holm"`, `emit_n_flagged`), and date regimes with `bocpd` |
| [how-to/check-a-two-stage-fit.md](how-to/check-a-two-stage-fit.md) | you validate a second-stage regression fitted on first-stage residuals using calibration and Newey-West standard errors |
| [how-to/check-standard-errors.md](how-to/check-standard-errors.md) | you evaluate coefficient t-statistics on a stream — compare plain, HC0/HC2, Newey-West HAC, session-clustered, and robust M-estimator sandwich standard errors (`emit_robust_se` on `huber` and `quantile`) |
| [how-to/find-what-the-model-misses.md](how-to/find-what-the-model-misses.md) | you diagnose omitted structure in a linear model — run specification tests, interpret which test fires, and add missing lags or nonlinearities |
| [how-to/measure-heavy-tails.md](how-to/measure-heavy-tails.md) | you calibrate residual thresholds on heavy-tailed streams — measure stable-stretch kurtosis to set `drift_threshold`, choose tail-aware detectors, and track column skewness and kurtosis with `ewm_moments` |
| [how-to/find-an-influential-row.md](how-to/find-an-influential-row.md) | you check whether a few extreme rows distorted the fit — rank rows by `influence` against size-adjusted cutoffs and decide whether to exclude them |
| [how-to/check-feature-health.md](how-to/check-feature-health.md) | you guard against stale or drifting inputs — monitor feature spread, level, and distribution shifts before coefficients degrade |
| [how-to/compare-two-models.md](how-to/compare-two-models.md) | you test whether one model predicts better than another using Diebold-Mariano, Clark-West for nested models, or anytime-valid `seqtest` |
| [how-to/evaluate-an-output-frame.md](how-to/evaluate-an-output-frame.md) | you score finished outputs by spec, group, or clock window with `rp.eval` — including lazy chunked sums for large files, online metrics, and classification or interval scoring |
| [how-to/put-an-interval-on-a-prediction.md](how-to/put-an-interval-on-a-prediction.md) | you attach uncertainty bounds to predictions — compare Gaussian, residual-quantile, and adaptive conformal intervals (including `conformal_rate="auto"` under late targets and `emit_conformal_p`) |
| [how-to/test-a-detector-on-known-truth.md](how-to/test-a-detector-on-known-truth.md) | you validate a break or regime detector by simulating planted regime changes with `rp.sim.regimes` and comparing detections against ground truth |
| **How-tos: choosing a model's settings** | |
| [CALIBRATION.md](CALIBRATION.md) | you tune half-lives, ridges, Kalman drift speeds, learning rates, Holt smoothing, or changepoint hazards in one pass with `rp.eval.grid_search` without selection bias |
| [how-to/choose-a-ridge-and-half-life.md](how-to/choose-a-ridge-and-half-life.md) | you tune `ewridge`'s `ridge` and `half_life` with `rp.eval.grid_search`, and want to see how `standardize` keeps regularization consistent across feature scales |
| [how-to/choose-when-ewridge-solves.md](how-to/choose-when-ewridge-solves.md) | you balance `ewridge` solve freshness against runtime using `solve_every` and `max_rows_between_solves` |
| [how-to/start-from-a-prior-fit.md](how-to/start-from-a-prior-fit.md) | you shrink `ewridge` toward prior coefficients — pass a static `coef_prior` vector (`ridge_scale="sum"` to fade or `"mean"` to persist) or a dynamic `List(Float64)` prior column (`coef_prior="col"` with `prior_weight`, captured per held row under `embargo`) |
| [how-to/shrink-each-groups-fit-toward-a-parent.md](how-to/shrink-each-groups-fit-toward-a-parent.md) | you fit per-group `ewridge` models where small groups need pooling — shrink each group toward a live parent spec with `prior_from` and `prior_weight` while keeping per-group intercepts |
| [how-to/blend-each-session-with-the-long-run.md](how-to/blend-each-session-with-the-long-run.md) | you anchor each new session of an `ewridge` fit to a slow long-run twin using `session_shrink` and `long_half_life` |
| [how-to/choose-a-kalman-drift-speed.md](how-to/choose-a-kalman-drift-speed.md) | you tune how quickly `kalman` coefficients drift, mean-revert, or extrapolate |
| [how-to/choose-a-learning-rate.md](how-to/choose-a-learning-rate.md) | you choose step sizes and schedules for `sgd`, `ftrl`, or `pa` |
| [how-to/choose-ftrl-penalties.md](how-to/choose-ftrl-penalties.md) | you tune `ftrl`'s L1 and L2 penalties, accounting for short half-lives and sparse streams |
| [how-to/choose-holts-smoothing.md](how-to/choose-holts-smoothing.md) | you configure `holt` level and trend forgetting speeds, flat baselines, multi-horizon `forecast_spans`, or known starting states |
| [how-to/choose-columns-on-the-lasso-path.md](how-to/choose-columns-on-the-lasso-path.md) | you perform sparse feature selection online with `lasso` or offline over saved Grams with `lars_path` and `lasso_path` |
| [how-to/choose-a-changepoint-hazard.md](how-to/choose-a-changepoint-hazard.md) | you tune `bocpd`'s `hazard`, priors, and `robust_beta` by out-of-sample log-likelihood via `grid_search(scoring="loglik")` |
| [how-to/choose-among-a-grid-online.md](how-to/choose-among-a-grid-online.md) | you run a parameter grid and want to select or average settings online (`emit_selected`, `emit_averaged`), or pick a fixed setting by hand on a held-out split with `rp.eval.metrics` |
| **How-tos: distributions, quantiles and events** | |
| [how-to/fit-a-distribution-to-a-target.md](how-to/fit-a-distribution-to-a-target.md) | you need online value at risk, expected shortfall, or predictive bands — fit `dist_fit`, pick the tail family, and verify exceedance rates |
| [how-to/track-a-columns-quantiles.md](how-to/track-a-columns-quantiles.md) | you monitor streaming percentiles and tail means in bounded memory with `tdigest` or `ddsketch` over a hard window |
| [how-to/model-events-that-trigger-more-events.md](how-to/model-events-that-trigger-more-events.md) | your events arrive in self-exciting bursts — fit `hawkes` to estimate branching ratios, decay rates, and inter-event intensity |
| **Reference** | |
| [MODELS.md](MODELS.md) | you want the hub for all sixty-six models — notation, the at-a-glance table, shared spec parameters (`clock`, `window_size`, warm-up gates, refusals), and pairwise model comparisons |
| [models/regression.md](models/regression.md) | you want full reference entries, update rules, parameters, and examples for the fourteen regression models (`ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `expectile`, `sgd`, `pa`, `ftrl`, `fm`, `glm`, `tobit`, `isotonic`) |
| [models/forecasting-and-trees.md](models/forecasting-and-trees.md) | you want full reference entries for the fourteen time-series, factor, kernel, neighbor, tree, forest, rule, and bagging regression models (`holt`, `ar`, `sarima`, `vector_ar`, `krls`, `knn_regressor`, `hoeffding_tree_regressor`, `amf_regressor`, `hat_regressor`, `sgt_regressor`, `amrules`, `arf_regressor`, `online_bagging_regressor`, `dynamic_factor`) |
| [models/covariance-and-moments.md](models/covariance-and-moments.md) | you want full reference entries for the nine covariance, PCA, higher-order moment, screening, spectral, audit, and nonlinear-dependence models (`ew_cov`, `pca`, `ewm_moments`, `marginal`, `deco`, `rcov`, `audit`, `spectral`, `dependence`) |
| [models/volatility-and-distributions.md](models/volatility-and-distributions.md) | you want full reference entries for the seven conditional-volatility, realized-variance, distribution-fit, and quantile-sketch models (`garch`, `dcc`, `realized`, `power_variation`, `dist_fit`, `tdigest`, `ddsketch`) |
| [models/clustering.md](models/clustering.md) | you want full reference entries for the fourteen online clustering and classification models (`kmeans`, `gmm`, `micro`, `ew_class`, `hoeffding_tree_classifier`, `amf_classifier`, `hat_classifier`, `sgt_classifier`, `arf_classifier`, `online_bagging_classifier`, `online_boosting_classifier`, `knn_classifier`, `multinomial`, `ordinal`) |
| [models/regimes.md](models/regimes.md) | you want full reference entries for the five sequential-test, correlation-change, changepoint, hidden-Markov (including Markov-switching regression), and Hawkes-process models |
| [models/bandits-anomalies.md](models/bandits-anomalies.md) | you want full reference entries for linear contextual `bandit` policies and the `half_space_trees` and `random_cut_forest` anomaly detectors |
| [OUTPUTS.md](OUTPUTS.md) | you need the exact output column schema for every model (auto-generated from code) and links to optional diagnostic fields in [DIAGNOSTICS.md](DIAGNOSTICS.md) |
| [RUNNER.md](RUNNER.md) | you run a bank from the standalone `rheon` command line and need every flag and TOML configuration key |
| [STATE-WORKFLOW.md](STATE-WORKFLOW.md) | you depend on saved states across runs — guarantees for saving, serving, resuming banks and window runs, pipeline checkpoints, and Polars streaming behavior |
| [DIAGNOSTICS.md](DIAGNOSTICS.md) | you want definitions, thresholds, false-alarm rates, costs, and theory for every diagnostic organized by question, linked to each runnable how-to |
| [DATA-QUALITY.md](DATA-QUALITY.md) | `bank.check()` flagged an issue or you want to prevent data traps — covers every finding code, its impact per model, Polars fixes, and runnable recipes |
| [REGIMES.md](REGIMES.md) | you evaluate `hmm`, `corrchange`, `bocpd`, `deco`, `rcov`, or asynchronous-tick remedies against measured benchmarks on planted ground truth |
| [VALIDATION.md](VALIDATION.md) | you want to inspect the public-dataset validation measurements behind library defaults (auto-generated by `scripts/validate.py`) |
| [PERFORMANCE.md](PERFORMANCE.md) | you want measured throughput by model and thread count, peak memory per execution mode, window-operator cost, and scaling curves |
| [VERSIONS.md](VERSIONS.md) | you pin or upgrade rheon — semantic versioning guarantees, state compatibility across releases, minor-release default changes, CPU requirements, and supported Polars versions |
| [EXAMPLE-DATA.md](EXAMPLE-DATA.md) | you run guide or docstring examples referencing `df`, `today`, `trades`, or their Parquet fixtures — full generator code and planted answers |
| **Explanations** | |
| [WINDOWS.md](WINDOWS.md) | you want to understand how window operators weight rows on irregular clocks, handle `closed` and `ties`, enforce element-wise formulas, truncate at gaps or sessions, and bucket `rp.ops.ewm_quantile` |
| [GRAM.md](GRAM.md) | you fit regressions from saved Grams — how a Gram summarizes rows, what it preserves and omits, assumptions of each solver, and a task map to the Gram how-tos |
| [explanation/coming-from-other-libraries.md](explanation/coming-from-other-libraries.md) | you are moving from scikit-learn, statsmodels, arch, river, or Polars rolling expressions and want side-by-side translation tables and parity recipes |
| [explanation/out-of-sample.md](explanation/out-of-sample.md) | you want to know why every prediction and diagnostic precedes learning, what that guarantees, and how forward-looking targets avoid leakage |
| [explanation/time-and-decay.md](explanation/time-and-decay.md) | you want to understand clock-based exponential decay, `gap_cap` and session handling, why infinite half-life differs from huge finite half-life, and how hard windows forget |
| [explanation/chunk-invariance-and-streaming.md](explanation/chunk-invariance-and-streaming.md) | you want to know why chunking never changes predictions, why memory stays flat, which Polars operations materialize streams, and why input ordering belongs upstream |
| [explanation/state-and-resuming.md](explanation/state-and-resuming.md) | you want to understand what saved state contains, why resumed runs match uninterrupted runs bit for bit, cross-OS portability, and upgrade rules |
| [explanation/warm-up-and-readiness.md](explanation/warm-up-and-readiness.md) | you want to understand why early predictions are withheld, what each readiness gate checks, why `min_weight` can be unreachable, and how self-seeding models warm up |
| [explanation/robust-scale.md](explanation/robust-scale.md) | you fit `huber`, `quantile`, or Huber `sgd` and want to understand adaptive residual scaling, initial-row refits, and regime-shift trade-offs |
| [explanation/outlier-threshold.md](explanation/outlier-threshold.md) | you set `outlier_threshold` to keep wild targets and features from dominating a fit, and want to know what it costs, which threshold to use and where it stops |
| [explanation/grids-and-instances.md](explanation/grids-and-instances.md) | you pass parameter grids to a spec and want to understand shared-pass execution, instances versus slots, and why hindsight-best grid error is optimistic |
| [explanation/where-the-time-and-memory-go.md](explanation/where-the-time-and-memory-go.md) | you want to understand bank overhead versus model compute, why memory stays bounded as rows grow, and measured state footprints |
| [explanation/against-scikit-learn.md](explanation/against-scikit-learn.md) | you compare rheon against scikit-learn's `SGDRegressor.partial_fit` — how exact running-sum solves differ from gradient steps and when each wins |
| [explanation/polars-interfaces.md](explanation/polars-interfaces.md) | you upgrade Polars and want to know the four integration points between rheon and Polars, which carry compatibility guarantees, and why wheels bundle Polars' Rust core |
| [explanation/how-the-library-is-tested.md](explanation/how-the-library-is-tested.md) | you evaluate numerical trustworthiness — independent reference checks, model invariants, adversarial tests, and CI coverage |
| [explanation/how-diagnostics-work.md](explanation/how-diagnostics-work.md) | you read per-row diagnostics and want to know how each tracks its own state, warms up, controls false alarms under peeking, and checks staged fits |
| [explanation/how-data-quality-checks-work.md](explanation/how-data-quality-checks-work.md) | you run `bank.check()` and want to know how findings are derived at zero extra runtime cost and why each issue degrades fits |
| [explanation/asynchronous-series.md](explanation/asynchronous-series.md) | you correlate series observed at different timestamps — why asynchronous sampling attenuates correlation (the Epps effect) and the two remedies |

## Contributing and internal docs

Maintainer and contributor documentation lives in [docs/contributing/README.md](contributing/README.md). That index covers the four top-level contributor guides (`EXTENDING.md`, `TESTING.md`, `RELEASE-READINESS.md`, and `WRITING.md`) alongside eleven contributor guides under `docs/contributing/`. For local build steps, pre-commit checks, and contribution conventions, start with [CONTRIBUTING.md](../CONTRIBUTING.md).

## Records

The plan, the design notes with their reasons, and the release history are indexed in [docs/records/README.md](records/README.md). A record holds a design's final state and why it is so, and not the discussion that led there.

## At the top of the repository

Five repository-level files sit at the project root alongside the README.

| document | what it holds |
|---|---|
| [`CHANGELOG.md`](../CHANGELOG.md) | release-by-release record of changes and rationale |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | local build steps, pre-commit tests, and contribution conventions |
| [`SECURITY.md`](../SECURITY.md) | private vulnerability reporting, supported versions, and security scope |
| [`CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) | Contributor Covenant version 2.1 as adapted here, plus private reporting contacts |
| [`llms.txt`](../llms.txt) | concise repository map formatted for coding agents |

## Section numbers

**Sections keep their original numbers even when a file is reorganized.** Code comments and records cite a record by section or entry ID, such as `docs/PLAN.md §4.4`, `E56`, and `C5`, so a number is never reused.
