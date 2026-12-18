<!-- kind: record -->
# Fixed row counts for warm-up and calibration: the audit (task 744)

The user, 2026-12-13: "Add a plan item to review all fixed row windows for
warmup or calibration to see if there is a better way to do it from first
principles." And the standing rule behind it, 2026-11-22: "Each time we need
to have an answer that checks for lack of convergence or similar problem
rather than fixing row counts."

*Status, 2026-12-15:* audit done, no model code changed. The replacements
worth doing are PLAN tasks 751 to 757 (section 5). This is also the list task
552 asks for. Task 587 (2026-11-28) did a first pass and built its Priority A
items: `garch`, `dcc`, `glm` and `expectile` starts and refits, the bin
warm-ups' edge-precision sizing, the evaluation tests' Kish degrees of
freedom and `bocpd`'s known-variance warm-up. Its full A/B list was not
written to a record, so this audit starts again from the code at
`rheon/main` 7b0bf5be0. Where an item here was one of 587's parked ones, it
is raised again on these terms.

## 1. Method and the yardstick

The search covered `crates/rheon-core`, `crates/rheon-polars` and
`python/rheon`, test files excluded. It looked at:

- every integer or float `const` whose name or docs read as a count of rows
  (`*_ROWS`, `WARM*`, `START*`, `PROBE*`, `MIN_*`, `*_CAP`, `HELD_*`,
  `BUF_*`; 246 matched, read one by one);
- every `default_*`, `*_or_default` and `resolved_*` function for a row-like
  setting, and every `unwrap_or(<number>)` in the spec layer;
- `warm_rows`, `refit_rows`, `window_rows`, `prior_rows`, `grace_period`,
  `warm_start`, `min_samples`, `start_rows`, `margin_warm_rows`,
  `bin_warm_rows`, and every Python keyword default that holds a number of
  rows;
- every model that withholds with `Reason::WarmRows` (31 files), checking
  what condition ends that wait;
- the spec layer's default `min_weight` for each model kind
  (`Spec::default_min_periods`).

Each count is sorted into one of three kinds:

- **user-set**: a keyword the user chooses, with a default. The rule allows a
  count the user picks. The audit still asks what the *default* stands in
  for.
- **fixed**: a count in code the user cannot move, or a default derived from
  a count with nothing behind it but a measurement on test streams.
- **not a warm-up**: a cost block, cadence or capacity that changes no output
  (bit-identical batching), or a structural size (a lag order, a tree's
  window). These are listed in section 4 so the next audit need not read them
  again.

For each fixed count, or default that works as one, the audit names the
condition the count stands in for and a guard that tests that condition.
`garch`'s start is the model to follow: a likelihood-ratio test against the
null model, the Newton decrement for convergence, and the parameters'
Fisher standard errors for localization. Tries double up to
`max_state_bytes`, and no row count decides. `gmm`'s start, `sarima`'s
start, `glm`'s adaptive refit (a leverage and Kish-count rule) and
`warmup.rs`'s scaler switch (a relative standard error from the rows' own
fourth moment) follow the same pattern.

**Ranking.** Two things set an item's rank. (T) How likely the count is tuned
to test data: high where its docs cite a seed grid or a measured share it
was picked to hit, and low where it falls out of a definition. (U) Its
effect on users: high where it is the default on a common model and decides
when output starts, or what the fit is, for every stream.

## 2. The ranked findings

| rank | where | what it guards | kind | the condition it stands in for | condition-based replacement | expected output effect | T / U |
|---|---|---|---|---|---|---|---|
| 1 | `crates/rheon-core/src/huber_refit.rs:109` `DEFAULT_REFIT_ROWS = 500`; `:114` `DEFAULT_REFIT_MAX_FEATURES = 100`; `:119` `default_refit_rows(k) = max(500, 10k)`, 0 past 100 features. Applied in `crates/rheon-polars/src/stream/model_cfgs.rs:1920` (`huber`), `:2033` (`quantile`), `:2193` (`sgd(loss="huber")`) | when the first rows' robust refit runs, and so when the one-pass warm-up's least-squares fit is replaced by the converged M-estimate (or quantile fit) | default of a user-set count (`huber_refit_rows`, `quantile_refit_rows`) | the buffered rows identify the robust fit: enough rows for its estimate to be localized, with no few rows deciding it | `glm`'s adaptive refit (`glm.rs:697` `ADAPTIVE_H_CUT`, `bulk_settled`): refit at each doubling of the buffer, bounded by `max_state_bytes`, and accept the first refit where IRLS has converged (it already stops by `converged`), the Kish count is at least `16 · edf` and no more than one row in 20 has a leverage above half the cut (under Huber weights, the weighted leverage of the IRLS's last pass). The 100-feature cliff goes, as it went for `glm` in 587. | the refit row moves on every default stream: earlier on clean, low-`k` streams, later on contaminated or wide ones. Every output after it moves past 5 ulps. Settled against statsmodels `RLM` and `QuantReg` on the buffered rows (`tests/test_second_opinion.py` already holds both) | high (500 was the user's pick from a 40-seed grid at 20% outliers: "18 of 40 / 10 / 3" off by 0.05 at 200 / 500 / 1,000) / high |
| 1b | `huber_refit.rs:136` `BIN_REFIT_ROWS_PER_BIN = 30`; `:140` `default_bin_refit_rows = max(500, 30·bins)`, applied at `crates/rheon-polars/src/stream/build.rs:1182` (`marginal(bin_stat="huber")`) | the same refit, per bin | default of a user-set count (`bin_refit_rows`) | each bin's M-location is localized | per bin, the M-location's own standard error (Huber's `E[ψ²]/E[ψ']²` over the bin's Kish count) under a stated fraction of the bin's scale, tried at doublings as in rank 1 | moves `marginal`'s Huber bins after the refit; oracle statsmodels' M-location per bin, as the existing study | high (30 per bin picked from a 50-seed spike study) / medium |
| 1c | `crates/rheon-core/src/robust.rs:598` `WARM_ROWS = 3.0` per coefficient; read at `robust/quantile_refit.rs:189` and in the refusal at `robust.rs:754` | below `3·k` rows the quantile refit is skipped (the warm-up's least squares stays), and a `quantile_refit_rows` under `3·k` is refused | fixed | the batch quantile fit is identified and stable: the design over the buffered rows is well conditioned beside the ridge, and no few rows determine the fit | the same leverage and Kish rule as rank 1 (the quantile fit's information is the design weighted by the sparsity, so the leverages are those of the weighted Gram), with the refusal replaced by a withhold that names the condition | refits on short, well-spread buffers that 3·k refuses today; none on ill-conditioned ones that 3·k lets through | high ("three was stable at every bandwidth and feature count tried") / medium |
| 2 | `crates/rheon-polars/src/stream/build.rs:955-961` `kmeans` `warm_rows = max(k, 500)`; `crates/rheon-polars/src/stream/model_cfgs.rs:1526-1532` `hmm` `warm_rows = max(k, 1000)` | the seeding buffer: every row is withheld (`below_warm_rows`) until it is full, then the centres or states are seeded from it once | default of a user-set count (`warm_rows`) | the seeded centres or states are identified: each holds enough weight for its mean (and covariance) to be localized, `k` of them are told apart from `k − 1`, and the seeding has stopped moving | `gmm`'s start (`crates/rheon-core/src/cluster/gmm.rs`, module docs, "The start"): seed at each doubling of the buffer (bounded by `max_state_bytes`, not the 256 MiB warm budget). Open when (1) each cluster's or state's Kish count is above the parameters it carries, (2) `k` beats `k − 1` by BIC by `delta_bic` and on held-out rows by a spent level, and (3) the new seeding scores the rows since the last try within `3p/n` of the last. For `kmeans`, use the spherical-Gaussian likelihood of the k-means objective; for `hmm`, the mixture likelihood its seeding already fits | the first row served moves, by a lot on well-separated data (often tens of rows, not 500 or 1,000), and so do the seeds. Oracle: scikit-learn `KMeans` and `GaussianMixture`, and `hmmlearn`, on the buffered rows | medium (round numbers, no study cited) / high (the default of two models; 1,000 rows withheld per group) |
| 3 | `crates/rheon-polars/src/spec.rs:3645` `default_min_periods`: `k + fit_intercept`, and `k + 1` at `:3637-3644` (`ew_cov`, `kmeans`, `micro`, `ew_class`, `holt`) | `min_weight` when the user gives none: the weight floor below which a row is withheld, compared with `n_eff` (the weight sum, rule 8) | default of a user-set floor | identifiability of a `k`-coefficient fit: at least as many independent rows as unknowns, and enough beyond that for the estimate to be usable | a floor on Kish's size `(Σw)²/Σw²`, not on `Σw`, as `ewridge`'s first-solve floor already is (`ewridge/warmup.rs`, `kish_floor_met`). Where a model has a per-row estimation variance (`rls`, `kalman`), add the noise gate `max_error_inflation = √2` that `ewridge`, `ar` and `vector_ar` default to. Today a stream of weights `1e-3` waits 1,000 times as many rows, and one of weights 100 passes on its first row | at unit weights without decay, none (Kish's size equals `n_eff`). Under decay, Kish's size is about half of `n_eff`, so withholding lasts about twice as long. *(Corrected 2026-12-16, review 2.2 C finding 2: the other way round. At unit weights and decay `λ`, `n_eff = 1/(1-λ)` and Kish's size is `(1+λ)/(1-λ)`, about `2 n_eff`, so the floor opens earlier; the user was told the right direction before the grant of exception 76.)* Under non-unit weights the floor stops depending on the weights' scale. Reopens task 116 D8 ("no default moves"), so **the user's decision**: the default's meaning under rule 8 changes | low (comes from the parameter count) / high (every regression model's default) |
| 4 | `crates/rheon-core/src/sgd.rs:591` `GAIN_DECAY` (a half-life of 100 stepped rows); `:680` `REST_WEIGHT = 108`; `:668` `AWAKE_ROWS = 100`; `:671` `PROBE_ROWS = 8`; the verdict at `:791` `q2 > 2q` | the stability gate: `sgd` withholds a target whose step gains say the fit diverges, `E[q²] > 2E[q]`, read as a point estimate over a 100-row memory | fixed | whether the step's mean-square contraction `E[(1 − q)²]` is below 1, known well enough to act on | a sequential test of the margin `E[q̂² − 2q̂] > 0`: withhold once the margin's lower confidence bound (its variance read from a third decayed sum, `Σq̂⁴`) passes 0 at a spent level, and serve once the upper bound falls below 0. The memory is then the model's own decay, or the undecayed sums under no decay, not 100 rows | fewer stable streams withheld near the bound (6-11% today at 0.77 times the bound) and a stated false-withhold rate. A rate past the bound is caught a few rows later. Moves only the withhold pattern. The rest schedule's counts (`REST_WEIGHT`, `AWAKE_ROWS`, `PROBE_ROWS`) only save time and should follow the test (rest while the upper bound is well below 0) | high (the half-life was set from measured withhold shares) / medium |
| 5 | `crates/rheon-core/src/cluster/kmeans.rs:496` `RADIUS_ROWS = 10`; `:500` `FAR_ROWS = 3` | a cluster's radius counts in the typical radius `R̃` (and so in the far cut and the split-merge) only after 10 rows; a merge places its freed centre on a far summary only if it holds 3 rows | fixed | the radius² is known to a stated precision; the far summary's mean is localized | a radius whose relative standard error `sqrt(2 / (p · n_kish))` (a `χ²_p` radius; with the measured tail, as `warmup.rs` reads it) is at most `WARMUP_PRECISION` (0.3). Ten rows give 0.45 at `p = 1` and 0.14 at `p = 10`, so today's count is loose at low `p` and strict at high `p`. A far summary whose mean's standard error is under a fraction of its distance from the centre | moves the split-merge rows on `kmeans` streams; oracle scikit-learn `KMeans` on the final partition | medium / medium |
| 6 | `crates/rheon-core/src/warmup.rs:128` `level_unsettled`: `(count − 1)·0.09 < 2`, about 23.2 rows | `sgd`'s target level warms up (the running mean stands in) until the target's spread is known to 0.3 | fixed, under the normal law | the target's spread is known to `WARMUP_PRECISION` | the feature switch's own rule, beside it in the same file: read the target's tail `κ` from its terms over the scaler's memory, and wait until `max(κ − 1, 2)/(n − 1) ≤ 0.09`. Today a heavy-tailed target, the usual case under `quantile` and `huber` losses, switches at 23 rows as a normal one would | heavy-tailed targets switch later; normal ones do not move | low (comes from the normal law) / medium |
| 7 | `crates/rheon-core/src/conformal_variants.rs:60` `DEFAULT_CONFORMAL_P_WINDOW_ROWS = 1000`, `:64` `MIN = 10`, `:82` `default_conformal_p_window_rows` | the ring `emit_conformal_p` ranks a row's score in | default of a user-set window | the scores the p-value should be exchangeable with: those inside the model's memory | under a row clock it is `10 · half_life` already. On an explicit clock with a finite `half_life` the default is 1,000 rows whatever the half-life: make it a clock window of `10 · half_life` (`conformal_p_window_size`, the clock-span ring that exists), capped by bytes as now. Under an infinite half-life the window is a state bound, not a warm-up: a conformal p-value is exact at any count, so keep 1,000 as the cap | moves `conformal_p` on explicit-clock specs with a finite half-life. *Task 756 found this already in place:* since task 584 (M18-9, 2026-12-01) `Spec::conformal_p_window` takes `Spec::conformal_p_default_span` = `10 h` (the grid's longest) on a clock column with a finite half-life, so the core function the audit read is reached on a clock column only under an infinite half-life. 756 added a test of it against the definition; no output moves | low / low-medium |
| 8 | `crates/rheon-core/src/margbins.rs:1896` `default_bin_warm_rows(B) = ⌈125 B² / 32⌉`; `crates/rheon-core/src/dependence.rs:124` `max(that, 5·B_x·B_y)` | the rows held before `marginal`'s and `dependence`'s bin edges are set | default of a user-set count (`bin_warm_rows`) | every edge's rank standard error within a quarter of a bin; Cochran's five rows per joint cell | the edge rule is from first principles, but it is counted in rows. Hold until Kish's size of the held rows meets `B²/(4ρ²)`, as its own docs say the precision follows. For `dependence`, replace Cochran's five with MI's own condition: the plug-in bias `(B_x − 1)(B_y − 1)/(2 n_kish)` below a stated fraction of the MI's standard error | none at unit weights without decay; later edges under uneven weights | low / low |
| 9 | `crates/rheon-core/src/kalman.rs:990` `PRIOR_ROWS = 3` | the noise `R` that sizes each standardized slot's prior `p0·R` comes from the median of the first three squared innovations, and is fixed after that | fixed | a noise scale large enough not to pin the filter (no process noise means a prior sized too small is never undone) | size from an upper confidence bound on the noise at the rows in hand, `Σe²/χ²_n(α)` over a median-of-means for robustness. It is available from the first observed row and conservative while few, so a small draw cannot pin the fit and no count is needed. Or keep re-sizing slots not yet corrected while the noise's relative standard error is above `WARMUP_PRECISION` | early predictions under `standardize` without `obs_var`; none with `obs_var` | low (the median of three tolerates one bad row) / low-medium |
| 10 | `crates/rheon-core/src/cluster/summary.rs:395` `START_ROWS = 5` | each feature's robust long-memory reference (the metric's floor) starts from the medians of its first 5 rows | fixed | a robust start: two rows at the input bound must not move it | a median-of-rows start is a breakdown choice, not a tuned count, so keep it. Optional: start from the first row and widen the reference's clip while its own relative SE is above precision | none expected | low / low |
| 11 | `crates/rheon-core/src/krls/scale.rs:822` `h_drift = n_kish.max(64.0)` | the half-life of the post-freeze scale-drift notice's EWMA | fixed floor | the drift EWMA's own noise at the threshold `scale_drift_factor` | the EWMA variance ratio's false-notice rate at the threshold, from the frozen scale's own Kish count: no floor | moves only when the one-time notice fires | low / low |

### What the ranking means for the work

Ranks 1 to 2 are the clear cases: defaults tuned on test grids (or round
numbers) that decide when output starts, or what the fit is, on common
models, and a model already in the code shows the condition-based form.
Rank 3 is the biggest change in reach but needs the user's decision. Ranks 4
to 6 are fixed counts tuned on measured shares, with a moderate reach. Ranks
7 to 11 are small.

## 3. User-set counts whose defaults are third-party conventions

The user chooses these, and their defaults match a reference library so that
library can serve as the oracle. They stay as they are. Each line names the
condition-based form, in case the user wants one as an option.

- **DDM / EDDM `drift_options["warm_start"] = 30`**
  (`crates/rheon-polars/src/spec/drift.rs:217`, river's default). DDM reads
  the error rate's normal approximation `p ± sqrt(p(1−p)/n)`, which is poor
  at small `n`; the warm start covers for that. Condition-based form: an
  exact binomial bound (Clopper-Pearson) on the rate, valid at every `n`,
  with no warm start. Could be an opt-in `drift_kind`; the default stays
  river's.
- **ADWIN `grace_period = 10`, `min_window_length = 5`, `clock = 32`**
  (`crates/rheon-core/src/drift/adwin.rs:122-130`, river's defaults; the
  same in `arf.rs:137`, `amrules.rs:272`). ADWIN's cut is a finite-sample
  Hoeffding bound valid at any width, so these counts only save time and
  match the reference. Keep.
- **Hoeffding trees `grace_period = 200`** (`python/rheon/_spec_tree.py:75`,
  `:365`), ARF and HAT `grace_period` 50 and `min_child_weight` 5
  (`crates/rheon-core/src/arf/regressor.rs:129-132`). The Hoeffding bound is
  valid at any count, and `grace_period` is how often a split is checked, a
  cost setting. Keep; river parity.
- **`holt(start="heuristic")`** (`crates/rheon-core/src/holt/ets.rs:177-220`):
  statsmodels' `_initialization_heuristic` (10 seasonally adjusted values,
  at most 5 seasons). Opt-in by definition; keep.
- **`garch` backcast `BACKCAST_ROWS = 75`, decay 0.94**
  (`crates/rheon-core/src/garch/fit.rs:25`): `arch`'s backcast of `σ²₀`,
  whose weight in the likelihood dies geometrically. Not a gate. Keep for
  `arch` parity.
- **`half_space_trees` `window_rows = 250`**
  (`crates/rheon-polars/src/spec/anomaly.rs:209`): river's tumbling window.
  The first window is withheld because the reference profile *is* that
  window: the model's structure, not a warm-up. Keep.
- **`eval`'s `min_samples = 30`** (`python/rheon/polars/eval.py:774, 1056,
  1317, 1451, 1842, 4588-4925`; `_eval_compare.py:1143-1215`;
  `_eval_classification.py:363`): Polars' name for a reporting floor.
  `diebold_mariano`, `clark_west` and `giacomini_white` already read
  Kish-effective Bartlett degrees of freedom (587, A11-A12), so their
  p-values are valid below 30. Condition-based form: report at any `n` and
  withhold only where the long-run variance is not positive. Better taken
  up under task 702, since 30 is a setting the user can move.
- **`gbdt`'s `sample_rows = 200_000`** (`python/rheon/polars/_gbdt.py:686`):
  the rows that set the histogram's bin edges. The same edge-rank precision
  as rank 8 would size it (`max_bin² / (4ρ²)`); user-set, and outside the
  online models. Keep.
- **`hmm` `prior_rows` default `d`** (`crates/rheon-core/src/hmm.rs:917`):
  the prior's strength in rows, the fewest that make a `d × d` prior
  definite (a Wishart's degrees of freedom). A prior, not a warm-up. Keep.
- **`kmeans` `BUF_CAP = 1000`** (`crates/rheon-core/src/cluster/kmeans.rs:805`):
  where the `first` seeding rule stops waiting for `k` distinct rows. This
  only matters on degenerate data. Condition-based form: stop waiting once
  the Good-Turing estimate of unseen mass (`n₁/n`, the share of rows seen
  once), the chance that the next row is new, falls below `1/n`. It would go
  with task 752.

## 4. Already condition-based, or not a warm-up

**Already condition-based** (checked; no count decides):

- `garch` / `gjr` / `egarch` / `figarch` and `dcc` starts
  (`crates/rheon-core/src/garch.rs:276` `MIN_START_ROWS = 1`, `:285`
  `default_garch_warm_rows`; `crates/rheon-core/src/dcc.rs:186`
  `DCC_WARM_ROWS = 64`, `:194`): the first try's size,
  `max(64, next_pow2(8·n_free))` with `64 > 4χ²₁(0.999)`, only places the
  first try. The LR test, the decrement and the Fisher-SE localization
  decide.
- `glm` and `expectile` adaptive refits (`glm.rs:702` and `expectile.rs:251`
  `ADAPTIVE_MIN_INIT = 16`, the first check at `max(16, 2k)` rows): the
  leverage and Kish rule decides, and the first check's place moves the
  accepted try by at most a factor of 2. `DEFAULT_GLM_REFIT_ROWS = 200` and
  `DEFAULT_EXPECTILE_REFIT_ROWS = 200` remain only for direct Rust callers
  and the byte-capped fallback. Worth folding into task 751's shared refit,
  so the three refits read one rule.
- `gmm` start (BIC plus a held-out Bayes factor plus the fit no longer
  moving), `sarima` start (Kish count against the parameters, `max_se`,
  the pair LR at a spent level), `bocpd`'s `warms_by_condition` (the prior
  scale's relative standard error), `pca` (the eigengap against the sampling
  error), `hawkes` (the noise gate), `krls` scale freeze (`scale_precision`,
  a jackknife over 8 to 16 dyadic blocks; 8 is the fewest the jackknife
  needs), `ewridge` / `ar` / `vector_ar` (the Kish first-solve floor and the
  noise gate), `warmup.rs`'s scaler switch for `sgd`, `pa` and `ftrl`, `kalman`'s
  per-slot sizing on a usable scale, `isotonic`, `tdigest`, `ddsketch`, the
  trees' and AMF's leaf identification, `spectral`, `corrchange` (each test
  at its exact finite-sample law, "with no least count"), `breaks` (Student
  `t` at the spread's Kish size from the first row), KSWIN's `stat_size`
  (calibrated from `alpha` and the effect size), `dependence`'s default
  bins (`5B² ≤ n_e`), and `ModelBank.check()`'s rules (Good-Turing, VIF
  tails, MacKinnon's finite-sample `τ_c(n)`).
- The spec-level `min_weight` defaults of 3 (`marginal`, `deco`), 1
  (`bocpd`) and 0 (the rest listed at `spec.rs:3546-3634`) are definitions:
  a correlation is not defined below 3 rows. Each model reports its own
  standard error from there.

**Not a warm-up** (a block, cadence or capacity, bit-identical or
structural): `ewcov/held.rs:7` `HELD_ROWS = 64`, `summary.rs:613`
`ACROSS_RUN_FROM = 8`, `window_moments.rs:65` `MIN_BLOCKS = 4`,
`marginal.rs:2880` `BATCH_ROWS = 256`, `ewm_moments.rs:262`
`EWM_MOMENTS_CLOCK_BLOCK_ROWS = 16`, `bank.rs:470` `PAR_MIN_ROWS = 4096`,
`solve.rs:673` `RECURSION_THRESHOLD`, `huber_refit.rs:1625` `GRAM_CHUNK`,
`DEFAULT_SOLVE_SHARE` (the solve cadence), `kmeans`'
`split_merge_every_rows = 100` and `update_every_rows = 1` (cadences),
`bocpd`'s `max_run = 10_000` (truncation), `corrchange`'s `n_perm = 200`
(a Monte Carlo count), the ADWIN `max_width` and HAT/ARF/ensemble widths
(state caps), `FIGARCH_TRUNCATION = 1000` (`arch`'s lag truncation),
`rcov`'s `iv_stride = 20` (a sampling stride; task 702's question if any),
`rcf`'s shingle fill (structural), `ar` / `vector_ar` lag fills
(structural), and every `min_samples = 1` / `0` in `python/rheon/polars/ops.py`
(Polars' own window semantics).

## 5. Tasks added

Each replacement worth doing is a PLAN task: 751 to 757. The costs below are
expected, not measured. Each task measures its own and states the state size
as a function of `k`, groups and window, beside today's, as the bounded-state
rule asks.

- **751** (rank 1, 1b, 1c; folds in `glm` / `expectile`'s first-check
  placement): one condition-gated, doubling refit for `huber`, `quantile`,
  `sgd(loss="huber")` and `marginal`'s Huber bins.
- **752** (rank 2, and `BUF_CAP`): `kmeans` and `hmm` seed by `gmm`'s
  condition start.
- **753** (rank 3): the default `min_weight` as a Kish-size floor, with the
  noise gate where a per-row estimation variance exists. The user's
  decision first.
- **754** (rank 4): `sgd`'s stability gate as a sequential test.
- **755** (ranks 5 and 8): `kmeans`' radius and far-summary counts as
  precision rules; bin warm-ups held to Kish's size.
- **756** (rank 7): `conformal_p`'s default window on an explicit clock with
  a finite half-life as a clock span. Already so since task 584 (M18-9):
  the audit read `default_conformal_p_window_rows` and not the spec layer
  that bypasses it. 756 tested it against the definition and corrected the
  core docs that misled the audit.
- **757** (ranks 6, 9 and 11): the small seeds, `sgd`'s target-level tail,
  `kalman`'s prior noise and `krls`' drift floor, each against its oracle.

Rank 10 (`START_ROWS`) is kept: it is a breakdown choice, not a count
standing in for a condition.
