## [Unreleased]

### Changed

- **`dist_fit`'s t and skewed t judge convergence by the trusted-share
  decrement**, the guard the GED, Johnson's SU and the normal inverse
  Gaussian already use (PLAN 584-pre), with the GED's two fixes: the trusted
  rows' curvature moves with the fit, and a row whose update stalls takes the
  location score of its first-order condition. Their old check, a surrogate
  that carried every row's score to the fit by the curvature at the fit the
  row was learned at, called a fit converged where the exact decrement of
  every learned row was beyond three times the noise bound: on Cauchy
  streams, 9 checks of 1,428 for the t and 19 for the skewed t, where the
  new guard calls none (over 15 scenarios and 10,710 checks a family, it is
  beyond the bound on 1 and 6). The price is rows withheld on the way in:
  the start trusts no row, so a fit reports once the rows learned since it
  hold half the weight, and again after each far move. Over the same checks
  the share converged went from 92.1% to 90.2% (t) and 82.8% to 78.7%
  (skewed t), the exact decrement at or under the bound on 98.9% and 88.2%.
  Near the skewed t's bound of the skew the share withheld about doubles
  (df 5, half-life 1,500: 11.5% at `lambda` 0.9, 42.2% at 0.98, against
  6.1% and 26.0%), and a fit in a slowly moving tail can wait a long time
  after a re-anchor (one test stream: rows 650 to 1,096 withheld at an exact
  decrement 0.19 to 0.30 of the bound).
  Only rows' withheld status moves, and with it every field of the rows
  that change status; the fit itself does not move. The state of each t
  target grows from 120 to 152 bytes, of each skewed-t target from 168 to
  208. Under the other families nothing moves. Moves: `dist_fit.loc_*`,
  `dist_fit.scale_*`, `dist_fit.df_*`, `dist_fit.lambda_*`, `dist_fit.q*`,
  `dist_fit.es*`, `dist_fit.pit_*`, `dist_fit.log_score_*`,
  `dist_fit.withheld_reason_*`.

- **`dist_fit`'s convergence check seeks the sample's maximum inside the
  parameters' bounds** (WAVE-19). A shape parameter was held only when it
  sat exactly on its bound with its score pushing out; a row that left it a
  hair inside (the t's `df` at 1.0015 on a tail past Cauchy's) had the
  decrement count the unbounded step far past the bound, 94 times the noise
  bound where scipy's bounded maximum gained 0.98 of it. Now a step that
  would cross a bound is held there and the rest re-solved; inside the box
  the check is the old one to the bit. Over 11,424 checks a family against
  the exact decrement in the box, the t converges on 10,235 (10,204 before)
  and the skewed t on 10,089 (9,285), none beyond three times the bound
  either way; the skewed t gains most on Cauchy streams (163 of 714 checks
  converged to 531). Johnson's SU moved on 147 of 143,541 checks in the
  tests, the GED and the NIG on none. Only rows' withheld status moves, and
  with it every field of the rows that change status. Moves:
  `dist_fit.loc_*`, `dist_fit.scale_*`, `dist_fit.df_*`,
  `dist_fit.lambda_*`, `dist_fit.nu_*`, `dist_fit.gamma_*`,
  `dist_fit.delta_*`, `dist_fit.a_*`, `dist_fit.b_*`, `dist_fit.q*`,
  `dist_fit.es*`, `dist_fit.pit_*`, `dist_fit.log_score_*`,
  `dist_fit.withheld_reason*`, `dist_fit.settled_frac`.

- **`emit_breaks` takes an explicit `breaks_half_life=inf` beside a kind
  that decays nothing** (PLAN 584; review 2026-11-29, §3). `break_wald`
  compares a fit at the breaks' memory with one at four times it; at an
  infinite memory the two are one fit and the statistic is 0/0, so it is
  null, as it already was under `half_life=inf` on a kind that decays. Beside
  `sarima` or `garch` an explicit `inf` was refused too, which left the
  CUSUMs run once (Brown, Durbin and Evans' test) unreachable there. One
  rule now holds for every kind: an infinite memory the spec wrote keeps a
  null `break_wald` beside its CUSUMs; an infinite memory that is only the
  kind's nature (no `breaks_half_life` given) is still refused, and the
  refusal names both ways out. Held by `cusum · sqrt(r)` equal to the running
  sum of the studentized residuals before each row on `sarima`.

- **`rp.ops.ewm_profile`'s harmonic variance is null where the fit has no
  freedom left at the row's phase** (PLAN 584-tr; the trade-off review of
  2026-11-29, item 4). With as many rows as terms, or with a phase held by
  one row while the others' weight has decayed away, the fit passes through
  the rows that weigh at the phase, and the variance there is 0 whatever the
  noise: rounding decided between a read of about `1e-19` and a null, and
  13 of 40 reads of a state fixture's stream differed between macOS and
  Windows. The fit keeps `G₂ = Σ (w d)² z zᵀ` beside its Gram, and the
  variance and standard deviation are null where `c(φ) = 1 − zᵀ G⁻¹ G₂ G⁻¹
  z`, the share of the rows' noise variance the variance keeps (its mean
  is `c(φ) σ²` under rows of equal noise: 0.6266 against `c = 0.6270` over
  20,000 draws), is within `1e-12` of 0. On a bin's indicator basis `c` is
  `(V1² − V2) / V1²`, so this is the bucket form's rule that a bin one row's
  weight fills reads no variance. A rule on the row count reads two of the
  review's four cases: four rows a third of the period apart, read at a
  phase one of them holds, and a fourth row of weight `1e-30`, whose read
  was `5.6e-16`. `c(φ)` is `1 − Σ aᵢ²` for the fit's weights at the phase,
  which sum to 1, so it is below 0 where the fit reaches across a gap
  between its rows; such a read is not 0 by construction and is kept. A
  mean, and the bucket form, do not move. Moves: an
  `ewm_profile` variance or standard deviation with `harmonics`, null at a
  phase whose fit has no freedom (none was in a release).

- **The names added since 2.0.0 follow one grammar** (PLAN 589; the user,
  2026-11-29). None of them was in a release, so none is read under its old
  name. Parameters: `ops.invert`'s `xtol`/`rtol` are `abs_tol`/`rel_tol`
  (Polars' `is_close` words); `ddsketch`'s `alpha` is `relative_accuracy`;
  `realized`'s `lm_confidence=0.99` is `lm_alpha=0.01`, the test's
  significance; `garch` and `dcc`'s `start_rows`/`start_span` are
  `warm_rows`/`warm_span`, and `dcc`'s `margin_start_*` are `margin_warm_*`
  (the withheld reason was already `below_warm_rows`); `dcc`'s `a`, `b`, `g`
  are `alpha`, `beta`, `gamma`, and its `coef` fields `coef_alpha`,
  `coef_beta`, `coef_gamma`; `garch`'s `max_horizon_work` is
  `max_forecast_work`; `glm`'s `step_cap` is `max_step`;
  `ModelBank.vector_ar`'s `periods` is `steps`; `bandit`'s `l2` is `ridge`
  and its policy `"eps_greedy"` is `"epsilon_greedy"`;
  `hoeffding_tree_classifier`'s `leaf_prediction` words are `"majority"`,
  `"naive_bayes"` and `"adaptive"` (default), where they were `"majority"`,
  `"nb"` and `"nba"`; `ops.bspline`'s `extrapolate` is `extrapolation`;
  `ops.interactions`'s `cols` is `inputs`; `eval.diebold_mariano`'s `hln` is
  `harvey_correction`. Output fields: `garch` and `dcc`'s `variance_<t>`,
  `variance_h<h>_<t>` and `variance_sum_h<h>_<t>` are `var_<t>`,
  `var_h<h>_<t>` and `var_sum_h<h>_<t>`; `garch`'s `std_resid_<t>` is
  `zscore_<t>`; `gmm`'s `log_density` is `loglik` and its `membership_<j>`
  `p_<j>`; `bandit`'s `prob` is `p_arm`; `spectral`'s `power_<t>_p<i>` is
  `power_p<i>_<t>`; `emit_target_weight`'s `weight_<t>` is
  `weight_sum_<t>`; `power_variation`'s `n_<t>` is `n_kish_<t>` (Kish's
  effective count, which a term may not be named); the withheld reason
  `input_negative` is `feature_negative`. Defaults: `bandit`,
  `half_space_trees` and `random_cut_forest` take `seed=None`, which is 0,
  as `kmeans`, `hmm` and `gmm` do; `gmm` writes `reg_covar=1e-6`,
  `delta_bic=10.0`, `n_init=1`, `max_iter=100` and `tol=1e-3` in its
  signature; the resolved `gmm` covariance reads `"full"`. `ar(select=)`
  gains `"hqic"`, as `vector_ar`'s. The API snapshot lists each
  `drift_options` key by `drift_kind`. A state a kept schema holds names a
  renamed `garch` or `glm` setting by its old key and loads under the new one.

- **Adaptive first-principles start and refit gates replace fixed row windows in
  `garch`, `dcc`, `glm`, and `expectile`, alongside principled warmups, Kish
  `df_NW`, and zero-weight gating across binning, changepoints, trees,
  conformal, and `rp.eval`** (PLAN 587):
  - **`garch`, `gjr`, `egarch`, `figarch`, and `dcc`**: lowered the minimum
    start floor from 50 to 1, extended α = 0.001 expected Fisher-information
    standard-error localization (including exact Student-t Fisher information
    and variance-targeting ARMA(1,1) SE) alongside LR and Newton decrement, and
    replaced the fixed 2,000-row (`garch`) and 500-row (`dcc`) defaults with
    adaptive doubling gated on quadratic-basin RPEM handoff Fisher/Bollerslev–Wooldridge
    sandwich SEs bounded by `max_state_bytes` (explicit `warm_rows` and
    `warm_span` unchanged).
  - **`glm` and `expectile`**: removed the fixed `max(200, 10*k)` refit
    default and the hard `k > 100` cliff in favour of adaptive doubling batch
    IRLS refits gated on Kish effective sample size / leverage
    (`max_i h_i <= 1/16`) and `max_state_bytes` (improving `glum_twenty` by
    30–52% across all 24 metrics and `canonical_links.twenty_features` by 56%).
  - **Bin warmups, `bocpd`, trees, conformal, `rp.eval`, and `ModelBank.check()`**:
    `dependence` derives `bin_warm_rows = max(ceil(62.5 * max(B_x, B_y)), 5 * B_x * B_y)`;
    `marginal` derives `bin_warm_rows = ceil(62.5 * B)` (bit-identical `1,000`
    at default `bins = 16`); `bocpd` `KnownVariance` warms in 2 rows independent
    of dimension `d`; `hoeffding_tree_classifier` and `hoeffding_tree_regressor`
    skip cap rechecks when 0 leaves are capped and scale cadence by
    `ceil(grace_period) * max(1, n_active_leaves)`; `conformal_p_window_rows`
    scales to `ceil(10 * h)` under finite row-clock `half_life`;
    `diebold_mariano`, `clark_west`, and `giacomini_white` gate HAC degrees of
    freedom and `min_samples` on Kish `n_eff` under `half_life`; `metrics`,
    `interval_metrics`, and `pinball` exclude zero-weight rows from
    `min_samples` and `ssc`; and `ModelBank.check()` uses MacKinnon finite-sample
    critical values down to `n = 25` and a 5% Lasso solve-failure rate.

- **Pre-release parameter naming consistency across unreleased post-2.0.0
  APIs** (PLAN 588): renamed 15 unreleased parameter surfaces for cross-library
  consistency without touching any stable 2.0.0 parameter:
  `rp.stream.merge(by -> group)`; `rp.ops.stl`/`mstl(window -> window_rows)`;
  `CommonKwargs` `feature_ks_window`/`feature_ks_recent` →
  `feature_ks_window_rows`/`feature_ks_recent_rows`; `rp.spec.realized`
  `lm_window` → `lm_window_rows` and `lm_beta` → `lm_alpha` (the significance, one minus the old confidence);
  `rp.spec.kalman` `alpha`/`beta`/`kappa` → `ukf_alpha`/`ukf_beta`/`ukf_kappa`;
  `rp.spec.huber(huber_norm -> norm)`; `rp.spec.ewm_moments(se -> emit_se)`;
  `ModelBank.vector_ar(stderr -> se)`; `rp.ops.ewm_profile(offset -> origin,
  buckets -> bins)`; `rp.corr.epps_invert(L -> lags)`;
  `rp.eval.classification_metrics`/`reliability_bins(n_bins -> bins)`;
  `rp.ops.bspline`/`natural_spline`/`hinge(col -> input)` and
  `interactions(sep -> separator)`; `rp.spec.hmm`
  `covars_prior`/`covars_weight` → `covariance_prior`/`covariance_weight`;
  `rp.spec.hoeffding_tree_regressor(min_samples_split -> min_child_weight)`;
  and `rp.spec.spectral` splitting `scaling="lomb_scargle"` into
  `method: Literal["dft", "lomb_scargle"] = "dft"`.

- **The window operators live in `rheon.polars.ops` alone; the root names
  2.0.0 exported are deprecated** (PLAN 579; the user, 2026-11-24).
  `rp.ewm_mean`, `rp.ewm_quantile`, `rp.ewm_rate`, `rp.ewm_std`,
  `rp.ewm_sum`, `rp.ewm_var` and `rp.increment` still work, each issuing a
  `RheonDeprecationWarning` that names its new path, `rp.ops.ewm_mean` and
  the rest, and each gives the same expression as before; the next major
  release removes them. They leave `rheon.polars.__all__`, so
  `from rheon.polars import *` no longer brings them. `rp.rewm_mean`,
  `rp.rewm_sum` and `rp.rewm_rate` still refuse the call, now naming
  `rp.ops.ewm_mean(..., reverse=True)` and the rest. The operators added
  since 2.0.0 are in `rp.ops` only: `rp.ops.cross_mean`,
  `rp.ops.cross_quantile`, `rp.ops.cross_rank`, `rp.ops.cross_ref`,
  `rp.ops.cross_std`, `rp.ops.ewm_moments`, `rp.ops.ewm_profile`,
  `rp.ops.rolling_max` and `rp.ops.rolling_min`, as `rp.ops.tick_sign`,
  `rp.ops.run_length` and the clock operators already were. An operator's
  error message names it by its `rp.ops` path.

- **`deco`'s `rho` reads the equicorrelation: the ratio of the weighted
  means** (PLAN 551; the user, 2026-11-22: "Replace rho with the ratio").
  The row's estimate `u`, Engle and Kelly's eq. 20, is a ratio over one row
  and reads toward 0 whatever the half-life or the number of series (1/3 at
  a true 0.6 for two series, 0.41 for many). `rho` was its EW mean, or the
  linear recursion on it targeted at that mean with `alpha + beta < 1`, so
  it settled at `E[u]`: two-thirds of the truth, a bias of this library's
  two departures from the paper, whose maximum-likelihood fit of the
  intercept and of `alpha + beta` rescales `u`. `rho` is now `EW(A)/EW(V)`,
  `A` the row's mean off-diagonal product and `V` its mean square (between
  blocks `EW(C)/sqrt(EW(V_A) EW(V_B))`): the weighted Gaussian
  maximum-likelihood estimate over the window, held to scipy's to 6.6e-9.
  Under `"linear"` it is the DCC recursion of `Q` averaged to two scalars,
  `N` and `D`, held to the full `n x n` recursion to 1e-11 and within
  2.7e-3 on average of the paper's eq. 7 on it. On five series alternating
  0.2 / 0.6 it settles at 0.198 and 0.607 where it read 0.130 and 0.381; on
  ten series alternating every 1,200 rows its error falls from 0.171 to
  0.098 (`"ew"`) and from 0.162 to 0.074 (`"linear"`), and to 0.105 and
  0.089 under t-tails of 4 degrees of freedom. After a step it reaches the
  midpoint between the two levels in one half-life, as an EW mean does: a
  median of 99.5 rows at a half-life of 100, where the old level, settling
  short of the truth on both sides, read 95. The level learns from a row
  only once the standardizer's weights hold a Kish size above 5, where a
  standardized row's fourth moment exists, and while no level has a value
  `withheld_reason` reads `below_warm_rows`; a half-life under 1.71 rows
  never learns. `u` does not move. A state saved by 2.0.0 or earlier
  switches to the ratio on load with its level restarted, since the sums
  the ratio needs are not in it: its standardizer, `u` and `weight_sum` go
  on as saved, and the level starts empty and relearns from the next rows
  under the same warm-up, `rho` null and `withheld_reason` `below_warm_rows`
  until it has a value. Moves: `deco.rho*`, `deco.loglik`,
  `deco.coef`, `deco.withheld_reason`.

- **`corrchange`'s monitor and sequential tests hold their level at every
  span length and correlation** (PLAN 553). Both papers' statistics compare
  a correlation of a span's or a period's first few rows with a reference,
  and a correlation of two rows is `±1` whatever the data: Wied, Krämer and
  Dehling's monitor flagged 26% of stable spans of 100 rows at a
  correlation of 0.9 and 41% of spans of 8 rows at 0, and Wied and
  Galeano's detector 23% to 33% of stable cycles at `boundary_gamma = 0.45`
  and a correlation of 0.6, at every history up to 1,000 rows, each at a
  nominal 0.05. (1) `kind="monitor"` is the linear form of the same test,
  the CUSUM `max_j |Σ_{t≤j} ξ_t| / (√T·D̂)` of the delta-method series `ξ`
  their proof reduces the statistic to, against the Kolmogorov quantile
  less `0.5826/√T` (a maximum over `T` rows, where the quantile is of a
  supremum): measured at 0.006 to 0.046 of stable spans in every cell of 8
  to 1,000 rows, Gaussian, `t_5`, GARCH and both scales doubling, and power
  0.42 / 0.83 for a jump from 0.5 to 0.7 at 200 / 500 rows. The same CUSUM
  of `x̃² − ỹ²` is read beside it: where the two columns' scale ratio
  moved, which takes `ξ` off its null law (0.93 of spans of 1,000 rows
  flagged at 0.9 with one scale doubling, nothing else moving), the flag
  is withheld, null, and `withheld_reason` names it `scale_ratio_moved`, a
  new reason, last in precedence. (2) `kind="sequential"` compares the
  monitored rows' correlation with the history's on Fisher's scale, each
  at its own variance: `((k − 3)/√(m − 3))·|atanh ρ̂_k − atanh ρ̂_h|·(1 −
  ρ̂_h²)/D̂` against Wied and Galeano's boundary at `b = (k − 3)/(m − 3)`,
  and their critical value at the period's information `(K − 3)/(m − 3)`
  (unchanged where `monitor_rows = window_rows`): 0.047 to 0.083 of stable
  cycles at every `boundary_gamma`, histories of 50 to 1,000 rows, Gaussian
  and GARCH; heavy tails at a short history are left, 0.121 at 50 rows of
  `t_5`. The first three monitored rows report nothing, as the first did;
  `monitor_rows` is at least 4 between pairs (2 under `scalar`), since a
  shorter period could report nothing. (3) No least count of rows is
  added: a span or history too short for a verdict is tested and cannot
  flag, by the statistic's own bound. Every number is held against its
  third-party pieces: statsmodels' `breaks_cusumolsresid` and
  `S_hac_simple`, numpy's `arctanh` and the information scipy's `pearsonr`
  puts on Fisher's `z`, and scipy's exact `permutation_test` for the window
  kind's `perm_block`. A state saved by an earlier build loads as it was
  and goes on under the new statistics; what it keeps of the old ones is
  where they flagged (the count since the last flag, and a sequential
  cycle's start). The new reason is a new category of every model's
  `withheld_reason` Enum, every value as it was. Moves: `corrchange.stat`,
  `corrchange.crit`, `corrchange.flag`, `corrchange.since_flag`,
  `corrchange.since_change`, `*.withheld_reason`.

- **`rp.stream.with_windows(..., save_state=...)` returns the newest
  stamp's rows** (PLAN 567). At the end of the whole input, the windows
  looking back that waited on the last stamp (under `closed="right"` or
  `"both"`) were held in the state and came out with the next run. A run
  resumed on an input that starts at that stamp is refused, so no row can
  join them: they are now read as they stand, and the rows whose windows
  have all resolved leave with this run, the last stamp's included. Only the
  rows with a window looking ahead still open are saved. One run equals any
  split into saved runs, to the bit, at every split point between stamps;
  the windows state's format is unchanged. With `group` the refusal needed
  no extension: the stream's clock refuses a row at any group's last stamp
  that follows a later row, as a step back. A run that the slice `head(n)`
  stopped holds its rows as before.
- **A zero-weight row leaves the clock where it was**, in the wording of
  the docs: the `weight` parameter's, `embargo`'s, `rows_zero_weight`'s and
  two Notes said it advanced the clock. The behavior is as it was.

- **`skip_learned` (and `--skip-learned`) keeps a row one spec has not
  learned** (PLAN 566). A row was kept only if every spec that reads a
  clock had it after its group's last clock, so one spec's tie at its last
  clock dropped a row that another spec, grouping differently, had not
  learned, though the bank takes that row. A row is now dropped when any
  spec has it strictly before its group's last clock, and kept when at
  least one spec has it after, in a group it has not seen, or on a null
  clock. A row of weight 0 at a last clock is kept too, unless a spec
  learned it at a positive weight there: it learns nothing and counts in no
  clock, so the predict rows of `rp.stream.embargo` survive a resume. A
  spec that has already learned a kept row learns it again, the cost of one
  list of rows for every spec. A row that was kept is still kept.

- **`bocpd` takes its hazard in rows or on the clock** (PLAN 547).
  `hazard_rows` is the expected rows between changepoints, `H =
  1/hazard_rows` the chance of a break after each row of positive weight on
  any clock: Adams and MacKay's hazard, per observation, and the default
  (250) where neither is given. `hazard` is now a clock parameter like every
  other: the expected clock time `τ` between changepoints, rows without a
  clock, the column's units on a numeric clock, a duration on a temporal
  one, the step of `dt` into each row carrying the chance `1 − exp(−dt/τ)`
  of a break before the row is read, a row of weight 0 in no step. A
  duration `hazard` reads as it did. A number `hazard` read as rows on
  every clock; for that reading, give `hazard_rows` (the builder's default
  now writes neither, so a spec that gave no hazard is unchanged). A number
  `hazard` without a clock or on a numeric one is now the clock form: on
  steps of one unit it is the per-row form at `hazard_rows = 1/(1 −
  e^{−1/τ})`, `run_mode` the same, `run_mean`, `loglik` and the predictive
  means to rounding (5e-14 measured), and `p_change` read without the mass
  the per-row form leaves at `r = 0`, `p_rows = H + (1 − H)·p_clock`; on
  irregular steps the gaps enter. A number `hazard` on a temporal clock is
  refused as every clock parameter's plain number is, and `hazard` beside
  `hazard_rows` or `hazard_col` is refused (a column falls back to
  `hazard_rows`). A state file a release wrote reads its number `hazard`
  as `hazard_rows`, which it meant, and loads beside the builder's default
  spec as before. Moves: `bocpd.p_change`, `bocpd.run_mode`,
  `bocpd.run_mean`, `bocpd.loglik`, `bocpd.pred_*`.

- **Every state file is written in one envelope** (PLAN 542). A bank's
  state, a window run's, a `rp.stream.refresh_time` run's and the new
  pipeline checkpoint are each a MessagePack map whose first three entries
  are `magic` (`"rheon-state"`), `kind` (`"bank"`, `"windows"`,
  `"refresh_time"` or `"checkpoint"`) and `version`, and whose last is the
  xxh3 checksum of every byte before it. A load reads the three from the
  file's first bytes before decoding anything, so a file of another kind is
  refused by name ("these bytes are a with_windows run's state, not a model
  bank's state") and a newer one by its number. The schema moves 71 -> 72
  (`rheon.schema_version()`; no model's state moved), a window run's state
  11 -> 12, and a `refresh_time` state 1 and 2 -> 3, which gains the
  checksum and names its clock's kind `clock_kind`. Every file saved before
  loads as it did, to the bit, and saves the new form: a bank file of schema
  61 to 71, a window run's state of version 9 to 11, and a `refresh_time`
  state of version 1 or 2. A bank's JSON export (`write_json`) carries the
  same head: its `magic` reads `rheon-state` where it read
  `polars-online-bank`, and `schema_version` is `version`.

- **A window run's state is no longer unstable** (PLAN 542). Its file loads
  in every later release, as a bank's does, with frozen states of every
  version held to their loaders; the formula tree inside a window run's
  state or a bank's is promised with it. `with_windows` with `load_state`
  or `save_state`, and `ModelBank.save`, `save_bytes`, `write_json`, `load`
  and `load_bytes` of a bank holding a formula target, no longer issue
  `UnstableWarning` under `RHEON_WARN_UNSTABLE=1`. A formula target's
  written form in a TOML config stays unstable, and the command line's
  notice now names the TOML file alone.

- **The build and development py-polars moves 2.0.0 -> 2.1.0** (task 540).
  The declared range `>=1.37.0,<3` is unchanged: rust `polars` 0.55.2 and
  `pyo3-polars` 0.28.0 are still the newest crates, and the wheel's own copy
  of Polars never meets the user's. `docs/VALIDATION.md` is regenerated on it.
- **A row of weight 0 counts in no clock, on every model** (hard rule 9;
  the user, 2026-11-21: "the next row should decay as if they were not
  present"). Such a row is still predicted, as `predict` predicts it from
  the rows before it, but no model sees it: the next row steps from the
  last row that weighed more than 0, so it is one step on a row clock, one
  gap under `gap_cap`, and one session change or step back for the session
  and step-back rules; no model, window, diagnostic, readiness wait, `coef`
  cadence or row held under `embargo` or `label_clock` counts it, and
  `weight_sum` does not decay over it. Before, the row was stepped at
  weight 0 and every memory decayed over its step, which moved every later
  row of every model that decays: on a row clock by a step of its own, on
  a time clock by the rounding of `λ^a·λ^b` against `λ^(a+b)` where no cap,
  session or window intervened, and by a whole capped step where one did.
  A zero-weight row that steps back is no longer refused or restarted on,
  and one at a session change takes no session's rule. Under `embargo` and
  `label_clock` it releases the held rows whose wait it has seen out before
  it is scored, and is held for nothing and counts in no `max_held_rows` or
  `labels_missing`, where it was held and learned as a step. Without
  `coef_every`, `coef` sits on the chunk's last row of positive weight. The
  data summary still counts the row (`rows_processed`, `rows_zero_weight`,
  the clock's range), and the window formula kinds, which take no weights,
  read every row as Polars' `ewm_mean_by` and `rolling_*_by` do. `audit`
  counts nothing of such a row, its clock step included, and `hawkes`
  keeps no carry of its own (its state is 8 bytes shorter). Measured by
  `scripts/compare_outputs.py` against the build before (arm64, polars
  2.0.0; 20 kinds, 8,000 rows, 3 groups, chunks of 700, gaps past the cap,
  a save and load): a stream with no row of weight 0 moves 0 ulps on every
  field; with 0.5% of the rows at weight 0, each fit field moves where it
  moves by a median 2 to 8 ulps and at most 5.8e-11 relative (`huber`), and
  `weight_sum` and `settled_frac` by up to 0.15 relative where a zero-weight
  row sat in a gap past the cap; `ewridge` and `rls` on the smoke stream by
  up to 1.1e-2 and 7.8e-2. On a row clock the moves are of the order of the
  weights themselves. A state saved by an earlier build after rows of
  weight 0 loads and goes on under the new rule, from the clock those rows
  left (rule 5's twenty-fifth exception: on a time clock its fits within
  3.4e-15 of a fresh run and `weight_sum` within 0.30, on a row clock its
  fits within 0.31). `seqtest` moves only through the residuals it
  compares: where two models' absolute residuals nearly tie, the moved
  residuals can change which is smaller, and the win then counts on the
  other side, so both win counts move by one and the leading side's
  e-value moves from that row on (in the release workload, `kalman`
  against `ridge`, whose residuals move from the zero-weight row 51 on:
  row 158's `|resid_b| - |resid_a|` was 8.5e-4 and is now -1.2e-3, and
  row 248's flips too). Moves: `bocpd.*`, `corrchange.*`, `deco.*`,
  `ew_class.*`, `ew_cov.*`, `ewridge.*`, `ftrl.*`, `glm.*`, `hawkes.*`,
  `hmm.*`, `holt.*`, `huber.*`, `kalman.*`, `kmeans.*`, `lasso.*`,
  `marginal.*`, `micro.*`, `pa.*`, `quantile.*`, `rcov.*`, `rls.*`,
  `seqtest.log_e_*`, `seqtest.wins_*`, `sgd.*`.
- **`hmm` under `covariance_type` `"full"` and `"diag"`, in a model that
  learns, forgets each state's covariance toward a prior,** where it kept a
  ridge that decayed with the state's data (stabilized forgetting, Kulhavý
  and Zarrop, 1993): a state reads `(W·M + P₀·diag(ψ))/(W + P₀)` after the
  row's decay, with `ψ` the features' pooled within-state variance and
  `P₀` the new spec option `prior_rows`, the number of features by default.
  A state that wins no rows for a while reads a broad density near
  `diag(ψ)`, where it collapsed onto its first row back: on simulated
  streams a regime absent 20 to 500 half-lives was recovered in 136 of 144
  `full` runs where 60 were (`diag`: 136 where 108), and three ways the
  ridge went NaN are gone (a constant feature, a feature that sticks, long
  gaps at 13 features or more). With no decay it is scikit-learn QDA's
  `reg_param = P₀/(W + P₀)` toward `diag(ψ)`. From 13 features the factor
  form moves its prior back by one factorization when it drifts 1/16 from
  its target (a posterior within 0.009 of the exact recursion). With
  `means` and `covs` given, each state's prior is the covariance it was
  given, rescaled as the rows' variances move: where the regimes differ in
  correlation alone a learning filter's share in the true state is 0.976,
  where it was 0.948.
  `precision_prior` stays required: the ridge under `"tied"` and with
  `learn = False`, and elsewhere only where every `ψ` is 0. Schema 70: a
  state saved earlier loads with a prior seeded from its moments and goes
  on under it, not as the old build would. Moves: `hmm.filtered_state*`,
  `hmm.predicted_state*`, `hmm.state`, `hmm.loglik`, `hmm.coef`.
- **`ModelBank.skip_learned` and the command line's `--skip-learned` refuse a
  spec with `session` or `restart_after_step_back` unless the caller
  declares that the clock runs on,** by `skip_learned(frame,
  clock_runs_on=True)`, `--clock-runs-on`, or the config key
  `clock_runs_on = true`. They keep a row whose clock is after its group's
  last one, which is right only where, within a group, the clock never goes
  back. Those two settings let it start again lower, at a session change or
  a large step back. On such a stream the rule dropped the next session's
  unlearned rows (0 kept of 300 on three days whose clock restarts daily)
  and kept learned ones, and the bank took them without a word. The input
  and the state cannot tell that stream from one whose clock runs on across
  sessions, where the rule is exactly right, so the caller says which. A
  call that was right before, under those settings, now needs the argument.

### Added

- **`dist_fit`: an online distribution fit per target** (PLAN 558). The
  family is `"normal"` (the weighted mean and variance), `"t"` (Student's t,
  with `df_<t>`) or `"skewt"` (Hansen's skewed t, with `df_<t>` and
  `lambda_<t>`), `"ged"` (the generalized error distribution, with
  `nu_<t>`), or `"johnsonsu"` (Johnson's SU, with the skew `gamma_<t>` and
  the tail `delta_<t>`, its shape identified by the one-sided score test of
  the normal on the target's weighted skewness and kurtosis), or `"nig"` (the
  normal inverse Gaussian, with scipy's `a_<t>` and `b_<t>`, its quantiles
  and shortfalls by quadrature, its checks Johnson's SU's). Each row reports `loc_<t>` and `scale_<t>`, the quantiles
  `q<level>_<t>`, the lower-tail expected shortfalls `es<level>_<t>`, and the
  row's own `pit_<t>` and `log_score_<t>`, all from the fit before the row. A
  target the fit cannot yet report names its reason in `withheld_reason_<t>`
  (`no_weight`, `min_weight`, `degenerate_variance`, `not_converged`,
  `shape_unidentified`). A value of a fit that reports but is past the float
  range (the t's shortfall at `df` 1, where the tail has no mean; a quantile
  at a level so near 0 or 1 that it overflows; the log score of a value so far
  out on a thin tail that it is below the most negative double) is null, the
  row's other values report, and the target's reason is `infinite`, so such a
  value is told from a fit withheld (PLAN 584-pre); the t's and Johnson's SU's
  log scores stay numbers where `z²` alone overflows. The t and skewed t are fitted by Newton steps on their
  weighted likelihood, with a convergence guard; the skewed t's `lambda` is
  released only where the joint Wald test of `(df, lambda)` against the normal
  identifies the skew. Checked against scipy's and arch's weighted fits, and
  against mpmath where scipy is inexact. Its limit: a skewed t whose skew is
  near its bound (`|lambda|` near 0.99) withholds 41 to 53 percent of rows as
  `not_converged`, against 12 percent at 0.9.

- **A supported Rust interface to the model bank: the `rheon-bank` crate**
  (PLAN 591), for a Rust program that runs the bank without Python, such as
  a live runner fed by its own parser. Two interfaces, each documented with
  what it is tied to:
  - **Plain Rust columns**, tied to no Polars version. A `Batch` of named
    columns (`f64`, every integer width, `bool`, `&str`, and the integers of
    a `Datetime` in its unit and zone, a `Date` or a `Duration`, with a
    mask for missing values) goes to `Bank::predict`, `fit_predict` or the
    learn-only `fit`; each spec's `Output` holds its fields as plain
    vectors with their type and validity. `Spec::from_json` reads the JSON
    `json.dumps` writes of a builder's dict, a bare `Infinity` included,
    and the text the new `rheon.spec.to_json(spec_or_list)` writes: the JSON
    `ModelBank` hands its native bank, an infinity as the string `"inf"`.
    `Bank::load_bytes` and `save_bytes` read and write the state files
    `ModelBank.save` and `load` use, byte for byte. `groups`,
    `drop_groups`, `rows_fed`, `solve_failures`, `set_threads` and
    `take_notices` complete it, under one `Error` with a `kind`. The batch
    goes through the same frame adapter and the same bank calls as the
    Python package's, so the outputs are the same to the bit: held so on a
    realistic stream of seven model kinds, on every frozen bank state's
    continuation, and by a Python test that continues a state saved here in
    a Rust program and loads the state it saves back.
  - **Arrow**, in `rheon_bank::arrow`: an `ArrowChunk` of `polars-arrow`
    arrays and the `ArrowBank` calls `predict_arrow`, `fit_predict_arrow`
    and `fit_predict_arrow_with`, returning one `StructArray` a spec. Its
    types are `polars-arrow`'s at the version rheon pins, and they change
    when that pin moves.
  - The crate is not on crates.io; a program depends on it by git or path.
    It is an ordinary Rust library (an rlib), linked with the Polars it pins
    into the program; no new library is linked into the wheel or the
    command line. On one thread, 12 banks fed 50 to 200 rows a call (126
    on average) take 2.45 ms a poll through the plain columns, against 2.24
    ms through Arrow arrays built beforehand: about 18 us a call, of which
    the batch is 5, the chunk built from it 5 and the output's vectors 4
    (`cargo run --release -p rheon-bank --example facade_overhead`, the
    median of 600 polls, M4 Pro, load about 5).

- **Wave 6 feature additions: step-back policy, basis expansion, streaming
  classification metrics, hierarchical parent priors, bounded `ewridge` QP,
  stable `FormulaTarget` wire format, and embargoed fixed-lag smoothing**
  (PLAN 571, 572, 574–577, §27.5; all new options default off so existing
  outputs and saved-state layouts are unchanged):
  - **Per-group step-back skip policy** (PLAN 571): `on_step_back="error"|"skip"`
    across `ModelBank` specs, `with_windows`, `merge`, `refresh_time`, and
    `bars`, composable with `restart_after_step_back` (skips stale rows within
    the threshold, restarts beyond it), emitting one summary `ReadinessWarning`
    per chunk when rows are skipped and persisting skip counts across save/load.
  - **Stateless basis-expansion operators** (PLAN 572): `rp.ops.bspline`,
    `rp.ops.natural_spline` (pure-Python Householder QR, zero NumPy),
    `rp.ops.hinge`, and `rp.ops.interactions`, verified against `scipy` and
    `scikit-learn` across 6 × 50-seed oracle grids (`<= 7.15e-14`).
  - **Streaming classification metrics and clocked-embargo calibration HAC**
    (PLAN 574): `rp.eval.classification_metrics` and `rp.eval.reliability_bins`
    using per-class `TDigest` sketches for ROC-AUC and Average Precision PR-AUC
    plus exact uniform-bin ECE, MCE, and Brier (verified against `scikit-learn`
    across 2 × 50-seed oracle grids), plus clock-duration Bartlett HAC over
    `2 * embargo` in `emit_calibration` bounded by `max_state_bytes`.
  - **Hierarchical parent priors on `ewridge`** (PLAN 575): `prior_from`,
    `prior_weight`, `prior_include_intercept`, and dynamic `List(Float64)`
    `coef_prior` column with topological DAG execution, strictly causal
    pre/post capture (zero lookahead even on `W == 0` cold-start rows), exact
    sum-scale normal equations composing with standardization, windows, linear
    `constraints`, and QP bounds, `ModelBank.predict` cold-start borrowing, and
    a 50-seed `scipy` oracle grid (`<= 1.12e-13`).
  - **Box bounds and fixed slope sum on `ewridge` and `rheon.gram.solve`**
    (PLAN 576): `coef_min`, `coef_max`, and `coef_sum` solved by a pure-Rust
    warm-started primal active-set QP (`kkt_err <= 4.22e-15` across a 50-seed
    `scipy` SLSQP oracle grid), switching default readiness to `min_weight` and
    refusing incompatible least-squares uncertainty flags, `constraints`,
    `evidence`, and `feature_sets`.
  - **Stable `FormulaTarget` serialized wire format** (PLAN 577): removed the
    unstable-format CLI warning and locked all `FormulaTarget`, `Node`, and
    `OpKind` wire representations under an exhaustive Rust contract test.
  - **Fixed-lag smoothing under `embargo` and look-ahead formula targets**
    (PLAN 496 / §27.5): `kalman` and `hmm` specs with `smooth_lag` now run
    under `embargo` and look-ahead formula targets by emitting parallel
    list-typed smoothed fields (`List(List(Float64))` for `smoothed_coef` /
    `smoothed_se_coef`, `List(Float64)` for `smoothed_state<j>`, and
    `List(<clock>)` for `smoothed_for*`, `null` on zero-release rows) with full
    `LastRow` persistence and zero change to non-delayed flat outputs.

- **Wave 5 feature additions across covariance, window operators, Kalman,
  diagnostics, forecast comparison, regimes, changepoints, regressions, and
  clustering** (PLAN 517–525; all new options default off so existing outputs
  and schemas are unchanged):
  - **`ew_cov` uncentered covariance and Gaussian log-likelihood** (PLAN 517):
    `assume_centered=True` emits uncentered `raw_cov` (RiskMetrics EWMA) and
    `emit_loglik=True` emits Gaussian log-likelihood beside `mahal`, verified
    against `scikit-learn` and `scipy.stats.multivariate_normal.logpdf`.
  - **Window operators** (PLAN 518): `rp.ops.rolling_quantile` (exact windowed
    quantile with Polars `interpolation=`), `rp.ops.rolling_rank`, and
    count-weighted `rp.ops.ewm_mean(adjust=True)`, verified exact against Polars.
  - **`kalman` prior and innovation diagnostics** (PLAN 519): `coef_prior` on
    linear, EKF, and UKF `kalman`, plus linear `emit_loglik` and `emit_mahal`,
    verified against `filterpy` across 12 × 50-seed oracle grids (`<= 2.1e-14`).
  - **Specification, calibration, and influence diagnostics** (PLAN 520):
    Engle's ARCH LM (`emit_arch_lm`, `arch_lm_lags`), White's test
    (`emit_white`, `white_interaction_terms`), Spiegelhalter's logistic
    calibration z-test (`emit_spiegelhalter`), Cook's distance
    (`emit_cooks_distance`), and per-coefficient DFBETAS (`emit_dfbetas`),
    verified against `statsmodels` and `mapie`.
  - **Forecast comparison tests** (PLAN 521): `rp.eval.diebold_mariano` gains
    Harvey-Leybourne-Newbold finite-sample scaling (`harvey_correction=True`), Student-t
    reference (`reference="t"`), custom `loss` (`"squared"`, `"absolute"`,
    `"pinball"`, `"linex"`, or callable), and one-sided `alternative`; new
    `rp.eval.giacomini_white` (pure-Python HAC Wald conditional predictive
    ability test) and `rp.eval.mean_seqtest` (anytime-valid bounded-mean CM-EB
    and betting tests), verified against `dieboldmariano` and `statsmodels`.
  - **`hmm` and `bocpd` extensions** (PLAN 522, 523): `hmm` adds fixed-lag
    smoothed probabilities (`smooth_lag`), `covariance_type="spherical"`,
    partial parameter learning (`params` `"t"`/`"m"`/`"c"`), and conjugate prior
    weights (`means_weight`, `covars_prior`, `covars_weight`); `bocpd` adds
    negative-binomial run-length hazard (`hazard_kind="neg_binomial"`,
    `hazard_k`, `hazard_p`), known-variance normal-normal conjugate emission
    (`obs_var`), and atomic runtime `HeldCap` under top-level `max_state_bytes`.
  - **Regression variants** (PLAN 524): MacKay empirical-Bayes
    `ewridge(evidence=True, evidence_prior=...)` with `pred_std_<t>`,
    `lasso(positive=True)`, redescending `huber` norms (`"tukey"`, `"andrews"`,
    `"hampel"`, `"ramsay"`), Polyak-Ruppert averaged `pa` and `sgd`
    (`average=True`), and `sgd` `l1` elastic-net, `schedule="optimal"`, and
    importance-invariant updates (`invariant=True`), verified against
    `scikit-learn` and `statsmodels`.
  - **Smaller options across existing models** (PLAN 525): `kmeans` fixed
    `centers`/`learn`/`emit_distances`/`emit_inertia`, `ew_class` fixed
    `priors`/`reg_param`/`var_smoothing`, `holt` `start="known"` with
    `forecast_spans`, `corrchange` Holm-Bonferroni (`alpha_adjust="holm"`) and
    `emit_n_flagged`, and standalone rolling two-sample KS feature health
    (`feature_ks_window`, `feature_ks_recent`) bounded by top-level
    `max_state_bytes`.

- **Nonlinear observation filters (EKF and UKF) on `kalman`** (PLAN 497):
  `rp.spec.kalman` accepts GLM observation `family` (`"gaussian"`, `"poisson"`,
  `"gamma"`, `"binomial"`, `"tweedie"`), `link`, `dispersion`, `tweedie_power`,
  `filter` (`"ekf"` or `"ukf"`), `ukf_rule` (`"scalar_index"` default — 4.07×
  faster than `"merwe"` at `k = 20` on arm64 and feature-order invariant — or
  `"merwe"` with `alpha`/`beta`/`kappa`), and `ukf_noise` (`"exact"` or
  `"plugin"`). Composes with fixed-lag RTS smoothing (`smooth_lag`), uses
  pure-Rust `libm` transcendentals, leaves linear `kalman` bit-identical, and
  matches `filterpy` within `1.32e-15` across 9 × 50-seed oracle grids
  (x86-64/aligned timings owed at task 583).

- **HyperLogLog++ and sliding-window distinct-count sketches in `audit`**
  (PLAN 509; the user, 2026-11-21 and 2026-11-27). `rp.spec.audit` gains
  optional `distinct_precision` (`8` to `16`, off by default),
  `distinct_window_rows`, `distinct_window_size`, `closed` (`"right"` or
  `"both"`), and `max_state_bytes` (default 256 KB, ceiling 64 MiB). When
  enabled, `ModelBank.audit(table="columns")` reports `approx_n_unique`
  (`Float64`) beside `n_unique` and `fit_predict` emits per-row out-of-sample
  `approx_n_unique_<col>`; when off, default schemas, outputs, and existing
  state fixtures are unchanged. Uses SplitMix64, HLL++ dense bias tables with
  `libm::log`, zero-weight skipping, atomic `HeldCap` checks, and `merge` /
  `pooled=True` for plain and clock-windowed sketches (`distinct_window_rows`
  pooling refused); held to `datasketch` `HyperLogLogPlusPlus` within `1e-12`
  relative across 50 seeds. Arm64 release (1 column, `p = 12`): off 94.1
  ns/row (unchanged), plain 109.7 ns/row (+15.6 ns, 13.4 KiB/col), sliding
  row window 136.1 ns/row, sliding clock window 202.6 ns/row (x86-64/aligned
  timings owed at task 583).

- **`rheon.spec.krls`, online kernel ridge regression** (PLAN 502):
  predicts one or more numeric targets with RBF, Laplacian, polynomial or
  linear kernels (`kernel`, `gamma`, `degree`, `coef0`, `ridge`,
  `fit_intercept=True`). In ALD mode (`max_atoms=100`,
  `ald_threshold=1e-3`, optional `half_life` / `lam`), admits dictionary
  atoms by approximate linear dependence in whitened Cholesky form with
  weighted centering and exact Givens updates when `lam == 1` and
  `fit_intercept=False`. In sliding-window mode (`window_rows` or
  `window_size`, `closed="right"` or `"both"`, no decay), maintains the
  exact window kernel Cholesky factor by orthogonal Givens updates on row
  expiry and Schur-complement intercept elimination, matching
  `sklearn.kernel_ridge.KernelRidge` on the same rows. Optional
  `emit_n_atoms=True` writes the pre-row atom or window count as `n_atoms`.
  State is bounded by `max_state_bytes` (256 KB default, 64 MiB ceiling),
  with atomic admission on `window_size`; supports all residual
  diagnostics, `embargo`, `label_clock`, formula targets and `half_life`
  grids. Schema 72 (unreleased).
- **`dependence` (`rp.spec.dependence`) and `ModelBank.dependence()` for online
  nonlinear dependence** (PLAN 510; the user, 2026-11-27). Measures every
  `(feature, target)` pair before each row is learned using any subset of five
  measures: plug-in binned mutual information in nats (`"mi"`, default),
  Miller-Madow bias-corrected MI (`"mi_mm"`, unit weights without decay; null
  while any non-unit positive weight is active), Spearman's rho (`"spearman"`),
  Kendall's tau-b (`"kendall"`, maintained incrementally in `O(W)` per enter and
  leave), and Chatterjee's xi (`"xi"`, ties in `x` broken deterministically by
  arrival order). Ratio-form MI uses `libm::log` for cross-platform bit
  stability, with per-cell row counts and cancellation resumming under windows.
  Bin edges may be fixed upfront (`bin_edges`, `target_bin_edges`) or learned
  once from `bin_warm_rows` (default `min(1000, window_rows)` under
  `window_rows`, else `1000`) or `bin_warm_span` clock units under `"quantile"`
  or `"fixed"`. Rank measures run over `window_rows` or `window_size`
  (`closed="right"` or `"both"`), with periodic per-row refresh for Spearman
  and xi via `rank_every_rows` / `rank_every`; `ModelBank.dependence(spec,
  group=None)` always returns fresh exact reads as a tidy DataFrame. State is
  bounded by `max_state_bytes` (default 256 KiB, ceiling 64 MiB) with atomic
  live enforcement and half-cap warnings under `window_size` or `bin_warm_span`
  (schema 72, unreleased; 5 new frozen state fixtures). Verified across 50
  seeds against `sklearn.metrics.mutual_info_score` (`< 5e-16`),
  `scipy.stats.spearmanr` (`< 6e-17`), `scipy.stats.kendalltau` (`< 3e-17`),
  `scipy.stats.chatterjeexi` (`0`), and `scipy.stats.entropy` (`< 1e-12`).
  Arm64 release (`k = 10, T = 1, 16 × 16, W = 1,000`, 0 steady-state allocs/row):
  9.5 µs/row (23.8 KiB) MI decayed, 9.3 µs/row (64.1 KiB) MI+MM windowed,
  45.0 µs/row (98.2 KiB) ranks at `rank_every_rows=10` (260.5 µs at 1), and
  54.5 µs/row (130.6 KiB) combined at `rank_every_rows=10` (269.3 µs at 1).
- **`hoeffding_tree_classifier` and `hoeffding_tree_regressor`: online Hoeffding trees under a per-group byte cap** (PLAN 503; the user, 2026-11-27).
  - `rp.spec.hoeffding_tree_classifier` fits Domingos and Hulten's Very Fast Decision Tree (VFDT) with per-feature per-class Gaussian observers (`n_splits = 10`), information-gain, Gini or Hellinger (2-class) splits, and majority-class, naive Bayes or adaptive naive Bayes (`"adaptive"`, default) leaf predictions. Writes `ew_class`'s outputs (`class`, `p_<label>` per declared class, `weight_sum`, `settled_frac`, `withheld_reason`) with no `coef`. Uses null-split merit `0.0` under `merit_preprune = True`, leaves zero-weight rows out of every count and observer bound (hard rule 9), and keeps deactivated leaves permanently inactive.
  - `rp.spec.hoeffding_tree_regressor` fits an incremental mean-leaf regression tree per target with bounded Quantization Observers (`radius = 0.25`, `max_slots = 32`) and variance-reduction splits (`min_samples_split = 5.0`), scoring the exact symmetric partition `{slots <= i - 1} | {slots >= i}` via prefix/suffix merges with unaliased child statistics. Supports multiple targets, sparse nulls, formula targets, and all residual diagnostics (linear-only readings refused, no `coef`).
  - Both models enforce `max_state_bytes` (default 256 KiB, ceiling 64 MiB; multi-target regressors divide the group cap equally across targets; `hoeffding_tree_regressor` warns when `len(features) >= 20` and `max_state_bytes < 1 MiB`) by pausing splits and deactivating the lowest-promise leaves' observers (rechecked every 1,000 learned rows, persisted in state) rather than refusing rows. Both take frequency weights, refuse `half_life`, `lam`, `min_settled_frac` and hard windows, and route every transcendental through pure-Rust `libm` for cross-platform bit-identity. Two `ModelState` variants added in schema 72 (unreleased) with frozen fixtures (`hoeffding_tree_classifier`, `hoeffding_tree_classifier_capped`, `hoeffding_tree_regressor`, `hoeffding_tree_regressor_capped`, and `bank_hoeffding_tree`).
- **`bandit`, `half_space_trees` and `random_cut_forest`: contextual bandits and streaming anomaly detectors** (PLAN 504, 507; the user, 2026-11-27).
  - `rp.spec.bandit` fits disjoint per-arm exponentially weighted ridge models (`policy="linucb"` default, `"thompson"`, `"epsilon_greedy"`), emitting out-of-sample `arm`, `score`, `score_<arm>` (and `p_arm` under `"epsilon_greedy"`), with counter-based Philox4x64-10 draws keyed by spec name and step for chunk-invariant reproducibility across platforms. Supports decay (`half_life`/`lam`), frequency weights, `fit_intercept`, and `max_state_bytes` (default 256 KiB, ceiling 64 MiB). Verified against `mabwiser` and longhand definitions across 50 seeds.
  - `rp.spec.half_space_trees` implements Tan, Ting and Liu's Half-Space Trees with fixed tumbling reference/working windows (`n_trees=10`, `height=8`, `window_rows=250`, optional per-feature `limits`, Philox4x64-10 seeding), emitting normalized anomaly `score` in `[0, 1]` after the first tumbling window (`below_warm_rows` until warm). Matches `river.anomaly.HalfSpaceTrees` to the bit on shared trees.
  - `rp.spec.random_cut_forest` implements Guha et al.'s Robust Random Cut Forest (`n_trees=40`, `tree_size=256`, `shingle_size=1`, Philox4x64-10 seeding) with uniform cut dimension selection over bounding-box spans and incremental CoDisp scoring (`score >= 0`, `below_warm_rows` until `shingle_size` consecutive rows fill the buffer). Both anomaly models enforce `max_state_bytes` at spec validation (up to 64 MiB ceiling), ignore zero-weight rows (hard rule 9), and add schema-72 (unreleased) frozen fixtures (`bandit`, `half_space_trees`, `random_cut_forest`, and `bank_bandit_anomaly`).
- **HC0–HC3 robust standard errors, linear equality constraints, and top-level `max_state_bytes`** (PLAN 512, 516; the user, 2026-11-27).
  - `robust_se_types` (list of `"hc0"`, `"hc1"`, `"hc2"`, `"hc3"`, default `["hc0"]` when `emit_robust_se=True`) computes heteroskedasticity-consistent sandwich covariance variants in one pass (with HC2/HC3 leverage scaling `1/(1-h_t)` and `1/(1-h_t)^2`, clipped away from singular leverages) and emits `robust_se_coef` (or per-type fields when multiple types are requested); `emit_robust_se=True` alone keeps 2.0.0 bit-exact outputs and state. Also adds M-estimator sandwich SEs for `huber`, Hall-Sheather kernel-density robust SEs for `quantile`, and ordered cluster-robust SEs (`robust_se_lags` / cluster support), verified against `statsmodels`.
  - `constraints` on `rp.spec.ewridge`, `rp.spec.rls`, and `rheon.gram.solve` imposes exact linear equality constraints `C beta = d` via closed-form KKT / null-space projection on the Gram system (zero extra state bytes for the solver beyond the constraint matrix, compatible with decay, windows, and uncertainty outputs), verified against `statsmodels` `RecursiveLS(constraints=)` and `GLM.fit_constrained`.
  - `max_state_bytes` is promoted to top-level `Spec` / `CommonKwargs` so every model and diagnostic buffer shares one uniform per-group byte-cap parameter (schema 72, unreleased; new frozen fixtures `bank_robust_se_types` and `bank_constrained`).
- **Streaming and evaluation interval/loss scores, plus asymmetric, multi-level and p-value conformal variants** (PLAN 513, 515; the user, 2026-11-27).
  - `emit_metrics` now accepts either a boolean (`True` keeps the exact 2.0.0 `ic`/`r2`/`hit_rate` trio and state layout) or a list choosing from `["ic", "r2", "hit_rate", "mae", "pinball", "log_loss", "coverage", "width", "winkler"]`, with optional `metric_quantiles` (`pinball_q<tau>_<slot>`) and pure-Rust `libm::log` streaming `log_loss` on binary logistic models (clipped to `[eps, 1 - eps]` matching `scikit-learn`). `rp.eval.metrics()` and `rp.eval.window_metrics()` gain `mae`, `pinball`, and `d2_pinball` without changing default outputs, and `rp.eval.interval_metrics()` adds `coverage`, `mean_width`, `winkler`, and equal-count size-stratified coverage (`ssc`).
  - `conformal` accepts either a scalar float (2.0.0 bit-exact legacy outputs and state) or a sorted list of levels in `(0, 1)` emitting non-crossing `lo_c<lvl>_<slot>`, `hi_c<lvl>_<slot>`, and `coverage_c<lvl>_<slot>`. `conformal_symmetric=False` adds signed lower/upper tail multipliers compatible with `conformal_rate="auto"`, `embargo`, and `label_clock`. `emit_conformal_p=True` emits out-of-sample unsmoothed conformal p-values over a bounded row ring (`conformal_p_window_rows`, default 1,000) or clock span (`conformal_p_window_size`) enforcing `max_state_bytes` and hard rule 9. Verified across 50-seed oracle grids against `scikit-learn`, `river`, `mapie`, and `crepes` (schema 72, unreleased; new frozen fixture `bank_conformal_scores`).
- **`emit_target_weight` writes `weight_sum_<target>`, the weight that target's
  `min_weight` reads** (PLAN 568; the user, 2026-11-23, from a workload
  report on 2.0.0). A row whose target is null teaches that target nothing
  but still adds to the shared `weight_sum`, so a row could show
  `weight_sum` above `min_weight` and `withheld_reason = "below_min_weight"`
  together, with nothing in the output naming the number below the floor.
  The field sits beside `weight_sum`, per instance, with its meaning: the
  target's own weight where the model keeps one, and `weight_sum` itself in
  `seqtest`, `hawkes` and `dcc`, which gate every target on the shared
  weight. Refused, by name, for a model with no target and for `marginal`.
  Off by default; off, a spec and a state file are written byte for byte as
  before, and no output moves. A learn mask is the `weight` column, as
  before: a row of weight 0 is scored and teaches nothing.
- **`ftrl(standardize=True)`** (PLAN 569; off by default, so every output
  and state of a spec without it is unchanged to the bit): the FTRL update
  runs on the features standardized against their EW moments with the row
  admitted, `sgd`'s scaler and unit of weight, so `l1`, `l2`, `alpha` and
  `beta` act on each feature in units of its spread and `l1` zeroes a
  coefficient by that evidence rather than by its units. The fit stays in
  the standardized coordinates, where `l1` acts (it is not moved to the
  caller's units after a warm-up, as `sgd`'s and `pa`'s are); `coef` reads
  it out with the moments as they stand. Its state gains the scaler and
  its warm-up count, written only when on (schema 72, unreleased; fixtures
  `ftrl_standardized` and `ftrl_standardized_warming`): `2k + 1` doubles
  of moments and three of count, about `24·k` bytes. Per row on arm64
  (one thread, the model alone, min of 9, squared loss, half-life 100):
  off 53/112/488 ns at k = 5/20/100 against the base's 51-56/111-113/487;
  on 78/182/775 ns, 1.5-1.6 times off.
- **`isotonic`, isotonic regression kept online: the monotone calibrator**
  (PLAN 573; the user, 2026-11-23). Each target is fitted as the best
  non-decreasing (or, with `increasing=False`, non-increasing) function of
  one feature, on the rows before each row, and read at the row's feature:
  scikit-learn's `IsotonicRegression(increasing, y_min, y_max,
  out_of_bounds)` with the rows' weights. Ties in the feature are pooled,
  then scipy's pool-adjacent-violators (Busing 2022) runs over the distinct
  values line for line, and the fit is read as `numpy.interp` reads it;
  beyond the rows' range it is null (`out_of_bounds="nan"`, withheld as
  `not_identified`) or the nearer end (`"clip"`). Over every row, a
  `window_rows` or `window_size` window (with `closed`), or a decay, the
  last two together if wished: a decay keeps each row's weight scaled from
  an origin on the clock, so no weight is touched on a row. Its state, the
  distinct feature values without a window or a clock window's rows, is
  held to `max_state_bytes` as the rows go in (said past half, refused past
  it); round a continuous score in the query to bound it. Against
  scikit-learn: with no decay and no repeated value outside a window, and
  under every window, each prediction is a longhand transcription of what
  scikit-learn runs to the bit, and scikit-learn is that transcription to
  the bit, fused or not, so the only gap is the multiply-add the arm64
  wheels of scipy and numpy fuse (8.3e-16 at worst on targets of order 1);
  ties without a window and a decay agree within 2.1e-15. Each learned row
  refits in full: about 2 ns a distinct value held on arm64 (2.0 µs a row
  at 1,000 values, 16 µs at 8,000), 3.4 ns a row under a window, and no
  allocation a row. The design and its open questions are in
  `docs/records/ISOTONIC-DESIGN.md`.
- **`holt` fits a season, a damped trend and Holt-Winters' fixed forms**
  (PLAN 488, part 2). `seasonal="add"` or `"mul"` with `seasonal_periods`
  values over `period` clock units and a `seasonal_half_life`;
  `damping_half_life` damps the trend; `start="known"` takes the initial
  states (`initial_level`, `initial_trend`, `initial_seasonal`) and
  `start="heuristic"` fits them to a target's first rows as statsmodels'
  `initialization_method="heuristic"` does, withholding those rows as
  `below_warm_rows`. Under either start every gain is the fixed one, and on
  a row clock at weight 1 the predictions are statsmodels'
  `ExponentialSmoothing`'s with the same parameters to the bit on Linux
  x86-64 (nine forms: no, an additive or a multiplicative season, by no,
  an additive or a damped trend); `ETSModel`'s within 8 ulps for its forms
  without a multiplicative season, whose seasonal update it forms from
  the new level; each seasonal form is held over 50 seeds in the oracle
  ledger. A row's phase is read from its raw clock value, in
  integers on a temporal or integer clock. A multiplicative season's row
  whose target, or whose level or factor after the update, would be 0 or
  below is predicted and not learned, with the new `withheld_reason`
  `target_not_positive`, the one reason that stands beside a prediction. Only that
  form's `withheld_reason` Enum holds the category, so every other spec's
  output, a `holt` without a season included, keeps its dtype. `max_state_bytes`
  (256 KB) bounds the state, 16 bytes a seasonal value a target and the
  heuristic start's held rows, and refuses a spec past it with the bytes
  it needs. Multiplicative trends, learned parameters and the error type
  are not in this part. State schema 72, not yet released, carries them
  (`holt`'s cfg and state gain the new fields at their end; a state of 71
  or earlier loads as the warm, unseasoned form it was). A spec that gives
  none of the new keys is unchanged.
- **`vector_ar`, a vector autoregression with online Granger tests**: a
  VAR(p) of the targets together, by exponentially weighted least squares on
  lags the model keeps itself, with the features as exogenous regressors in
  every equation and the constant under `fit_intercept`. Its fit is one
  `ewridge` over the regressors and the targets, solved on the regressors on
  `ewridge`'s schedule and defaults, so its running means hold the targets'
  co-moments beside the regressors'. Each declared test
  (`causality=[{"caused": ..., "causing": ...}]`) writes its statistic and
  p-value on every row, read at the last solve from one Cholesky factor
  with no restricted fit run, as `causality_kind` `"f"` (the default) or
  `"wald"` (statsmodels' `test_causality`) or the single-equation
  `"ssr_f"`, `"ssr_chi2"` and `"lr"` (`grangercausalitytests`); the F and
  χ² tails are written on the `libm` crate and read for output only.
  `select` chooses the order by AIC, BIC, HQIC or FPE at each solve, as
  `VAR.select_order` does, with Kish's count. `emit_se_coef` is
  statsmodels' `bse`. `ModelBank.vector_ar` reads the impulse responses and
  their standard errors (orthogonalized too, with `Σ_u`'s own estimation
  term), the forecast-error variance decomposition, the companion matrix's
  eigenvalues, the long-run mean, every order's criteria and a test of any
  two sets from the moments as they stand, with nothing kept for them. With
  no decay it is statsmodels' `VAR` on the same rows: coefficients within
  1e-12, standard errors within 1e-11, tests within 1e-11 and their
  p-values within 1e-10, the reads within 1e-10. A row of weight 0 or with
  a target null learns nothing and is not a lag (`missing="drop"`), the row
  with a target null still predicted; a session change or a capped gap
  empties the lags and keeps the fit; `embargo` is refused; the fit is read
  once its Gram is positive definite, withheld as `not_identified` before,
  with no count of rows; the tests need `df = n − (d + 1) > 0` at Kish's
  count `n`. Under decay the F test at 5% rejected 4.4% at an effective 199
  rows and 3.6% at 39. `window_size` is `ewridge`'s snapshot window. The
  state, `8kp` bytes of lags, the fit over `K = kp + e + k + 1` slots and
  the last solve's read, is held to `max_state_bytes` when the spec is
  built: ten series at ten lags (462,088 bytes) are refused by default.
  New in the state at schema 72 (unreleased): the `VectorAr` variant, with
  its frozen fixtures.
- **`kalman`'s fixed-lag smoother, `smooth_lag`** (task 496): on the row
  that completes `L` observations of a target after an earlier one, the
  coefficients at that earlier observation estimated from every row up to
  this one, by the Rauch-Tung-Striebel recursion run back `L` observations
  over a ring of each observation's gain `G_n = P_n Fᵀ (P⁻)⁻¹`, `F` the
  filter's own map between observations (its transitions and re-maps).
  Fields `smoothed_coef`, `smoothed_se_coef` (under `emit_smoothed_se`) and
  `smoothed_for_<t>`, the clock of the row described, written on the line
  of the row that completed the lag and never fed back: every prediction is
  the filter's, to the bit. A row of weight 0 or a null target takes no
  slot and counts in no lag; a value describing a row `min_weight` withheld
  is null. The ring's bytes are held to `max_state_bytes` (256 KB a group by
  default, 64 MiB at most) when the spec is built. Refused under
  `covariance_form="square_root"` and beside `embargo` or `label_clock`.
  `ModelBank.smoothed_tail` reads the last `L` observations from the state.
  Exact against the whole-prefix smoother written from the filter's pairs
  with LU gains: within 2.3e-15 on a random walk and 1.6e-13 under
  `share_p`. New state rides on schema 72 (written only when a spec sets
  `smooth_lag`).
- **Shrinkage covariance on `ew_cov`, and as `ew_class`'s shrinkage** (task
  511): `shrinkage="ledoit_wolf"` (Ledoit and Wolf 2004, §3.3), `"oas"`
  (Chen, Wiesel, Eldar and Hero 2010, Eq. 23, in scikit-learn's form, which
  drops the `2/p` terms) or a fixed intensity in `[0, 1]`, toward `μ I`
  (`μ = tr C / p`) or, for a fixed intensity, toward a symmetric positive
  semidefinite `shrinkage_target`. Every second moment `ew_cov` reports --
  `var`, `std`, `cov`, `corr`, `partial_corr`, `mahal`, the components --
  reads `(1 − s) C + s T`, and the new `shrinkage` statistic writes `s`.
  `ew_class` shrinks each class's covariance at its own intensity before the
  ridge, and `"tied"` pools the shrunk matrices by the priors
  (scikit-learn's `LinearDiscriminantAnalysis(covariance_estimator=...)`);
  `"diag"` refuses it. Both intensities read Kish's effective size `W² / Q`,
  the row count at unit weights, kept as of the last learned row so a row of
  weight 0 moves no shrunk output; `weight_sum` and `min_weight` are
  unchanged. At unit weights and no decay the outputs are scikit-learn's
  `LedoitWolf`, `OAS` and `ShrunkCovariance` on the rows read, unwindowed
  and in a hard window. Off by default, and off is the model before it to
  the bit (outputs and state bytes). `"ledoit_wolf"` under `window_size` is
  refused for now: the window does not yet cut the rows' fourth moments.
  The state adds 8 bytes (Kish's size), `8 (p + 1)` under `"ledoit_wolf"`,
  per accumulator or class, and a target's `8 p (p + 1) / 2` bytes in the
  configuration; nothing grows with the stream.

- **`dcc`, dynamic conditional correlation fitted one row at a time** (task
  493, with task 514's recursion): the full correlation matrix of `k` return
  series, Engle's (2002) DCC or, with `asymmetric=True`, Cappiello, Engle
  and Sheppard's (2006) ADCC, `Q_{t+1} = (1 − a − b) Q̄ − g N̄ + a z zᵀ + g n
  nᵀ + b Q_t`, its targets the running means of the rows learned. Each
  series is standardized by its own GARCH(1,1) margin, `garch`'s model
  unchanged (`vol`, `dist`, `truncation`, `variance_targeting`,
  `margin_warm_rows`, `margin_warm_span`), or taken as a standardized
  residual already (`margins="none"`). Each row reports, before it is
  learned, every series' variance, every pair's correlation `corr_<a>_<b>`
  and its Gaussian log-density; `coef` holds `alpha`, `beta` (and `gamma`). The
  parameters are given (`alpha`, `beta`, `gamma`) or learned by recursive
  quasi-likelihood, `θ ← Proj_H(θ + r H⁻¹ g)` with the expected information,
  after a start of `warm_rows` rows (500) or a `warm_span` of the clock
  fitted by the model's own projected Fisher scoring. Both are held at
  every row in `α, β, γ ≥ 0`, `α + β + δ γ ≤ 1 − 10⁻⁴`, `δ` the largest
  eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}`, exactly where every `Q` is positive
  definite. A Student-t margin fitted at or below 4 degrees of freedom is
  said once, as a warning. A decay (`half_life` or `lam`, required, `"inf"`
  for none) acts on the targets, the weight and the gain; no rolling window,
  since the estimate's sensitivities cannot have a row taken back out.
  State: `32 k² + 96` bytes for DCC and `48 k² + 144` for ADCC, learned
  (`16 k² + 64` and `24 k² + 72` given), the margins' 168 a series, and
  each start's buffer until it is fitted (`8 (k + 2)` bytes a row of the
  correlation's, 16 a row a series of the margins'), held to
  `max_state_bytes` (256 KB, eight series at the default starts; at most 64
  MiB). Against the batch quasi-likelihood fit written from the definition
  and maximized by scipy (no Python library fits DCC), on 50 simulated
  series of each of six forms at 10,000 rows, every parameter was within two
  of its standard errors on all 50 (largest gap 1.17 SE under normal
  innovations, 1.95 under t(5)). The start reports only a recursion its rows
  identify, by the condition and no count of rows: its fit is withheld
  (`withheld_reason` `not_identified`) until the likelihood-ratio statistic
  against constant correlation, at Kish's count, reaches χ² at 0.999 (13.8
  for DCC, 16.3 for ADCC) with the information positive definite, and is
  stepped from only at its optimum (the projected Newton step's predicted
  gain at most 1e-6 nats); a start that fails waits for twice its rows,
  at most twice, then buffers afresh. `warm_rows` takes any count from 1. Its cost through the bank, on arm64 only
  (an optimized build of the wheel without LTO, one thread, a load of 7 to
  9, the best of three runs of 200,000 rows): 0.4 µs a row at two and three
  series, 1.0 to 1.3 µs at five and 5.0 to 6.5 µs at ten, learned, about
  half that with the parameters given, and 1.7 µs at three series with
  GARCH margins; a learned row allocates nothing.

- **`corrchange` on the clock: `window_size` and `monitor_span`** (PLAN
  553), in place of `window_rows` and `monitor_rows`, a number of the
  clock's units or a duration. A `"monitor"` span and a `"sequential"`
  history run from their first row through the first at least
  `window_size` after it (on a clock of one unit a row, `window_size = n`
  is `window_rows = n + 1` to the bit); a period ends at the first of
  `monitor_span` and `⌊m·monitor_span/window_size⌋` rows, its critical
  value read at its own `m`; `"window"`'s two windows are `(t − 2D, t − D]`
  and `(t − D, t]`, its held permutation value rescaled to each report's
  counts by `√((1/n₁ + 1/n₂)/(1/n₁⁰ + 1/n₂⁰))`. Each is tested at the rows
  it holds, checked against `max_state_bytes` (256 KB by default) as they
  come. A clock window reads both windows whole, `p²` times its rows a
  report.

- **Polars' time-zone support is built in** (PLAN 556; the user,
  2026-11-23). The Rust side's Polars is built with its `timezones` and
  `dtype-date` features. Without them, a cast of a column to a zoned
  `Datetime` came back naive, and a zoned clock cast to its own dtype no
  longer subtracted from a column of nulls; a zoned clock now keeps its
  zone through every cast, as it already did through every path that
  returns a clock (`rp.stream.merge`, `rp.stream.refresh_time`, a bank's
  clocks, `with_windows`, a pipeline checkpoint), which
  `tests/test_zoned_clocks.py` holds on a clock across a daylight-saving
  change. No output moves. The zone data was already linked; on arm64 the
  CLI grows 1.55% and the wheel 1.65% (to 27.0 MB, 77.3 MB installed).

- **A stream's last value carried forward, with its age on the clock**
  (PLAN 556): `rp.stream.merge(..., carry=[...])` and
  `rp.stream.refresh_time(..., age=True)`, so that how stale a value may be
  is a threshold the user writes in Polars, such as
  `pl.col("bid_age") <= pl.duration(seconds=1)`. Under `carry`, each column
  named is filled forward over the merged rows of each `by` group, as
  Polars' `forward_fill` fills it (a null is no value, so the value before
  it goes on), and a column `<c>_age` gives the row's clock less the clock
  of the row the value came from, by Polars' own subtraction of the clock's
  dtype (a `Duration` on a temporal clock); before a group's first value
  both are null. Under `restart_after_step_back` a value is carried within
  its day only. Held to the bit against the backward `join_asof` of each
  merged row onto the rows with a value (on the row's place in the merge,
  and on the clock where no two rows share one) and against
  `forward_fill(...).over(by)`, over Hypothesis-drawn streams, clock
  dtypes, ties, nulls, groups and chunkings (`tests/test_stream_carry.py`),
  and in Rust to the definition (`merge/carry_tests.rs`). Under `age=True`,
  each point of the refresh grid gains `<s>_age` (`a_age` and `b_age` under
  `pairs`): `time_refresh` less the clock of the tick `<s>_value` came from,
  held to the backward `join_asof` of each point's completing tick onto the
  series' ticks with a value; the grid's other columns do not move. Both
  are resumable: a merge's state keeps each group's last value of each
  column, with its clock, and a grid's the clock of each series' last tick
  since the last point, one value a column (or a series) a group, whatever
  the stream's length (the scaling cells `merge.carry_groups`,
  `merge.carry_history`, `refresh.age_groups` and `refresh.age_history`).
  Neither state's version moves: a state without the option writes the
  bytes it did, and one saved with it loads only into a call with it (and
  the reverse), refused by name; frozen fixtures `merge_carry`,
  `refresh_time_age` and `refresh_time_age_held` hold each new form. The
  how-to [Merge streams by the clock](docs/how-to/merge-streams-by-the-clock.md)
  gains a staleness example. Its cost on arm64 (M4 Pro, best of 5, load 3,
  the dev-wheel build): carrying two columns of two streams of 2M rows each
  takes 45 ns a row against 25 without, and 60 against 38 under `by` over
  100 groups, about 10 ns a row a column; a merge state of 100 groups
  grows from 3.1 KB to 14 KB with two columns carried. `age=True` takes 51
  ns a tick against 46 on a joint grid of four series, and 182 against 155
  with `pairs`.

- **`rp.ops.fourier` and `rp.ops.calendar_fourier`: Fourier terms of the
  clock** (PLAN 489), the sine and cosine of each row's phase in a fixed
  period or a calendar hour, day, week, month, quarter or year, as plain
  Polars expressions with no state. The phase is reduced in whole numbers
  before it becomes an angle, so its rounding does not grow with the clock;
  the terms are statsmodels' `Fourier` and `CalendarFourier` to the last
  bit, a zoned clock read on its wall clock. They live in `rheon.polars.ops`
  alone.
- **`rp.ops.stl` and `rp.ops.mstl`: STL and MSTL read behind an embargo**
  (PLAN 490), in `rp.stream.with_windows`: on each row, the trend, a season
  or the remainder of statsmodels' `STL` or `MSTL` of the group's last `W`
  learned rows, read `lag` rows back. It runs the operations of
  statsmodels' compiled STL (the authors' Fortran) in their order, so each
  value is within the rounding of those operations of the exact
  decomposition, as statsmodels' is: the two agree to the bit on Linux
  x86-64, and in the last bits on macOS arm64, where statsmodels' build
  fuses some multiply-adds (W14-15: either side within 0.13 of the
  operations' rounding bound on the tests' windows). By default
  `W = 2h + 1` and the lag `h + 1`, `h = max p (s - 1) / 2` the seasonal
  smoother's reach; `closed="left"` by default, so a value reads no row at
  or after its own, where `"right"` reads the row's own value and leaks it
  as a feature of itself. A null learns nothing; a clock break, session
  change or reset empties the ring. A group's state is its ring, `8 W + 24`
  bytes, refused past `max_state_bytes` (256 KB) when the run is built.
  Windows state 14, within bank schema 72: a 13 state loads as a 14
  without a ring. They live in `rheon.polars.ops` alone.
- **`rp.ops.ewm_profile`: a column's EW mean, variance, standard deviation or
  quantile by each row's phase of a period** (PLAN 560), read at the row's
  own phase, one profile per group, in `rp.stream.with_windows`. The
  phase is Polars' `t − t.dt.truncate(period)` less an `offset`, on the
  wall clock of the clock column's own time zone, so a rush hour keeps its
  phase across a daylight-saving change; a week starts on Monday; a
  calendar period (`"1mo"`) is refused. `buckets=` keeps a weighted
  Welford mean and variance per phase, or `ewm_quantile`'s sketch for a
  quantile; `harmonics=` fits a Fourier series of `x` and `x²` by EW least
  squares, its variance the fit of `x²` less the fit of `x` squared,
  withheld where negative, where the rows do not pin the curve down, or
  where the fit has no freedom left at the phase (the entry above).
  The harmonic fit keeps its moments about the rows' weighted mean, which
  each row moves by Welford's step: of a level near 100 that moves by
  `1e-3` about its curve, moments of `x` itself kept six of the variance's
  digits (5e-9 relative against an mpmath fit at 60 digits), and Windows
  Server 2022's `exp2`, one ulp from Apple's in a decay, moved a state
  fixture's variance by as much; about the mean it is within 1.6e-15 of a
  fit on the level removed exactly. The shift is one number more in a
  Gram, so the fit holds `8 (p(p + 1)/2 + 2p + 3)` bytes, and a variance's
  `8 p(p + 1)/2` more for `G₂`.
  Each phase decays by the clock's age; `window_size` keeps each phase's
  rows in two stacks, so a row leaves without a subtraction. A phase is
  read once it holds `min_samples` rows. `closed="right"` by default, as
  `rp.ops.ewm_mean`; `"left"` for an adjustment from earlier rows alone. The
  state is bounded by the period's shape and the window and held to
  `max_state_bytes` (a warning at half, a refusal at the cap naming the
  row). Held to Polars' `group_by` over the phase, `zoneinfo` row by row
  across both daylight-saving changes, NumPy's weighted `inverted_cdf`,
  statsmodels' `WLS` on `CalendarFourier`'s basis, chunk invariance, and a
  save and load. `chrono-tz` and `libm`, already in the build through
  Polars and `rheon-core`, are named by `rheon-polars` for the zone and the
  harmonic basis.

- **`rp.ops.rolling_max` and `rp.ops.rolling_min`: the largest and smallest value
  of a window on the clock, or since an event** (PLAN 561, the min and max
  of PLAN 518's window operators). Polars' `rolling_max_by` and
  `rolling_min_by` over every `closed`, held to them bit for bit (on 400
  frames of `0.0`, `-0.0`, `1.0` and `-1.0` too: the earliest row of a
  window wins a tie, and looking ahead the latest), looking back and, under
  `reverse=True`, ahead. With no `window_size` the running form: every row
  since the stretch began, in a few doubles a group. `since=`, an
  element-wise boolean, starts the window over at the stamp of a true row,
  every row of that stamp in; under `closed="left"` or `"none"` the event's
  stamp is null. `since` with `reverse=True` is refused, saying why. A NaN
  or an infinity is read as missing, as for every operator, where Polars
  lets a NaN make the window NaN. A drawdown is the formula
  `pl.col("x") - rp.ops.rolling_max("x", since=...)`. A windowed extremum's
  queue is bounded by `max_state_bytes` (256 KB a group, at most 64 MiB):
  refused when the query is built on the row clock, at the row that passes
  it on a clock; a row costs 112 bytes for one extremum on its own window.
  The windows state is version 13, which reads a 12 as a 13 without an
  extremum; the bank's schema stays 72, which no release has written.
  A row of weight 0 in a spec's formula target still moves its window, as
  every operator's does (recorded by a test expected to fail).
- **`rp.stream.bars`: threshold-triggered bars** (PLAN 562). A stream
  operator, beside `refresh_time` and `merge`, that aggregates a stream into
  one row per run of rows whose count (`kind="count"`), sum (`"sum"`, the
  remainder carried as the multiples of the threshold on the running total)
  or signed sum (`"imbalance"`, reset at each bar) reaches `threshold`, a
  number or a column, with `>=`: tick, volume, dollar and imbalance bars.
  A row larger than the threshold stays whole, with `thresholds` counting
  what it crossed. The running total is kept exactly, as Shewchuk's
  expansion sums (`rheon_core::exact`), so the bars are those of exact
  arithmetic and the same bits on every system. Aggregates are Polars'
  `first`, `last`, `min`, `max`, `sum`, `count` and `pl.len()` over
  element-wise inputs, matched to Polars' dtypes and nulls, a float sum
  rounded once as `math.fsum` rounds it. `weight` takes 0 or 1 (a row of
  weight 0 in no bar and no clock), `group` gives each key its bars, bounded
  by `max_state_bytes` a group and `max_total_bytes` for the stream, and
  `session`, `gap_cap`, `max_span`, `restart_after_step_back` and
  `group_close="monotone"` cut a bar short, marked `complete = false`.
  `final=True` emits the bars still open at the end. It streams, resumes
  from a state file of a new kind, `bars`, version 1, and is held to Polars'
  `cum_sum` and `group_by` construction, to the definitions in
  `fractions.Fraction`, and to bar-forge's tick, volume, dollar and
  imbalance bars (a test-only dependency).

- **`rp.ops.tick_sign`: the tick rule, as a window operator** (PLAN 562). A
  row's sign is +1 on a price above its last one within the group and
  session, -1 below it, and over a step of 0 the sign of the last step that
  was not 0; null on a row with no step (a session's first, a missing
  price) and on the rows at the first price until it moves. It is a step,
  as `rp.ops.increment` is: `with_windows` computes it, a window operator's
  input may read it (signed flow, `rp.ops.ewm_sum(rp.ops.tick_sign("price") *
  pl.col("size"), ...)`), and it feeds `rp.stream.bars`' imbalance bars.
  Each tick sign carries its sign in the windows state's `prev`, past the
  increments' previous values, so the layout of a state file is unchanged
  and a state with no tick sign is the bytes it was; a state with one names
  `tick_sign` in its formulas, which an older build refuses by name. Held to
  bar-forge's `tick_rule_signs` (with its first trade's +1 filled in) and to
  Polars' `sign` of `diff` with the last nonzero sign filled forward, to the
  bit.

- **`rp.ops.run_length`, `rp.ops.clock_lag` and `rp.ops.clock_drift`: a stream's health
  as columns** (PLAN 564, part 2). `rp.ops.run_length(x, abs_tol=0.0)` gives each
  row its place in the run of unchanged values it ends, so a frozen feed
  shows as a run that keeps growing: Polars' `rle` read row by row, a run of
  nulls a run of its own, `0.0` and `-0.0` one value, and a NaN, an infinity
  or a value past 1e100 missing, as every operator reads it. `abs_tol` takes two
  adjacent rows within it as one value. `rp.ops.clock_lag(arrival, event,
  half_life=)` is the decayed mean of `arrival - event`, and
  `rp.ops.clock_drift(arrival, event, half_life=)` its weighted least-squares
  slope on the arrival time, null while the arrivals have no spread. Each is
  a group's own, computed a row at a time beside `rp.ops.increment` in
  `with_windows`, and costs 48 bytes (a run) or 88 (a drift) a group. Held
  to Polars' `rle`, numpy's weighted mean and statsmodels' `WLS`. A window
  run's state moves to version 14; a version-13 state loads as one without
  these.
- **`rp.ops.clock_step`: a decayed statistic of a time's steps** (PLAN 564,
  part 3). Each row's step is its time less the time before it in its
  group, and `rp.ops.clock_step(time, half_life=, stat=)` gives the steps'
  decayed mean (`"mean"`), variance (`"var"`) or standard deviation
  (`"std"`), corrected for the weights' count as Polars' `ewm_var` is unless
  `bias=True`, or the decayed weight of the steps of exactly 0 (`"zeros"`)
  or below 0 (`"backs"`). The statistics are `rp.ops.ewm_moments`' decayed
  moments (one term, order 1 or 2), a count the weight of a moments state
  that learns only the steps it counts, so no second running sum is kept.
  A row whose time is missing gives null and the next time takes no step
  across it; the steps start again at a clock break and a reset, as a
  drift's sums do. Held to Polars' `ewm_mean`, `ewm_var` and `ewm_std` of
  `diff()` on a clock of one unit a row, to statsmodels' `DescrStatsW` on a
  temporal clock, chunk invariance and a save at every row. A group's state
  holds the moments' settings and one summary beside the increment's
  previous value, written in the windows state's version 14.
- **`rp.stream.merge`: streams that each run in clock order, merged into one
  stream in clock order** (PLAN 541). It takes any number of frames or
  queries, by position or in a dict of name to frame, and gives every row
  once, at its own clock, with a `source` column naming its stream; columns
  are matched by name, and one a stream lacks is null on its rows. A tie goes
  to the stream given first, then to each stream's own order, so the output
  is `pl.concat(frames, how="diagonal").sort(clock, maintain_order=True)`,
  and eager `merge_sorted` chained from the first stream, to the bit
  (`tests/test_stream_merge.py`, over Hypothesis-drawn streams, clock dtypes
  and chunkings). Clocks must be of one dtype, unit and time zone, and are
  refused otherwise naming the two streams. It runs as an operator of the
  Rust core read as a lazy source, an N-way heap over the heads of one chunk
  of each stream, so its output is the same for any chunking. Each stream's
  clock is read as a bank reads a group's: a step back is refused naming the
  stream and its row, or, past `restart_after_step_back`, starts that stream
  again, its later rows sorting after every row before; with `by`, the
  merged rows of each group are checked as a bank grouped by it checks them.
  `save_state` and `load_state` resume it on the next part of every stream,
  cut at one clock, with the rows at the last clock held in the state; under
  a slice nothing is held, and each stream resumes after its rows the slice
  returned. The state is a new kind of the state envelope, `"merge"` version
  1, with frozen fixtures of each form it takes, and a stage of a pipeline
  checkpoint. A zero-weight row passes through like any row. Its cost on
  arm64 (M4 Pro, 4M rows of three float columns, best of 5, load 6-9): 20,
  28 and 42 ns a row for 2, 8 and 64 streams, against 6 to 10 ns for Polars'
  sort of the concatenation on 14 threads (13 to 34 ns on one) and 29, 90
  and 546 ns for chained `merge_sorted`. Its own memory was measured at its
  bound, one chunk of each stream and one of output (22, 65 and 468 MB at
  the default 100,000-row chunk over 8M rows of 72 bytes); the process's
  peak, with Polars' row-group prefetch at 1, was 142, 535 and 751 MB, where
  Polars' readers of the same streams alone, read in turn, peaked at 104,
  199 and 731 MB and Polars' sort of the concatenation at 949 to 1,148 MB.

- **Cross-group operators** (PLAN 557): `rp.ops.cross_mean`, `rp.ops.cross_std`,
  `rp.ops.cross_rank` and `rp.ops.cross_quantile` reduce every group's row at one
  stamp of the clock and give each row the result, and `rp.ops.cross_ref`
  reads one reference row's value (the row its `where=` predicate picks)
  at each stamp. They run in `rp.stream.with_windows` under a `clock`.
  Under `closed="right"`, the default, a row reads its own stamp and is
  held until the stamp closes: Polars' `over(clock)` on the whole frame,
  to the bit for the mean's, the rank's and the quantile's tests but
  `"linear"`'s, which Polars reads from an index offset by a group's
  nulls. Under `closed="left"` a row reads the stamp before, known as it
  arrives. `neighbors=` names a List column of group keys, and each row
  reads the rows of the groups its list names. A weight above 0 and a
  value make a row a member; a cross-section of fewer than two members is
  null; a stamp earlier than the open one is refused by row. A rank
  takes Polars' tie rules but `"random"` and no weight; a weighted
  quantile reads only `"equiprobable"`, NumPy's weighted `inverted_cdf`.
  The state is the open stamp's rows, held to `max_state_bytes` (256 KB
  by default, at most 64 MiB, a warning past half and a refusal at the
  cap naming the row), never the stream's length. A formula target
  refuses a cross operator, since a model learns each group apart. Held
  to Polars' `over`, `group_by` and joins, `join_asof`, SciPy's
  `rankdata` and NumPy's `quantile` on one chunk, and to chunk
  invariance and a save and load at every stamp.

- **`rheon.spec.ddsketch`: quantiles and tail means of each column within a
  relative accuracy** (PLAN 544). A spec of `type = "ddsketch"` takes its
  columns as `targets`, the levels as `quantiles=[...]` and a `relative_accuracy`
  (default `tanh(1/128)`, about 0.0078), and writes `q<level>_<column>` and
  `es<level>_<column>` for each level and column, read before the row is
  added, beside `weight_sum`, `settled_frac` and `withheld_reason`; no
  `pred` or `coef`. Each column has its own DDSketch in each group (Masson,
  Rim and Lee's sketch with the `ddsketch` package's logarithmic mapping,
  sparse stores), every quantile within `relative_accuracy` of the exact one and every
  tail mean (the partial-mass rule over the buckets) within `relative_accuracy` times
  the tail's mean magnitude; its buckets and quantiles are the `ddsketch`
  package's (3.0.1). `window_rows` or `window_size` (with `closed`) reads a
  window's rows alone, a ring taking each row out of its bucket exactly; a
  `half_life` or `lam` decays every bucket, each step rounded once, so a
  bucket formed `k` rows ago is its exact decayed sum within a relative
  `2k 2^-53` (refused beside a window). A level is null until
  its rows identify it (`level_beyond_sample`), and 0.5 is refused by name.
  The buckets are checked against `max_state_bytes` as the rows go in. The
  state file gains the variant `DdSketch`, with no schema change (72 is
  unreleased).

- **`rheon.spec.tdigest`: quantiles of each column from a merging
  t-digest** (PLAN 544). A spec of `type = "tdigest"` takes its columns as
  `targets`, the levels as `quantiles=[...]` and a `compression` (default
  100, at least 10 and no ceiling but `max_state_bytes`), and writes `q<level>_<column>` and
  `es<level>_<column>` for each level and column, read before the row is
  added, beside `weight_sum`, `settled_frac` and `withheld_reason`; no
  `pred` or `coef`. `es<level>_<column>` is the expected shortfall, the
  partial-mass mean of the digest's own centroids past the quantile (within
  4.3% of the exact tail mean at compression 100), the lower
  tail below a level of 0.5 and the upper above it (0.5 itself is refused
  by name), in the values' own sign; the quantile is the value at risk. Each column has its own digest in
  each group (Dunning and Ertl's merging digest on the `k_1` scale), its
  rank error measured at most 2.0e-3 at compression 100 and 9.3e-4 at 200
  against exact ranks, and read within those tolerances of the `tdigest`
  package. A level is null until its rows identify it, `p (n + 1) >= 1` and
  `(1 - p)(n + 1) >= 1` for Kish's effective size `n`, and
  `withheld_reason` names the new `level_beyond_sample` there. The state is
  bounded by the compression, refused at the call past `max_state_bytes`;
  a `half_life`, `lam` or window is refused, naming the windowed DDSketch
  (`ewm_quantile` with a `window_size`) as the quantile that forgets. The
  state file gains the variant `TDigest`, with no schema change (72 is
  unreleased).

- **`ewm_moments`, moments to any order, and the window operator
  `rp.ops.ewm_moments`** (PLAN 554). A new spec kind,
  `rheon.spec.ewm_moments(name, terms=...)`, names its terms: each maps its
  legs, a column or a column lagged `k` back (`"x@1"`, `"x@5m"` on a
  temporal clock), to a power, and reads it as a central, raw or
  standardized moment or a cumulant (`kind`), plug-in or unbiased to order
  4 (`bias`, each statistic's Polars default), with its standard error
  under `se=True`, decayed or over `window_rows` or `window_size`. Skew,
  kurtosis, cumulants, co-skewness, autocovariances and autocorrelations
  are its terms, read before each row from one bounded state, merged a row
  at a time by Pebay's update. Its fields are each term, `se_<term>` after
  every term, `weight_sum`, `settled_frac` and `withheld_reason`. The window
  operator `rp.ops.ewm_moments(legs, half_life=..., kind=..., ...)` gives one
  term a call as a column of `with_windows`, read after its row, each value
  weighing the decayed time it is held over, as `rp.ops.ewm_var`'s does; fed
  those weights the spec gives the same bits. Held to scipy's `moment`,
  `skew`, `kurtosis` and `kstat`, numpy's weighted averages and `cov`,
  statsmodels' `acovf` and Polars' `rolling_skew` and `rolling_kurtosis`.
  Schema 72 gains `ewm_moments`' state and a window run's state the
  operator's, each absent from a file without them, so no file saved before
  moves a byte. No output of another model moves.

- **`spectral`, the power of each target at chosen periods** (task 491):
  an exponentially weighted Fourier transform on the clock (a row a clock
  unit without a clock column), read as scipy's `periodogram` with the
  decay's amplitudes as the window: `scaling` `"density"` (the default) or
  `"spectrum"`, the weighted mean removed under `detrend`. A direct
  transform at the periods given, `O(F)` a row, no FFT; its `sin` and
  `cos` from the `libm` crate, the same bits on every OS. A break empties
  the transform; the state is `8 (4F + 3)` bytes a target, held to
  `max_state_bytes`. `scaling="lomb_scargle"` reads the generalised
  Lomb-Scargle power instead (the share of the weighted variance a
  sinusoid explains, scipy's `lombscargle(normalize=True,
  floating_mean=detrend)` with the amplitudes as weights), which needs no
  even clock: two sums more, `8 (6F + 4)` bytes a target, its early rows
  guarded by the fit's spread, not a count. `window_size` (with `closed`,
  `snapshot_every`, `max_rows_between_snapshots` and `window_budget`)
  gives the sliding-window transform of the rows inside it: the rows in
  blocks, each block's sums at its own clock origin, a closed block turned
  once to a reference origin and added to a running total, written afresh
  when the reference moves; within 1e-12 of the direct sum over the
  window's rows from a thousand to ten million rows, with the clock near 0
  and near 2^40.
- **`ar`, an autoregression for each target** (task 486): AR(p), or any
  list of lags, by exponentially weighted least squares on lags the model
  keeps itself, with the features as exogenous regressors and the constant
  under `fit_intercept` (statsmodels' `trend="c"` or `"n"`). Each target is
  its own series: a ring of its last `max(lags)` learned values and a fit of
  its own, solved after every learned row. With no decay its coefficients are
  `AutoReg`'s on the same rows, within 1e-9; under decay, weighted least
  squares with the weights on the clock. A row of weight 0 or a null target
  is not a lag (`AutoReg(missing="drop")`), a session change or a capped gap
  empties the lags and keeps the fit, `embargo` is refused (a delay would
  make the lags older for the rows predicted than for the rows learned), a
  target predicts once its Gram is positive definite (no count of rows
  guards the early fits; `min_weight` defaults to 0), `emit_se_coef` is
  `ewridge`'s standard error of each target's fit, `select="aic"` or
  `"bic"` chooses the order after every learned row with Kish's effective
  count (`ar_select_order`'s choice with no decay), `window_size` cuts each
  target's fit at a span of the clock under one `window_budget` for the
  group (each target's fit a share), its definiteness checked on every row
  under a window,
  and the state, `8 max(lags)` plus at
  most `8 (4k² + 17k + 64)` bytes a target, is held to `max_state_bytes`
  when the spec is built. Spans: the half-life in rows or on the clock; the
  lags count learned rows only, since a value `ℓ` rows back has no meaning
  on a clock. New in the state at schema 72 (unreleased): the `Ar` variant,
  with its frozen fixtures.
- **Clock forms for the remaining counts of rows** (task 538, part 2), each
  beside its count and refused with it, each a number of the clock's units
  (rows without a clock) or a duration on a temporal clock, read off the
  rows' exact stamps, a row of weight 0 in none: `warm_span` for `kmeans`,
  `hmm` and `bocpd` (held to their 256 MiB warm-up limit as the rows come);
  `huber_refit_span` for `huber` and `sgd(loss="huber")` and
  `quantile_refit_span` for `quantile` (their buffers grow with the rows
  rather than being held at a count's full size, and are held to
  `max_state_bytes`, which `glm`, `huber`, `quantile` and `sgd` now take as
  every model with a state the data sizes does: 256 KB a group by default,
  at most 64 MiB, a warning past half and a refusal at the cap naming the
  group and the bytes; `glm`'s count is held to it too, its default
  unchanged); and the cadences `update_every` and `split_merge_every` for
  `kmeans` and `permute_every` for `corrchange`'s window, which fire every
  span since their last event as well as at their count. On a clock of one
  unit a row a start's span `D` is its count `D + 1`, and a cadence's `D`
  its count `D`, to the bit (`tests/test_rows_and_clock.py`, which also
  holds a start to the rows Polars' own datetime arithmetic gives on an
  irregular clock, a duration to its seconds on a number clock, zero-weight
  rows, chunking and a saved state for every entry). `update_every`,
  `split_merge_every` and `permute_every` were renamed to their `_rows`
  names before 1.0 so that the plain names could later take a clock form;
  they now do, and are no longer refused as old names. No output moves and
  no state file moves a byte where a spec gives what it gave before; per row
  `huber` and `sgd` with their default refit are level (arm64 release, best
  of 7, 20 features: 179.8 against 179.0 ns and 134.1 against 131.6 ns).
  `marginal`'s `bin_warm_rows` and `bin_refit_rows`, and `corrchange`'s
  `window_rows` and `monitor_rows`, take no clock form yet.

- **`refit_span` for `glm` and `expectile`: the first rows' refit over a span
  of the clock** (task 538), beside `refit_rows`' count, so a temporal
  clock takes `refit_span="1h"` as it takes `half_life="1h"`. A target's
  rows from its first learned row through the first row at least the span
  after it are refit once they hold a row per coefficient, the span read off
  the rows' exact stamps (integer nanoseconds on a temporal clock) and a row
  of weight 0 no row of it. On a clock of one unit a row a span of `D` is
  `refit_rows = D + 1`, to the bit; on an irregular clock it is the count
  Polars' own datetime arithmetic gives (`tests/test_refit_span.py`). How
  many rows a span holds the data decides, so its buffers are checked as
  they fill, as `hawkes`' and `expectile`'s clock windows and `garch`'s
  `warm_span` are: a warning past half of the cap, once a group, and an
  error naming the group and the bytes at the row that would pass it
  (`expectile`'s and `glm`'s `max_state_bytes`). Refused beside
  `refit_rows`, and in `expectile` beside a window. Every span of the clock
  that holds rows now decides its end and checks its cap in one place
  (`rheon_core`'s `clock_span`), `garch`'s start and the two clock windows
  included, to the bit. The audit of every span parameter in every kind,
  diagnostic and option, with the form each takes and why, is
  `docs/records/SPAN-INVENTORY.md`. No output moves where a spec gives what
  it gave before, and no state file moves a byte: the new fields are
  written only when set. Per row, `glm` and `expectile` at 20 features
  under the default refit run at the same speed (arm64, release, best of
  7: `glm` 1826 against 1821 ns, `expectile` 1838 against 1821 ns, load
  6-10).

- **Five more drift detectors for `emit_drift`** (task 508), chosen by
  `drift_kind` in place of Page-Hinkley, each still one flag a slot,
  `drift_<slot>`, and each honouring `drift_action = "reset"`:
  `"cusum"`, Page's (1954) tabular two-sided CUSUM on `resid / sigma`,
  `C± = max(0, C± + d(±z − k))` over the clock, `k` the `drift_delta` and
  `h` the `drift_threshold` (default 5 without a clock); `"adwin"`,
  Bifet and Gavaldà's adaptive window on `|resid|`; `"ddm"` and `"eddm"`,
  Gama's and Baena-García's error-rate detectors on `|resid| >
  error_above`, which they require (0.5 on a probability of a 0/1 target
  counts misclassifications); and `"kswin"`, Raab's windowed
  Kolmogorov-Smirnov test on `|resid|`, its older sample drawn from a
  seeded SplitMix64 by Floyd's algorithm so a stream draws the same in any
  chunks, flagging where the exact two-sided p-value is at most `alpha` and
  `D > 0.1`. Their settings go in `drift_options` by river's names and
  defaults. ADWIN gains `max_width` (default 1,000,000), so its window is
  bounded, and ADWIN and KSWIN take `restart = false`, the papers' form
  that keeps what a flag left; their state is checked at the call against
  `max_state_bytes` (256 KB a group, every slot together): ADWIN's
  `104 · levels + 104` bytes at `max_buckets = 5` (1,976 at a million
  rows), KSWIN's `8 · window_size + 48`. Held flag for flag to river 0.26.1
  (`drift.ADWIN`, `drift.binary.DDM`, `drift.binary.EDDM`) on a bank's
  residuals, KSWIN to `scipy.stats.ks_2samp(method="exact")` on the samples
  it draws, CUSUM to Page's recursion and, in Rust, to the published
  average run lengths at `k = 0.5` (168 rows at `h = 4`, 465 at `h = 5`).
  ADWIN, DDM, EDDM and KSWIN count rows of positive weight, not clock; a
  zero-weight row reaches none of them. A Page-Hinkley detector's state
  file is the bytes it was; the new kinds are written under their names
  (`Adwin`, `Ddm`, `Eddm`, `Kswin`, `Cusum`), frozen by the
  `bank_drift_kinds` fixture. *Performance*, a detector's own update per
  slot and row on arm64 (release, load 5): Page-Hinkley 11 ns (as before),
  CUSUM 4.5, DDM 8, EDDM 2, ADWIN 16 at `clock = 32` and 210 at
  `clock = 1`, KSWIN 0.7 µs at `window_size = 100, stat_size = 30` and
  2.5 µs at 1,000 and 100. Nothing moves for a spec without `drift_kind`.

- **A pipeline checkpoint: the states of a run's stages as one file,
  written in full or not at all** (PLAN 542).
  `rp.stream.save_checkpoint(path, {"grid": ..., "windows": ..., "bank":
  bank})` takes each stage's state as a `ModelBank`, a state's bytes or a
  state file's path, and `rp.stream.load_checkpoint(path)` gives each back
  as bytes, by name and in order, to load where it was saved; `with_windows`
  and `refresh_time` now take a state's bytes as `load_state` as well as a
  path. Each stage is its kind's own state file byte for byte, so it loads
  through that kind's loader at any version, and a kind added later is one
  more stage. The file is written to a temporary beside `path` through the
  hashing writer, flushed to the disk, renamed over `path`, and on macOS and
  Linux the folder is flushed after the rename, so once the call returns a
  stream processor can commit its offsets. On Windows a rename refused
  because another process holds the old file open (a virus scanner or an
  indexer, for a moment) is tried again for about 0.8 s before the save
  fails; the old file is never removed first, so a crash leaves the old
  checkpoint or the new one.

- **A weekly check for yanked locked versions** (task 540):
  `.github/workflows/yanks.yml` runs `scripts/yanks.py`, which looks every
  registry package of `Cargo.lock` up in crates.io's index and of `uv.lock`
  in PyPI's JSON API, and fails on a yanked version. Dependabot has no yank
  alerts, since GitHub's advisory database holds security advisories only.
  It runs on Thursdays and on a push that changes either lock.

- **`expectile`, expectile regression fitted one row at a time** (task
  501): the squared error with the rows above the fit weighed `tau` and
  those at or below it `1 - tau`, one level a spec. Each row's side is
  judged at the fit before it and the row enters mean-form sums at weight
  `w·a`: `S = λS + wa`, `G += (wa/S)(zzᵀ − G)`, `c += (wa/S)(zy − c)`,
  `β = (G + r·(W/S)·D)⁻¹c`, `r` the `ridge` on the slopes (default 1e-6,
  which keeps a constant or duplicated feature solvable from the first
  row; 0 the exact fit); a row's own update cannot move its residual
  across zero, so one solve a row is the whole step. Each target's first `max(200, 10k)`
  rows are refit exactly once (`refit_rows`, under `refit_budget`), the
  sums rebuilt at the sides the exact fit gives them; or a window of the
  last `window_rows` rows, or of the last `window_size` of the clock (a
  number or a duration, its edge by `closed`), is refit exactly on every
  row, warm-started, by weighted least squares at the current sides until
  no side changes. Against statsmodels' `RLM` with `MQuantileNorm(tau,
  LeastSquares())` on the same rows the refit and the window agree to
  1e-12 relative (the study measured 2.3e-14 and 7.6e-15), a window of the
  constant alone `scipy.stats.expectile` within 4 ulps of the largest
  target, and the one pass at `tau = 0.5` the decayed weighted least
  squares to 1e-12; elsewhere the one pass stands within the batch fit's
  own sampling error of the exact decayed fit (1.2 of it at worst). Rows of
  weight 0 count in no clock: the next row decays from the last row that
  counted, its gap taken once from the two rows' stamps, and the weighted
  rows' outputs are those of the stream without them, to the bit. State:
  `k(k+1)/2 + 2k + 4` numbers a target, and a refit buffer of
  `refit_rows·(features + 2)` numbers or a window of `window_rows` rows of
  `8·(features + targets + 1) + targets` bytes, each checked against
  `max_state_bytes` (256 KB by default, at most 64 MiB) when the spec is
  built; a `window_size` window, which the data sizes, is warned of at half
  the cap and refused at it, naming the group and the bytes. Cost on an M-series Mac at a load of 14,
  native release build: 1.75 µs a row at 20 features (glm 1.83, quantile
  0.46), and 21.5 µs a row for a window of 500 rows at 5 features.

- **`glm`, generalized linear models fitted one row at a time** (task 500):
  Poisson, Gamma, binomial and Tweedie regression, each with its log or
  canonical link (the Poisson's log, the Gamma's log and inverse, the
  binomial's logit, the Tweedie's log and power `μ^(1−p)`). Each row takes
  one Fisher-scoring step on the penalized likelihood, `G = λG + wW·zzᵀ`,
  `β += (G + R·I)⁻¹·wW(z̃ − η)·z`, each row's weight frozen at the fit that
  scored it; the prediction is the mean, made before the row. Each target's
  first `max(200, 10k)` learned rows are refit to convergence by penalized
  IRLS (`refit_rows`, under `refit_budget`), since without a start 23 and
  34 of 50 Poisson and Gamma streams at 20 coefficients stuck or ran away;
  while the buffer fills its rows are held to a step of 1 in their own
  linear predictor, and `max_step` is the alternative with no buffer, at
  1.5 to 2 times the refit's gap without decay. A row weight counts its row
  (statsmodels' `freq_weights`). Against statsmodels' `GLM` and glum over
  50 seeds at 20 coefficients the largest gap was 0.47, 0.33 and 0.61
  standard errors at 10,000 rows (Poisson, Gamma, Tweedie at `p = 1.5`) and
  0.20, 0.16 and 0.31 at 100,000. A target outside the family's range is
  refused, naming the row. Decay only, no window: an exact window needs
  each row in it. The family objects (variance, link, unit deviance,
  working weight and response) are written once in `rheon-core`'s
  `family.rs`, for the models that will reuse them. State: `k(k+1)/2 + k +
  1` numbers a target, and `refit_rows·(features + 2)` more until the
  refit runs, a group's buffers held to 256 KB when the spec is built.

- **`garch`, the GARCH family fitted one row at a time** (task 492): a
  conditional variance for each target, a zero-mean return series, from
  GARCH(1,1), GJR, EGARCH or FIGARCH (`vol`, truncated at `truncation`
  lags, 1,000 by default), with normal, Student-t or skewed-t innovations
  (`dist`; the t on `garch` and `gjr`, the skewed t on `garch`). Each row
  reports its variance before it is learned, its standardized residual and,
  at each of `forecast_rows`, the variance further ahead and its sum (below);
  `coef` holds the parameters.
  The parameters are learned by a recursive Gauss-Newton step on each row's
  score, `θ ← Proj_H(θ + a H⁻¹ g)`, projected onto the process's set in
  `H`'s own metric, after a start of `warm_rows` rows (2,000) or a
  `warm_span` of the clock fitted by the model's own projected Newton; a
  start that did not converge or sits on a bound doubles its rows and
  refits, at most twice. A t's `ν` is stepped as `ln(ν − 2)`. Variance
  targeting is an option of `garch` with normal innovations, with a
  Huber-clipped score; it forecasts worse than the free `ω` on persistent
  series. EGARCH's guard keeps its filter contracting: `α ≥ |γ|`, `α ≤ 1`,
  `arch`'s variance bounds, and the mean of `ln |β − (α |z| + γ z)/2|` held
  below 0 by cutting the step back, never by refusing it. No decay: the
  recursion is per observation, and a row of weight 0 or a null return
  steps nothing. The state is `8 (2k + m + n(n + 1)/2 + 9)` bytes a target,
  plus EGARCH's 512 bytes of residual bins, the start's buffer (16 bytes a
  row until it is fitted) and FIGARCH's ring (`8 M`), held to
  `max_state_bytes` (256 KB, at most 64 MiB). Against `arch`'s batch fit of
  10,000 simulated rows, 50 series a form: every parameter within 2 of
  `arch`'s standard errors on all 50, the out-of-sample log-likelihood lost
  to `arch`'s path a median 0.9 of its expected size and at most 2.6 times
  it; at 100,000 rows the median gap 0.04 to 0.14 standard errors. GARCH(2,2)
  is left out: its two `β`s are not yet held to a tolerance.

- **`pca`, principal components learned one row at a time** (task 505):
  the top `n_components` directions of the decayed covariance of the
  features, in state of `8 (2 + 3k + qk + q)` bytes for `k` features and
  `q` kept directions (one more than written), checked against
  `max_state_bytes` when the spec is built. Three methods: `"svd"`, the
  incremental SVD (scikit-learn's `IncrementalPCA` update, a row at a time,
  under decay and weights; exact while the data's rank is at most `q`),
  `"ccipca"` and `"oja"` (a gain, `learning_rate`, default 4). Per
  component its variance, its share, its loadings and the row's score, read
  before the row; a component is withheld until the test of the equality of
  its eigenvalue with a neighbor's passes at 1% at Kish's effective size,
  with a new `withheld_reason`, `"not_separated"`: every model's
  `withheld_reason` enum gains the category after the six before it, and
  no value moves: the release comparison reads the new category as the
  field's dtype moving. Moves: `*.withheld_reason`. Checked against
  `IncrementalPCA` (7.0e-13 rad), `PCA` and `eigh` on the weighted rows
  (1.4e-14 rad), and, for the stochastic two, their definitions and their
  convergence to `PCA`. No window: none of the three can remove a row.
- **`garch`'s forecasts at several horizons, with their sums** (task 559,
  in place of the single `horizon` and its `forecast_<t>`): `forecast_rows`, a
  list of row counts or a dict naming them, gives per target and horizon
  `h` the variance `h − 1` rows past the row, `var_h<h>_<t>`, and the
  sum of the variances over the `h` rows, `var_sum_h<h>_<t>`, the
  variance of the `h`-row return; horizon 1 is `var_<t>` itself. Every
  process takes them: GARCH and GJR by the recursion run ahead, FIGARCH by
  its weights over the forecasts and its ring, and EGARCH, which took one
  row only, by Nelson's closed form for normal innovations, the product of
  the news terms' moment generating function (`arch` simulates it; its
  simulation agrees within its sampling error). One pass makes every horizon
  and carries the sum, compensated; its work, the largest horizon times one
  step's (4, `truncation + 2` or 164 multiply-adds), is held under
  `max_forecast_work`, 2^20 a target a row by default, refused at the spec
  with the work it would take. Horizons count rows: the recursion steps once
  a learned row, so a span of the clock has no forecast. No state is added.
  The forecast's arithmetic is the single horizon's, `ω + P f` with `P = α
  + γ/2 + β`, so its values are unchanged to the bit; a state saved with
  `horizon = h` loads as `forecast_rows = [h]` and goes on to the bit.
- **`holt` and `kalman` forecast at horizons on the clock** (task 559):
  `forecast_spans`, spans of the clock past the row (numbers of clock units, rows
  without a clock, or durations such as `"30d"`; a dict names them), give per
  target and horizon the forecast `forecast_<h>_<t>` and its integral over
  the span `forecast_sum_<h>_<t>`, read before the row from the rows before
  it; at a span of 0 the forecast is `pred_<t>`, to the bit. `holt`'s is
  `l + b (s + Δ)` and `Δ (l + b (s + Δ/2))`, held to `statsmodels`' `Holt`
  forecast and scipy's integral of it; it has no forecast variance, since
  ETS's counts the innovations of the rows a span holds under fixed gains,
  which holds here only on evenly spaced rows of equal weight once the gains
  stop moving (it matched within 0.7% there). `kalman`'s is the prediction a
  row of this row's features would get `Δ` past the row with no row
  between, its integral, and its variance `forecast_var_<h>_<t>` from the
  covariance carried through the transition and the drift of the clock
  since the last observation plus `Δ`; against `filterpy`'s filter on the
  same rows the three agree to 1.4e-15. No state is added; a configuration
  without horizons is written as before. The Python `kalman` builder moves
  to a module of its own (`_spec.py` passed its 250 KB cap).
- **`garch` takes inputs in its variance equation, GARCH-X** (task 559):
  `features` are inputs `x` whose row's own value enters that row's
  variance, `π'x_t` added to GARCH's and GJR's `s_t` and to EGARCH's
  `ln s_t`, each `π` learned beside the process's parameters, by the start's
  likelihood and the online step, its sensitivity the filter's recursion
  driven by the input. The row's own input is read, as `rugarch`'s
  `external.regressors` read it (measured: its variance equation and the
  definition agree to 7.2e-16), so an input measured the row before is
  lagged by the caller. Under GARCH and GJR `π ≥ 0` and an input must be at
  least 0, so the variance stays positive: a row whose input is below 0
  reports nothing and is learned as a row of weight 0, named by a new
  `withheld_reason`, `feature_negative`, after `not_identified`. Under EGARCH
  `π` and the input take any sign. The start's test against constant
  variance takes one more restriction an input (`π = 0`; 16.3 for `garch`
  with one, χ² at 0.999), a `π` at 0 is no bound that makes a start wait,
  and a start waits (`not_identified`) while its information in the
  variance equation's parameters is singular to the rounding, as an input
  constant over its rows makes it. The forecasts at horizons past the row
  hold each input at its weighted mean over the rows learned. FIGARCH and
  variance targeting take no inputs; at most 8. A target's state is `8 (2k
  + q + m + n(n + 1)/2 + 9)` bytes, `k` parameters in the variance
  equation and `n` stepped coordinates each counting the `q` inputs' `π`,
  the `q` their running mean, and the start's buffer `16 + 8q` bytes a row:
  288 bytes for `garch` with two inputs, 168 with none. A spec with no
  inputs writes the state it wrote, to the byte, and its outputs do not
  move. `withheld_reason`'s new
  name changes its Enum's categories in every model's output. Moves:
  `*.withheld_reason`.
- **`hawkes`, a self-exciting point process** (task 498): each target a
  node, a value above 0 on a row an event of that mark; exponential kernels
  at the given `kernel_decays`. Each row reports every node's
  `intensity_<t>` before the row's events, from the fit on the rows before;
  `coef` holds each node's `mu` and `alpha_<j>_beta<β>`. The fit is the
  least-squares contrast's minimiser exactly, read at each row from a state
  of `8 (k + D (1 + k) + D (D + 1) / 2 + 2)` bytes (`G` read from `b` and
  the node pairs' marks): tick's minimiser to 4e-14. Forgetting per unit of
  the clock (`half_life`), or a window of the last `window_events` rows
  with an event, removed exactly, the group's state held to
  `max_state_bytes` (256 KB by default) at the call. A fit the events
  cannot identify (a scaled pivot of `G` below `1e-10`) reports no
  intensity. A row's weight gates its events and scales none.
  Or a window of the last `window_size` clock units (task 538: every model
  works on rows and on the clock where it can), the events of the last that
  long, observed over the same span, agreeing with tick refit on them to
  5e-14; its edge is the window kinds', `closed="right"` (the default) or
  `"both"`, decided on the rows' exact stamps. The events a span holds are
  the data's, so its state is held to `max_state_bytes` as the rows go in: a
  warning past half of it, once for the group, and an error at it, each
  naming the group and the bytes. Under a window `weight_sum` and
  `min_weight` read the weight of the event rows inside it. On a temporal
  clock the span is a duration (`window_size="5m"`) and the kernels are
  given by their half-lives (`kernel_half_lives=["500ms", "2s"]`, `β = ln 2
  / half-life`, in place of `kernel_decays`), the intensity and `mu` in
  events per second. A row of weight 0 counts in no clock, is in no window
  and no `weight_sum`, and is still read (task 539).
- **`realized`, realized volatility and the jump tests on it** (task
  499): each target a series of returns; each row reports, from the returns
  before it, the realized variance `rv`, the bipower and tripower
  variations `bv` and `tv` (which leave jumps out), the tripower quarticity
  `tq` and Barndorff-Nielsen and Shephard's adjusted ratio test `bns`, and
  of its own return Lee and Mykland's statistic `lm` (the return over the
  volatility of the returns before it, `lm_window = K` returns of its own or
  the measures') and its flag `lm_jump` at confidence `lm_beta` (0.99). No
  small-sample factor, as the papers: a window of `W` returns holds `W - 1`
  products and `W - 2` triples. The count of returns `n` both tests read is
  Kish's effective count of the returns' weights, decayed or in a window;
  the quarticity's factor is their weight. One pass, a decay (the default form), a window of rows
  (checked against `max_state_bytes` when the spec is built, refused naming
  the largest that fits) or of the clock (`window_size`, `closed`; checked
  as the rows go in, a warning past half of the cap and a refusal at it).
  The sums are TwoSum-compensated pairs: a day of 23,400 returns keeps the
  rounding of its terms, and a window takes a leaving jump back exactly.
  State `8 + 144 m` bytes for `m` targets; a window `32` and `16 + 56 m` a
  row; `lm_window` `16 (K - 2) + 32` a target. Against R's `highfrequency`
  and `yuima` and Python's `hfvol` (test-only; R's through rpy2 in its own
  `r-oracles` group and CI job, the `r_oracle` marker), with their
  small-sample factors divided out: RV and BV to a few units in the last
  place, TV and TQ to 64, the ratio test to the rounding of its difference,
  `lm` to 8 ulps of `intradayJumpTest`'s (`dontIncludeLast = TRUE`), whose
  flags at `alpha = 0.05` are the rows past the paper's critical value.
- **`power_variation`, power variation and kernel-weighted autocovariance
  sums** (task 555): each target a series of returns; each row reports,
  from the returns before it, each named term (`<term>_<t>`) and the count
  of returns `n_kish_<t>`. A term is a multipower sum of consecutive absolute
  returns at any powers, oldest first (`normalize` gives Barndorff-Nielsen
  and Shephard's multipower variation, so `realized`'s `rv`, `bv` and `tq`
  are terms, the first two to the bit, under a decay too), or a kernel sum `Σ r_j² + 2 Σ_h c_h
  r_j r_{j-h}` up to a bandwidth `H` with the Bartlett, Parzen,
  Tukey-Hanning or rectangular kernel at `c_h = k(h/(H + 1))`; `flat_top`
  for the flat-top realized kernel's `k((h - 1)/H)`, `center` for the sum
  about the mean (the HAC long-run variance times `n`). A `scale` of `K`
  takes a term of the `K`-step returns, averaged over the `K` offsets, from
  which two-scale realized variance is composed in Polars. No small-sample
  factor. The forms are `realized`'s: one pass, a decay, a window of rows
  or of the clock, each checked against `max_state_bytes`; a term is in a
  window while every return in it is. State `8` bytes and, per target, `16`
  a sum and `8` a return a term reaches back over. Against R's `yuima`
  (`mpv`, any powers) and `highfrequency` (`rMPVar`, `rKernelCov`) to 9 ulps
  and 2.2 ε of a kernel sum's scale, `sandwich`'s `kernHAC` to 1.2 ε,
  Python's `arch` (its kernel long-run covariances) to 0.2 ε and `hfhd`
  (`krvm`, `tsrc`) to 3 ulps, test-only.
- **`kalman(covariance_form="square_root")`** (task 281 (3)): the filter
  holds its covariance as an upper-triangular factor, `P = C Cᵀ`, and
  updates the factor by Carlson's step, so a vague prior costs it no
  digits. The default, `"covariance"`, subtracts two numbers of `P`'s size
  on each row and rounds at `u·p0`: at `p0 = 1e12` it was 6.7e-5 off the
  posterior in a coefficient where the square root was 1.0e-13, and at
  `p0 = 1e15` its predictions were up to 0.78 off statsmodels' exact
  diffuse filter where the square root's agreed to 3.3e-13. Use it for
  `p0` of about 1e8 or more. On arm64 it costs 1.14 to 1.72 times the
  covariance form's time per row with no drift, and 2.4 to 16 times under
  `coef_half_life` or `q`, at 5 to 50 coefficients. The default is
  unchanged and moves no output bit. The state's schema is 68: a state of
  the square root says so in `covariance_form`, written only there, and a
  state of 67 or earlier loads as the covariance form it is, to the bit.
  It holds at any scale of the noise inside the input bound: Carlson's
  step took the root of a product of two numbers of the noise's order,
  which overflowed from a noise near 1e154 (the coefficients finite and
  wrong, 2.2 off statsmodels' exact diffuse filter at a target scale of
  1e80) and underflowed from one near 1e-154 (every prediction withheld);
  where that product is not a normal double the two roots are taken apart,
  and the filter is 4.1e-15 off statsmodels at every scale.

### Fixed

- **The incomplete beta and gamma functions in the deep tail** (PLAN 558).
  `betainc`, `gammainc` and `gammaincc` now compute with the core's own
  series and continued fractions on `libm`, in place of the earlier ones,
  which lost many digits where the value is small: `gammainc` reached
  74.7 million ulps against mpmath at `a = 20`, `x ≈ 1.7e-6`; now 10. Max
  ulps against mpmath over the test grid: `gammaincc` 38,103 to 144; `betainc`
  1,492 to 512. `ln P(a, x)`, which `cm_eb` reads, is in log space below
  `x = a + 1`, so it stays finite where `P` underflows (at `a = 150`,
  `x = 10⁻⁶`). `ln Γ`, `ψ` and `ψ′` are one copy, unchanged to the bit.
  `Moves:` the callers' outputs: `student_t_sf` 1,950 to 54 ulps (its
  p-values in `rheon.polars` evaluations, `special_student_t_sf`); `chi2_sf`
  189 to 9 ulps (`special_chi2_sf`); `special_betainc`, `special_gammainc`,
  `special_gammaincc`. Four points move away from mpmath, all in the tail:
  `betainc` at `a = b = 150`, `x ≈ 0.0085` (289 to 512 ulps, value 5e-223);
  `gammaincc` at `a = 150`, `x = 700` (121 to 144); `student_t_sf` at
  `df = 4`, `t = 30` (1 to 8); `gammainc` at `a = 0.43`, `x = 1.7e-6`
  (3 to 7). The test bound for each function is its new maximum over its grid.

- **A bank fed only Rust Arrow chunks writes a nanosecond clock's fields
  as instants** (PLAN 591). An `ArrowChunk` whose clock is
  `ArrowCol::Nanos` names no dtype, and its clock was read as no type at
  all, so the bank kept a number clock and wrote `scored_clock`,
  `learned_clock` and the other clock fields as nulls. The nanoseconds are
  now a naive `Datetime("ns")`, the fields and the state a `Datetime("ns")`
  column of a frame gives. Only a Rust caller building chunks by hand met
  it: the Python package and the command line read frames, whose clock
  carries its dtype, and a bank that had kept a clock type goes on in it.

- **`gmm`'s start also tells its components apart on rows its fits did not
  see** (PLAN 584; review 2026-11-29, §5). BIC and the convergence rule are
  asymptotic in rows over parameters; at 16 rows a two-component `full` fit
  (11 parameters) passed BIC by 16.6 with a component variance of 0.025. On
  seed 11 of the scikit-learn comparison that start let about 70 rows of the
  far cluster into the wide component's sums, where under `half_life=inf`
  they stay at `1/n` each: after 4,000 rows a covariance entry was 0.78 off
  scikit-learn's fit and the mean log-density −3.141 against −3.093, a point
  one pass of batch EM leaves at once. Condition 2 now also asks the last
  try's fits with `K` and `K − 1` components, scored on the rows added since,
  to differ by `delta_bic / 2` in summed log density (at the rows' Kish
  size): a prequential log Bayes factor on BIC's scale, valid at any count of
  rows. The `K − 1` fit is kept in the state until the next try (`gmm`'s
  layout within unreleased schema 72; fixtures regenerated). Seed 11 now
  starts at 128 rows and ends within 0.0015 of scikit-learn's covariance;
  over 50 seeds `full`'s worst covariance gap is 0.0057 (0.0094 over the 49
  others before), so its band in the test is back at the other types' size,
  `(0.0003, 0.0021, 0.0076)` from `(0.023, 0.2, 1.0)`. Starts move one or
  more doublings later on 18 of 50 seeds of `full`, 6 of `diag`, 2 of
  `spherical` and 19 of `tied`; no type's worst gap grew. Moves: `gmm.*`.

- **`garch`'s Euclidean fallback projection stops each parameter on its own
  scale** (PLAN 584; review 2026-11-29, §6). Dykstra's sweeps stopped when no
  coordinate moved by `1e-14` of the point's *largest* coordinate. `ω` is a
  variance and the other parameters are pure numbers, so they stopped
  `1e-14 ω` short of the projection: `1.7e-10` at `ω = 1e4`, `1.5e-6` at
  `1e8` and `1.5e-2` at `1e12` (a standard error of `α`), an accuracy that
  depended on the target's units although GARCH is equivariant to them. Each
  coordinate now stops at `1e-14` of its own size (at least 1); every set
  bounds `ω` alone, so the stop was the only place the units met. Held to
  the projection by its optimality conditions on the unit-free block at
  `ω` from `1e-6` to `1e12` (within `1e-12`; the old stop failed at `1e4`).
  Over every projection the state fixtures' runs make (29,023), none is
  further from that exact projection than before by more than `1e-12`, and
  27 come closer by up to `1e-11`. No emitted output moved: 8 forms, 3
  seeds and the series scaled by 1 to `1e6` (`ω` to `1e12`), 96 runs, are
  bit-identical. The withheld start fits of the `garch_skewt` fixture's
  state (`ν` at its floor of 2.05, `λ` at −0.99, where the optimizer's
  active set turns on residues of `1e-15`) took other paths: the 100-row
  fit to a higher maximum (log-likelihood 102.41 against 102.26; sweeps run
  until nothing moves reach 102.42), the 200-row fit to a lower one (198.18
  against 199.18, which those sweeps keep).

- **A refit that has run returns its group's reservation against
  `refit_budget`** (PLAN 584-tr, review item 2b (i)). Each new group of
  `huber`, `quantile`, `sgd(loss="huber")`, `marginal`'s bins, `glm` and
  `expectile` reserves the most its refit buffers can hold, and kept it for
  the bank's life, though the buffers are freed when the refit runs: once
  the first `budget / reservation` groups had arrived, every later group
  gave its refit up, however long ago the first ones finished (under
  `glm`'s default adaptive refit, about 1,280 groups in 320 MiB). The
  reservation now goes back on the row the refit runs, and a new group is
  admitted when, at its first row, the reservations of the refits still
  waiting leave room for its own, so the budget bounds the buffers held at
  once. Which groups refit still depends on the rows alone: a new group
  that the budget cannot take without a reservation its own chunk returns
  waits until the groups before it have run their rows, the ones whose
  refits are in doubt a row at a time, so a chunk of 1 row and one of the
  whole stream admit the same groups. Where a spec can start a group's
  model over (`restart_after_step_back`, `session_gap="reset"`,
  `group_close="session"`, `drift_action="reset"`), whose rebuilt model
  refits again, each reservation is kept for the bank's life, as before. A
  state of schema 71 or earlier loads with the reservations of its
  waiting refits. Only a bank whose budget binds moves: a group arriving
  after another's refit has run now refits where it gave its refit up.
  Moves: `huber.*`, `quantile.*`, `sgd.*`, `marginal.*`, `glm.*`,
  `expectile.*`.
- **A `prior_from` parent pooled over a grouped child's groups is refused
  under a row embargo** (PLAN 584-tr). Without a clock an embargo counts
  the rows of its spec's group, so a parent with no `group` released each
  label after that many rows of the whole bank, sooner than the child's
  group did, and its coefficients passed the label to the child before the
  child's own embargo had: with two groups alternating and an embargo of 3
  on both, a target moved at row 60 moved the child's predictions from row
  63, where its group releases it at row 66. The bank now refuses such a
  parent, or one grouped by another key, when it is built, as `seqtest`
  refuses a test pooled over a side's groups, naming the remedy: give the
  parent the child's `group`, or give both specs a clock and the embargo
  in its units. A grouped parent under a pooled child, the same grouping,
  and any grouping on a clock are accepted, and nothing they compute moves.
- **`seqtest(a=, b=)` refuses a comparison that would count a trial before
  its label is released** (PLAN 584-tr, review item 7). A side under an
  `embargo` or a `label_clock` writes its residual on the row it scores,
  from a label a live run has only later; the test counted that trial at
  the row, so a backtest crossed `log(1/alpha)` earlier than a live run
  could act on it, by the delay. The bank now refuses such a test when it
  is built, as it refuses a `prior_from` parent whose delay is shorter than
  its child's, naming the remedy: give the test an `embargo` at least the
  side's, on the side's clock (and, without a clock, its group), or the
  side's own `label_clock`. The test's own embargo already held each trial
  to its release: over 400 rows with sides at an embargo of 5, 188 trials
  were in the test at row 200 with it, the 188 labels released by then,
  and 192 without it. No number moves: a bank this refuses gave the early
  numbers, and one it accepts is unchanged.
- **`glm`'s adaptive refit no longer commits a fit that a few rows of high
  leverage determine by themselves.** Its rule for a fit with a row past the
  leverage cut, at most one row in 20 above half the cut, now also asks the
  rows under it to determine, by their own information beside the ridge, at
  least half of the fit's effective degrees of freedom. Under a Tweedie power
  of 3, a target of `2.7e-15` among 128 rows gave a penalized fit with `|β|`
  29 that met that row's `ln y` and sent every other row's mean far past its
  own; whether it was committed turned on whether its IRLS reached its
  rounding-floor stop within its passes, which the targets' last bits
  decided, and once committed the path stayed past 10 to the end. It now
  waits for the next doubling, whose fit is the stream's. No fit the rule
  committed over the 500 default streams of the GLM second-opinion tests, nor
  any of the canonical-link grid's, moved (in each the rows under the cut
  determine about all of the fit). Moves: `glm.*`.
- **Stage 1c review residue (`578c`/`578e`/`578j`) and hot-path instruction
  budgets:** closed `MERGE-2` (exact `i128` `restart_after_step_back` past 104
  days / `2^53`), `MERGE-4` (eager `by`-dtype validation, `restarts` overflow
  guard, damaged-state reporting, compound dtype names), `BANK-4` (typed empty
  chunks validate clock dtype conflicts), `BANK-11` (refused chunks forget
  fresh formula resolvers), `BANK-12` (`ArrowCol::Num` reaches formula targets),
  `PY-15 (5, 6)` (`gram.py` mapping and shape checks), `DIAG-10 (2, 3)`
  (scoring-clock late-row preservation and `HeldMedian::Tree::rescale`
  bottom-up sum recomputation), `PY-10` (`rp.sim.regimes` validation and
  boundary-PSD jitter), `PY-13 (1)` (`glm` uncentred limits), `TEST-3`
  (binomial refit parity), `TEST-6` (HMM docstring figure), `TEST-11`, and
  `TEST-10` proptests (fixing overflow bugs in `spectral.rs` and
  `realized`/`power_variation`). Outlined `Audit::step_with_hll` and checked
  window decay memos before the `MASS_SCALE_FROM` branch to recover
  `audit_continuous` and `window_ewm_*` instruction counts, and tightened
  `window_clock_step_running` by −44.02% (`3,107,954` to `1,739,908`).

- **FIGARCH start identification uses `SE(d)` at `α = 0.001` instead of fixed
  row floors** (GARCH-8 (2); the user, 2026-11-27). Removed FIGARCH's
  2,000-row `warm_rows` floor (`warm_rows >= 1`) and 50-row `warm_span`
  wait (`warm_span` closes on the span directly); FIGARCH now gates start
  acceptance on `SE(d) <= 1 / (2 sqrt(chi2_1(0.999)))` (about `0.1520`) from
  Kish-scaled expected Gaussian Fisher information, reusing `garch`'s own
  `α = 0.001` level on `d`'s `[0, 1)` domain with 0 state bytes added and 0
  ulps moved on existing fixtures and goldens.

- **Row-only `with_windows` calls no longer carry a placeholder sum kernel**
  (`WINDOWS_VERSION` 14 to 15 within unreleased schema 72). Row-only calls
  (`increment`, `tick_sign`, `run_length`, `clock_lag`, `clock_drift`,
  `clock_step`) now run an empty 0-kernel clock-only core and skip dummy
  input evaluation (`queued == 0`, ~300 B/group smaller state; arm64 release
  default layout -31% to -60% ns/row, x86-64/aligned timings owed at task
  583), with bit-identical outputs and a v9–v14 loader that verifies and
  strips the legacy stand-in cleanly.

- **Atomic span and window state-cap enforcement across all 16 `HeldCap`
  models** (SPAN-2, SPAN-3, REG-11). Checking `max_state_bytes` now runs
  read-only across all targets and post-expiry window bytes before mutating
  any online state, clock, or earlier target buffer; once over cap, subsequent
  rows leave pre-cap state unchanged.

- **Stamp-gated `predict_with_floor` and clock-window scored reads**
  (PLAN 578f follow-up). Routed ungated `predict_with_floor` and scored
  reads through exact row stamps across `hawkes`, `ewm_moments`, `expectile`,
  `isotonic` (including pre-trim floor detection), `ddsketch`, and
  `corrchange`, and fixed temporal `label_clock` scored-row stamp origin so
  window edges match learned steps to the bit.

- **Import-time x86-64 CPU check verifies OS YMM support and enforces W^X on
  Windows** (PYO3-2 (1, 2)). Checks CPUID `OSXSAVE` and `XGETBV` XCR0 bits
  before reporting `avx`, `avx2`, or `fma`, and allocates Windows stub memory
  `PAGE_READWRITE` before `VirtualProtect` to `PAGE_EXECUTE_READ` (freeing
  on failure). Added the 50-seed `isotonic` oracle-ledger grid (PLAN 573).

- **Window operators hold finite means, variances and rates at extreme
  half-lives up to `f64::MAX`** (WIN-4, WIN-5, WIN-10 option (b)). Each
  kernel with finite `half_life >= 2^511` now scales its masses into a
  power-of-two unit `2^k` so `half_life * scale` stays in `[2^510, 2^511)`,
  preventing overflow in `h / ln 2`, `m * x`, and `V1^2` without adding
  state bytes or bumping `WINDOWS_VERSION`. Where `t * ln 2 / h < 2^-53`,
  mass reads the linear scaled interval `t * scale` directly, and
  `Stat::Rate` uses clock-unit `clock_mass` with an overflow guard. Below
  `half_life = 2^511` no bit moves.

- **Remaining core state-file load checks** (STATE-3). State restoration
  now verifies span/window byte caps on load (`glm`, `expectile`, `sgd`,
  `robust`, `bocpd`, `hmm`), `rls` factor pivots and finiteness, `sgd`
  `StepGain` invariants on both serde and `State::restore`, and weight
  invariants in `glm`, `expectile`, `bocpd`, `hmm`, and `lasso`, with no
  schema bump and no change to valid saved states.

- **Resolved five RUSTSEC advisories in `Cargo.lock`** by updating `url`
  (2.5.8 to 2.5.9), `form_urlencoded` (1.2.2 to 1.2.3), and `zstd` /
  `zstd-safe` / `zstd-sys` (0.13.6 / 7.4.2 / 2.2.0) under MSRV 1.95.

- **`emit_breaks` no longer keeps a residual whose square overflows**
  (W14-15, found by a sweep of every kind with a row at the input bound
  and a save after it). A residual is not bounded by the inputs' bound: an
  `ar` or `vector_ar` fit whose lag was `1e100` predicted the row after it
  past `1e154`, and the recursive residuals' spread, `Σ ω v²`, became
  `inf` for good. Every later residual was then studentized to 0, and the
  state was refused at its load as "shaped for other features, lags or
  levels". Such a residual now only ages the sums, as one that is not a
  number does. Only the rows after such a residual move. Moves:
  `*.studentized_*`, `*.cusum_*`, `*.break_wald_*`.

- **A `garch` state saved after a row at the input bound loads again**
  (W14-15, from TEST-11's property test: 133 returns, `1e100` at row 123,
  saved after it). After a squared return of `1e200` the step's `ω` is near
  `1e195`, and the projection in the step's metric, whose tolerance its
  point's scale sets, left GARCH's and GJR's `α` and `β` at `ω`'s
  rounding, `1e167` to `1e180`: an explosive process, outside the set the
  load reads, so the load refused it as damaged. The step now holds the
  sum's bound, `α + β ≤ 1 − 1e-4` (GJR's `α + γ/2 + β`), as it holds the
  bounds at 0, cutting a sum past it back to the bound; a point the
  projection left inside its own tolerance keeps its bits, so no stream
  without such a row moves. Under variance targeting the same row took an
  entry of the information matrix past `1e308`, `inf` for good: no step
  was solved again and the state was refused too. A row whose update a
  running mean cannot hold is now not learned, as an absent residual is
  not. Each form and shape, after `±1e100` and the row past it, now loads
  and goes on to the bit (`a_state_after_a_row_at_the_input_bound_loads_and_goes_on_to_the_bit`),
  and a state outside the set is still refused. Only the rows after a row
  at the input bound move. Moves: `garch.*`.

- **`glm` under the log link no longer runs away on an upward step**
  (PLAN 581, GLM-4; from Rheon C's oracle work). The Fisher step moves the
  row's own `η` by `δ = q' w μ^(1−p) (y − μ)` (`q' = x̃'(G + R I)⁻¹x̃`, `p`
  the variance power, 1 for the Poisson and 2 for the Gamma): downward by
  less than 1, but upward by an amount that grows as `y μ^(1−p)` without
  bound as `μ` falls. With `refit_rows = 0` and `step_cap = inf`, over 100
  seeded streams of 300 rows at 3 coefficients, the coefficients passed 10
  on 0, 17, 0, 1, 7, 35 and 64 of them (Poisson, Gamma, Tweedie at `p` 1.2,
  1.5, 1.8, 2.5, 3); under the default spec, whose cap is off after its
  refit, one target 1000 times its draw at row 250 sent them past 10 on 14,
  41, 17, 38 and 48 of 100 (Poisson, Gamma, Tweedie at 1.5, 2.5, 3). Now,
  on every learned row the start's cap does not hold (no refit, or once it
  has run), an upward step that would carry `η` past `ln y` is scaled, as
  `max_step` scales one, so that `η` lands on the root `u` in `(η, ln y]`
  of the row's own proximal problem, `u − η + w q e^((1−p)u)(e^u − y) = 0`,
  `q = x̃'(λG + R I)⁻¹x̃` before the row (by Sherman-Morrison from the step
  already solved: no second solve), the smaller of its scale and a cap's
  winning. The root is a bracketed Newton solve, run only on such rows.
  With it no seed of either set passes 10, against statsmodels' family
  objects and scipy's `brentq` row by row and statsmodels' `GLM` at the
  end (`tests/test_second_opinion_glm.py`, in the oracle ledger as
  `log_link_guard`), and over 100 seeds a family of the Rust tests' own
  streams, where the step without it ran away on 0 to 57 (no refit) and 23
  to 44 (default spec) (`glm/guard_tests.rs`). It is a floor, not a
  remedy: without a refit the first rows' curvature stays in `G`, and the
  refit or a cap of 1 makes the fit accurate. A row it does not fire on is
  the Fisher step's to the bit: over the 1,440 log- and logit-link runs of
  the grid that checked the exact step's change (refit waiting, run and
  given up, capped and not, decayed and weighted), the 1,321 with no firing
  row gave every output's bits as before, and the 119 with one moved (116
  of them without a refit, 3 of the 288 after a refit of 40). The start's
  cap still holds the rows before the refit, where the guard would have
  fired on 17 to 30 of 100 calm streams. The logit link takes no guard: its
  step moves `η` by `w (y − μ) q'`, at most `w |x̃|²/R` either way, and
  over 960 seeded streams (3 and 21 coefficients, means down to `e^−7`,
  0/1 and fractional targets) it passed 10 on none. No measurable cost on
  arm64: a calm stream and one with a target 1000 times its draw every
  100th row, at 3 and 21 coefficients, after a refit of 210, ran 0.98 to
  1.02 times the time before at the median of 6 ABBA rounds, an identical
  binary 0.98 to 1.02 (release, load 6 to 13); not timed on x86-64.
  Moves: `glm.*` on rows where the guard fires (the golden pipeline's
  `glm` at row 119, 41.87 to 3.87 against a target of 0.10; the current
  `glm_cap` and `glm_refit_done` state fixtures).

- **`glm` under the inverse and power links fits each row exactly after
  its refit** (PLAN 581; review 2026-11-23, GLM-3 (1)). These links give a
  mean only where `η > 0`, and the Fisher step scored a row at the fit
  before it: one Gamma target 1000 times its mean pushed `β` past the
  domain's edge, the rows after it had no mean and taught nothing, so none
  brought it back -- 197 to 998 null predictions after a refit that had
  run in 11 of the 18 seeded streams of `glm/prox_tests.rs`, and on the
  statsmodels grid's stream below, 58 standard errors off with 454 null
  in its first seed (measured on 8f43d614); a group whose refit was given up past
  `refit_budget` kept every coefficient at 0, no mean, null for good. Once
  a target's refit has run or been given up, each learned row now
  minimises its own penalized deviance, `w d(y, μ)/2 + (b − β)'(G + R I)(b
  − β)/2`: its `η` moves along `P x̃` to the one root `u > 0` of `u − η +
  (w q/(p − 1))(y − u^(−1/(p−1))) = 0` (`q = x̃'P x̃`, `P = (G + R I)⁻¹`;
  the Gamma's in closed form, the Tweedie's by Newton's passes), which lies
  between `η` and the link at `y`, and `G` takes the row at the smaller of
  its Fisher weights before and after. The start's cap of 1 no longer
  holds a given-up group's rows under these links; `max_step` still holds
  `|u − η|`. Against statsmodels' `GLM` (held to the link's domain:
  restarted from the in-domain minimum where its IRLS settles on negative
  means) on 16 adversarial streams of 3,000 rows, 20 seeds each
  (`tests/test_second_opinion_glm_canonical.py`, in the oracle ledger):
  the median seed 0.03 to 0.21 standard errors off without a far target
  (0.58 at 20 features), the worst 0.11 to 0.86; with a target 1000 times
  its mean, or a first target of 1e6, the median 0.8 to 1.6 and the worst
  6.2 (58 before), at most 16 null predictions after the refit (933
  before). The log and logit links keep every bit: the digests of 1,440
  runs over the Poisson, Gamma, binomial and Tweedie under them, with the
  refit waiting, run and given up, capped and not, decayed and weighted,
  were equal before and after, and `glm/prox_tests.rs` replays their rows
  through the Fisher step to the bit. With neither a refit nor a cap under
  the power link, over 100 seeded streams at each of five powers from 1.2
  to 3, the Fisher step ran more than 20 standard errors from the batch fit
  on 6% to 45% of them, the exact step on none. The ridge under these links is not
  free of the target's units (`β` is on the scale of `1/μ`), now said in
  the docstring and MODELS.md. Moves: `glm.*` (the Gamma's inverse link
  and the Tweedie's power link only).

- **`glm`'s refit at the log link's clip, a refit given up, and rows at
  the doubles' edges** (review 2026-11-23, GLM-1, GLM-3 (2), GLM-4, GLM-5).
  The refit of the first rows started at `ln ȳ` and read a row's score at
  the clipped mean `e^30` as if it were not clipped, while its objective,
  flat in `η` past the clip, read the clipped mean: at a Poisson target of
  1e14 the intercept went to 32.33, and at 1e25 to 1e6, reported as
  converged. A row past the clip now has no score or curvature in the
  refit, the start is held to the clip, and the fit stops at the clip's
  edge, the nearest mean the link gives. A line search that finds no step
  lowering the objective is convergence only where the full step's
  predicted fall is too small for the objective to show; otherwise the fit
  stands and counts in `solve_failures` (under the Gamma's inverse link a
  start `1e15` times worse than the fit in reach was reported converged).
  A group past `refit_budget` kept no step cap where the spec left
  `max_step` out (a row moved its own `η` by 2.6); it now keeps the
  start's cap of 1. A row whose score overflows (`x = 1e100` at `η = −30`)
  teaches nothing, as one whose Gram overflows does, where it left `1e298`
  in the Gram and froze that direction. The Tweedie deviance past the
  largest double is `+∞`, not NaN, and the Gamma's where `y/μ` underflows
  is finite; no family takes an infinite target; a negative weight handed
  to the model directly is a weight of 0. Every row inside the clip, with a
  refit that runs or no refit, keeps its bits. Moves: `glm.*` (the cases
  above only).
- **`expectile`'s windows and refits keep no fit of rows that left, and fit
  a constant, far-off or dead feature** (review 2026-11-23, EXP-1 to
  EXP-4). At `τ ≠ 1/2` a clock window emptied by a gap, or a row window
  with fewer rows carrying the target than coefficients, read the fit of
  the rows that had left; it now reads none, as `τ = 1/2` did, and the
  lost fit counts in `solve_failures` at every level. The exact refit, of a
  window or of the first rows, falls back, where its raw solve fails, to
  the solve about its rows' own weighted means: a feature constant at
  -1500 read NaN on every row of a window, and one at `1e6 + 1e-3 N(0,
  1)` too; each now reads the exact fit. The solves about the means read
  the pivot floor against each pivot's own diagonal, so a feature that is
  always 0 beside one of spread 1e7 is fitted under the ridge, where the
  one pass froze at an early row's fit. On the row clock, `predict` and a
  row of weight 0 read a window `d_clock` rows on, as a numeric clock reads
  it `d_clock` units on (the bank scores a row of weight 0 by `predict`,
  so this moves rows scored under `embargo`). A clock window's `min_weight`
  gate reads the weight the row reports, the window's before the rows
  that leave at the row, as `n_eff` and `hawkes` read it: a row reporting
  `weight_sum` 5 against a floor of 3 was withheld with no reason. Every
  stream whose solves passed their floors keeps its bits. Moves:
  `expectile.*` (the cases above only).
- **A spec is refused for what no stream can carry, and by its own key**
  (the 2026-11-23 review, batch i, PLAN 578i). A NUL character in a
  feature, a feature set, a `deco` block, an `ew_class` class or any column
  a spec names reached a field name of the Arrow export, which panicked
  after the bank had learned the chunk; each is refused when the spec is
  checked. `kmeans`' `update_every` and `split_merge_every` and
  `corrchange`'s `permute_every` at `inf` write `"inf"` in JSON, where
  `null` made `resolved_defaults` and the state's JSON export refuse. A
  refit's count given beside its span is refused at 0 too (the span ran and
  the 0 was ignored). A feature named `intercept` is refused only by the
  twelve models whose fit names its own constant so (`audit`, `bocpd`,
  `corrchange`, `deco`, `rcov` and `marginal` refused it). `sgd` names
  `huber_refit_span` and `max_state_bytes` with its other Huber parameters
  under another loss, and a span refit at an infinite cut is named by its
  span. A repeated level of `resid_quantiles` or `mahal_quantiles`, and a
  repeated or overflowing half-life of `hawkes`' `kernel_half_lives`, are
  refused by their own key (they blamed the output's field names, or
  `kernel_decays`). A `refit_budget` with no refit is refused on `glm` and
  `expectile`. A `glm`'s formula target resolved outside its family's
  support is refused naming the row, as a column target is, where the model
  skipped the row and still counted its weight. A bank file of another
  model is told by its `type`, and a formula target with no operator
  looking ahead is told all six that do. No output moves.
- **State files and checkpoints** (the same review). `save_checkpoint`
  refuses a stage whose checksum is missing (a state cut short, or damaged
  in its last bytes), which replaced the good checkpoint on disk, and a
  stage from a file written before the envelope. Damaged Arrow IPC in a
  `refresh_time` state or a window run's last row is refused, not a panic;
  a length a damaged file claims reserves at most 1 MiB ahead of the
  bytes. A checkpoint's save holds no second copy of a stage. Every saved
  file's temporary is created new (`O_EXCL`), never through a file or a
  link already at its name, and with the destination's permission bits
  from its first byte; setuid, setgid and sticky are not copied. A path
  ending in a separator names no file and is refused before a run, in the
  command line and in every Python plan form that saves. `audit`, `micro`,
  `rcov`, `ftrl` and every model's diagnostic moments refuse a restored
  state that no stream writes (a minimum above the maximum, a cluster count
  that is not the labels', a ring past its depth, a negative sum). The
  bank's save and load run without the GIL.
- **The command line and Python** (the same review). The NDJSON output
  writes a list or an array of zoned instants in UTC, as a column is
  written. The closing lines keep a group whose last row was skipped among
  the withheld. A required model key left out of a TOML file is said as
  missing, without blaming a key given. `drift_options` is checked as any
  mapping, and each key by its type; six counts added since 2.0 are told
  their floor of 1. `hawkes` warns of a window past half its cap only once
  the spec passes its checks. `ModelBank.threads` read during a
  `fit_predict` on another thread says the bank is busy. Docstrings that
  said `WrongTypeError` and `RefusedValueError` were each both a
  `TypeError` and a `ValueError` say the one class each is. The build
  records the features a `target-cpu` psABI level and a `-feature` imply.
- **The window operators far from their rows, and their state** (review
  2026-11-23, PLAN 578d). An `ewm_quantile` window's sketch, made when its
  rows turn over, was anchored at its end row whether that row held a
  value or not, and its weights are discounts from the anchor: past 1074
  half-lives from a null end row the rows with values weighed 0 and the
  quantile was null (WIN-2). It is anchored at the nearest row with a
  value, and a window looking ahead whose anchor row has left, leaving
  rows weighing less than `2^-64` of it, is made again from the oldest of
  them. A number clock whose every step is finite but whose distance from
  its windows' first row passes the largest double is refused at that row
  by name; its windows read nothing from there and the state it saved was
  refused as damaged (WIN-9). A window run's state whose increment lists do
  not fit its call, or that holds two states for one group, is refused as
  damaged at its load; a short list panicked at the next row (WIN-11). A
  quantile's state is checked for the weights a row's removal puts back
  and for a weight with no anchor (WIN-7). On the suite's long-window and
  definition streams no output moves by a bit.

- **A window read far from its values weighs them by their own masses**
  (review 2026-11-23, PLAN 578d, WIN-1 and WIN-2 (3)). The decayed mass of
  an interval `[a, b]` seen from a row at `T` was the difference of two
  masses from the row, `M(T − a) − M(T − b)`, which loses a bit of the mass
  for every half-life between the row and the interval and is 0 from 54,
  where both round to `h / ln 2`. So a window whose newest values are
  followed by null rows, or looking ahead one whose values come long after
  the row, read a mean, a variance and a standard deviation that drifted,
  then dropped the older values, then went null. Against the definition in
  80-digit decimal (`tests/reference_windows.py`), the mean of 100 and 200
  a unit apart, read `T` half-lives later over a window of 200, was 1.2e-14
  of 200 off at 10 half-lives, 8.7e-9 at 30, 1.5e-5 at 40, 4.0e-4 at 45 and
  a quarter of it from 54; on a stream with runs of 40 null rows, a window
  of 120 half-lives read a mean a quarter of the largest value off, and
  null on 20 rows with a value in the window, and a window of 15 half-lives
  read 4e-13 off. Under a finite half-life the mass is now taken with no
  subtraction of near-equal numbers. Looking back it is taken from the
  interval's far end: `λ^(T − a) (h / ln 2) expm1(u)`, `u = (b − a) ln 2 /
  h`, for an interval shorter than a half-life, and `(h / ln 2)(λ^(T − b) −
  λ^(T − a))`, where the first term is at least twice the second, for a
  longer one. A window's cut reads its oldest value's interval at the
  window's far edge, whose distance from the row is the window up to
  rounding and is kept between rows, so a row makes one libm call, as it
  did before the fix. Looking ahead the mass is the interval's own,
  discounted from its near end, `λ^(a − T) M(b − a)`. With no decay it is
  the length, as it was. A
  mean looking ahead is read where its sums are anchored, at the first row
  in the window with a value: discounted to the row at its close, values
  more than 1074 half-lives ahead weighed 0 and the mean was null. The two
  forms against 120-digit decimal, over half-lives from `1e-3` to `1e9`,
  intervals from `1e-12` to `1e4` half-lives long and from 0 to 1,000
  half-lives away: the difference is 4 ulps off at one half-life, 2,400 at
  10, 2.5e6 at 20 and all of the mass from 54; the product is 2 ulps off to
  one half-life, 20 at 54 and 430 at 1,000 (its exponent `d / h` is rounded
  once), and in no draw more than 4 ulps further off than the difference.
  The form from the far end against 60-digit arithmetic, over half-lives
  from `1e-3` to `1e6`, windows from `1e-6` to 1,000 half-lives and
  intervals from `1e-9` of the window to all of it (4,000 draws a window
  length): a relative error of at most 4.5e-16 to one half-life, 1.6e-15 at
  10, 6.0e-15 at 54, 1.2e-14 at 100, 7.3e-14 at 500 and 8.2e-14 at 1,000,
  where the product from the near end is 4.6e-16, 1.4e-15, 6.0e-15,
  9.4e-15, 5.3e-14 and 8.2e-14: at most 1.4 times its error, the
  exponent's own rounding in both. Through `with_windows`, over eight operators, half-lives of 0.5, 4, 50 and
  none, windows of 7, 60 and 400 clock units and every `closed`: the
  largest error was 0.31 of the largest value and is 9.5e-15, one cell of
  the 96 is further off than before (9.0e-16 to 1.8e-15), and 104 rows null
  on one side alone are 8. The `ewm_mean`, `ewm_var` and `ewm_std` of every
  window with a finite half-life move, by rounding where the window is read
  at its values and by the errors above where it is read past them; a sum,
  a rate, a quantile, an extremum, a window with no decay and an operator
  with no window do not. Moves: `*.pred_*`, `*.resid_*` and `*.coef` of a
  model whose target is a window formula with a half-life (the release
  probe's has none, and none of its fields moves).

- **A running product of decays keeps a normal factor below `2^-512`**
  (review 2026-11-23, CWIN-1). Taken by a product just above `2^-512`, one
  exact scaling by `2^512` left it under `2^-512`, and the product forgot
  everything before it: a window's snapshot then read a factor of 0 for
  one of `2^-513`, and an emptied window kept its history. Two scalings
  keep it; a subnormal factor still forgets.

- **A correlation of columns near `1e80` or `1e-85` is read** (review
  2026-11-23, CWIN-2). `corrchange`'s statistic, its critical value and its
  window sums formed `√(S_aa S_bb)` as the root of the product, which
  overflowed (every correlation 0, so 0 against a critical value of 0) or
  underflowed (NaN). Where the product is not a normal double the two
  roots are taken apart; elsewhere the bits are as before. Moves:
  `corrchange.stat`, `corrchange.crit`.
- **`garch` at its edges: the start's line search, EGARCH's guard and
  bounds, the t's score far out, the bounds that keep a variance positive,
  the projection in an ill-conditioned metric, and a damaged state**
  (review 2026-11-23, GARCH-1, 3, 4, 5, 6, 10, 11, 12; PLAN 578a). The
  start's line search read a step from the slopes at its two ends whenever
  the quadratic model's gain was under `f`'s rounding, so a projected step
  that overshot, its model predicting a loss, was taken while `f` fell (3.5
  nats on a test objective; the review's 22 on a GARCH-t start): such a
  step is now read from `f` and taken only uphill, the slopes deciding only
  a step whose two terms are both under the rounding. Where a step left
  EGARCH's filter explosive from a point that already was, the guard
  lowered `β` alone, which raises `|β − (α|z| + γz)/2|` where it is
  negative, down to `β = 0`, more explosive than the step (0.72 against
  0.12): it now shrinks `(α, γ, β)` together, along which the guard's mean
  falls as `ln t`, to the guard's edge. The t's and skewed t's density and
  scores at `|z|` past `1.34·10¹⁵⁴` (a return of `10¹⁰⁰` on a series at
  `10⁻⁵⁵`) read `∞/∞` and poisoned the information matrix with NaN for
  good; their ratios are read in `1/z` there. EGARCH's upper bound formed
  `s/hi`, which overflowed to an infinite variance at `hi = 10⁻⁶`; it is now
  `hi + ln s − ln hi`, `arch`'s own order, and its sensitivity there is the
  bounded variance's slope, not 0 (a central difference of the two-row
  run; it was 0 where the difference reads `9.6·10⁻⁷`). An EGARCH whose
  first 75 rows were 0 had a backcast of 0 and never started; its
  backcast is then the rows' mean square. A projection leaves a bound
  `10⁻¹²` of its size short, and a shock's weight a hair below 0 times a
  return of `10⁸` reported a variance of −38.7 (GJR) and −9·10⁵ (FIGARCH),
  and a GJR with a t learned NaN from it: every bound that keeps a weight
  at 0 or above is now made exact after each projection and at the
  start's fit, FIGARCH's weights read at 0 or above, and a variance that is
  not a positive number is neither reported nor learned. Where Dykstra's
  sweeps in a metric of condition `10⁸` or more did not reach their stop,
  their point was up to 1.5 (in the metric) off the minimizer, and the
  caller took its Euclidean projection; the projection is then solved
  exactly from its optimality conditions (within `5·10⁻¹²` of the
  minimizer found in exact rational arithmetic, on every such call in the
  tests' runs; a few in 20,000 rows, and at a t's start's decrement). A
  state with `ν = −10¹⁷` sent `ln Γ` into a loop that never ended; `ln Γ`
  and `ψ` return NaN off their domain, and a state whose parameters are out
  of their set, whose shape is out of its range, whose weights are below 0
  or not numbers, or whose buffer is past `max_state_bytes`, is refused as
  damaged. A start whose rows are all 0 waits as `not_identified`, not
  `below_warm_rows`: its rows tell no process from a constant variance. The
  goldens and every state fixture's continuation are unchanged; two
  degenerate fixtures' withheld fits (never reported) moved with the line
  search. Each case's test fails on the build before. Moves: `garch.*`.

- **A broken bank says so first at the Arrow entry points**, as the frame
  pair does (review 2026-11-23, BANK-10): `fit_predict_arrow` and
  `predict_arrow` named a clock column of another type before the refusal
  that the bank cannot go on. `garch`'s next row's stamp and its pending
  warning are no longer written to its state, as no other model's are.

- **A `hawkes` window keeps the gaps after a long quiet stretch** (review
  2026-11-23, HAWKES-7, both of its paths). The window held a newer row's
  time from its block's start, so after a quiet stretch of `1e16` a gap of
  0.25 was held in `1e16 + 0.25`, which a double rounds to `1e16`. Whether
  the stretch fell before the newer block's first row or after it, the
  block formed from those times read the events after the stretch as at
  one clock: the observation `G₀₀` read 0 and every intensity was null, or
  the fit was off. Each newer row now holds its gap to the row before it,
  read from the clock since the newest row, which the window keeps beside
  the clock since the block's start (8 bytes a group, none a row). Held to
  the windowed least-squares fit of the window's events at 60 digits
  (Python `decimal`, on tick's simulated streams of one node and one decay
  and of two nodes and two decays, every row): on an integer clock under
  `window_events=8`, the worst coefficient error after a stretch of `1e16`
  went from 1.6e-2 of the largest coefficient to 1.2e-15 (one node) and
  from 1.3e-2 to 2.2e-13 (two), and after `1e18` from 2.5 to 1.2e-15 and
  from 0.81 to 2.2e-13. On ordinary streams, `window_events` 3 to 150 and
  `window_size` 3 to 80, the fits move by rounding alone, at most 1.1e-11
  of the largest coefficient (`window_size=3`, two nodes, where the system
  is near singular), and neither build is the nearer: the moved rows split
  between them, and each case's worst error against the 60-digit fit is
  the same to two digits, smaller in eleven cases, larger in the five of
  one stream (1.3e-14 to 1.4e-14). On a clock whose sums are exact nothing
  moves. A saved window loads into the new form, exactly
  where the clock's sums were exact, as in the kept fixtures. Moves:
  `hawkes.intensity_*`, `hawkes.coef`.
- **`hawkes` reports no fit where a node has no excitation over the
  observation, and names the reason.** A window that held no event of a
  node before the read still reported a fit: taking the node's events back
  left rounding in its sums, and the scaling to a unit diagonal hid that
  column from the pivot test, so the coefficients were a fit of the
  rounding. Against the 60-digit fit, 52 rows of the streams above whose
  system is singular reported one (18 of 158 under `window_size=3` with
  one node; 1 to 4 a case elsewhere); none does now, and no row whose fit
  exists lost it. The window counts each node's rows with an event and
  withholds the fit while a node has none before the read's clock, and a
  node's sums are set to 0 as its last event leaves. Every `hawkes` row
  whose intensities are null with its weight at `min_weight` now names
  `not_identified` in `withheld_reason`, where it named nothing: before
  every node's first event, a window without a node's events, and two
  nodes whose events fall on the same rows. The `Enum` is unchanged.
  Moves: `hawkes.intensity_*`, `hawkes.coef`, `hawkes.withheld_reason`.
- **`ewm_moments`, `realized` and `power_variation` recover from a value at
  the input bound.** A moment or a power of a value near `1e100` passes
  the largest double (a fourth power is `1e400`) and overflowed to `inf`,
  which no decay washes out: 29,000 rows later `ewm_moments`' kurtosis and
  `realized`'s `tq` were still NaN, and a window's next take-back of the
  term, `inf − inf`, left `realized`'s and `power_variation`'s window sums
  NaN for as long as the window held a row. `ewm_moments` now holds each
  summary's moments at a scale of a power of two once they would pass the
  largest double, so they are kept exactly however large, a skew or a
  kurtosis is read while its moments are past a double's range, and a
  central moment or a cumulant past it is withheld as overflowed; they
  wash out as the stream's own do (a fifth moment of a row at the bound,
  of weight at the bound, takes about 2,000 half-lives). `realized` and
  `power_variation` hold a term and a sum past the largest double at it,
  a bound that each output reads alone, and a window sums its terms again
  where one leaving would leave it only rounding (a return near the bound
  leaving a window of ordinary ones, whose compensated sum kept nothing of
  what was left); `realized`'s Lee and Mykland window does the same, and
  `power_variation` forms a product of powers that passes the largest
  double from each factor's fraction and power of two, so `0 · inf` is 0.
  Below the bound nothing moves, to the bit: every output and state on
  heavy-tailed GARCH returns, row by row, is the build's before.

- **`drift_kind="adwin"` keeps a state that loads after a residual whose
  square passes the largest double.** ADWIN sums each row's absolute
  residual and its squared deviation; a residual past about 1.3e154 (an
  `expectile` fit after a target at the input bound) made the spread
  infinite, and the bank refused its own saved state as damaged. The sums
  now stop at the largest double, the most a double holds; below that
  residual nothing changes, to the bit.
- **`ModelBank.write_json` exports every state, NaN and infinities
  included, wherever they sit** (JSON-NaN). The export tagged a non-finite
  float only in a field annotated by hand; any other reached JSON as
  `null`, so the export's read-back refused the bank. On main 31 of the 35
  kinds refused under an embargo with withheld rows (a held `score_pred`
  is NaN on a withheld row), and `deco` (`rho`), `garch` (`theta`) and
  `tdigest` (an empty digest's `lo`, `inf`) refused without one. The JSON
  export now passes every float through a wrapper around `serde_json`'s
  serializer and deserializer (`rheon_core::tagged`), so a new field or
  kind needs nothing. A NaN keeps its bits: `"nan"` is the usual one,
  `"-nan"` one with the sign bit set (what `0.0 / 0.0` gives on x86-64),
  and `"nan:0x"` with 16 hex digits any other, where every NaN was
  `"nan"` and an x86-64 NaN would not have read back to the state's bytes.
  The state file's msgpack is unchanged byte for byte: the frozen state
  fixtures pass untouched. `tests/test_state_json_every_kind.py` exports
  and resumes every kind of the registry with an embargo, withheld rows,
  null and zero-weight rows and every output switch, at four points of
  the stream.

- **`power_variation`'s normalized terms scale by the returns' weight, and
  `n` is Kish's count under a window too** (Fable's W13 review, B1 and B2,
  as `realized` was fixed). `normalize` multiplied a term of powers `p` by
  `n^(Σp/2 − 1)` with `n` Kish's count, so the tripower quarticity over
  the bipower variation squared was `W/V`, not 1, at a constant volatility
  under unequal or decayed weights: bipower's statistic made of the terms,
  `√n (1 − BV/RV)/√(ϑ max(1, TQ/BV²))`, had a standard deviation of 0.70
  under a half-life of 100 rows, 0.5 at a weight of 0.25 (simulated, 2,000
  streams a case). The factor is now the weight `W`, which is `n` at unit
  weights without a decay, and `n` under a window is Kish's count of its
  weights where it was the count of returns: the statistic's sd is 0.96 to
  0.99 and its size at 2.326 0.009 to 0.014 in each case (2,000 and 20,000
  streams), and the normalized quarticity is `realized`'s `tq` under a
  decay too.
  Terms whose powers sum to 2 (`[2]`, `[1, 1]`) do not move. Moves:
  `power_variation.*`.
- **`huber` and `quantile` under `standardize=True` take their scales
  from every row** (review 2026-11-23, REG-18; the user's decision,
  "Scales from every row"). The scales came from the moments of the rows
  the fit's own Gram holds. Under `quantile` that Gram holds only the rows
  inside the smoothing band, near the fit, so a 0/1 feature that is
  constant on them had no variance there. It was dropped, and its
  coefficient held at 0: `y = 2x₀ + 20x₁` with two outliers fit
  `[16.67, 0.29, 0.0]`. Each target now keeps its features' moments over
  every row it is learned on with a positive weight, decayed as the
  model's own, and its scales are read from them, refreshed at each row
  that moves its band. The case above fits as the unstandardized fit and
  statsmodels' `QuantReg` do, within the band's half-width. A feature is
  dropped only where it has no spread over those rows (and none in the
  band). Under `huber` the scales move from the Huber-weighted rows' to
  every row's, which moves its fit by the ridge's share. A state of schema
  71 or earlier loads and starts the moments at its first row after the
  load, reading the band's scales until they give one (rule 5's
  twenty-ninth exception). Moves: `huber.*`, `quantile.*`.

- **Weights too small to square in a double count as rows** (review
  2026-11-23, REG-12). Kish's count `(Σw)² / Σw²` is the same at every
  scale of the weights, but below about `1.5·10^-154` each `w²` was 0.
  `sgd`'s and `pa`'s warm-up then never switched, `sgd`'s level never
  warmed, `rls`'s Kish ratio (and with it `se_coef` and the error
  inflation) was absent, and every accumulator's Kish size, which
  standard errors divide by, was absent too. Each sum of squared weights
  is now kept beside a power of two of its own, and a row's weight enters
  it at that scale. While the weights square to doubles the exponent is 0
  and every operation is the plain one, to the bit. A state writes no
  exponent then, so its bytes are as before; one at such weights writes
  `w2_scale` or `s2_scale` beside its sum, or an accumulator's `q_sum` as
  `[q, s]`. Moves: `sgd.*`,
  `pa.*`, `rls.*`, `ewridge.*`, `lasso.*`, `ew_cov.*`.

- **A mean takes a row after a gap that forgot its history as the row
  itself** (review 2026-11-23, REG-7). A mean steps toward each row by `b·(x
  − m)`, and where the history keeps almost none of the weight (`b`
  within a rounding of 1) that step is rounded at the mean's level: a
  mean at `1e18` took a row at 1, after a gap of ten thousand half-lives,
  to 0, and `ewridge` predicted 0 where its rows read 1. Below a history's
  share of `2^-52` the step is taken from the row back, `x − a·(x − m)`,
  the same number exactly, rounded at the result's level; after a gap
  that forgot everything the mean is the row's, to the bit. A row whose
  history keeps more than `2^-52` of the weight moves no bit. Moves:
  `ewridge.*`, `lasso.*`, `ew_cov.*`, `ew_class.*`, `sgd.*`, `huber.*`,
  `quantile.*`, `kalman.*`, `hmm.*`, `deco.*`, `corrchange.*`.
- **Kish's size holds across a long decay** (review 2026-11-23, COV-4). A
  step of no weight decays the weight by `λ` and the squared weights by
  `λ²`, which across 538 half-lives is below the doubles: `Σw²` faded to 0
  first, and `ew_cov(bias=False)`'s variances, covariances and distances
  went NaN, `rls`, `ewridge` and `lasso` read an infinite error inflation
  and no standard errors, though no decay moves Kish's size. The sum's
  power of two now takes such a decay, to the scale of the least normal
  weight, and a weight decayed past the normal doubles counts as no rows.
  Moves: `ew_cov.*`, `rls.*`, `ewridge.*`, `lasso.*`.
- **`ew_cov`'s components wait for a defined scale** (review 2026-11-23,
  COV-1). Under `bias=False`, components refreshed while one row was read
  (a first row whose weight alone reaches `min_weight`, or a window just
  emptied by a gap) have NaN variances, and stood for the whole
  `pca_every` cadence; they are refreshed again on the next row. Moves:
  `ew_cov.pc*`.
- **`deco` learns nothing from a row of weight 0 at its standardiser's
  mean** (review 2026-11-23, DECO-1). Such a row has no estimate, `0/0`,
  and skipped the decay of its level's weight that a row of weight 0 away
  from the mean took, so the row's values moved `rho` after it. A row
  whose squared standardised values pass the doubles now has an estimate
  `u`, read at a power of two of each block's sums, where it was NaN, in
  `deco` and in `corrchange`'s `scalar` CUSUM (COV-5). Moves: `deco.*`,
  `corrchange.*`.
- **`ew_class("diag")` scores a class with a constant feature after its
  ridge has faded** (review 2026-11-23, COV-3). Past about 1,075
  half-lives the decaying ridge is 0, and a feature constant within a
  class read `0/0` on every row after: the class and its probabilities
  were null for good. Such a class takes the jitter `"full"`'s and
  `"tied"`'s factorization takes. Moves: `ew_class.class`, `ew_class.p_*`.
- **A window's ridge is the window's** (review 2026-11-23, COV-3; rule 5's
  thirty-second exception). A windowed `ew_class` and `ew_cov` read their
  precision prior's scale off the whole history, its share of the
  history's weight, against the window's co-moments: after 394 rows had
  left a window of 6, `ew_class` read 0.99 for a class a model of the
  window's rows reads at 0.50, and `ew_cov`'s distance was 7.3 times off.
  The window's scale is the prior's weight over the window's weight, which
  with no decay is a fresh model's on the window's rows; `"tied"` and
  `"diag"` read it off the window's accumulators, as `"full"` did. A
  saved windowed state goes on with the window's ridge. Moves:
  `ew_class.class`, `ew_class.p_*`, `ew_cov.mahal*`, `ew_cov.partial_corr*`.
- **`marginal`'s windowed lag correlations are re-centred over the rows
  they are taken on** (review 2026-11-23, MARG-1). Under a window the lag
  moments are taken about the series' first values and re-centred at the
  window's means when read, which is exact only where every row in the
  window has its partner `ℓ` rows back. A target absent the row before, or
  the first rows after a session break, left a term that grows with the
  series' drift from its first value: a series at 1000 after a first row
  at 0, one target missing, read a lag correlation of 20.6 where the
  definition reads -0.12. The lag moments now keep, beside each lag, the
  rows' sums now over the rows a lagged one was taken on and those rows'
  weights, `6·L·T + 3·(L + C)·p·T` doubles a snapshot in place of `2·L·T +
  2·(L + C)·p·T` (`window_lags`' table), and a windowed step costs 1.13
  times what it did (arm64, 20 features, three lags, every lag crossed;
  no window, unchanged). A state saved before them starts
  them where it loads and reads them once its window's boundary is a
  snapshot taken after the load. Moves: `marginal.lag_corr*`,
  `marginal.n_serial`, `marginal.t_stat_serial`, `marginal.phi*`,
  `marginal.split_gain_t`.
- **`rcov`'s kernel estimate on stretches shorter than `2m` returns**
  (review 2026-11-23, COV-5; rule 5's thirty-third exception). A stretch
  emitted its leading jittered return at its `m`-th return and could not
  then close its trailing one, so a stretch shorter than `2m` returns,
  cut short by a break, read otherwise backwards. The lead is held until
  the stretch has `2m` returns; a stretch of `2m − 1` closes with its one
  jittered return, both jitters meeting, and a shorter one has none, as
  `n − 2m + 2` counts. Moves: `rcov.*`.
- **`marginal`'s Kish size is null where its squared weights faded**
  (review 2026-11-23, MARG-3). A missing target across 538 half-lives
  left `Σw²` at 0 beside a weight above 0: `n_kish` read `inf`, and `t`
  an infinity on noise. Moves: `marginal.n_kish`, `marginal.t_stat*`,
  `marginal.n_serial`, `marginal.split_gain_t`.
- **`micro`'s prune horizon is in the clock's own unit** (review
  2026-11-23, CLUST-1). DenStream rounds `Tp` up to a whole timestamp; a
  clock here is any unit, and rounded up, a half-life of 1 at `beta_mu =
  72` held an old outlier summary to 2 rows where it is 72. Moves:
  `micro.*`.
- **`kmeans` re-places a dead cluster on its own far rows with their
  weight** (review 2026-11-23, CLUST-2): it took half the weight it was
  dead at, and came back dead. Moves: `kmeans.*`.
- **`rheon.corr`** (review 2026-11-23, MATH-1, MATH-2, MATH-5): `nearest`
  reads each change relative to the new iterate, as Higham's test does,
  so a negative definite input no longer stops at its second iteration
  with the identity; `epps_invert` is `nan` for a column whose long-run
  variance is not above 0, where two negative ones read a correlation;
  `loss` refuses a `z_mse` `n` that is not a number above 3 and a `mu` of
  the wrong length, and is `nan` for a `qlike` pair not both positive
  definite and a `minvar` forecast that is not.
- **Refusals** (review 2026-11-23, REFRESH-1, REFRESH-2, REGIME-1, MARG-2,
  COV-2): `rp.stream.refresh_time` resumed on a clock of the other kind is
  refused before the points a state held come out (they came out cast to
  the input's clock), refuses a state whose last clock is not a number or
  of the other kind, warns of an order hazard and of a spent single-use
  source, and is not pure where it saves a state; `corrchange` refuses
  `permute_every` outside `kind="window"`, and a state whose clock since
  the last draw does not match its cadence; `marginal` refuses a state
  whose runs do not match its window; `EwCov::from_moments` and
  `EwCovDiag::from_moments` at a weight above 0 know no squared weights.

- **Five edge cases of `rheon.corr` and `rheon.gram`** (review 2026-11-23,
  MATH-6). `corr.mp_edge` and `corr.mp_density` refuse a count `n` or `m`
  that is not finite; NaN passed the check and gave NaN edges.
  `corr.absorption` and `corr.spectral` read a matrix's symmetric part:
  the eigensolvers read the lower triangle alone, so the upper half of a
  matrix whose halves differ went unread. `corr.from_blocks` names the
  pair that fails its symmetry check where one side is NaN; it named
  another pair that matched. `gram.subset` of a Gram with no targets gives
  `cross_moments` the subset's width. `gram.solve_subsets` refuses a
  position that is not a whole number, where `True` read as 1 and `0.5`
  as 0.

- **`ewridge` under `target_gaps="pairwise"` reads each target's errors at
  its own rows** (review 2026-11-23, REG-13). Its slopes solve the Gram
  of every row against the target's cross-moments over the rows it is
  present on, so their variance is the noise over those rows' Kish size,
  and its intercept is centred at those rows' column means. `se_coef`, the
  error inflation and the row's leverage read the Gram's size and means
  instead. A target present on a quarter of the rows had standard errors
  half the size of least squares' on its rows (statsmodels' WLS on the
  pairwise-complete rows); they now agree within the sampling gap between
  the two Grams. `"own_rows"` does not move. Moves: `ewridge.*`.

- **`rheon.gram.merge` takes nothing from a part with no weight on a
  target** (review 2026-11-23, MATH-3). The merge weights each part's
  target moments by its share of the target's weight, so a part with none
  entered at a share of 0. A Gram built elsewhere may hold NaN for a target
  it has no rows of, and `0 · NaN` made the pooled moments NaN, under
  `within=True` too. A part's moments for a target it has no weight on are
  now read as 0, and the merge with it is the other parts alone for that
  target. The Grams `ModelBank.gram()` returns hold 0 there and merge as
  before.

- **`rheon.gram.coef_stats` counts an intercept off the fit in the
  residuals** (review 2026-11-23, MATH-4). Its residual variance was the
  residuals' variance about their own mean, so coefficients whose
  intercept was not least squares' `ȳ − m'b` read as fitting better than
  they do: `[100, 2]` on `y = 2x` gave `r2` 1 and `sigma2` 0. It is now
  their mean square, with the intercept's error squared added, which is 0
  to a rounding for the coefficients `rheon.gram.solve` returns.

- **`huber` and `quantile` refuse a state whose refit span has no place on
  the clock** (review 2026-11-23, REG-16). A refit over a span of the
  clock keeps where the span began, and `sgd`'s load checked that a state
  has that place exactly when its configuration has a span, but
  `huber`'s and `quantile`'s did not. A damaged state without its place
  loaded and never closed its span, holding rows until `max_state_bytes`
  stopped them. It is now refused as damaged, as `sgd`'s is.

- **`lasso` reads the size a decayed stream grows to with its first row at
  no clock** (review 2026-11-23, LASSO-2). A descent that runs out of
  sweeps is not counted in `solve_failures` while the Gram's rows are too
  few for its features and more rows would cure it. Whether they would is
  read from the Kish size the stream settles at under its decay, from the
  product of the decays the Gram has taken. The first row has no clock
  before it and decays by 1, so that product is `λ^{t−1}` after `t` rows,
  where it was read as `λᵗ`. The settled size came out up to twice the
  true one, so at 50 features a half-life of 30, which settles at 87 rows
  against a bound of 115, was excused on its first rows. The decay per row
  is now solved from the size and the product together. Moves: `lasso.*`.

- **A positive definite system whose trace is past the largest double
  solves** (review 2026-11-23, SOLVE-1). The factorization's jitters are
  multiples of the mean diagonal, the trace over `k`. At `diag(1e308,
  1e308)` the trace was infinite, the first rung's jitter `0 · ∞` NaN, and
  every rung failed, so the fit was counted a failure. The first rung now
  adds nothing whatever the base, and the base is the sum of each entry
  over `k` where the trace is infinite. A finite trace keeps its bits.

- **The weighted LARS path holds at penalty weights near the ends of the
  doubles** (review 2026-11-23, MATH-8). The path with a penalty weight
  per column runs on the correlations over `w_i w_j`, which were 0 at
  weights of `1e200`, so every column read as collinear and every slope
  stayed 0, and infinite at `1e-160`. The weights are now taken to a power
  of two near 1 first, which moves no bit of the path and multiplies its
  penalties back. Weights more than `2^256` (about `1.2e77`) apart, past
  what those correlations can hold, are refused with a message that says
  so.

- **`sgd`'s and `pa`'s coefficient constraints project soundly at any
  feature scales** (review 2026-11-23, REG-8 and REG-19). Under
  `standardize=True` the projection onto `coef_min`, `coef_max` and
  `coef_sum` takes steps of `1/s_i²` per unit of its multiplier, `s_i` each
  feature's scale. At a spread near `1e-155` that step is infinite, and the
  fit was NaN for good from the row the warm-up ended. Near `1e-154` the
  sum of the steps was infinite and the point was left off the sum. At
  scales `10^156` apart a breakpoint left the doubles and was dropped from
  the search, and the point was off the sum by a third; at `10^85` apart
  the steps cancelled and a coefficient read `-3.6·10^121`. Where a step is
  not a normal double, a breakpoint of a finite bound is lost, or the point
  is off the sum, the projection is now made again in the caller's units
  by scale groups. It solves the coordinates within `2^53` of the smallest
  scale with steps normalized to at most 1, holding the stiffer ones where
  they are while the others can meet the sum, and then meets the sum from
  itself. A projection that was sound keeps its bits. A coordinate whose
  value in the standardized coordinates is not a double, such as
  `coef_min = 1e-220` at a scale of `1e-110`, still rounds there.
  Moves: `sgd.*`, `pa.*`.

- **`lasso`'s warm start begins at 0 where the last fit is not a number in
  the new scale** (review 2026-11-23, LASSO-3). Each solve starts from the
  last one's coefficients times the features' new spreads. A coefficient
  near `1e229`, fitted while a feature's spread was `1e-130` beside a
  target near `1e99`, is finite, but times a spread widened to `1e99` it
  is not: the descent started at `±inf` and the fit was counted a failure
  and withheld. Such a coordinate now starts at 0, and the solve converges.
  Moves: `lasso.*`.

- **`ftrl`'s and `sgd`'s AdaGrad sums never pass the largest double**
  (review 2026-11-23, REG-9). A row whose squared gradient would overflow
  was skipped, but not one whose square fits while the sum it joins does
  not: two gradients of `1.2·10^154` left the sum infinite. Under `ftrl`
  the step from it made the coefficient NaN for good; under
  `sgd(learning_rate="adagrad")` with an infinite `clip_gradient` the
  slot's steps were 0 for good, and NaN after a gap past the decay's
  underflow. Such a row is now skipped as the square's check skips one:
  under `ftrl` by a bound on the largest sum, which also refuses a step
  past the largest double at a small `alpha`, and under `sgd` slot by slot.
  `ftrl` forms the largest gradient in the update's own order, so a row
  whose gradient overflowed while the check's did not is refused too.
  Rows of ordinary size move nothing. Moves: `ftrl.*`, `sgd.*`.

- **`sgd`'s Huber refit on the row its scaler's warm-up completes is
  projected with the scaler's means** (review 2026-11-23, REG-6). Under
  `standardize=True` and a constraint, a refit projects its fit in the
  metric of the standardized coordinates, and the intercept takes
  `Σ m_i (β_i − β'_i)` of the slopes' move. The map of means and scales it
  reads is formed only on a row that starts in the caller's units, so on
  the switching row it was still `m = 0`, `s = 1`: the intercept kept the
  unprojected value (off by 1.46 on a 60-row test stream). It is now the
  scaler's on that row. Moves: `sgd.*`.

- **`ewridge`'s residual variance stays finite where a weighted square of
  a residual is past the largest double** (review 2026-11-23, REG-10). At
  a weight of `1e100` and a residual of `2·10^104` the square is in range
  but `w·r·r` overflowed, so `σ²` was infinite, and at the next gap past
  the decay's underflow `0·∞` made it NaN for good, with `sigma2`,
  `se_coef` and `pred_se`. Such a mean is now formed as the mean of shares,
  and a square past the largest double ages `σ²`'s weight as a row without
  a prediction does. A finite mean keeps its bits. Moves: `ewridge.*`.

- **`holt` keeps a finite level and trend across a clock step too small
  for its slope** (review 2026-11-23, REG-4). A step was read as clock
  wherever its reciprocal is finite, so at `y = 0, 10` a step of `1e-308`
  apart measured a slope of `5·10^308`, past the largest double. The trend
  was infinite, and the level NaN for good from the next row. Such a step
  is now read as one of no clock, as a step whose reciprocal is infinite
  already was: the level moves and the trend holds. A trend or a level
  whose weighted mean is in range while `w·slope` or `held·pred` is not
  (a step of `1e-200`, a rise of `1e50`, a weight of `1e100`) is formed as
  the mean of shares. A finite trend and level keep their bits.
  Moves: `holt.*`.

- **`holt`'s line fit keeps its slope at weights near the ends of the
  doubles** (review 2026-11-23, REG-5). The spread of the ages took the
  term `S0·w·ā²/S0'` in that order, so `S0·w` underflowed to 0 at weights
  near `2^-512` and overflowed near `2^512` beside a long clock step. The
  slope's gain was then lost: a straight line at every weight `1e-200`
  forecast 41% short. Where `S0·w·ā²` is not a normal double the term is
  now formed from `S0/S0'` first; a term formed in range keeps its bits.
  Only streams at such weights move. Moves: `holt.*`.

- **A coordinate descent that runs to infinities is not converged**
  (review 2026-11-23, LASSO-1). `lasso`'s and the Gram path's descent end
  when a sweep's largest move is under the tolerance. On a correlation
  matrix that is not positive semidefinite, which a window's subtraction
  can leave, the moves grow until the coefficients are `±inf`. There
  `|inf − inf|` is NaN, which `f64::max` drops, so the sweep read as one
  that moved nothing and the fit counted as converged. A descent that
  settles now converges only at finite coefficients; one that does not is
  counted in `solve_failures`, and its prediction is withheld as before.

- **A gap past the decay's underflow while a refit buffer is open forgets
  the rows before it, and the state saves and loads** (review 2026-11-23,
  REG-1). At a half-life `h`, a gap of `1075 h` or more decays by exactly
  0. Under `huber`, `quantile` or `sgd(loss="huber")` with a refit still
  filling and the MAD scale, a row whose target was null across such a gap
  took `frexp(0)` in the held median: a debug build panicked, and a release
  build read `2^-1087` for the 0, so the rows before the gap kept their
  weight in the scale. A row learned across the gap stored its factor of 0
  in the buffer, and the load refused it as damaged. The held median now
  lets every row go on a run of decays of 0, as on one decay of 0, and a
  buffer's factors may be 0. Only streams with such a gap move.
  Moves: `huber.*`, `quantile.*`, `sgd.*`.

- **A `kswin` detector's state holding a value that is not finite is
  refused on load, and a value that is not finite is no row for it**
  (review 2026-11-23, DRIFT-4). `KSWIN` sorts each sample with NaN at an
  end, where its scan reads the gap between the two samples' counts, so a
  damaged file whose ring held a NaN loaded and read a wrong statistic on
  every row the NaN stayed in the ring. The bank feeds it only finite
  residuals, so no output moves.
- **A pooled audit whose counters pass `distinct_cap` drops the counters
  below the cut** (review 2026-11-23, AUDIT-1). Merging two columns' counts
  past the cap takes the `(cap + 1)`-th largest count from every counter;
  a counter below it was taken below zero, which wrapped to nearly `2^64`
  in a release build (a debug build panicked). Two groups pooled under a
  cap of 2, counts 10, 8, 6 and 2, read a `top_count` of `2^63 - 1` and an
  `equal_by_chance` of `5e35`, and the merged state no longer loaded. That
  counter now goes, as Misra-Gries' merge drops each one at the cut.
- **An `adwin` detector takes its window's sum and spread again from the
  buckets left when it drops one** (review 2026-11-23, DRIFT-2). It took
  the dropped bucket's share out of them, as river does, and that
  subtraction cancels when the bucket held most of the window's spread:
  two outliers of `1e20` and `3.3e19` leaving a `max_width` of 25 left a
  window of zeros with a sum of squared deviations of `1.2e24`, whose
  bound no later shift could pass, and other values left it below 0, where
  the bound is NaN and nothing is cut again. The flags under the default
  `restart` are river's as before, since a row's first cut flags it and
  empties the window; under `restart=False`, or once `max_width` drops a
  bucket, a flag can come where it did not.
- **A `kswin` ring or a `hawkes` window too large for its bytes to be
  counted is refused** (review 2026-11-23, HAWKES-1). Their bytes were
  multiplied out in a `u64` that wrapped: `window_size = 2^61` read 48
  bytes and passed `max_state_bytes`, then asked for the ring at the first
  row; `stat_size = 2^63` doubled to 0 and passed the check that the ring
  holds two samples; and `hawkes`' `window_events = 2^59` read 72 bytes. A
  debug build panicked on each. The bytes now stop at the largest `u64`,
  which no cap takes.
- **Every drift detector in a loaded state is held to a shape its rows run
  on** (review 2026-11-23, DRIFT-5). Only `adwin` and `kswin` were checked,
  so a damaged file loaded an `eddm` whose last error came after its last
  row, where the next distance wrapped to `1.8e19` (a debug build
  panicked), and `ddm`, `page_hinkley` and `cusum` numbers out of their
  range or not finite. Each kind is checked against the bounds a spec
  takes and the invariants its rows keep. `adwin`'s check also refuses an
  empty top level, a window wider than `max_width`, a `min_window_length`
  of 0, and sums that are not finite or a spread below 0. The review's
  endless loop on an empty top level was gone before this change, which
  bounded that loop; the window stayed past its cap instead.
- **A `glm` refuses `emit_specification` and `emit_tails`, and an
  `expectile` at a level other than 0.5 refuses `emit_calibration` and
  `emit_breaks`** (review 2026-11-23, DIAG-11). Each test's null fails on
  such a fit by construction. A `glm`'s residuals have its family's
  variance and shape: on a stream a Poisson fit fits exactly,
  Breusch-Pagan and Jarque-Bera rejected on every row and RESET on a
  quarter. An expectile off the mean has residuals whose mean is not 0: at
  0.9 the calibration's Wald and the CUSUM rejected on every row. Both
  models are new in this release, so no released spec is refused.
- **`emit_tails` reads null where the doubles cannot hold its moments, and
  a residual whose fourth power overflows no longer breaks the saved state**
  (review 2026-11-23, DIAG-4). After a gap of about 538 half-lives `Σω²`
  underflowed to 0 while `W` did not, and `jarque_bera` read infinite;
  residuals near `1e-90` underflowed `m_2²` and `m_4`, and `kurtosis` read
  NaN; and a residual past about `1.2e77`, inside the input bound, made
  `m_4` infinite, after which the saved state no longer loaded. Each of
  the three reads null there, and such a residual only ages the sums. No
  output in the doubles' normal range moves.
- **`rp.eval.window_metrics` windows an `Int64` or `Duration` clock without
  wrapping** (review 2026-11-23, PY-1). An `Int64` clock near its least
  value, windowed by 10, had its window start wrap to near its greatest;
  a `Duration("ms")` or `Duration("us")` clock past 292 years was read
  through its nanoseconds, which wrapped, and a clock of `1e13` ms windowed
  by a second started at -267.7 years. The window's edge is now the clock
  less its floor remainder, in the clock's own units where `every` is a
  whole number of them, and a window that would start before the least
  value the clock's type holds is refused by name.
- **`micro`'s and the conformal band's mean weight no longer cancel**
  (review 2026-11-23, CLUST-3; the user, 2026-11-23: "Exception 30, full
  fix"). After a row of weight `1e16`, a gap of 60 half-lives and a row of
  weight 1, the Welford step `1e16 + (1 − 1e16) / 1` read 0, and a `micro`
  summary scaled by it admitted a point `1.4e6` away at `eps = 1`; at a
  share of `2^-30` it read `8e-8` off, and the band's read 0 after total
  forgetting. Each is now taken at the old mean's and the row's shares,
  `(R/R')·w̄ + (1/R')·w`, so neither term cancels, and a `micro` mean at 0
  or below reads a row of weight 1. A constant weight is its own mean to
  the bit; uneven weights move the mean weight in its last bits, and a
  saved state goes on by the new step (rule 5's thirtieth exception).
  Moves: `micro.*`, `*.lo_*`, `*.hi_*`, `*.coverage_*`.
- **`calibration_wald` under a horizon is read about the predictions' own
  mean** (review 2026-11-23, DIAG-2). Its Newey-West covariance was moved
  from the frame its sums are kept in to the predictions' own units before
  it was solved, which multiplied its condition by the square of the
  predictions' level over their spread: a target at `1e6` read the test
  `3.9e-5` off statsmodels', and one at `1e8` read 0.722 where the test is
  0.593 (or null, where the covariance did not factorize). A test of every
  coefficient, as the calibration's is, now reads the distance in that
  frame, where it is statsmodels' HAC kernel to `1e-6` at both levels.
  Elsewhere it moves the test by rounding. Moves: `*.calibration_wald_*`.
- **`emit_specification` keeps its saved state loadable after a row whose
  powers overflow** (review 2026-11-23, DIAG-3, in part). Inside the input
  bound, a prediction past about `1e51` from the first one made RESET's
  sums of `q⁶` infinite, and a residual past about `1e77` Breusch-Pagan's
  sums of `e⁴`, after which the saved state no longer loaded. Such a row
  now only ages the sums. RESET read about a first prediction far from
  where the predictions settle (`1e4` to `1e6` away) still reads null:
  its powers' moments lose the curvature in rounding there, which a
  change of origin, not of the solve, would fix.
- **`page_hinkley` and `cusum` read a residual whose ratio to its scale
  overflows as a drift, and keep reading past an overflow** (review
  2026-11-23, DRIFT-6). A finite residual over a scale near `1e-250` read
  infinite and was dropped as no row; on a step of 0 such a ratio made
  CUSUM's sums `0 · ∞ = NaN`, which `max(0, ·)` read as 0, wiping both; and
  a Page-Hinkley excess that overflowed below left its statistic NaN for
  good. The ratio is now the largest double, which flags; a step of 0 adds
  nothing to CUSUM; and Page-Hinkley starts its sums again at such a low,
  where its statistic is 0. No finite path moves.
- **`drift_kind="ddm"` refuses a `drift_threshold` of 1 or under**
  (review 2026-11-23, DRIFT-7). DDM flags where `p + s` passes `p_min +
  drift_threshold · s_min`, and the row that sets the minimum has `p + s =
  p_min + s_min`, so at 1 or under a stream whose error rate never moved
  flagged on the first row past each warm start: 10 flags in 310 rows at
  0.5. `drift_kind` is new in this release, so no released spec is
  refused.
- **A standardizing `kalman` holds its history up after a gap no further
  than the weight it had** (review 2026-11-23, REG-15). More than a
  half-life after a target was last learned, the feature moments read
  their history at no less than the row's own weight, and so a history
  lighter than the row was lifted past what it held: a row of weight
  `1e-6`, then a row of weight 1 a little past a half-life later, read the
  light row at half the share. The history is now read at `max(lam·W,
  min(W, w))`, `W` its weight before the gap, as `sgd`'s scaler reads it,
  and the same however rows of weight 0 split the gap. Moves:
  `kalman.pred_*`, `kalman.coef`.
- **A `conformal` level within `2^-53` of 1 starts its band** (review
  2026-11-23, DIAG-6). `1 − α/2` rounds to 1 there, and `Φ⁻¹(1)` made the
  band's starting multiplier and its gain NaN for good. The upper quantile
  is read from the lower tail where that rounding happens, and every other
  level keeps its bits. A weight that is not a finite number above 0 only
  ages the band, as a weight of 0 does, for a caller of the Rust type.
- **`emit_metrics` and `emit_influence` keep a saved state loadable after a
  prediction far past its target** (review 2026-11-23, DIAG-12). No bound
  holds a prediction, and one near `1e160` squared past the largest double
  in the metrics' moments and the influence's spread, after which `r2` read
  null and the saved state no longer loaded. Such a row is aged and not
  scored. And an error inflation past `1.34e154`, whose square overflowed,
  read the influence infinite; it is read as `e·sqrt(1 − 1/infl²)` there.
- **An audit's `unit_root_t` reads a lagged spread near the smallest or
  the largest doubles** (review 2026-11-23, AUDIT-3, in part). On `[0,
  1e-155, 0, 1]` the Dickey-Fuller standard error's denominator underflowed
  and the ratio overflowed, `se` read infinite and the statistic `-0.0`
  where it is `-0.577`. Where either leaves the normal doubles the ratio is
  taken in its square roots; elsewhere it keeps its bits. The moments'
  scale for values near `1e-81`, which still corrupts `kurtosis` there, is
  not changed in this release.
- **`drift_kind="adwin"` takes a `range`** (review 2026-11-23, DRIFT-1;
  the user, 2026-11-23: "Allow both by parameter"). ADWIN's bound has the
  values' range `R` in its second term, which river, and so this detector,
  writes as 1, so its flags depend on the residuals' unit: a threefold rise
  in their spread was found in 15 rows at a spread of 1, in 655 at 0.01
  and not in 8,000 at 0.001. `drift_options={"range": ...}` takes a number,
  the residuals' range in the target's units (1, river's, by default, its
  flags river's to the bit), or `"window"`, the range the window holds
  now, under which the flags are the same in any unit, to the bit at a
  power of two. Each bucket then keeps its least and greatest value, two
  numbers more. No default moves.
- **`emit_feature_health` reads an `expectile` window as its memory, and
  `garch` is not told to set a finite `half_life`** (review 2026-11-23,
  SPEC-8). Beside `expectile(window_size=...)`, or `window_rows=...` with
  no clock column, feature health was refused as "half_life is inf, with
  no window_size", and the diagnostics read the infinite half-life, not the
  window's; `window_rows` on a clock now says its rows are no span of the
  clock. And `min_settled_frac` on `garch`, which refuses a finite
  `half_life`, advised setting one; it now says `garch` does not decay.
- **`kswin`'s critical count is found in about `r ln r` operations**
  (review 2026-11-23, DRIFT-8). The search for the least `h` whose exact
  tail is at most `alpha` built the binomial ratios again for each `h`,
  `r^{3/2}` operations and a vector of `r + 1` numbers a step, about 219 MB
  allocated in all at `stat_size = 50,000`. They are built once; the
  numbers and their order are the same, so `h*` is the same to the bit.
- **`rp.eval`'s tests and windows refuse arguments of the wrong type by
  name** (review 2026-11-23, PY-6). `diebold_mariano` and `clark_west`
  scored with a `min_samples` of -5, `True` or `None`, and raised Polars'
  or Python's own error on `"30"` or 2.5; a `half_life` of `True` read as
  one row; `window_metrics(every=True)` read one clock unit and
  `every=None` raised Python's own comparison error; and
  `seqtest(targets="ret")` read the columns `r`, `e` and `t`. Each is now a
  `WrongTypeError` or `ValueError` naming the argument.
- **`rp.eval.seqtest` checks `min_weight`, and the scores refuse `binary`
  given as a string** (review 2026-11-23, PY-15). `min_weight=nan` nulled
  every output and -5 or `True` were taken; `binary="false"`, a non-empty
  string, read as true and scored a regression as a classifier. Each is
  refused by name.
- **`emit_breaks` studentizes no row by a spread a step has forgotten, and
  keeps its saved state loadable** (review 2026-11-23, DIAG-8). A row after
  a step whose decay is 0 (a gap past about 1,075 half-lives) was
  studentized by the rows the step had forgotten; it now joins the sums as
  a fresh stream's first row does. A studentized residual whose fourth
  power overflows (a residual near `1e100` against a spread near `1e-80`),
  and a row whose twin-fit products overflow (a weight and a feature near
  the input bound), only age the sums, where they left them infinite.
- **A loaded state's conformal bands are held to a shape their rows run
  on** (review 2026-11-23, DIAG-10). A damaged file whose band held a
  negative multiplier, a coverage past 1 or a weight that is not a number
  loaded and ran; it is refused as damaged, as the other diagnostics' are.
- **Two audits merge only under the same clock settings** (review
  2026-11-23, AUDIT-2). A merge of an audit with a clock column and one
  without, or under two `gap_cap`s, was taken, and the merged clock's gaps
  read as neither stream's; it is refused as other settings that differ
  are.
- **Under a horizon, `cusum`, `break_wald` and a quantile fit's
  `calibration_wald` read a statistic where their long-run variance read
  none** (review 2026-11-23, DIAG-1; the user, 2026-11-23). The variance
  pairs the null's lag 0 with the residuals' Bartlett-weighted lag
  products, which shocks alternating in sign can cancel to 0 or below, and
  there each read null. Where that happens it now takes the terms' own lag
  0, Newey and West's estimate, statsmodels' `S_hac_simple` at the same
  lags; everywhere else every number is as it was. Size and power on
  simulated streams are the old form's. A saved state starts the new sum
  at the null's value and goes on (rule 5's thirty-first exception).
  Moves: `*.cusum_*`, `*.break_wald_*`, `*.calibration_wald_*`.
- **A window looking ahead whose far edge is the input's last row is whole
  at the end of the input** (PLAN 565). Under `closed="right"` or `"both"`,
  `rp.ops.ewm_sum`, `rp.ops.ewm_mean`, `rp.ops.ewm_rate` and `rp.ops.ewm_quantile` with
  `reverse=True` gave null for a row whose window's far edge fell on its
  group's last row, where the same window before a gap or a reset was
  whole. Nothing later can join it, so it now gives its value. A window
  reaching past the last row stays null. A formula target of a spec learns
  those rows' targets, which it did not. Only those windows' values move.

- **`pca` under `"oja"` writes a component only where its rate has found
  it** (Fable's W13 review, C1). The eigengap test is of two eigenvalue
  estimates; `oja`'s variances are running means along directions that
  still move, and its rate `c/t`, `c = learning_rate / tr` per unit of
  variance, turns a direction toward an eigenvector faster than its
  sampling error shrinks only where `c · gap > 1/2`. Below that the test read
  the directions' convergence error as a gap: at 20 features with
  variances 4, 4 and then 1, one component and the default gain (0.46),
  the component the tie leaves unidentified was written on every row of
  the second half of 20,000 on 3 of 8 seeds (58% on one, reproduced in
  Rust). `oja` now also needs `learning_rate · gap / tr > 1/2` against each
  neighbor and is withheld otherwise, as a component its rows have not
  told apart; a tie is now
  tested under all three methods, and an isotropic stream too. `svd` and
  `ccipca` do not move. Moves: `pca.pc*`, `pca.withheld_reason`.

- **`dcc`'s start judges `Q̄` by its conditioning and waits on its evidence
  with no count of tries** (Fable's W13 review, A1 to A3). The "`Q̄`
  positive definite" gate was a Cholesky pivot `> 0`, so a `Q̄` short of
  rank (fewer rows than series, two series the same) was passed or refused
  by the rounding of an exact 0: at `warm_rows = 1` four series once
  started on two rows, and eight never on the 1, 2 and 4 rows they were
  tried at. It now refuses a condition number past `1 / (k ε)` (measured:
  at least 4.2 times that short of rank, at most `5·10⁻⁴` of it at `k`
  rows). A try that does not start keeps its buffer, which grows to what
  `max_state_bytes` holds and then keeps the latest rows, each try on rows
  the last did not see; it was dropped after two doublings, so at
  `warm_rows = 100` a stream identified at 1,000 rows was never looked at
  past 400. A fit short of its optimum is withheld rather than stepped from
  once the doublings ran out, and the wait after it is `below_warm_rows`
  rather than the earlier try's `not_identified`. Where a start fires
  earlier, later or not at all moves every output of the rows around it.
  Moves: `dcc.corr_*`, `dcc.loglik`, `dcc.coef`, `dcc.withheld_reason`.

- **`garch`'s start waits on its evidence with no count of tries, and
  steps only from a fit at its optimum** (Fable's W13 review, A2, which
  found `dcc`'s start's count of tries and named `garch`'s as the same).
  A start that did not start waited for twice its rows and fitted again,
  at most twice, then let every row go and buffered afresh, or, for a fit
  short of its optimum, stepped from it; so a FIGARCH whose cap could not
  hold twice its start stepped at once from whatever its first fit gave.
  Now a try that does not start keeps its rows, and the next comes once as
  many new rows have come as it held: twice its rows while
  `max_state_bytes` holds them (each target's share of it), then the
  latest rows the share holds, the oldest leaving as each new one comes.
  No count of tries ends the wait, nothing is cleared, and a fit short of
  its optimum is never stepped from: the wait after it is
  `below_warm_rows`, after one its rows did not identify
  `not_identified`, the last try's reason alone. A fit is at its optimum
  when the gain its Newton step predicts inside the process's set is at
  most `10⁻⁶` nats, the step projected onto the set (a t's shape held to
  its range beside it) in the curvature's metric: an optimum on a face of
  the set, a GJR whose `α` is 0 or a t whose `ν` reaches its ceiling, is
  one, where before a fit on any bound was not, so without the count it
  would never have started. On the tests' series every form starts at its
  first or second try. Where a start fires earlier, later or not at all
  moves every output of the rows around it. Moves: `garch.*`.

- **`realized`'s `bns` is a standard normal without jumps under a decay
  and under weights** (Fable's W13 review, B1 and B2). It read one count
  `n`, Kish's `(Σw)²/Σw²`, both in front (`√n`) and inside the tripower
  quarticity (`TQ = n μ⁻³ Σ`). The two stand for different things once the
  weights are unequal: `1 - BV/RV` has the variance `ϑ Σw²/(Σw)² = ϑ/n`, so
  `√n` is Kish's, but `TQ/BV²` is 1 at a constant volatility only with
  `TQ`'s factor the weight `W = Σw`. With Kish's count there `max(1,
  TQ/BV²)` read `W/V`, about `1 + λ` under any decay, and `bns` was
  N(0, 1/(1 + λ)): a simulated null under a half-life of 100 rows gave an
  sd of 0.70 and a size of 0.0009 at a nominal 0.01; at a constant weight
  of 0.25 the sd was 0.5. `TQ` is now `W μ⁻³ Σ`, and under a window `n` is
  Kish's count of its weights too (it was the count of returns whatever
  their weights): the simulated null gives an sd within 0.035 of 1 and a
  size between 0.008 and 0.016 over 20,000 streams under the decay, a
  weight of 0.25 and a window of weights from 0.1 to 1.9, and `bns` no
  longer moves with the weights' scale. Without a decay at unit weights `W`
  and `n` are both the count of returns, so the papers' forms, and the
  R `highfrequency` and `yuima` oracles, are unmoved. Moves: `realized.tq_*`,
  `realized.bns_*`, `realized.lm_jump_*`.

- **`ModelBank.write_json` of a `bocpd` with its hazard on the clock**
  (PLAN 547). Under a clock hazard the empty run's log joint is `-inf`
  after every row, which JSON has no number for: the export wrote it as
  null, failed its own read-back and raised, for a duration `hazard` too.
  It is now written `"-inf"`, as every other non-finite value in a state's
  JSON is. The state file's bytes are unchanged.
- **`predict` scores a row after a break as `fit_predict` reads it**
  (PLAN 491). A row after a gap past `gap_cap`, or in a new session, breaks
  the rows behind it: a learning stream clears what is lagged by rows
  before it reads the row. `predict` scored such a row with the lags it
  had, so `ar` predicted from lags `fit_predict` had dropped, and
  `spectral`'s power read across the break. Such a row is now scored with
  a copy whose lags are cleared, as a row in a new session is scored with
  a blended copy.

- **A window's refusal names the row and the bytes** (PLAN 491). A chunk
  that would take a hard window past a refusing `window_budget` is refused
  before any row is learned, as it was; the message now says which of the
  chunk's rows would take it there, counted from 0, and the MiB the window
  would then hold, and that the bank learned none of the chunk.

- **`output_index` tells `spectral`'s periods apart** (PLAN 491). Each
  `power_p<k>_<t>` field's `component` is its period's place in
  `periods`; the fields of one target matched apart from their names.

- **`garch` gives the same numbers on every platform** (W10's CI on
  f1aa0fe0, run 44991677911: the `garch_egarch` and `garch_skewt` goldens
  failed on Linux x86-64 and Windows, `garch_gjr_t` on Windows, and the
  committed `garch_skewt` and `garch_egarch` state fixtures on both, a
  skewed t's fitted `ω` 29.6 on Linux and 20.5 on Windows against macOS's
  28.3). The start's optimizer compares likelihoods and step sizes, and
  where the likelihood is flat along a ridge (a short start with no GARCH
  effect, or a t's shape the rows barely tell) those comparisons sit at the
  rounding, so the last bits of the platform's `ln` and `exp` chose the
  path the fit took, and its stop. That is not confined to short starts:
  with the `libm` crate's functions in place of Apple's, 3 to 6 of 50
  series of 10,000 rows with t innovations, started on 2,000 rows, fitted
  another start. No ordering of the comparisons fixes a climb whose end
  the rounding decides, and the step after the start then carries a
  difference through a nearly singular information matrix (5e-12 within
  20 rows with only the fit made the same). `garch` now reads `ln`, `exp`
  and `ln_1p` from the `libm` crate, compiled from source and the same
  bits everywhere, in its fit and its step alike, and calls no platform
  math library, so every output and state is the same bits on every
  platform; its goldens and state fixtures are now held to the bit on all
  three. Against `arch` over 50 seeds a form at 10,000 rows the agreement
  holds: the same 50 of 50 within 2 SE, the same worst excess, gap and
  90th-percentile D in every form; the means of D move with the series
  that took another path (`garch` t 0.0968 to 0.0977, skewed t 0.1069 to
  0.1059, `gjr` t 0.1121 to 0.1137) and the normal forms' by under 2e-6
  relative. On macOS the golden signatures move by up to 1.8e-7 of `1 +
  |value|` (`egarch`), 3.0e-8 (skewed t) and 2.8e-14 (`gjr` t), and not at
  all for `garch`, the targeted form and `figarch`; the two fixtures' fits
  move as far as the platforms' did. A row's step costs the same for
  `garch` and `gjr` under the normal or the t and for `figarch`, which call
  neither function on a row or too few to show; the skewed t's is 4% to
  13% slower and `egarch`'s 14%, on arm64, where the crate's `ln` is 1.4
  times Apple's and its `exp` 1.8 times. Moves: `garch.*`.

- **`garch` reports only a process its start's rows identify, and its
  start is judged by where it is, not by how it stopped** (PLAN 548, from
  the study of PLAN 549). Three changes to the start. (1) A start's fit is
  at its optimum when its Newton decrement `½ gᵀ M⁻¹ g` is at most 1e-6
  nats (the weights at Kish's count). Before, a fit was sound only if the
  iteration stopped by its step-size test; at an optimum it could as well
  stop for want of an ascent, its decrement at most 1.6e-12 nats, and that
  coin, tossed by `ln`'s last bits, doubled the start in 25 of 25 path
  switches between two math libraries on realistic series. Where such a
  stop was not an optimum its decrement was 0.07 nats or more, so the cut
  sits six orders above the one and five below the other. (2) The Newton
  runs to its rounding: a step whose gain is under the likelihood's own
  rounding (`1e-10 (1 + |f|)`) stands when the slopes at its two ends say
  the likelihood did not fall, as `glm`'s refit does, and the fit stops
  once a step is at the parameters' rounding. (3) **A start waits for a
  real GARCH effect**: its fit is withheld until its likelihood-ratio
  statistic against constant variance, `2 (f − f₀) Σw/Σw²`, reaches
  chi-squared at 0.999 for the restrictions constant variance puts on the
  process, 13.8 for `garch` and the targeted form (2) and 16.3 for `gjr`,
  `egarch` and `figarch` (3); a t's shape is fitted in both. A withheld
  start doubles its rows at most twice, as an unsound one does, then
  buffers afresh; its rows report nothing, named `not_identified`, a new
  `withheld_reason` (after `unstable_rate`), and the start's own rows are
  now named `below_warm_rows`, where they were named nothing. On returns
  with no conditional variance it withheld every first start of 500, 1,000
  and 2,000 rows (900 series) and 899 of 900 series for all 10,000 of
  their rows; on realistic series (persistence 0.97 to 0.985, and 0.90) no
  start of 2,000 rows, 15 of 650 of 1,000 rows and 122 of 650 of 500 rows,
  each of which started on twice or four times the rows. Against `arch`
  on each start's own rows (50 seeds of 13 truths): no start of 1,000 or
  2,000 rows short of `arch`'s fit by more than 9.1e-13 nats (1.8e-12
  before), and of 500 rows 2 short by more than 0.01 (4 before), local
  maxima the grid's best point chose; starting from the three best grid
  points as well fixed one of the two at 2.5 times the start's cost, and
  was not taken. At 10,000 rows against `arch`'s batch fit, every form
  holds 50 of 50 within 2 SE and the same 90th-percentile D and excess;
  one skewed-t series took another start (D 0.002 to 0.061), and every
  other number moved by under 1e-4. The degenerate goldens and state
  fixtures, whose start's rows are a linear target, now withhold; goldens
  and fixtures of every form on its `arch` truth are added beside them. A
  start's fit costs 1.13 to 1.20 times what it did under the normal, and
  1.9 to 2.6 times with a t, which fits the constant-variance null's shape
  too (2,000 rows: 2.2 ms for `garch`, 70 ms with a t, 144 with a skewed
  t, once a start, on arm64); a row after the start costs what it did. The
  new reason is a new category of every model's `withheld_reason` Enum,
  every value of the other models as it was. Moves: `garch.*`,
  `*.withheld_reason`.

- **`glm`'s refit gives the same fit on every platform** (W9's CI on
  1819e678: the committed `glm_refit_done` state fixture failed on Windows
  and the golden pipeline's `glm.pred_y0_sq` on Linux x86-64, 2.1e-8 from
  macOS's). The refit's Fisher scoring converges only linearly where the
  link is not the family's canonical one (0.6 a pass for the Gamma's log
  link in the fixture), and its last passes compared objectives below
  their own rounding: which step halving stood, and which pass first met
  the stop at a step of 1e-11, were decided by the last bit of `exp` and
  `ln`, which differ between macOS, glibc and Windows. A change the
  objective cannot show is now read from the slopes at the step's two ends
  (the trapezoid rule, exact for a quadratic), and the refit runs on until
  its step stops shrinking at its rounding, so a last-bit difference moves
  the fit by rounding only. Measured on macOS arm64 with the `libm` crate's
  `exp`, `ln` and `pow` in the family's place, as another platform's: the
  refit moved by up to 1.05e-9 before and 1.1e-16 after (one ulp in every
  target: 7.7e-9 and 2.2e-16); the state fixtures then pass the
  cross-platform comparison, the Rust golden differs in one value by 1 ulp
  and the golden pipeline's `glm` fields not at all (3.0e-9 before). The fit itself
  moves on every platform by up to 4e-9 (a Tweedie fit of order 1; 9e-11
  for the Gamma, 5e-12 for the Poisson); the golden pipeline's `glm`
  predictions by 2.4e-11 relative. A refit under a non-canonical link takes
  about 1.7 times the passes (at most 75 of its 100 for the Gamma's log
  link at 20 features over 50 seeds, 41 before); the Poisson's are
  unchanged. Moves: `glm.pred_*`, `glm.resid_*`, `glm.coef`.

- **Under `label_clock`, a row of weight 0 steps the clock as under
  `embargo`** (review P1; the step itself was taken away again by the
  entry above, under which such a row counts in no clock under either).
  `embargo = d` and a label time of `clock + d` now give the same numbers
  with zero weights, as they are documented to. Likewise a stream whose
  first row is skipped (a null feature) starts the clock of the labels
  learned at that row's label time,
  as it starts `embargo`'s at its clock, so the first label learned steps
  from it as under `embargo` (`rls`'s prior decayed over no step).
  Measured by `scripts/compare_outputs.py`
  against the build before (arm64, polars 2.0.0; 12 models, 1 to 200
  groups, chunks of 7 to a whole stream, gaps, nulls, a save and load):
  outputs move only for weighted specs under `label_clock` whose stream has
  rows of weight 0, by up to the whole value (nulls appear and vanish where
  `min_weight` reads the new weight), and for unweighted ones whose group's
  first row is skipped (`rls`, `sgd`, `pa`); every spec under `embargo` or
  no delay moves 0 ulps. A state saved by an earlier build loads and
  continues by the new rule from the rows it holds, not to the bit of a
  fresh run. Moves: `ewridge.pred_*`, `ewridge.resid_*`, `ewridge.coef`,
  `ewridge.support_coef`, `ewridge.sigma_*`, `ewridge.lo_*`,
  `ewridge.hi_*`, `ewridge.coverage_*`, `ewridge.hit_rate_*`,
  `ewridge.ic_*`, `ewridge.r2_*`, `ewridge.drift_*`, `ewridge.weight_sum`,
  `ewridge.withheld_reason`, `rls.pred_*`, `rls.resid_*`, `rls.coef`,
  `rls.weight_sum`, `rls.withheld_reason`, `lasso.pred_*`,
  `lasso.resid_*`, `lasso.coef`, `lasso.weight_sum`,
  `lasso.withheld_reason`, `huber.pred_*`, `huber.resid_*`, `huber.coef`,
  `huber.support_coef`, `huber.weight_sum`, `huber.withheld_reason`,
  `quantile.pred_*`, `quantile.resid_*`, `quantile.coef`,
  `quantile.support_coef`, `quantile.weight_sum`,
  `quantile.withheld_reason`, `sgd.pred_*`, `sgd.resid_*`, `sgd.coef`,
  `sgd.weight_sum`, `sgd.withheld_reason`, `pa.pred_*`, `pa.resid_*`,
  `pa.coef`, `pa.weight_sum`, `pa.withheld_reason`, `ftrl.pred_*`,
  `ftrl.resid_*`, `ftrl.coef`, `ftrl.weight_sum`, `ftrl.withheld_reason`,
  `ew_cov.mean_*`, `ew_cov.std_*`, `ew_cov.corr_*`, `ew_cov.weight_sum`,
  `ew_cov.withheld_reason`, `kmeans.dist`, `kmeans.dist_second`,
  `kmeans.coef`, `kmeans.weight_sum`, `kmeans.withheld_reason`,
  `ew_class.p_*`, `ew_class.class`, `ew_class.coef`,
  `ew_class.weight_sum`, `ew_class.withheld_reason`.
- **`audit` learns nothing from a row of weight 0** (hard rule 9; the
  user's decision of 2026-11-21). Such a row's values reach
  no count, moment, distinct-value counter, run, lag or pair, so every
  column and pair reads as the stream with that row left out; until now its
  values were counted like any other's. A bank's `audit` takes no `weight`
  column, so every row it reads weighs 1 and no output or `ModelBank.audit()`
  table moves (`scripts/compare_outputs.py` against 2875e1f9: 0 ulps on
  every field of four cases, two of them an `audit` with pairs beside a
  weighted `ewridge` on streams with zero-weight rows, and the three audit
  tables identical); the change is to the model's own counts, for a caller
  that steps it with weights. An audit state saved by an earlier build
  keeps what it counted, goes on to the bit, and counts no zero-weight row
  from its load.
- **A query under `group_close` with nowhere to put the closed groups
  keeps none of them** (review P8). `lf.rheon.fit_predict(specs)` with a
  spec that closes groups, and neither `closed_groups=` nor `save_state=`,
  kept every closed group's row, its Gram among it, in a bank nobody could
  read, to the end of the query: about 4 KB a group at 20 features, 2.2 GB
  at 400,000 groups. Each chunk's closed rows are now dropped after it.
- **Three more kinds of damaged state file are refused at load, and a
  fourth at the chunk that reads it** (review P7), where each loaded and
  panicked at the first chunk: a residual window's later snapshot of the
  wrong width (every snapshot is now checked, not the boundary alone); a
  Huber state whose saved model emits a scale its spec does not; a
  quantile window's row whose bucket its sketch does not hold; and a
  formula target's held rows damaged where Polars' IPC reader unwraps a
  field, now refused as damaged. Polars' reader trusts the lengths the
  held rows state, so some damage there still asked for an allocation that
  aborts the process; the checksum below refuses such a file first.
- **A bank's and a window run's state file end with a checksum, checked
  before anything is read** (review P7). The file's last entry, `checksum`,
  is the 64-bit xxh3 hash of every byte before it (the hash Polars already
  links; nothing new is linked), so a changed byte or a file cut short is
  refused as damaged. Without it, about one damage in fifty that still
  decoded loaded in silence and changed the output (28 of 1,500 random
  single-byte damages of a `with_windows` state), a few loaded into a state
  that failed at its next chunk, and a held row's Arrow IPC whose length
  byte read 0x7f made Polars ask for 3.6e16 bytes, which aborts the process
  before any error can be raised. Every byte of a saved bank file and
  window state, set to five other values, is now refused, and none panics
  or aborts. The bank's schema is 71 and the window state's version 11; a
  file of schema 70 or earlier (version 10 or earlier) has no checksum and
  loads as it did, to the bit, and saves the new form. The JSON export
  carries none. Cost, on arm64 (M4 Pro, a bank of 1,000 groups holding an
  `ewridge` and an `ew_cov` each, 4.2 MB, the median of 12 runs of 41 in
  an ABBA against 2875e1f9 at a load of 4 to 7): `save_bytes` 5.6 to 6.6
  ms (+1.0 ms, one pass of the hash over the encoded bytes), a save to a
  file 16.6 to 17.3 ms (+4%, hashed as it is written), `load_bytes` 16.4
  to 16.6 ms (+1.4%); a window run of 1,000 groups (1.7 MB) saves in 1.49
  to 1.55 ms (+4%) and loads in 4.31 to 4.34 ms (+0.7%). The base build's
  own runs spread by 5.5 to 6.5 ms in `save_bytes`, so only that figure is
  outside it. Not measured on x86-64.
- **Two text group keys whose hashes collide are two groups** (review
  P6). A chunk's rows were bucketed by a 64-bit FNV-1a hash of the key
  alone, so two keys with one hash, which can be made at will, were one
  group inside a chunk and two across chunks: one group's rows were learned
  into the other's model, and the answer depended on the chunking. A hash
  match is now confirmed by the keys' text, by their Arrow string views
  first, which for a key of up to 12 bytes are the text itself. The saved
  state is unchanged. Measured on arm64, `ew_cov` at k=4 over 400,000 rows
  of 50 text groups, one thread: about 1% slower for 6-byte keys and 2%
  for 23-byte ones; nothing measurable at 5,000 groups. Session values are
  still told apart by their hash.
- **A NUL character in a spec's name, a target's name or a `with_windows`
  output's name is refused** (review P11) when the spec or the call is
  checked, and so is a column so named in a frame handed to a bank or a
  `with_windows`, `refresh_time` or plan surface, before it crosses. Each
  panicked in the Arrow export, whose column names are C strings, the
  names after the bank had learned the chunk.
- **A feature named `intercept` beside `fit_intercept=True` is refused**
  (review P14). The fit's own constant term is named `intercept` in
  `coef`, the Gram and the bank's tables, so two coefficients shared one
  name, and `unnest` refused the output with advice that could not work.
  Rename the column, or set `fit_intercept=False`.
- **A chunk of no rows built without dtypes no longer pins a clock's
  type** (review P10). `pl.DataFrame({"t": [], ...})`, what a poll that
  found nothing builds, has `Null` columns, and fed first it pinned the
  clock to `Float64`, in the bank and in its saved state, so the first rows
  of an integer clock were refused; fed mid-stream, it was refused itself.
  A chunk that holds no value of the clock now says nothing of its type.
- **A clock field shown in a coarser unit floors an instant before 1970**
  (review P15). The clock fields keep the first chunk's unit, and a later
  chunk's finer instant before 1970 was truncated toward 1970, to a time
  after the row's own (`23:59:59.999` became `00:00:00.000`). It is
  floored, as Polars' cast to the coarser unit floors it. The fit reads
  nanoseconds and does not move.
- **A command-line run under `group_close` keeps nothing of a closed
  group** (review P5). Its closing lines kept an entry for every group it
  ever saw, about 190 bytes each, so a `--no-output --closed-groups` run
  over a stream of many groups grew with the groups it closed: 886 MB at
  four million against 166 MB at a quarter million. A closed group's entry
  now goes, and the closing lines count the groups still open. A run with
  neither `closed_groups` nor `save_state` drops each closed group's row
  after its chunk, where the bank kept it to the end for nobody.
- **A `--skip-learned` error names the input's row** (review P12), where it
  named the row's place among the rows kept: a step back at input row 800,
  after 600 learned rows were skipped, was reported at row 200.
- **The command line refuses two paths that name one file** (review P4):
  of `input`, `output`, `load_state`, `save_state` and `closed_groups`,
  any two naming one file, however spelled, are refused before the run,
  where the run wrote one over the other (the state over the output or the
  input, the output over the state the next run resumes from). `load_state`
  and `save_state` may still be one file.
- **An unwritable `save_state` directory is refused before the run**
  (review P9), by the run and by `--dry-run`, which make and remove a
  temporary beside the file; it was found by the save, after the output had
  been published. The dry run checks the output's and `closed_groups`'
  directories the same way.
- **The command line's text and IPC outputs take every column Python's
  do** (review P2, P3). An IPC output of a Categorical column failed at the
  first chunk holding a category an earlier chunk did not, so the run
  depended on `chunk_size`: Arrow's IPC file holds one dictionary a column
  for all its batches. The IPC output now carries a Categorical column as
  String, at any chunk size. A CSV output refused every `Date`, `Time` and
  `Datetime` column, and a zoned `Datetime` failed as a group column and
  panicked the NDJSON writer: the command line carries no time zone
  database. Each is written as Polars writes it, a zoned instant in UTC
  with the offset that says so (`+0000` in a CSV, `+00:00` in NDJSON), and
  a zoned group column's key is its instant in UTC, as the bank's is.
- **`--dry-run` lays out the output** (review P13), so an input column
  named as a flattened field, such as `m.pred_y` beside spec `m`, is
  refused by the dry run of a flat or CSV output, as the run refuses it.
- `lasso`: under a `window_size`, `solve_failures` counts a coordinate
  descent that runs out of `max_iter` sweeps once rows have aged out of the
  window, where it excused one by the window's effective rows alone. A window
  that has started to drop rows holds its span's rows however long the
  stream, so one holding fewer than the warm-up bound (about 2.3 rows a
  feature at the defaults; 50 features in a window of 80 rows) is never out
  of its warm-up, and its cap hits are the settings', not the rows'. While the
  window still holds every row, the rule is the unwindowed one. The rebuild
  after a clock gap longer than the window is counted the same way. Only this
  count moves: predictions, coefficients and every emitted column are as
  before, and a state saved by an earlier build continues to the bit except
  for it. Moves: `lasso.solve_failures`.
- **`sgd` and `pa` with `standardize` come back from a long clock gap.**
  The row is standardized against moments that include it, and after a gap
  of about 53 half-lives or more the history's share of those moments, `a`,
  is below `2⁻⁵³`. The row's deviation from their mean was formed as
  `x − (m + b·d)`, whose rounding, `2⁻⁵³·|d|`, is then larger than the
  deviation itself, `a·d`; divided by a scale of `sqrt(a)`, it made a step
  that left the slopes up to 1e151 for good. On a two-feature stream with
  one gap of 100 to 1,000 half-lives, 3 seeds in 20 ended 4e9 to 8e150 off
  under `sgd` and 3e11 to 6e15 off under `pa`; now none does. Where `a` is
  below `2⁻¹⁰` the deviation is `a·d`, held to a 2,048-bit longhand of the
  standardization to 1e-12; above it the arithmetic is as it was, so only
  rows after a gap of about 14 half-lives or more move (by up to 1.1e-12
  after one of 15, measured). Moves: `sgd.*`, `pa.*`.
- **`sgd` and `pa` with `standardize` read each row in the stream's own
  unit of weight, and keep one row's weight of history into it.** The
  scaler's unit is one row's weight of the stream, `ŵ = Σw²/Σw` over the
  rows it learned while it warmed up (Kish's weight per row; exactly 1
  when every weight is 1). While it warms up a row is read at `ŵ` and the
  history keeps at least `ŵ·n/(n + 1)`, `n` Kish's count; once the
  coefficients are held in the caller's units a row is read at its own
  weight, at most `ŵ`, and the history decays by `max(lam, min(1, ŵ/W))`,
  `W` its weight before the row. Two things were wrong. Every row was read
  at weight 1 against moments in the weights' units, so a row was a share
  of them that grew as the weights shrank: at weights of 1/8, AdaGrad on 8
  features had an error of 1,140 noise variances where weights of 1 give
  0.18, and `pa` 1,720; on weights falling 100-fold over the stream
  AdaGrad's was 4,176; with one row in 100 at 100 times the rest and a
  half-life of 5 rows, 444. And after a long gap the history's share `a`
  of the moments a row is read against was tiny: each step is divided by
  the row's scale, `sqrt(a)` times the feature's spread, so AdaGrad moved
  a slope by `lr / sqrt(a)` spreads (2e8 rates after 60 half-lives, slopes
  near 1e89 after two gaps of 600 in a row), and the next rows were read
  against a scaler of one or two rows. Over rows 6 to 100 after a gap of
  30 half-lives or more, a constant rate's error at the 99th percentile
  over seeds was up to 185 times that of the same stream with no gap and
  `pa`'s 6,000 times; after a gap of 60 half-lives at the warm-up's
  twenty-first row, 1e17 to 1e19 times. Now AdaGrad moves a slope by at
  most `sqrt(2)` rates of its feature's spread across any gap, at any
  scale of the weights (at most 1.414212 measured, to 2,000 half-lives,
  at weights times 2^-7 and 128); each learner's error after a gap is within 1.1
  (constant, `pa`) and about 3 (AdaGrad) times the no-gap stream's, and
  within 1.24, 1.22 and 3.7 after one at row 20 or 21; weights all scaled
  by a power of two are read as the unscaled ones, to the bit, and AdaGrad
  fits them within 4e-5 of the target's spread (its epsilon is in the
  target's units); the four weighted cases above score 0.184, 0.097, 0.174
  and 0.69. On streams whose weights are all 1 the floor binds only where
  the history's decayed weight is under one row, at a half-life of 20 rows
  after a gap of more than about 5 half-lives, and nothing else moves. On
  weighted streams every prediction and coefficient moves from the second
  learned row: at a half-life of 20 rows and weights of 0.5 to 1.5, by a
  median of 2e-3 to 5e-3 relative, the error the same. `weight_sum`,
  `min_weight` and the state's layout are unchanged; a weighted state saved
  before continues by the new read, not to the bit. Moves: `sgd.*`, `pa.*`.
- **`kalman` with `standardize` comes back from a long clock gap.** `b`
  and `P` are held in coordinates the features' moments define. After a
  gap that decayed the moments' history to a share `a` of the moments with
  the row in, the row alone moved them by a scale of `sqrt(a)` of the
  feature's spread, past what the re-map of `b` and `P` carries: on
  streams of 2 and 8 features at a half-life of 20 rows, the error after a
  gap of 30 half-lives was 3e9 times that of the same rows with no gap
  (2e8 to 3e60 over gaps of 30 to 200), and under a drifting truth 8e6
  times that of a filter started at the gap. Now, on a row more than one
  half-life after a target was last learned, the moments read their history
  at no less than the row's own weight. With no drift the rows after a gap
  of 30 to 1,100 half-lives are those with no gap to three digits, and
  under drift within 1.1 of a fresh filter. The weight kept is the plain
  recursion's, so `weight_sum` and `min_weight` do not move, and a row
  within a half-life of the last learned one is as it was, to the bit.
  Moves: `kalman.*`.
- `kalman` with `revert_half_life`: `predict` withholds the prediction
  where the step does, across a clock gap long enough to take the
  covariance to exactly 0 (about 540 reversion half-lives, 1,075 in the
  square root). It read the covariance before the transition and gave
  `z·b` at a `b` shrunk to nothing, where the step, which reads it after,
  withheld. Moves: `kalman.pred_*`.
- `holt` reads a weight below the smallest normal double, `2⁻¹⁰²²`, as 0:
  the row advances the clock and learns nothing. Its gains multiply by kept
  reciprocals, and a first row of weight `1e-310` made the line fit's `1/Q`
  infinite and the level and trend NaN for good. A spread of the line
  fit's ages, or a clock step, too small to invert (below `2⁻¹⁰²⁴`) is read
  as none, as at 0, where it made the trend NaN with normal weights. Moves:
  `holt.*`.
- `lasso` withholds a prediction whose `β·x` is beyond the largest double,
  where it reported `±inf` (from 13 features, on rows inside the input
  bound, once rows at the bound had grown the coefficients), and its
  selection scores a row only where every path point's squared error is a
  number, so such a row cannot leave a point's error NaN or infinite for
  good. Moves: `lasso.*`.
- `lf.rheon.predict(bank)` runs from several threads at once on one bank, as
  `bank.predict` does. Building the plan peeks at the bank's closed groups,
  and the peek took the bank for itself, so it was refused with "the bank is
  in use on another thread" while another thread was scoring: 9 of 20 lazy
  predicts from four threads failed on py-polars 2.0, 16 of 20 on 1.37.
  `bank.closed_groups(drop=False)` now reads beside a `predict` too; a drain
  still needs the bank alone.
- Refusals that came as Python's or pyo3's own words now name the call and
  the argument, with what to pass: `ModelBank.drop_groups(None)` (pass
  `[None]` for the null group) or a key that is not a string;
  `ModelBank(None)`; a spec dict holding a set, by its key; `fit(None)`,
  `fit_predict_batches(None)` and a dict of columns given in place of a
  frame; `ModelBank.save` to a file opened for text. `ModelBank.load_bytes`
  takes a `bytearray` or a `memoryview`, as `ModelBank.load` does, and
  names anything else. A spec named as an input column is refused without
  Polars' `duplicate: ` in front of the sentence.
- `rheon.corr` checks three more arguments by name: `mp_edge` and
  `mp_density` refuse a `sigma2` that is not a finite number above 0 (a
  negative one gave a lower edge above the upper); `absorption` refuses a
  `k` that is not a whole number, as `spectral` does (`True` ran as 1, and
  `2.0` failed in numpy's slicing); `nearest` refuses a `tol` not above 0,
  which no run can meet.
- `rheon.gram`'s numpy functions (`merge`, `subset`, `correlation`,
  `solve`, `coef_stats`, `vif`, `condition`) check that a Gram's arrays are
  sized to its columns and targets, as `lars_path`, `lasso_path` and
  `solve_subsets` already did, and refuse with the same message. A `means`
  of one entry was broadcast by `merge` into a wrong fit with nothing said,
  and ignored by `solve` and `vif`; a `comoments` too small raised numpy's
  own errors. A Gram as `ModelBank.gram()` returns it, whole or packed, is
  unchanged.
- With only the old `POLARS_ONLINE_WARN_UNSTABLE=1` set, the
  `UnstableWarning` said to set or unset `RHEON_WARN_UNSTABLE`, which was
  not set; it names the variable the value was read from. And `bocpd`'s
  `hazard_col`, missing from the input, is called the hazard column, not a
  target column.
- `rp.stream.with_windows` checks `chunk_size` as `refresh_time` and
  `lf.rheon.fit_predict` do, while the plan is built: `True` ran in one-row
  chunks, `2.5` failed only when the plan ran, and `"a"` raised Python's own
  comparison error. Each is now a `WrongTypeError` naming `chunk_size`.

- **A `glm`'s `hit_rate` is its family's** (review 2026-11-23, GLM-METRICS).
  `emit_metrics` and `rp.eval` read every `glm` by the sign test about
  zero. A binomial `glm`'s mean is a probability against a 0/1 label, so
  every row with label 0 was a miss: its `hit_rate` is now the 0.5
  threshold's, as a logistic `sgd`'s, and `rp.eval` scores it as a
  classifier (`log_loss`, `brier_skill`, `accuracy`). A Poisson, Gamma or
  Tweedie mean is positive against a target never negative, so the sign
  test agreed on every row and read 1.0 whatever the fit: its `hit_rate` is
  null, as a Poisson `sgd`'s is. Moves: `glm.hit_rate_*`.
- **`rp.stream.merge(...).head(n)` reads no row past the slice** (review
  2026-11-23, MERGE-1). When the slice's last row ended a stream's chunk,
  the merge read that stream's next chunk before it stopped, so a clock
  past the slice that is not a number, or a step back there, refused a
  slice that never reaches it.
- **A number clock whose capped-off time passes the largest double is
  refused by row** (review 2026-11-23, CLOCK-1). Two finite steps,
  `-1e308` to 0 to `1e308` under a `gap_cap` of 10, took about `2e308` out
  of the decayed clock, and its removed time, infinite, made every later
  stamp less an older one `inf - inf`: every span, clock window and
  `coef_every` compared equal to any length from then on. The bank
  refuses the row whose step could take the removed time there, as it
  refuses a single step past the largest double; only a clock whose
  values span more than a double holds reaches it.
- **A row of weight 0 under `embargo` or `label_clock` releases nothing**
  (review 2026-11-23, STRM-1; the user, 2026-11-23: "Score as predict").
  Such a row released the held rows whose wait or label time its clock had
  seen out into the live models before it was scored. A row of weight 0
  counts in no step-back rule, so a later row of positive weight at an
  earlier clock was then scored by a model that had learned a label the
  embargo still held there, and a stream that ended on such a row saved a
  state that had learned what the stream without it still held. It is now
  scored as `predict` scores it, from the rows learned before it, over the
  held rows' clock and its own step, and moves no live state: the cost is
  that it does not see a label that matured at its own clock. The rows of
  positive weight move only after a row of weight 0 that stepped past
  them. Moves: `*.pred_*`, `*.resid_*`, `*.sigma_*`, `*.zscore_*`,
  `*.lo_*`, `*.hi_*`, `*.coverage_*`, `*.ic_*`, `*.r2_*`, `*.hit_rate_*`,
  `*.weight_sum`, `*.settled_frac`, `*.withheld_reason`, `*.coef`,
  `*.support_coef`, `*.learned_clock`.
- **A row of weight 0 that starts a fresh session reads a fresh stream's
  diagnostics** (review 2026-11-23, STRM-2). Under `session_gap = "reset"`
  (or a session that closes its group) such a row was scored by a fresh
  model beside the closed session's `settled_frac`, `sigma`, metrics,
  conformal band, checks and `learned_clock`, so its `min_settled_frac`
  gate opened on a model that had seen nothing. It now reads what `predict`
  reads for it, a fresh stream's, and `predict`'s `learned_clock` on such a
  row is null too. No row of positive weight moves.
- **`summary()["weight_sum_settled"]` leaves out the rows of weight 0**
  (review 2026-11-23, STRM-3). The ceiling's first-row term took the
  rows' mean weight over every row processed, the rows of weight 0
  among them: with one after each row it read half the weight, 2% off
  after 20 rows at a half-life of 30. The mean is over the rows that
  carry weight.
- **`ew_class` holds `min_weight` to its labelled rows** (review
  2026-11-23, STRM-4). Its weight counted every row with its features, a
  row whose label is null among them, so four unlabelled rows opened the
  gate and the first labelled row's class was predicted with certainty.
  `min_weight` is checked against the label's own weight, the classes'
  weights summed (inside the window under one), as a regression checks
  each target's own; `weight_sum` stays the shared weight. And
  `learned_clock` moves only on a row with a target to learn: a row whose
  every target is null is only predicted, as the summary counts it.
  Moves: `ew_class.p_*`, `ew_class.class`, `ew_class.withheld_reason`,
  `*.learned_clock`.
- **`rheon.gram.solve_subsets` and the LARS paths pool a part with no
  weight for a target as nothing** (review 2026-11-23, MATH-7 and REG-14).
  A part whose target is null (`rheon.gram.from_row` writes its moments
  NaN at weight 0) was multiplied in at 0, and `0 · NaN` made every merged
  moment of the target, and every fit on it, NaN. The co-moments' spread
  weight `W_a W_b / W²` overflowed past `1.3e154` and underflowed below
  `1.5e-154`, so parts that light or heavy merged to NaN: it, the blends
  and each target's `Σ w²` are read in shares or over a power of two
  where the plain form leaves the doubles, and keep their bits where it
  does not. A weighted part with no Kish size added nothing to `Σ w²`, so
  beside 10 rows a part of weight 1000 made a size of 102,010: the merged
  size is now unknown (NaN), as it is where no part has one.
- **A refit over a span of the clock holds its ageing rows to
  `max_state_bytes`** (review 2026-11-23, REG-2). Under
  `huber_refit_span` or `quantile_refit_span` (`huber`, `quantile`,
  `sgd(loss="huber")`) a row whose target is null adds a run of 32 bytes
  to the open buffer wherever its decay is not the last run's, and no cap
  saw it: on an irregular clock a target that went quiet grew its buffer
  a run a row, with no warning or refusal. It is held to the cap as a
  learned row is.
- **`ModelBank.skip_learned` and `--skip-learned` drop a group a monotone
  close closed, and keep an infinite clock** (review 2026-11-23, BANK-1
  and BANK-2). Under `group_close = "monotone"` a closed group is gone from
  the bank's last clocks, so its rows were kept as a group the bank had not
  seen, and `fit_predict` refused them as below the largest group read; a
  group below that key is now dropped, in key order. A clock of `-inf`
  read as before the last clock and its row was dropped, where a NaN or a
  null is kept for the bank to refuse by row; so is `-inf`.
- The refit budget's notice names the setting each model sizes its refit
  by (review 2026-11-23, BANK-5): `refit_rows` for `glm` and `expectile`,
  which were told of `huber_refit_rows`, and `max_state_bytes` under a
  refit over a span of the clock. A notice or refusal for the null group of
  a grouped spec names `group null`, where it named no group (BANK-8).
  `rp.stream.embargo` takes an input that holds a column named
  `__embargo_key` or `__embargo_order` (PY-7), and `ModelBank.check()`'s
  `ridge_shrinks` tells an `expectile`, which takes no `standardize`, to
  lower its ridge (PY-11). A temporal step or span past 292 years is said
  at its length, where a cast to 64 bits said 292 years, and `audit`'s
  duration columns give such a span as null rather than the range's end
  (BANK-9).
- **`hawkes`' window holds nothing of the rows that have left it**
  (review 2026-11-23, HAWKES-2). A window of clock units emptied by its
  older block's last rows kept what their subtractions rounded to: marks
  of `1e8` and 1 left `Q = 1e16 + 1 − 1e16 − 1 = −1`, and a burst of ten
  events after it fitted from `Q = 9`, its `alpha` 8.5% off. An empty
  window's sums are now 0 exactly, and its clock runs only while it holds
  a row, so a quiet stretch of `1e16` no longer rounds the next gaps of
  0.25 away; a window of events starts its clock at its first event. The
  fit is the definition's on the events in the window, to `1e-12`, before
  and after the window empties. Moves: `hawkes.intensity_*`.
- **`hawkes` is held to the 64 MiB ceiling of `max_state_bytes`**, checks
  its default cap of 256 KB as a given one, and refuses a saved window of
  clock units that holds more than its cap takes (review 2026-11-23,
  HAWKES-3). It refuses a `half_life` whose rate `ln 2 / half_life` is
  past the largest double, where the first row's `G₀₀` was NaN, and
  `kernel_decays` two of which sum or multiply past it (HAWKES-4). A row
  of weight 0 reads a window of clock units at its own stamp, as its step
  would be handed it, where it read the last learned row's stamp moved on
  by the step, a sum that put a row exactly a span old on the other side
  of the edge on a clock in tenths (HAWKES-5). `MODELS.md`'s figures are
  64 and 200 bytes, and 6,551 and 3,273 rows (HAWKES-6). Moves:
  `hawkes.intensity_*`.
- **`hmm` refuses a `tvtp_coef` that is not finite in a Rust or TOML
  spec** (review 2026-11-23, SPEC-2), as Python's builder did; it made
  every transition row NaN. It refuses, in Rust, a
  `warm_span` beside given states (HMM-5), as the spec does. Under given
  states, a row whose squared deviation in units of a state's given
  variance passes the largest double (`1e80` from a state given `1e-150`)
  no longer leaves the prior's scale NaN or infinite, a state no load
  took: a state the row is not in adds nothing, and such a row ages the
  scale as a row of no weight does (HMM-1). Where every tracked scale is
  0, after a gap that leaves the scale no weight and a row exactly on the
  means, given states read the covariances they were given, not a
  thousandth of them (`precision_prior`; HMM-2). A failed move of the
  prior on a row of weight 0 handed to the core directly is not counted
  in `diagnostics`' failures (HMM-4). A saved state whose clock place does
  not match its `warm_span` is refused, and the row that seeds the states
  from a `warm_span` raises the half-cap warning when it is the row that
  passed half the cap (HMM-5). Rows within the doubles read as before, to
  the bit.
- **`hmm` reads given covariances that are the same diagonal in every
  state, with variances that differ, as given** (review 2026-11-23,
  HMM-3). Such covariances kept no shape, so the stabilized prior's scale
  `psi` was the variances themselves, and its floor, `2^-100` of the
  largest, lifted one more than `2^100` below another: `diag(1e-20, 1e20)`
  read `7.9e-11` on the first row, where the same covariances one ulp
  apart read `1e-20`. They now keep their shape, as covariances that
  differ between states do, and only the same multiple of the identity in
  every state keeps none. Under `"full"` and `"diag"` in a model that
  learns, with such covariances, every output moves: to the given
  variances where the floor bound, and elsewhere by rounding, at most
  5.7e-14 relative over 2,000 rows at `diag(1e-6, 1e6)` (`diag(0.25, 4)`:
  2.9e-14). A state saved before this change by such a model holds its
  scale as variances, and loads and goes on as it was saved, to the bit;
  a state saved now says it keeps the shape. Moves: `hmm.filtered_state*`,
  `hmm.predicted_state*`, `hmm.state`, `hmm.loglik`, `hmm.coef`.
- **`kalman`'s square-root form holds at every scale** (review 2026-11-23,
  KAL-2 and KAL-3). Its rank-one update rotated by `sqrt(l² + x²)`, which
  was NaN below `1.5e-154` and zeroed the factor's row above `1.3e154`, a
  finite factor no check refused; the pair is scaled first where the sum
  of squares is not a normal double. An exact observation (`R / w` of 0,
  a noise of `1e-250` at a weight of `1e100`) made Carlson's update NaN
  and lost the factor; it is the update's limit, as the covariance form's
  is. A form given and given back squares the diagonal again (KAL-4). The
  noise of a gap stays off a diffuse intercept in the readouts, as in the
  update (KAL-5), and the intercept's variance in the current coordinates
  and the prior quadratic form read a rounding below 0 as 0 (KAL-7).
  Elsewhere, to the bit.
- **`kalman` under `standardize` reads the moments' own gap** (review
  2026-11-23, KAL-6). On a row more than a half-life after the moments
  last moved, the moments read their history at no less than the row's
  own weight. That gap was read as the clock since a target was last
  observed, but a row that observes no target moves the moments all the
  same, so the floor opened on rows whose moments had moved one row
  before: on 16 of 20 such rows at a half-life of 5. It binds, and moves
  the moments from the plain recursion, where such a row weighs more
  than the history's decayed weight. The gap is now the moments' own, the
  clock since the last row of weight above 0, kept in the state where it
  is not the clock since a target was observed. Streams with a run of
  missing targets longer than a half-life move from the first such row
  the floor bound on; elsewhere, to the bit. A state saved before this
  change reads the clock since a target was observed until its next row
  of weight above 0. Moves: `kalman.pred_*`, `kalman.coef`.
- **A window's mean keeps the digits of its spread at a level** (review
  2026-11-23, CWIN-3). A mean over a `window` is the running mean less a
  snapshot's, formed as `(w_now·m − f·w_old·m_old) / w`, whose rounding is
  that of the level: at a level of `1e8`, a window holding 1% of the
  weight read 1.5e-7 off the exact value of its doubles, and at `1e305`
  with a weight of `1e5` the product overflowed and read NaN. It is now
  centred, `m + r·(m − m_old)` with `r = f·w_old / w`, whose rounding is
  that of the window's distance from the running mean. Against exact
  rationals over 180,000 draws in 90 cells (levels 0 to `1e12`, spreads
  `1e-6` to `1e3`, windows holding a half to a millionth of the weight),
  its largest and median error are at or under the old form's in every
  cell, and it is exact where the two means are equal or nothing is
  subtracted. What reads it moves in its last bits under a `window`: the
  residual spread a bank keeps (and what reads it: `zscore`, the conformal
  band, the drift scale, `emit_selected` and `emit_averaged`), `ewridge`'s
  residual variance and `lasso`'s selection errors (the bank fixture's
  `sigma_y` by one ulp). Moves: `*.sigma_*`, `*.zscore_*`, `*.lo_*`,
  `*.hi_*`, `*.coverage_*`, `*.pred_*`, `ewridge.*`, `lasso.*`.
- **`bocpd` keeps its joint a number** (review 2026-11-23, BOCPD-1,
  BOCPD-3 and BOCPD-5). A run that cannot have produced a row has
  tempered likelihood `π⁰ = 1` under `robust` and at a row of no share,
  where `0·(−∞)` made the joint NaN for good; a second pass whose joint is
  not a number refuses the row. A clock step whose `d/τ` passes the
  largest double is a certain break, where it was refused. A run's
  predictive variance is taken in its share form where `ψ₀ = 1e308` or
  `κ₀ = 1e307` overflowed its first form, which read every row as
  impossible and fabricated breaks on constant data; the run posterior is
  the same at `ψ₀ = 1e308` as at `1e308 · 2⁻¹⁰⁰⁰`. The log of a product
  of `ψₙ` reads its partial products where a value is below `2⁻¹²⁷`: one
  that passed through the subnormals was 0.4 off (BOCPD-2). Elsewhere, to
  the bit.

### Tests and documents

- `glm`'s docstring and the models guide say what `max_step=1` does after
  the refit, which by default caps nothing (PLAN 584-tr, review item 2a): it
  bounds each row's influence, binding only on a target about 17 or more
  times its mean, so it changed no prediction on 20 calm streams of 4,000
  rows and cut the error after a target 1000 times its draw by about two
  thirds. It moves the fit nearer the batch fit of the rows given for the
  Gamma and farther for the Poisson, with a best value that differs by
  family, so it stays an option, not the default. A test holds the calm
  rows unchanged and the far target bounded.
- The release comparison now starts `garch` and `dcc`, on returns
  whose variance and correlation move, where on the linear targets it fed
  them every output was null; it resets `garch` and `hawkes` after a step
  back, and reaches every drift detector, `kalman`'s square root, `hmm`'s
  factor form, `lasso` past 40 features, `glm`'s other families and links,
  the windows of `expectile` and `hawkes`, and the cadences given as spans.
  The heavy `garch` and `glm` oracle grids run in the oracle tier, held by
  its ledger, rather than in every full run. A timed-out mutant fails the
  mutation report as a survivor does. The x86-64 wheels the VM checks time
  are built as the release builds them, with AVX2 and FMA.
- The guides name the frame namespace `rheon` throughout, the output
  reference lists every `withheld_reason` and `garch`'s `forecast_<t>`, and
  the model lists and counts in the guides and docstrings match the
  builders.

- Every output is compared with the newest release's, bit for bit, on every
  push and pull request, on Linux, macOS and Windows, and a field that moves
  without a `Moves:` declaration fails the run (the header above has the
  format). The comparison used to gate only a release, and ran on one
  platform between releases as a report. Its workload now also reaches the
  paths that could move numbers without a tolerance-held test seeing it,
  and counts each one so a path it stops reaching fails the run as well:
  `bocpd` dropping runs below `prune_below` and folding the runs at
  `max_run`, the low part of `kmeans`' and `micro`'s compensated means, a
  numeric and a temporal clock crossing a session, a temporal clock at a
  decade's age, a reset after a step back in each of the 23 kinds that read
  a clock, and every spec run again with each group's first row at weight 0,
  with it null, and saved mid-stream, loaded and continued: 6,158 fields of
  416 specs, against 1,296 of 74. Against 2.0.0 every field is identical.

### Performance

- **Since 2.0.0, `ewridge` at 200 features, `corrchange`'s window kind and
  a windowed `ewm_mean` or `ewm_sum` take 9% to 31% fewer instructions a
  row.** `ewridge`'s solve keeps its rarer paths (the evidence, a prior,
  bounds) in functions of their own; `corrchange` permutes a window's row
  indices in place where a block is one row, and keeps its work buffers
  between windows; a one-operator windowed mean or sum runs a loop
  specialized to its kernel. Each output is unchanged to the bit. On macOS
  arm64 (release, each case's measured block of 1,000 rows after its
  warm-up, instructions retired from `proc_pid_rusage`, the minimum of
  three fresh setups, load 4 to 6), 2.0.0 against now: `ewridge` at 200
  features 291.3 to 265.5 million (0.91), `corrchange` window over 100 rows
  13.58 to 11.11 million (0.82), the windowed mean 1.92 to 1.54 million
  (0.80), the windowed sum 1.39 to 0.96 million (0.69).

- **`sarima` at estimated parameters allocates nothing a row after its
  start.** Each row formed the parameters and their Jacobian from the
  unconstrained coordinates twice (before the step and after it, each
  polynomial's transform with four vectors of its own), the lag
  polynomials and their two products twice, and the signals, the step's
  right-hand side and its Cholesky factor, all new vectors: 65.7
  allocations a row in the instruction-count case, an ARMA(1,1) with a
  seasonal ARMA(1,1) at a season of 24, and 42 at two regressors, where
  the row's differenced regressors were copied besides. They are written
  over in a working space the model keeps now, which is not state: the
  saved model and every output are as they were, to the bit. The
  allocator's work was most of the row, and how far it searched followed
  the heap's state, so the case's count moved from one build to the next
  under Linux's allocator. On macOS arm64 (release, the case's measured
  block of 1,000 rows after its 2,000-row warm-up, instructions retired
  and cycles from `proc_pid_rusage`, the minimum of five fresh setups,
  three before-after-after-before alternations, load 4 to 6): 62,474 to
  12,607 instructions a row (0.20), 2,085 to 503 ns a row (0.24).

- **`dist_fit`'s memory budget for `withheld_reason_z`** is 1.125 bytes a row, as a measuring run writes it: the 1.0 was an unmeasured placeholder; set from measurement.

- **`rp.ops.ewm_profile`'s harmonic variance keeps a second Gram** for
  its residual freedom (the entry in Changed), `p(p + 1)/2` numbers more a
  Gram, held in the vector of the first so a decay and a merge move both
  at once: one harmonic 120 to 168 bytes a group and 160 to 208 a row in a
  window, three harmonics 360 to 584 and 400 to 624, so a window under the
  same `max_state_bytes` holds 23% fewer rows at one harmonic and 36% at
  three. A mean keeps none. Measured on macOS arm64 (release, `winbench`
  with `WB_OPSET=profile`: a datetime clock with exponential steps of mean
  0.5 s, a period of 600 s, a half-life of 5 s, 200,000 rows; instructions
  retired from the difference of runs of one and three passes):
  a variance at one harmonic 22,526 to 22,309 a row (0.99), in a window of
  300 s 25,890 to 26,580 (1.03), at three harmonics 26,887 to 28,324
  (1.05), in a window of 60 s 31,789 to 33,974 (1.07), a standard
  deviation over 100 groups 21,684 to 21,994 (1.01); a mean 20,598 to
  19,854 and 24,634 to 24,452 in a window (layout). Time, four
  alternations, median of the best of five runs, load 12 to 15: 769 to 761
  ns a row at one harmonic (0.99), 958 to 971 in a window (1.01), 1,028 to
  1,090 at three harmonics (1.06). The same numbers in a vector of their
  own cost 1.18 to 1.24 times the instructions, from the vector's
  allocation at each decay and merge.

- **A grouped bank takes a group's last row with each empty output field
  tested inline.** The bank keeps the last row each group learned from,
  copied out of the chunk's buffers each time the group appears, and the
  fields most specs leave empty (the robust standard errors, the
  smoothers' lists, the scores) each cost a function's call to find
  nothing to copy. The test is now inlined at each field and only the
  copy is out of line. On arm64 `seqtest` at 1,000 groups runs 9,621
  instructions a row where it ran 9,751 (v2.0.0: 8,730), counted by the
  process's retired-instruction counter around a block of 1,000 rows, and
  times 0.98-0.99 of the build before in both code layouts (ABBA, 30
  rounds, two runs each, load 3-5; an identical binary's median 1.00).
  Outputs and states unchanged to the bit. x86-64 is not timed yet.

- **`hmm` keeps its factor cache's slots between rows, and tests a
  state's width first when it decides whether the states take up their
  factors.** Each learned row emptied the cache by draining it, so the
  next row's read sized it again before it could store a factor; it now
  empties each slot in place. The take-up's test, run every row, asked
  about the configuration's covariance prior and parameters before the
  width, which alone rules out the factor form below 13 features. On
  arm64 the standard case (two states, four features, `full`) runs 7,401
  instructions a row where it ran 7,480, counted by the process's
  retired-instruction counter around a block of 1,000 rows, and times 0.97
  of the build before in both code layouts (ABBA, 30 rounds, two runs
  each, load 3-5; an identical binary's median 1.00). Outputs and states
  unchanged to the bit. x86-64 is not timed yet. The rest of what `hmm`
  costs since v2.0.0 (6,223 instructions a row there) is the stabilized
  prior and the guards for a history the decay all but forgot, each
  entered below.

- **A regression's all-row mean forms its history's share only where the
  row's own share is a half or more.** The share decides whether the mean
  steps from the row back, which it does only once the history keeps less
  than a rounding of 1; a row whose share is under a half leaves the
  history more than a third, so the division a row is skipped there and
  the branch goes as before. Part of `ewridge`'s figure in the entry on
  its NaN slots, not timed apart. Outputs and states unchanged to the bit.
  x86-64 is not timed yet.

- **`ewridge` sets its prediction slots to NaN without a call into the C
  library.** On macOS, filling a slice with a pattern wider than a byte is
  a call to `memset_pattern16`, whatever its length, and a row of
  `ewridge` made that call for its one slot: 3% of the row's time in a
  sampled profile on arm64. The one to four slots a row usually has are
  now written one at a time, the same writes. Together with the entry on
  the all-row mean's share, on arm64 the standard case (5 features) runs
  2,068 instructions a row where it ran 2,131 (v2.0.0: 1,960), counted by
  the process's retired-instruction counter around a block of 1,000 rows,
  and times 0.95-0.96 of the build before in both code layouts (ABBA, 30
  rounds, two runs each, load 3-5; an identical binary's median 1.00);
  through the bank, 0.97-1.00 on one stream and 0.98-1.00 on 1,000
  groups. Outputs and states unchanged to the bit. x86-64 is not timed
  yet.

- **`ftrl` without `standardize` no longer reads its scaler's warm-up
  every row.** The read, one row's weight and Kish's count from sums of
  squares kept at a power of two of their own, fed only the scaler, which
  such a model does not have. On arm64 the standard case (20 features)
  runs 3,322 instructions a row where it ran 3,351 (v2.0.0: 3,236; the
  rest is the bound on each target's sum of squared gradients, which keeps
  a sum from overflowing), counted by the process's retired-instruction
  counter around a block of 1,000 rows; its time, 0.99 of the build before
  in both code layouts, is within an identical binary's spread. Outputs
  and states unchanged to the bit. x86-64 is not timed yet. Keeping each
  target's largest sum as the sums move, in place of the bound's pass over
  them, cost 12 instructions a row more than it saved, so the pass stays.

- **`holt` takes 4% fewer instructions a row: its forecasts at horizons
  are formed in a pass of their own, ahead of the loop that learns.** The
  loop held a branch for them on every target of every row, asked for or
  not. No target's update reads or moves another's, so the pass reads the
  same level, trend and clock each target's slots read before. On arm64
  the step of the standard case (one target, no horizons) runs 530
  instructions a row where it ran 551 (v2.0.0: 442), counted by the
  process's retired-instruction counter around a block of 1,000 rows, and
  the block times 0.96 of the build before in both code layouts (ABBA, 30
  rounds, two runs each, load 3-5; an identical binary's median 0.99-1.00,
  its rounds 0.90-1.12). Outputs and states unchanged to the bit. x86-64 is
  not timed yet. Moving the range fallbacks of the trend and the line fit
  out of line as well cut 7 instructions more but timed 3% slower in both
  layouts, so they stay where they are.

- **The per-group step-back policy costs the bank about 2% a row** of
  `seqtest`, the cheapest model, in CI's Linux instruction counts: +2.4% on
  one group, +2.3% on 1,000 (`bank_seqtest`, `bank_seqtest_groups`). The
  row plan carries whether a row is a stale step back, the clock's advance
  reports a skipped step back beside its reset, and the removed-time bound
  and a weight-0 row's plan each read the policy. `Bars::feed` paid 13%
  for the same policy, a second lookup of the row's group and the policy's
  checks on every row; it now looks its group up once and reaches the
  checks only on a step back, in a method of its own (on arm64 the block
  went from 2.01 to 1.67 million instructions, against 1.73 before the
  policy; 2.88 to 2.49 on 100 groups, against 2.54). The window
  operators' clock steps compare the clocks only where a policy acts on a
  step back, and the Hoeffding trees read their leaves for a capped one
  only on a row count the recheck interval can divide.

- **The Hoeffding trees take their recheck grace as a row count without a
  float `ceil` on every learned row.** A tree tests each learned row's
  count against `ceil(grace_period)` before it reads its leaves, and on the
  baseline x86-64 target a float `ceil` is a library call. The grace is now
  the truncation raised by one where it cut, in a few instructions, and
  equal to the float `ceil` for every input a test holds it to (fractions,
  exact integers, the edges at 2^53 and 4e18, infinities, a NaN). In CI's
  Linux instruction counts the regressor's block went from 1,970,514 to
  1,952,589, against 1,927,097 before a capped tree rechecked its leaves
  every `ceil(grace_period)` times its active leaves' rows (+1.3%, the
  recheck itself). The classifier's went from 9,793,547 to 9,821,637
  (+0.3%), inside the spread two builds of unchanged code show: `sarima`,
  whose own code did not change between them, counted 34.1, 35.7 and 33.7
  million for the same block, since a third of its block is `malloc`,
  `calloc` and `free` in its per-row polynomials and Jacobian, and the
  allocator's cost moves with the heap's state, which unrelated code shifts.

- **`vector_ar`'s `coef` and `se_coef` memory budgets rise from 8.125 to
  129.629 and 131.5275 bytes a row, a correction and no growth.** The
  memory workload's `z` target was a constant (the GARCH loop that builds the
  stream reassigned the name), which is collinear with the intercept, so the
  model's Gram was singular, every row was `not_identified` and both lists
  were null on every row, which a budget of 8.125 (the offsets and the
  validity) recorded. With `z` varying the model learns, and a row carries
  16 coefficients of 8 bytes, null only on the 5.1% of rows that are skipped
  or withheld. The workload now refuses a model whose `coef` is null on half
  its rows, so a budget cannot again measure an empty field.

- **Wave W14-15's per-row costs, each the price of a fix or a feature, in
  CI's Linux instruction counts against 13f5ffe4.** The review's guards for
  a history the decay all but forgot cost 1% to 5% a row (`ewridge` +4.3%
  at 5 features, `sgd` +3.8%, `deco` +2.3%, `hmm` +1.7%): each mean's step
  tests the history's share and a Kish sum tests its held value, so a long
  gap no longer loses the row or the sum. `bocpd`'s guards against overflow
  cost 3% to 5% a row. `holt`'s forecasts at horizons cost 11% of its small
  step, with none asked for. The bank pays under 1% a row for each of the
  target-weight field, `ets`, the `hawkes` window fix, `vector_ar` and the
  fixed-lag smoother (3.4% together on 10 groups of `seqtest`).

- **`glm`'s exact row step under the inverse and power links costs 1% to
  4% a row at 20 features, and 8% (Gamma) to 34% (Tweedie) at 2** (PLAN
  581), for a fit that a target far from its mean no longer pushes out of
  the link's domain (*Fixed*). The step takes the one solve the Fisher step
  took, and a root: the Gamma's a square root, the Tweedie's two or three
  Newton passes of one `powf` each in a steady stream. Measured on macOS
  arm64 (release, load 9 to 14, the 19,790 rows after a refit of 210 on a
  20,000-row stream, best of 20 passes in each of 6 runs alternated with
  the build before, ABBA): the Gamma's inverse link 78.7 to 85.3 ns a row at
  2 features (+8.4%) and 1,748 to 1,765 at 20 (+1.0%; +1.7% at the
  median); the Tweedie's power link at `p = 1.5` 119.7 to 160.7 (+34%) and
  1,793 to 1,844 (+2.9%; +4.0%), at `p = 3` 117.7 to 156.5 (+33%). The log
  and logit links take the same path as before, a test of the link aside:
  the Poisson 91.3 to 92.1 at 2 features and 1,776 to 1,777 at 20, within
  the runs' spread. No budget case runs these links (`glm_k20` is a
  Poisson). No state grows. Not timed on x86-64.

- **A windowed mean keeps its values' proportions however far it is read
  from them at the cost it had before** (review 2026-11-23, WIN-1; the
  trade-off review of 2026-11-29, item 1), where its first form was
  recorded as "A windowed mean costs one more `exp2` a row on an irregular
  clock". The oldest held value's mass
  inside the window was two masses, one of a distance that repeats (the
  window's length) and is kept between rows. The fix first took it as a
  discount and a mass, neither of which repeats unless the clock's steps
  do: one more libm call a row, 1.095 and 1.101 times the time of the
  build before on x86-64 for grouped windowed means over 100 groups, in two
  code layouts (a copy of the build before, 0.98 and 1.00). It is now taken
  from the window's far edge, whose discount is kept between rows in the
  four-entry table that held the window's mass, so a row makes one
  `expm1` or one `exp2`, as before the fix. Measured on macOS arm64
  (release, `winbench`: a datetime clock with exponential steps of mean
  0.5 s, a window of 60 s, a half-life of 5 s, one mean, 1,000,000 rows
  over 100 groups; six alternations of this build, the build before and a
  copy of the build before, median of the best of five runs each, load 5):
  75.3 to 74.3 ns a row, 0.987 (the copy 1.022); instructions retired, from
  the difference of runs of one and three passes, 1,913 to 1,864 a row
  (−49). On one group, an irregular clock 1,895 to 1,837, a standard
  deviation 2,547 to 2,492, 30% null rows 1,950 to 1,894, a regular clock
  1,458 to 1,462, and a mean looking ahead (unchanged) 1,799 to 1,797. The
  first form against the build before the fix, on macOS arm64 (release, load 5, 1,000,000 rows, half-life 5 over a window
  of 60, best of 12 runs alternated with the build before, and the same
  alternation of one binary with its copy beside each): a mean on an
  irregular clock 86.5 to 88.4 ns a row, 1.022 (identical binary 0.993); on
  a regular clock 1.002 (0.998), no measurable change; with 30% null rows
  1.027 (0.996); a standard deviation 1.008 (1.004); a mean, a deviation, a
  sum and a variance of one kernel 1.033 (1.016); a mean looking ahead
  1.020 (1.001) on an irregular clock and 1.015 (1.014) on a regular one;
  an operator with no window 0.989 (0.979). Instructions retired, from the
  difference of runs of one and two million rows: 2,471 to 2,525 a row for
  the mean on an irregular clock (+54), 2,045 to 2,050 on a regular one,
  2,759 to 2,810 for the deviation, and 2,640 to 2,623 for the mean looking
  ahead, which takes one `exp2` fewer at its close. No state grows: the two
  new memo slots (16 bytes a queue each) are not written to a state. The
  form from the far edge is not yet timed on x86-64.
- **A `hawkes` window's step costs about 1% to 3% more a row** for keeping
  its gaps and counting each node's events (the two fixes above), 8 bytes
  a group in the saved state and 4 bytes a node in memory. Measured on
  macOS arm64 (release, load 3.5, best of 15 passes over 20,000 rows, the
  median of 12 runs, beside a second copy of the old binary): two nodes and
  two decays under `window_events=10` 1.031 of the old build's time (the
  copy 1.009), under `window_events=100` 1.006 (0.991), under a clock
  window 1.011 (0.993); without a window 1.006 and 1.019 (1.001 and
  1.012), within the copy's spread.
- **`ew_cov` and `ew_class` with `shrinkage`** (task 511) cost per row, on
  one thread of a Linux x86-64 VM (release, `ew_cov` with `mean`, `std`
  and `corr`, the best of 8 alternating rounds, load about 1.5): at 5
  features 70.4 ns a row without it, 1.20 times that with a fixed
  intensity, 1.32 with `"oas"` and 1.84 with `"ledoit_wolf"`; at 20
  features 278.3 ns, and 1.28, 1.36 and 1.94 times it. The fourth moments'
  step is a pass over the packed co-moments beside the update's own; every
  estimator then reads the shrunk matrix from a kept copy. Without
  `shrinkage` the outputs and state bytes are those before it, to the bit,
  and the time is level with 13f5ffe4's (5 features 68.8 against 68.0 ns,
  20 features 274.7 against 274.9, 24 alternating runs of each; the
  instructions 1.5% more, a check and an argument a row, which the bench's
  control `ew_cov_k5` beside `ew_cov` counts in CI).

- **`huber`'s and `quantile`'s scales from every row cost 0.3% to 2.7%
  a row and `8(3k + 2)` bytes a target under `standardize=True`** (review
  2026-11-23, REG-18), for a feature that varies anywhere in the stream
  never dropped from the fit. Each target keeps its features' moments over
  every row it learns, an `O(k)` update a row, and the `k` scales its band
  last moved at. Measured on macOS arm64 (release, load 5, best of 3 over
  200,000 rows, the moments' update beside `quantile`'s step): 6.7 ns a row
  at 4 features against the step's 251 ns, 12.9 at 20 against 1,394, and
  18.8 at 50 against 6,783. The state grows by 112, 496 and 1,216 bytes a
  target for the moments, and by `8k` for the scales. Unstandardized,
  neither is kept.

- **A model bank row reads each model's kind once an instance, not once a
  row** (PLAN 548 to 553). The checks a few kinds add to a row (the start a
  `garch`, `dcc`, `deco`, `kmeans`, `hmm`, `bocpd` or `kalman` waits on, a
  `dcc` margin's heavy tail, a `corrchange` flag's scale ratio, a `pca`
  component's separation) each dispatched on the model's kind every row,
  about 20 instructions for the first of them and 30 for the four after,
  paid by every other kind. They are decided when an instance starts, and a
  row of any other kind pays a branch apiece. Measured as retired
  instructions of one 1,000-row chunk through the bank on macOS arm64
  (minimum of 20 runs, one thread): `seqtest` 2,127,009 before 548, 2,156,376
  with it and 2,189,619 with the rest of wave 13, 2,159,977 now;
  `ewridge` with 5 features 4,998,290, 5,034,588, 5,066,990 and 5,045,486.
  The rest of the rise since 548, about 33 to 47 instructions a row, is not
  in a check of this kind: with the wait read as a constant the count is as
  now.

- **A sum of squared weights kept at its own power of two costs a test a
  row** (review 2026-11-23, REG-12), for Kish's count, `rls`'s error
  inflation and `sgd`'s level and warm-up at weights whose squares are
  below the doubles, where they were 0 for good. Every row of `ew_cov`,
  the Grams of `ewridge`, `rls`, and `sgd`'s and `pa`'s level and warm-up
  tests the sum's power and the weight's range before the plain update; a
  row outside it, or a sum whose power has moved, takes the general update
  out of line. Retired instructions of one 1,000-row block on macOS arm64
  (bench profile, exact to a few instructions), before the review, with
  its first form, and now: `ewridge` with 5 features 1,977,682, 2,009,682
  and 1,987,685 (+0.51%); `sgd` 2,469,977, 2,555,852 and 2,500,726
  (+1.24%, about 20 instructions a row of it the level's sum); `rls`
  6,034,477 and 6,049,477 now (+0.25%); `ew_cov` 7,413,477 and 7,426,477
  (+0.18%). Outputs are unchanged.

- **`ftrl` bounds each target's sum of squared gradients before its
  step** (review 2026-11-23, REG-9), so a row that would take a sum past
  the largest double is skipped instead of leaving a coefficient NaN for
  good. The bound reads the largest feature and the largest sum of the
  target, a pass over its `k` slots a row: 3.4% more instructions a row in
  CI's count on Linux (20 features, logistic loss).

- **`holt` forms its trend and line fit in range at the ends of the
  doubles** (review 2026-11-23, REG-4 and REG-5): a row tests whether each
  product it forms is a normal double before using it, and forms the term
  another way where it is not, so a trend no longer goes infinite and a
  slope no longer drops out at tiny weights. 5.6% more instructions a row
  in CI's count on Linux (one column, half-life 1,000).

- **`corrchange`'s monitor and window kinds cost 4.7% and 2.3% more
  instructions a row** (PLAN 553, CI's count on Linux): the monitor keeps
  the CUSUM of `x̃² − ỹ²` beside each pair's, to withhold a flag where the
  two columns' scale ratio moved, and both kinds carry the clock's spans
  and the state's bound that a span of the clock needs, which a span of
  rows pays a branch apiece for.

- **The bank's step check bounds the time the clock's caps remove, a test
  a row** (review 2026-11-23, CLOCK-1 and STRM-1), so two finite steps can
  no longer take the removed time past the largest double and make every
  later span `inf - inf`. Each row's step adds its part past `gap_cap`, or
  its size and the session's gap across a session, to a bound on what the
  caps can remove, and the row is refused where the bound is no longer
  finite; a row of weight 0 adds nothing and releases nothing. In the
  Linux bisect of CI's count at the merge: `seqtest` through the bank
  1.63% more instructions a row, `ewridge` with 5 features 0.67%, the same
  over 1,000 groups 0.46%, and a formula target holding 1,000 rows 0.35%.

- **A window core that can hold cross-group operators costs a formula
  target 0.71% more instructions a row** (PLAN 557, the Linux bisect of
  CI's count at the merge, a formula target holding 1,000 rows), though
  the target has none: each row the core's push asks whether there are
  cross-group operators to check, step and hold the row for, and the feed
  hands each row its neighbor lists. The bisect placed the cost in the
  window core's push and flush path, not on one line; on macOS arm64 it is
  inside the run-to-run spread of the case's count.

- **`deco`'s ratio level costs 3-4% a row unblocked and 18-22% over four
  blocks** (PLAN 551), for a level that reads the equicorrelation where the
  EW mean of `u` read two-thirds of it. Each value keeps the EW means of the
  row's numerator and denominator, a pair keeps its second block's too, and
  `"linear"` its `N` and `D`, where it kept the mean of `u`. Measured on
  macOS arm64 (best of 7, 20,000 rows of 20 features, load 4-8): unblocked
  112.2 -> 116.7 ns a row (`"ew"`), 112.7 -> 116.3 (`"linear"`); four blocks
  of five, ten values, 240.5 -> 283.0 and 244.2 -> 297.7. The state grows
  by 127 and 145 bytes unblocked, 397 and 631 over four blocks (807 -> 934,
  827 -> 972, 1,156 -> 1,553, 1,176 -> 1,807), bounded by the blocks. Not
  measured on x86-64.

- **`corrchange(kind="sequential")` costs one `atanh` a pair a row more**
  (PLAN 553): the Fisher-`z` detector takes `atanh` of each pair's
  monitored correlation, from the `libm` crate so its bits are the same on
  every platform. Measured on arm64 (release, best of 7, 60,000 rows, a
  critical value no row reaches so both builds monitor the same rows, load
  5-8): one pair 87 to 99 ns a row, six pairs 121 to 150 ns. With the
  detector's own critical value the cycles differ (the old one flagged
  stable cycles in their first rows and spent more rows in history), 85 to
  111 and 119 to 160 ns. `kind="monitor"` is level (one pair 34 against 34
  ns, six pairs over spans of 2,500 rows 94 against 97 ns): the CUSUM forms
  no prefix correlations, where the check on the scale ratio adds one
  series a pair. `kind="window"` is unchanged.

- **`ewm_moments` reads a window through two stacks, 12.7 to 214 times as
  fast as merging the window's blocks on each read, at the same accuracy**
  (PLAN 554). The window's rows are cut into blocks; the back stack folds
  the rows from a block boundary on, one merge a row, and the front holds
  each block's merge to that boundary, formed once, so a read is one merge
  whatever the window's length, where merging the blocks took `w / b`
  merges and up to `2b` row folds a read. Measured on one release test
  binary holding both forms (the minimum of three rounds of 20,000 steps
  after three windows of warm-up; a skew, a kurtosis and a correlation):
  1,000 rows 4.25 against 53.7 µs a row (12.7), 1,000 clock units 4.35
  against 85.8 (19.7), 10,000 rows 4.23 against 178 (42.1), 10,000 clock
  units 4.23 against 907 (214). Both are within a few times 1e-15 of a
  fresh fold of the window's rows. The cost is the stacks' working memory,
  `rows / b + b + 2` summaries where merging the blocks kept `rows / b + 2`
  (one column to order 4 at 10,000 rows: 14.5 KB against 7.3 KB, beside the
  ring's 240 KB), and one number more in the saved ring, 8 bytes, the
  stacks' boundary, from which the stacks are rebuilt on loading.

- **`ewm_moments` keeps each mean as a compensated pair: 8 bytes more a
  column** (PLAN 554). One column to order `P` takes `8 (P + 4)` bytes (64
  at order 4), where its plain mean took `8 (P + 3)`: the pair's low part
  keeps the deviation `z - m` at the spread's scale under a large level, so
  a moment at a level decays with its history rather than settling on a
  stalled mean's rounding, as `ew_cov`'s and `rp.ops.ewm_var`'s means do. Order
  2 then runs `ew_cov`'s update operation for operation, and a variance here
  is `ew_cov`'s to the bit.
- **`ar` reads its fits' systems in place** (PLAN 491). Its order
  selection and, under a window, the definiteness check it makes on every
  row read each fit's own accumulators and a window view kept between
  rows, where they copied the Gram and its cross-moments and factored into
  new buffers a row. Outputs are unchanged to the bit. Allocations a row in
  a release build, `lags=6, select="bic"`: 22 -> 1; `lags=3,
  window_size=200`: 44.083 -> 1.083. Measured on an x86-64 Linux VM, one
  target and one feature over 60,000 rows (the best of 5): 1,491-1,605 ->
  1,063-1,132 ns a row under `select`, and 2,289-2,390 -> 1,080-1,139 ns a
  row under the window.

- **A state loads faster in the envelope, and its size moves by a few
  bytes** (PLAN 542). A load reads the file's kind and version from its
  first bytes, where it walked the whole MessagePack map once to find them
  before decoding it again. Measured on macOS arm64 with one binary loading
  the same state in both layouts (the median of 61 alternated runs, load
  5-6): a bank of 1,000 groups of `ewridge` over 4 features, 2.75 MB, 10.77
  -> 8.69 ms (0.81); a window run's state of 1,000 groups and 1,000 rows
  held, 0.96 MB, 3.03 -> 2.05 ms (0.68); a `refresh_time` state of 1,000
  groups, which was read in one pass already, 0.301 -> 0.305 ms (1.01, the
  checksum's hash). Sizes: the bank file 4 bytes smaller, the window run's
  3 bytes larger, the `refresh_time` state 28 bytes larger (its checksum
  entry and the head). Saving is the same encoding but for the head, and
  was not timed against the build before. A checkpoint of those three
  states adds 140 bytes to their 3.84 MB; `save_checkpoint` with the stages'
  bytes in hand took 10.1 ms, against 24.9 ms for the three stages' own
  saves to three files, and includes a second sync, of the folder, which
  took 4.0 ms (`F_FULLFSYNC`), as a file's does. No budget moved: none
  times a load or a save.

- **A row of weight 0 counting in no clock costs the bank's cheapest case
  about 2% to 4% a row.** The schedule that leaves such a row out of every
  clock adds a test of each row's weight to the stream's planning pass, a
  place for a model kept aside to be put back in its scoring pass, and,
  for every group of a chunk, a weight argument to the step and clock checks
  and the first-refused-row rule across them. On a stream with no zero
  weight none of it runs, but the code around the loops moved. Counted on
  Linux by CI (`bank_seqtest`, 1,000 rows of `seqtest` through the bank):
  2,031,959 to 2,119,655 instructions (+4.32%); `bank_seqtest_groups`, 1,000
  groups of one row: 9,608,553 to 9,901,589 (+3.05%). On arm64, retired
  instructions of the block (median of 15, one process): 1.902 to 1.949
  million (+2.4%) and 8.795 to 8.986 million (+2.2%), bisected to the
  commits that built the schedule (+2.2% and +0.65% of it) and the one
  that made the first refused row the same under every chunking (+0.7% of
  the groups'). Taking the plan's zero-weight branch out of line and boxing
  the model kept aside, which a row with no weight now meets as a null
  check, returns about 1% of the first case on arm64; the rest is the
  rule's price, which the two budgets rise by. Outputs are unchanged.

- **`sgd` and `pa` with `standardize` pay a division a row for reading each
  row in the stream's own unit of weight.** The read that bounds a step
  after a gap and makes the fit invariant to the scale of the weights costs
  2.4% to 5.3% more instructions a row (Linux, 20 features: `sgd` 4.5%,
  `sgd` with the Huber loss 2.4%, `pa` 5.3%); on arm64 the time is within
  the run-to-run spread.

- **`hmm`'s stabilized prior costs time under `"full"` below 13 features
  and under `"diag"`, and little or none in the factor form.** On arm64,
  two states, against the ridge it replaces: `"full"` at 13 to 32
  features 0.95 to 0.98 of its time at a half-life of 500 rows and 1.10 to
  1.20 at 50; `"full"` at 4 and 8 features 1.08 to 1.20; `"diag"` 1.19 to
  1.29. The instruction case (`hmm`, 4 features, `"full"`) retires 1.15
  times the instructions on arm64, and its budget rises with it. The
  state grows by `2d + 1` numbers a model in the factor form, `d + 1`
  elsewhere.
- **`lasso`'s coordinate descent sweeps without a chain of dependent
  subtractions from 40 features.** Each coordinate's update subtracted the
  terms of the coefficients after it one at a time, each waiting for the
  one before, and that chain was most of a row at wide widths (73% at 500
  features). Now every partial sum takes the sweep's starting coefficients
  off before the sweep begins, and each new coefficient's column comes off
  the coordinates after it as soon as it is set: the same descent, each
  update's terms in another order, all of it vector arithmetic. A zero
  coefficient's column is left out where the correlation matrix is finite,
  which is read only when a sweep first meets a zero coefficient, in one
  pass that runs as vectors; the sweep it replaces from 64 features, which
  left the zeros out too, read the matrix every solve. Against the build
  before this release (the matrix reuse below included), a row takes, with
  one penalty and with three (ranges over both function layouts), on arm64 (Apple M4 Pro): 0.83 to 0.84 and
  0.78 at 40 features, 0.78 to 0.80 and 0.71 at 48, 0.67 to 0.68 and 0.66
  at 64, 0.76 to 0.77 and 0.63 to 0.64 at 96, 0.78 to 0.81 and 0.61 to
  0.62 at 128, 0.68 to 0.70 and 0.48 at 200, 0.61 to 0.63 and 0.41 at 500.
  On x86-64 (AMD EPYC 9V74, a GitHub runner, measured on this change
  against the build before it): 0.97 to 0.98 and 0.95 to 0.96 at 40, 0.95
  to 0.96 and 0.90 at 48, 0.83 to 0.84 and 0.86 to 0.87 at 64, 0.83 to 0.86
  and 0.80 to 0.81 at 96, 0.83 to 0.85 and 0.76 to 0.77 at 128, 0.73 to
  0.75 and 0.61 to 0.62 at 200, 0.67 and 0.54 to 0.55 at 500. At 32
  features it was 1.00 to 1.01 with one penalty and 1.03 with three on
  x86, in both layouts, though faster on arm64 (0.83 to 0.89), so it
  starts at 40 on every platform. Below 40 features nothing changes, to
  the bit, and a row costs what it did. From 40 the order of each sum
  moves predictions by at most about 61,000 ulps (8e-12 relative; 1,500 to
  8,300 ulps at the 99.9th percentile) and coefficients by 1e-12 relative
  at the 99.9th percentile, more where a fit in its warm-up stops at
  `max_iter` before it settles (to 1e-6 relative at 500 features); every
  descent tested stopped on the same sweep as before, and against
  scikit-learn's coordinate descent on the same problem the fits are as
  close to the optimum as they were. The penalty selected did not change
  in any case measured, but a choice between two penalties that predict
  alike to the last bits can, and so can whether a descent settles within
  `max_iter`. Every field read from a fit or its residuals moves; the
  features' health, the weights and the clocks do not. Moves:
  `lasso.pred_*`, `lasso.resid_*`, `lasso.abs_resid_*`, `lasso.coef`,
  `lasso.sigma_*`, `lasso.zscore_*`, `lasso.studentized_*`, `lasso.lo_*`,
  `lasso.hi_*`, `lasso.coverage_*`, `lasso.hit_rate_*`, `lasso.ic_*`,
  `lasso.r2_*`, `lasso.autocorr_*`, `lasso.drift*`, `lasso.calibration_*`,
  `lasso.cusum*`, `lasso.break_wald_*`, `lasso.ljung_box_*`,
  `lasso.breusch_pagan_*`, `lasso.ramsey_reset_*`, `lasso.skew_*`,
  `lasso.kurtosis_*`, `lasso.jarque_bera_*`, `lasso.selected_*`,
  `lasso.penalty_selected_*`, `lasso.withheld_reason`,
  `lasso.solve_failures`.

- **`hmm` with a full covariance and 13 features or more keeps each state's
  Cholesky factor as the state**, `M = s·L·Lᵀ` with the scalar `s` held
  between 1/4 and 1, and a learned row moves it by plane rotations in time
  `d²`, where the state kept co-moments and factorized them after every
  learned row in time `d³`. A row of 2 states takes, against the build with
  the column loop below (both function layouts, each beside an
  identical-binary control within ±6.5%): on arm64 (Apple M4 Pro) 0.93 of
  the time at 13 features, 0.75 to 0.76 at 20 and 0.48 at 32, and against
  the build before that loop 0.84 to 0.85, 0.73 to 0.74 and 0.52 to 0.54; on
  x86-64 (AMD EPYC, the same arithmetic timed before landing) 0.91 at 13,
  0.79 at 20 and 0.535 at 32. Below 13 features the rotations
  are the slower (1.05 to 1.07 at 4 and 8 features on both platforms), so a
  narrower state, and every `tied` and `diag` one, keeps its co-moments and
  every output bit. The saved state is smaller: 2,621 bytes for 2 states of
  13 features against 4,180, 5,023 against 8,598 at 20, 11,179 against
  20,262 at 32. The two forms hold the same matrix in exact arithmetic and
  round differently: against 2.0.0 over 20,000 rows at 13, 20 and 32
  features (grouped, chunked, saved and loaded, with nulls, with no decay),
  a filtered or predicted state probability moved by at most 5.7e-12
  (99.9th percentile 2.8e-13), `loglik` by at most 9.0e-11 relative (99.9th
  percentile of its absolute movement 5.0e-11), a state mean in `coef` by
  at most 1.4e-11; no `state` and no argmax of the probabilities changed.
  Against the same recursion carried in 512 bits, the factor form's
  densities, probabilities and scores are as close as the co-moments' (its
  matrix within 680 units of rounding, theirs within 95, on 13 to 32
  features). A state saved by an earlier build at that width loads as the
  factor of its co-moments and goes on in the factor form within rounding
  of the earlier build; the schema is 69. Moves:
  `hmm.filtered_state*`, `hmm.predicted_state*`, `hmm.loglik`, `hmm.state`,
  `hmm.coef`.
- `lasso` writes each solve's correlation matrix over the one its thread's
  last solve left, where every solve made and zeroed a new one (2 MB at 500
  features): 0.97 of the time a row at 500 features on arm64 (Apple M4 Pro,
  both function layouts), level at 20 and 200. A thread keeps one matrix of
  up to 4 MiB (724 features); a wider one is made and dropped as before.
  Every output is unchanged to the bit.
- A Cholesky factorization of 13 to 64 features is computed by a loop of
  our own, a column at a time, where it went through faer's call: the
  same products in the same order, so every factor is faer's to the bit,
  without faer's dispatch and scratch. A column's rows are taken in vector
  lanes, up to 32 rows held in registers across every earlier column, on
  x86-64 with AVX2 and on arm64 from 16 features; on arm64 below 16, eight
  rows at a time. On arm64 (Apple M4 Pro, both function layouts, each
  against the build before these changes) a row takes 0.91 to 0.93 of the
  time at 13 and 16 features in `hmm` (two states, full covariance), 0.82
  to 0.83 at 20 and 32; `ew_class` full 0.94 to 0.95 at 13 and 0.88 at 20;
  `bocpd` with a full covariance 0.96 at 16 (`ew_cov`'s `mahal` below,
  with its working space). Every other model that factorizes a matrix of
  that size (`ewridge`, `deco` and the rest) takes the same loop,
  unmeasured here. Up to 12 features nothing changes, and an x86-64 CPU
  with AVX2 keeps faer's call from 9 to 12. Every output is unchanged to
  the bit.
- `ew_cov`'s `mahal` factorizes and solves in a working space its thread
  keeps, written over from row to row, where each row made a new matrix
  for the factor, another for the solve and two lists. On arm64 (Apple M4
  Pro, both function layouts) a row takes 0.35 to 0.42 of the time at 2 and
  4 features, 0.60 to 0.66 at 6 and 8, 0.90 at 20 and 0.92 at 32, and the
  same time at 10 to 16, where the factorization is most of a row; with
  the factorization's loop above as well, 0.65 to 0.66 at 13 and 32
  features and 0.70 at 16. The space is one factor a thread, of the order
  it last read, not one a model, so a bank of many groups holds no more
  memory. Every output is unchanged to the bit.

