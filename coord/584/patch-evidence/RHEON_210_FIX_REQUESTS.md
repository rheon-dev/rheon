# `rheon 2.1.0` Pre-Release Fixes & Field-Testing Fix Requests

Branch: `fix/rheon-210-prerelease-blockers` (based on `origin/main` `bfa5373ab`; field-audit baseline `fa1cf8756`)

This document tracks:
1. **Patched on this branch** — self-contained `2.1.0` pre-release blocker fixes with regression tests.
2. **Open upstream fix requests** — remaining `rheon 2.1.0` defects, edge cases, and ergonomics gaps observed during multi-day production replay testing on NYC MTA Subway (`v5.0`–`v5.2`, `173` hours / `31,130` polls / `16` banks) and NYC MTA Bus (`v2.0`–`v2.2`, `48k` rows/poll / `5` banks) that require upstream design sign-off before changing defaults, public APIs, or state schemas.
3. **Already resolved upstream (`3d174eac1..fa1cf8756`)** — earlier `2.1.0` field issues confirmed fixed on `fa1cf8756`.

---

## 1. Fixes Patched on This Branch

### 1.1 `prior_from` State-Cap Pre-Pass Coverage & `Bank::is_broken()`
- **Problem:**
  1. `crates/rheon-polars/src/bank/cap_prepass.rs` skipped every `prior_from` spec (`derived.prior_parent.is_none() && derived.compare.is_none()`). When a `prior_from` child crossed a state cap (e.g., `embargo` held rows or clocked `emit_conformal_p` / `emit_calibration` rings), the refusal fired mid-chunk (`CapFound::AsRowsGoIn`) after earlier layers had already mutated state, permanently latching `Bank.broken = Some(...)` and bricking `predict()` and `save_bytes()`.
  2. `crates/rheon-polars/src/bank.rs` checked `stream.state_over_cap()` in the `AsRowsGoIn` path but did not check `stream.held_rows_over(spec)`, leaving held-row caps unenforced whenever `cap_prepass` was skipped or disabled.
  3. Neither `rheon_polars::Bank` nor `rheon_bank::Bank` exposed `is_broken(&self) -> bool`, so Rust daemons could not distinguish an atomic pre-pass refusal (bank still healthy) from a latched mid-chunk failure (must reload last saved checkpoint).
- **Fix:**
  - Extended `cap_prepass::runs()` to include `prior_from` specs (`derived.compare.is_none()`). Only when a `prior_from` child is actually at risk (`could_pass_state_cap || held_rows_could_pass`) — zero overhead otherwise — `cap_prepass::refusal()` replays transitive ancestor specs on cloned `Stream` copies in topological layer order to synthesize exact chunk `PriorRows`, then replays the at-risk child copy before mutating live bank state.
  - Passed existing dynamic `coef_prior` column views (`sc.prior`) during `cap_prepass` replay as well.
  - Added the missing `stream.held_rows_over(spec)` guard on the `AsRowsGoIn` path in `crates/rheon-polars/src/bank.rs`.
  - Exposed `pub fn is_broken(&self) -> bool` on both `rheon_polars::Bank` and `rheon_bank::Bank`.
- **Tests:** `prior_from_child_past_cap_is_refused_before_learning_and_not_broken` and `is_broken_latches_on_mid_chunk_refusal_including_held_rows_fallback` in `crates/rheon-polars/tests/state_cap_contract.rs`; `prior_from_cap_refusal_keeps_rheon_bank_unbroken` in `crates/rheon-bank/tests/parity.rs`.

### 1.2 `embargo` + `max_held_rows`, Shared-Cap Decoupling & Held-Row Refusal Hints
- **Problem:**
  1. `crates/rheon-polars/src/bank/refusals.rs` advised `"Shorten the embargo, or give max_held_rows"` on every `HeldRows` refusal, even though `crates/rheon-polars/src/spec/label_clock.rs` rejected `max_held_rows` whenever `label_clock` was absent (including `embargo` and formula-target specs). It also formatted `spec.label_clock` with `{l:?}` (printing `One("avail")` instead of `"avail"`).
  2. Under shared per-group `max_state_bytes` (`STATE_BYTES_CEILING = 64 MiB`), any spec with a model cap and `embargo` split `max_state_bytes` in half (`<= 32 MiB` per share). High-throughput streams (such as NYC Bus `ghost_ht_hell` at `embargo = "40m"`, `~55 MiB` transient queue) could not run with *any* legal `max_state_bytes`, forcing callers to omit `max_state_bytes` completely (leaving both the model and the held queue uncapped by `max_state_bytes`).
- **Fix:**
  - Allowed `max_held_rows` and `held_overflow` (`"refuse"` or `"drop_oldest"`) on `embargo` specs (without formula targets), backed by atomic pre-pass checking in `Stream::check_labels` (respecting `session_close`) and FIFO oldest-row eviction in `Stream::apply_label_delay` (keeping `score_pred` in lockstep via `places` and counting evictions in `labels_dropped`, with zero Schema-72 layout changes).
  - Added `Spec::holds_rows_under_state_cap()` (`holds_rows() && max_held_rows.is_none()`). When `max_held_rows` is explicitly set, that row bound governs the held-row queue directly (while `Bank::total_bytes()` and `max_total_bytes` still account for its exact bytes), so the model and diagnostics keep their full `max_state_bytes` budget without halving or hitting the `32 MiB` split ceiling.
  - Fixed `bank/refusals.rs` and `bank/total.rs` to format `label_clock` via `l.column()` and emit strictly legal per-mode remedies (never suggesting `max_held_rows` on formula-target specs).
- **Tests:** `embargo_accepts_max_held_rows_refuse_and_drop_oldest_with_chunk_invariance` and `explicit_max_held_rows_decouples_held_queue_from_model_max_state_bytes` in `crates/rheon-polars/tests/state_cap_contract.rs`.
- **Design Trade-Off for Maintainer Review:** Decoupling held rows from `part_cap()` when `max_held_rows` is set preserves 100% of existing `STATE_BYTES_CEILING = 64 MiB` and `part_cap()` contracts when `max_held_rows` is omitted, while giving high-throughput `embargo` / `label_clock` users a bounded, non-contradictory configuration without introducing new spec JSON keys or breaking Schema-72. Formula-target specs (which cannot drop unresolved rows) still share `max_state_bytes`; see Request 2.10 if a dedicated `max_held_bytes` or higher ceiling is desired later.

### 1.3 Actionable Total `max_state_bytes` Floors Under Shared Caps
- **Problem:**
  - When `Spec::model_state_cap()` divided `max_state_bytes` across shares (`embargo`, `label_clock`, `emit_conformal_p`, multi-half-life grids, or fixed `settings_parts`), `Spec::validate()` and `rheon-core` validators (`hoeffding_tree_regressor`, `hoeffding_tree_classifier`, `isotonic`, `gmm`, `emit_conformal_p`, and `CapFound::AtLoad`) reported the divided `part_cap` as `"max_state_bytes"` and prescribed the single-share floor `need` (e.g., `"Raise max_state_bytes to at least 19395"` when `38790` was actually required under 2 shares). Following the error's exact number still failed validation.
- **Fix:**
  - Added `Spec::total_cap_for_part(part_need)` (`part_need * shares + settings`) and `Spec::rewrite_part_cap_refusal(msg)` in `crates/rheon-polars/src/spec/diagnostics.rs`.
  - Applied `rewrite_part_cap_refusal` centrally across `Spec::validate` (`validate_model`), `stream/build.rs` (`build_models_for`), and `spec/conformal.rs` (`emit_conformal_p`), and scaled `CapFound::AtLoad` in `bank/refusals.rs`.
  - Added explicit numeric floor hints to `isotonic` (`crates/rheon-core/src/isotonic.rs`) and `gmm`'s fixed-bytes check (`crates/rheon-core/src/cluster/gmm.rs`).
  - When `total_cap_for_part(need) > STATE_BYTES_CEILING`, the refusal explains that the combined layout exceeds the `64 MiB` limit instead of recommending an illegal value.
- **Tests:** `shared_cap_floor_errors_prescribe_true_total_max_state_bytes` in `crates/rheon-polars/tests/state_cap_contract.rs` (verifying parse-and-retry acceptance at `need` and rejection at `need - 1` across `hoeffding_tree_regressor`, `hoeffding_tree_classifier`, `isotonic`, `gmm`, `emit_conformal_p`, ceiling overflow, and `AtLoad`).

### 1.4 Workspace `rheon-bank` Dependency Version Pin
- **Problem:** Root `Cargo.toml:24` still declared `rheon-bank = { path = "crates/rheon-bank", version = "2.0.0" }` while `[workspace.package].version`, `rheon-core`, and `rheon-polars` were bumped to `"2.1.0"`.
- **Fix:** Updated `Cargo.toml:24` to `version = "2.1.0"`.

---

## 2. Open Upstream Fix Requests (Requiring Design Sign-Off)

Every item below was verified still present on `fa1cf8756` and intentionally left out of the patches above because each involves a numerical contract, public API surface, or default-behavior decision.

### Request 2.1 (`P1`) — `standardize = true` Zero-Variance Rounding Jitter & Sparse-Pulse Z-Score Explosion
- **Location:** `crates/rheon-core/src/ewcov.rs:96` (`variance_is_usable`), `crates/rheon-core/src/sgd.rs:2365, 2548, 2787, 2828, 2960`
- **Observed Failure:**
  - `variance_is_usable(var, _raw_second_moment)` ignores `_raw_second_moment` and accepts any `var > 0.0 && var.is_finite()`.
  - When a feature holds a constant non-zero fallback value (e.g., `0.30`) with floating-point rounding jitter `var ~ 1e-32`, dividing by `sqrt(var)` produces `z ~ 1e15`.
  - Even for exact zero-centered sparse binary indicators (e.g., `0.0` for `W = 20,000` rows, then a single `1.0` pulse), Welford variance is `~1 / W` so the first pulse standardizes to `z ≈ sqrt(W) ≈ 141`.
  - **Field Impact:** On NYC Bus (`ftrl` and `sgd` with `standardize = true` over sparse route/flag indicators), enabling `standardize = true` degraded `ftrl` MAE from `175.3s` to `193.9s` (`+18.6s`, worse than `standardize = false`), and regressed Bus `L1` calibration by `+2.9s..+5.0s`.
- **Minimal Repro:** Fit `ftrl` or `sgd` with `standardize = true` on `20,000` rows where `x0 = 0.0` (or `0.30 + 1e-16 * (i % 2)`), then feed `x0 = 1.0` on row `20,001`.
- **Proposed Upstream Fix:**
  1. Guard against cancellation/rounding dust relative to `raw_second_moment` (e.g., `var > 64.0 * f64::EPSILON * f64::EPSILON * raw_second_moment` or a configurable minimum spread floor) when `mean != 0`.
  2. Offer an optional `standardize_clip: Option<f64>` (or warmup-weight threshold before applying per-feature scaling in `sgd` / `ftrl`) so sparse binary/indicator pulses cannot produce `|z| > 100` gradient spikes.

### Request 2.2 (`P1`) — `conformal_rate` Default `0.05` Destabilizes Intervals Under `embargo` / `label_clock`
- **Location:** `crates/rheon-polars/src/spec.rs:2743-2745, 3591-3601`, `crates/rheon-polars/src/spec/conformal.rs:320-335`
- **Observed Failure:**
  - When `conformal` is set without `conformal_rate`, `conformal_rate_or_default()` returns fixed `0.05` even when `embargo` or `label_clock` holds hundreds or thousands of concurrent pending rows.
  - Because feedback is delayed by the full embargo window, a fixed `0.05` multiplier step over-corrects across an entire burst of pending rows before the first adjusted prediction matures, causing severe width oscillation.
  - **Field Impact:** On NYC Subway `70m` embargo (`conformal = 0.9`), default `conformal_rate = 0.05` inflated median interval width to `13.61 min` (pinball `1.5192 min`) vs `2.46 min` (pinball `0.5932 min`) with `conformal_rate = "auto"`.
- **Proposed Upstream Fix:**
  - Either default `conformal_rate` to `"auto"` whenever `embargo` or `label_clock` is set (for a minor/major default update), OR emit a one-time readiness notice / `Bank.check()` warning whenever fixed `conformal_rate` is used alongside `embargo` or `label_clock` with high concurrent pending-row counts.

### Request 2.3 (`P1`) — `quantile` Warmup Refit Pass Cap (`REFIT_PASSES = 200`) Conflation With `solve_failures` & High-`p` Oscillation
- **Location:** `crates/rheon-core/src/robust/quantile_refit.rs:167-257`, `crates/rheon-core/src/huber_refit.rs:81-85`, `crates/rheon-core/src/robust/quantile_refit_tests.rs:684-719`
- **Observed Failure:**
  - On high-dimensional non-smooth pinball data (NYC Subway `v5.2`, `p = 58`, `tau = 0.2857`, `quantile_eps = 0.50`, default `quantile_refit_rows`), the one-time warmup refit reached `REFIT_PASSES = 200` once during sparse overnight warmup despite producing finite, well-conditioned weights and `0` online solve failures across `470k+` subsequent rows.
  - Two structural causes in `quantile_refit.rs`:
    1. `refit_done()` (`line 225`) measures `pass_move` on the *undamped* full Newton step `next` before `damped()` (`line 228`), so a damped step `c` that has already converged inside `REFIT_TOL = 1e-10` still fails to terminate.
    2. `band_at()` (`line 172`) recomputes `h` from residual MAD on every pass, so on high-`p` non-smooth data the active set inside `|r_i| < h` can 2-cycle between two close finite fits without reaching `1e-10`.
  - Under the current inner-iteration contract (`quantile_refit.rs:255-257` and `tests/test_convergence_iterations.py`), hitting `REFIT_PASSES` increments `self.solve_failures += 1`, conflating a benign warmup polish cap hit with genuine linear-algebra failures (singular/non-PD Cholesky, jitter, kept previous fit) and tripping strict `solve_failures == 0` production health gates unless callers set `quantile_refit_rows = 0`.
- **Note:** Left unpatched on this branch to preserve the existing inner-iteration honesty test (`a_refit_that_runs_to_its_cap_is_counted_once` in `quantile_refit_tests.rs:684-719`) and bit-exact frozen `quantile` state fixtures.
- **Proposed Upstream Fix:**
  - **Telemetry separation (preferred):** Surface `refit_cap_hits` (already tracked per target via `RefitStatus::ran_to_cap()`) as its own summary column / `check()` finding separate from linear-solve `solve_failures`, consistently across `quantile`, `huber`, `sgd(loss="huber")`, and `expectile`.
  - **Convergence improvement:** Evaluate `refit_done()` against the accepted damped step `fit` (as well as `next`), and detect/freeze `h` when the active set cycles under damping (gated for backward state continuation just like `warm_by_variance`).

### Request 2.4 (`P1`) — `isotonic` Unbounded Distinct-`x` Growth Without `window_rows` / `window_size`
- **Location:** `crates/rheon-core/src/isotonic.rs:24-52, 82, 244-255`
- **Observed Failure:**
  - Without `window_rows` or `window_size`, `isotonic` stores every distinct `f64` input value `x` (`~40 B` each). On continuous predicted probabilities or scores, almost every row is distinct, exhausting the `256 KiB` default `max_state_bytes` after `~6,553` rows and refusing or halting learning.
  - **Field Impact:** NYC Bus `ghost_iso_500` had to manually quantize scores to `500` fixed buckets in caller code before feeding `isotonic` to keep steady-state checkpoints at `16 KiB`.
- **Proposed Upstream Fix:** Add an optional native binning parameter (e.g., `max_knots: Option<usize>` or `x_bins` / `x_step`) that merges adjacent `x` knots / bins online inside `rheon-core` while preserving PAV monotonicity and bounded memory.

### Request 2.5 (`P1`) — `hoeffding_tree_regressor` / `hoeffding_tree_classifier` Weighted `grace_period` / `min_child_weight` vs Kish `n_eff` & Non-Stationary Decay
- **Location:** `crates/rheon-core/src/hoeffding_tree_regressor.rs:77-85, 478, 503`, `crates/rheon-core/src/hoeffding_tree_classifier.rs:50, 155, 1154`
- **Observed Failure:**
  1. Both Hoeffding trees compare raw weight sums (`sum(w)`) against `grace_period` and `min_child_weight`. Under Horvitz-Thompson inverse-probability stride weights (e.g., `w = 30..40` for subsampled transit streams), `grace_period = 100..200` triggers noisy split evaluations every `3–5` physical rows, fragmenting trees prematurely.
  2. Neither tree supports exponential forgetting (`half_life` / `lam`) or sliding-window statistics, causing day-of-week / seasonal concept drift to accumulate stale split counts indefinitely (observed on NYC Bus multi-day replay where linear models adapted to weekday/weekend shifts while Hoeffding trees stayed anchored to early days).
- **Proposed Upstream Fix:**
  1. Track `sum(w^2)` per leaf (or expose a `weight_mode = "frequency" | "kish"` option) so the Hoeffding bound, `grace_period`, and `min_child_weight` can operate on Kish effective sample size `n_eff = (sum w)^2 / sum(w^2)` under importance/stride weights.
  2. Consider optional leaf/observer decay or ADWIN-style alternate-subtree pruning for non-stationary streams.

### Request 2.6 (`P1`) — `expectile` and `glm` Missing `standardize` and `solve_every`
- **Location:** `crates/rheon-core/src/expectile.rs:272`, `crates/rheon-core/src/glm.rs:651`
- **Observed Failure:**
  - Unlike `ewridge`, `huber`, `quantile`, and `lasso`, neither `expectile` nor `glm` supports `solve_every` / `max_rows_between_solves` or `standardize`.
  - Every learned row executes a full `O(p^3)` dense Cholesky/IRLS solve.
  - **Field Impact:** On NYC Subway (`p = 48`), `expectile` took `32.3 ms/tick` vs `4.2 ms/tick` for `ewridge(solve_every = "15m")` (`~7.7x` slower), making `expectile` and `glm` impractical for wide real-time specs on small `2 GiB` VMs without manual feature scaling and subsampling.
- **Proposed Upstream Fix:** Add `solve_every` / `max_rows_between_solves` cadence and `standardize` support to `ExpectileCfg` and `GlmCfg`, matching `ewridge` and `robust`.

### Request 2.7 (`P2`) — `hoeffding_tree_classifier` `leaf_prediction = "adaptive"` Collapse on Sparse Imbalanced Binary Features
- **Location:** `crates/rheon-core/src/hoeffding_tree_classifier.rs:27-35, 547, 1117`
- **Observed Failure:**
  - The default `"adaptive"` leaf predictor evaluates a Gaussian Naive Bayes observer against majority-class accuracy. On imbalanced binary targets (`~2%–8%` positives) with sparse 0/1 indicator features, Gaussian variance estimates collapse or miscalibrate probabilities, causing `"adaptive"` to fall back to majority-class prediction (observed PR-AUC `0.0746 < 0.0797` base rate on Subway; `0.0236..0.0484` on Bus).
- **Proposed Upstream Fix:** Add Bernoulli/categorical handling (or smoothed Laplace/hybrid likelihood) for binary/low-cardinality indicators, and evaluate `"adaptive"` switching using log-loss / Brier score rather than raw 0-1 accuracy (which heavily favors majority class under class imbalance).

### Request 2.8 (`P2`) — Explicit `Bank::drain_to(clock)` / Checkpoint Flush API for `embargo` & `label_clock`
- **Location:** `crates/rheon-polars/src/stream/label_delay.rs:457-472`, `crates/rheon-bank/src/bank.rs`
- **Observed Failure:**
  - Because zero-weight rows (`w == 0.0`) intentionally neither advance clocks nor release held rows, a pipeline preparing a read-only inference checkpoint after offline training cannot drain already-matured embargo rows without synthesizing artificial sentinel rows (`w = 1.0, y = NaN, label_clock = NULL`) at `t_last + embargo`.
  - **Field Impact:** NYC Bus offline checkpoint staging had to inject fake sentinel rows to shrink saved checkpoints from `~682 MiB` (pending embargo buffers) down to `1.66 MiB` (`416 KiB`–`698 KiB` per bank) for `subwait-prod` serving.
- **Proposed Upstream Fix:** Provide an explicit `Bank::drain_to(clock)` (or `Bank::flush_pending_to(clock)` / `Bank::drop_pending()`) method that releases all held rows matured at `<= clock` (or clears pending buffers when exporting an inference-only checkpoint) without requiring synthetic input rows.

### Request 2.9 (`P2`) — `dist_fit` MLE Withholding on Discrete Lattice Durations & Survival Families
- **Location:** `crates/rheon-core/src/dist_fit.rs:135-198`
- **Observed Failure:**
  - All 4 heavy-tailed MLE families (`t`, `skewt`, `johnsonsu`, `nig`) returned `None` (`withheld_reason`) on positive durations measured on a discrete lattice (e.g., 5-minute transit buckets) where tied observations collapse local scale/shape optimization.
  - Additionally, positive right-skewed wait/duration modeling would benefit from native `weibull`, `lognormal`, or `gamma` parametric families in `dist_fit`.
- **Proposed Upstream Fix:** Document/handle discrete-tie convergence cleanly in `dist_fit` MLE guards (or add jitter-free profile-likelihood fallback), and consider adding positive-support families (`lognormal`, `weibull`, `gamma`).

### Request 2.10 (`P2`) — Pure-Rust `rheon-bank` Streaming Transforms & Formula-Target Cap Ergonomics
- **Location:** `crates/rheon-bank/src/lib.rs`, `crates/rheon-core/src/clock_span.rs:46-50`
- **Observed Gaps:**
  1. Streaming transforms (`with_windows`, `calendar_fourier`, `ewm_profile`, `cross_mean`) are available in Python / `rheon-polars` but not yet exposed in the Polars-free `rheon-bank` crate, forcing pure-Rust services to reimplement EWM profiles and Fourier clocks manually.
  2. While Commit 2 on this branch resolves the `64 MiB` / `part_cap()` split paradox for `embargo` and `label_clock` specs via `max_held_rows`, specs with forward **formula targets** (which cannot drop unresolved rows) or many-share half-life grids still share a single `STATE_BYTES_CEILING = 64 MiB` cap. Upstream may wish to consider a dedicated `max_held_bytes` key or a higher ceiling for multi-share groups in a future release.

---

## 3. Earlier `2.1.0` Field Issues Verified Already Fixed in `3d174eac1..fa1cf8756`

Confirmed resolved on `fa1cf8756` during this audit (no duplicate patch needed):
- **Quantile warm-up & level-shift convergence (`759ba0b33`, `c53a34481`):** Variance-based warm-up exit and rounding-band stopping fixed `quantile` convergence on finite half-lives, enabling Subway `v5.2` `p = 58` `quantile(0.2857)` to converge cleanly and beat offline gradient-boosted trees.
- **GLM Gamma/inverse/power link stability & null-target penalty scales (`4a2ad71d1`, `fbc5dd27a`, `69d6e051a`):** Pooled-mean deviance step guard, deletion guard, and per-target taught-row penalty scaling landed.
- **Byte-check overflow saturation (`f8fe69bb0`):** Saturated multiplication across `isotonic`, `realized`, `power_variation`, `garch`, `dcc`, `expectile`, `holt`, `ewm_moments`, and `stl`.
- **Arrival-dated decay under `label_clock` (`374519c0d`):** Late labels discount by arrival-clock age relative to newest learned row; scored rows read distance from newest learned row without going negative.
- **Unified span clock & per-target weights (`9e5f5d1b8`, `9134b2ea8`):** Single span clock across all windowed models; per-target weight tracking enforced across all 15 previously omitted models.
- **Session-closing `cap_prepass` replay (`95b4bcd65`):** Replays session-closing specs span-by-span on fresh stream copies.
- **Bank-wide `max_total_bytes` (`abb57dff7`, `756939e7d`):** Enforced across `Bank`, `merge`, `with_windows`, and `refresh_time`.
