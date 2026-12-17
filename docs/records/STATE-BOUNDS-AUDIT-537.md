<!-- kind: record -->
# Bounded-State Audit Across All Models, Diagnostics, and Wave 3 Trees/Ensembles (PLAN 537)

**Date:** 2026-12-09
**Branch / Base:** `delegate/2026-12-06` (`v2.1.0` base `143eb1f23`, `SCHEMA_VERSION = 72`)
**Scope:** Standing bounded-state review of every model in `v2.1.0` (`47` `ModelKind` variants), every Wave 3 tree/ensemble core model (`621`, `615`, `616`, `617`, `619`, `620`, `618`), all bank-level diagnostics and held-row queues, all stateful window/stream operators, and `docs/EXTENDING.md`.

---

## 1. Executive Verdict

**Zero models in `v2.1.0` (`47/47`) and zero Wave 3 core models (`12/12`) can grow without bound inside a group.** Every data-sized component — clock-span windows, event queues, warm-up/start/refit buffers, tree/forest/rule nodes, dictionary atoms, sketches, ADWIN buckets, held embargo/label rows, STL/MSTL embargo rings, conformal rings, clock-HAC rings, feature-KS rings, and HLL registers — is bounded by spec-time validation (`max_state_bytes`, default `256 KiB`, ceiling `64 MiB`), runtime `clock_span::HeldCap` (warn once at half, refuse row atomically at cap), fixed-capacity ring/eviction, or graceful observer deactivation/pruning, alongside `window_budget`, `refit_budget`, `bin_budget`, and bank-wide `max_total_bytes` (default `1 GiB` notice, settable with `inf` opt-out).

The direct code audit surfaced **five concrete findings**: **three closed in this commit** (Wave 3 code/tests + `docs/EXTENDING.md`), and **two `v2.1.0` / `v73` architectural defects** documented below for the coordinator (untouched on `v2.1.0` `rheon-polars` per the deleted delegation record of 2026-12-06 (git history, aa9b13d45) §4):

| # | Area | Finding | Severity | Action in Task 537 |
|---|---|---|---|---|
| **F1** | Wave 3 `ensemble.rs:222` | `OnlineModelMember<M>::member_state_bytes` returned `held_state() + window_bytes()` (`0` for fixed-state learners like `EwRidge`, `Sgd`, `Ftrl`, `Pa`, `EwClass`) instead of `online_model_bytes(&self.0)` (unlike `impl_online_model_member!` at line 284). | Medium (under-counted wrapped members) | **Fixed now** (`ensemble.rs:222`) + unit-tested in `ensemble/bagging.rs`. |
| **F2** | Wave 3 unit tests | Five Wave 3 modules (`sgt/classifier.rs`, `sgt/regressor.rs`, `amrules.rs`, `ensemble/bagging.rs`, `ensemble/boosting.rs`) relied on integration oracle tests rather than in-module `#[cfg(test)]` tight-cap growth+shrink tests (visible to `cargo mutants`). | Medium (mutation coverage) | **Fixed now** — added tight-cap growth + refusal + `set_state_cap` shrink unit tests in all 5 modules (matching `arf`, `hat`, `amf`, `hoeffding_tree_regressor`). |
| **F3** | `docs/EXTENDING.md` | Had the `HeldCap` table row in Step 1, but no dedicated bounded-state review checklist covering fixed-sized vs data-sized vs self-capping models, `takes_model_max_state_bytes` / `model_state_cap()`, `max_total_bytes`, or `state_cap_contract.rs`. | Low (process gate) | **Fixed now** — added `#### Bounded state` subsection to Step 1 of `docs/EXTENDING.md`. |
| **F4** | `v2.1.0` `dist_fit` cap plumbing | `DistFitCfg` has `max_state_bytes` (default `256 KiB` capping its non-normal start ring in `dist_fit/start.rs`), so it **cannot grow unbounded**. However, `ModelKind::DistFit` is omitted from `ModelKind::takes_model_max_state_bytes()` (`spec/diagnostics.rs:195`), `dist_fit_cfg()` (`stream/model_cfgs.rs:2367`) passes raw `spec.max_state_bytes` instead of `spec.model_state_cap()`, and `DistFit` does not override `OnlineModel::set_state_cap`. Plain `dist_fit(..., max_state_bytes=...)` is refused today, while a multi-half-life grid with a diagnostic gives every instance the full unsplit cap. | Medium (API consistency & grid cap sharing) | **Documented for coordinator** (§2.1 below; untouched on `v2.1.0` `rheon-polars` spec validation per §4). |
| **F5** | `v2.1.0` + `v73` `Bank::total_bytes()` | `Bank::total_bytes()` (`bank/total.rs:66,101`) computes `fresh_group_bytes * n_groups + stream_held`, where `stream_held = m.held_state() + m.window_bytes()`. Self-capping models that start near-empty (~200 B at row 0) and grow up to `256 KiB`–`64 MiB` per group without `HeldCap` (`hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `random_cut_forest`, `dist_fit`, `gmm`, `sarima`, `micro`, `tdigest`, and Wave 3 `615–620` once wired) do not override `OnlineModel::held_state()`, so `max_total_bytes` under-counts their post-growth footprint across many groups. | High at high group counts | **Documented for coordinator / `v73`** (§2.2 below; requires `OnlineModel::dynamic_state_bytes` distinct from `HeldCap` load-refusal semantics). |

---

## 2. Exact Fix Designs for Open Coordinator Findings (F4 & F5)

### 2.1 Finding F4 — `dist_fit` `max_state_bytes` Wiring

1. Add `ModelKind::DistFit { .. }` to `ModelKind::takes_model_max_state_bytes()` (`crates/rheon-polars/src/spec/diagnostics.rs:195`), and exempt `family == "normal"` (which has no start buffer) inside `Spec::model_takes_cap()` (`spec/diagnostics.rs:772`) if desired, or accept `max_state_bytes` uniformly across families.
2. In `crates/rheon-polars/src/stream/model_cfgs.rs:2367`, change `max_state_bytes: spec.max_state_bytes` to `max_state_bytes: spec.model_state_cap()` so multi-half-life `dist_fit` grids and diagnostics share one group `max_state_bytes`.
3. In `crates/rheon-core/src/dist_fit.rs`, override `OnlineModel::set_state_cap(&mut self, cap: Option<u64>)` to update `self.cfg.max_state_bytes` and trim any unstarted family's start ring to `self.cfg.start_rows()`.
4. Ensure `DistFitCfg::validate()` refusal wording integrates cleanly with `state_cap_contract.rs::every_kind_s_refusal_under_a_shared_cap_prescribes_a_total`.

### 2.2 Finding F5 — `Bank::total_bytes()` Accounting for Self-Capping Models

`OnlineModel::held_state(&self) -> Option<(u64, u64)>` currently serves **two** callers with different contracts:
- `stream/state_cap.rs::hold_models_to_cap` (refuses a restored state if `held > cap`), and
- `bank/total.rs::stream_held` (adds dynamic growth past `fresh_group_bytes` to `Bank::total_bytes()` for `max_total_bytes`).

Self-capping models (`hoeffding_tree_*`, `random_cut_forest`, `dist_fit`, `gmm`, `sarima`, `micro`, `tdigest`, and Wave 3 `615–620`) do not use `HeldCap`, so they currently return `None` from `held_state()` — leaving `Bank::total_bytes()` blind to their growth from ~200 B at row 0 to `256 KiB` (or `64 MiB`) per group.

**Recommended fix (`v73` / next minor):**
Add a default trait method on `OnlineModel`:
```rust
/// Packed bytes currently held beyond a fresh empty instance's fixed header,
/// read by `Bank::total_bytes()` for `max_total_bytes` accounting.
fn dynamic_state_bytes(&self) -> u64 {
    self.held_state().map_or(0, |(held, _)| held)
}
```
Have `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `random_cut_forest`, `dist_fit`, `gmm`, `sarima`, `micro`, `tdigest`, and all Wave 3 models (`615–620`) override `dynamic_state_bytes(&self)` to return their exact live `state_bytes()` (or excess over `fresh_group_bytes`), and have `Stream::held_bytes()` (or `bank/total.rs::stream_held`) sum `m.dynamic_state_bytes()`. This keeps `HeldCap` load-time refusal semantics untouched while giving `max_total_bytes` accurate cross-group totals for every growing model.

---

## 3. Complete Audit of All 47 `v2.1.0` `ModelKind` Variants

Legend for `Cap Path`:
- **`MSB-val`**: validated at spec/build time against `max_state_bytes` (`256 KiB` default, `64 MiB` ceiling).
- **`HeldCap`**: runtime `clock_span::HeldCap` (warn once at half, atomic row refusal at cap) + `held_state()` + `set_state_cap()`.
- **`SelfCap`**: bounded ring, eviction, or observer deactivation within `max_state_bytes` (cannot grow unbounded; see F5 for `max_total_bytes`).
- **`WinBud`**: hard-window `Snapshots` bounded by `window_budget` (`set_window_budget` + `window_bytes`).
- **`RefitBud`**: first-rows refit buffer bounded by `refit_budget` (`refit_reservation`).
- **`CountCap`**: `rheon 2.0.0` count-held setting checked in `spec/count_caps.rs` (notice past `256 KiB` when no `max_state_bytes`, hard refusal when `max_state_bytes` is set).
- **`Fixed`**: purely O(features, targets, classes, components) fixed-size arrays; no data-sized component.
- **`§5`**: audited read-only (owned by coordinator's §5 wave; untouched).

| # | `ModelKind` | `takes_model_max_state_bytes` | Data-sized / variable state components | Cap path & bound | `state_cap_contract` | Status / Notes |
|---|---|---|---|---|---|---|
| 1 | `ewridge` | No (fixed + `WinBud`/`CountCap`) | Hard window `Snapshots`; ridge/feature-set grids | `WinBud`, `CountCap` (`ridge`/`feature_sets`) | `KINDS` | Bounded |
| 2 | `rls` | No | Fixed `(k+1)^2` Cholesky/Gram | `Fixed` | `KINDS` | Bounded |
| 3 | `lasso` | No | Hard window `Snapshots`; `penalties` path | `WinBud`, `CountCap` (`penalties`) | `KINDS` | Bounded |
| 4 | `kalman` (§5) | Yes (when `smooth_lag`) | Fixed-lag RTS smoother ring (`smooth_lag`) | `MSB-val` (`spec/smooth.rs`) | `KINDS` | Bounded (§5 read-only) |
| 5 | `huber` | Yes | `huber_refit_rows` / `huber_refit_span` buffer | `RefitBud`, `HeldCap` (span) | `KINDS`, `DATA_SIZED` | Bounded |
| 6 | `quantile` | Yes | `quantile_refit_rows` / `quantile_refit_span` buffer | `RefitBud`, `HeldCap` (span) | `KINDS`, `DATA_SIZED` | Bounded |
| 7 | `ftrl` | No | Fixed `O(m k)` accumulators | `Fixed` | `KINDS` | Bounded |
| 8 | `ew_cov` (§5) | No | Hard window `Snapshots`; `lags` ring | `WinBud`, `CountCap` (`lags`) | `KINDS` | Bounded (§5 read-only) |
| 9 | `sgd` | Yes (when `loss="huber"`) | `huber_refit_rows` / `huber_refit_span` buffer | `RefitBud`, `HeldCap` (span) | `KINDS` | Bounded |
| 10 | `pa` | No | Fixed `O(m k)` weights (+ optional Polyak avg) | `Fixed` | `KINDS` | Bounded |
| 11 | `holt` | Yes | Seasonal state (`period` slots) | `MSB-val` | `KINDS` | Bounded |
| 12 | `kmeans` | Yes | `warm_rows` (`WARM_BUDGET_MIB`) / `warm_span` | `MSB-val`, `HeldCap` (span) | `KINDS`, `DATA_SIZED` | Bounded |
| 13 | `gmm` (§5) | Yes | Start EM buffer (`max_state_bytes` ring) | `MSB-val`, `SelfCap` (`set_state_cap`) | `KINDS` | Bounded (§5 read-only; see F5) |
| 14 | `micro` | No | Live micro-clusters up to `max_clusters` (default `200`) | `SelfCap` + `CountCap` (`max_clusters`) | `KINDS` | Bounded (see F5) |
| 15 | `ew_class` | No | Hard window `Snapshots`; `C` class Gaussians | `WinBud`, `Fixed` | `KINDS` | Bounded |
| 16 | `seqtest` | No | Fixed per-target log e-values & counts | `Fixed` | `KINDS` | Bounded |
| 17 | `marginal` | No | Hard window `Snapshots`; `lags` ring; `bin_warm_rows` / `bin_refit_rows` | `WinBud`, `CountCap` (`lags`), `bin_budget` (`256 MiB`), `RefitBud` | `KINDS` | Bounded (`bin_*_span` design filed in Task 538) |
| 18 | `deco` | No | Fixed block correlation accumulators | `Fixed` | `KINDS` | Bounded |
| 19 | `rcov` | No | Kernel/pre-averaging rings (`<= block_rows`, `<= 2^20`) | `CountCap` (`rcov`'s rings/strides) | `KINDS` | Bounded (unbounded preavg-HY / full QS refused) |
| 20 | `hmm` | Yes | `warm_rows` (`WARM_BUDGET_MIB`) / `warm_span`; `smooth_lag` ring | `MSB-val`, `HeldCap` (span) | `KINDS`, `DATA_SIZED`, grid smoothers | Bounded (review 584 M2-5 + P3-5 verified) |
| 21 | `corrchange` | Yes (when `window_size`) | Reference + monitor windows (`window_rows` / `window_size`) | `MSB-val`, `HeldCap` (clock) | `KINDS`, `DATA_SIZED` | Bounded |
| 22 | `bocpd` | Yes | Run-length posterior (`max_run`), `warm_span` | `MSB-val`, `HeldCap` (span & hazard) | `KINDS`, `DATA_SIZED` | Bounded |
| 23 | `audit` | Yes | HLL registers (`distinct_cap`), `distinct_window_*`, t-digest | `MSB-val`, `HeldCap` (clock) | `KINDS` | Bounded |
| 24 | `glm` (§5) | Yes | `refit_rows` / `refit_span` buffer | `RefitBud`, `HeldCap` (span) | `KINDS`, `DATA_SIZED` | Bounded (§5 read-only) |
| 25 | `hawkes` (§5) | Yes | Event-count or clock-span event queue | `MSB-val`, `HeldCap` (clock) | `KINDS`, `DATA_SIZED` | Bounded (§5 read-only) |
| 26 | `expectile` (§5) | Yes | `window_size` / `refit_rows` / `refit_span` | `RefitBud`, `HeldCap` (clock/span) | `KINDS`, `DATA_SIZED` | Bounded (§5 read-only) |
| 27 | `garch` | Yes | `warm_rows` / `warm_span` start buffer | `MSB-val`, `HeldCap` (span) | `KINDS`, `DATA_SIZED` | Bounded |
| 28 | `dist_fit` | **No (Bug F4)** | Non-normal MLE start ring (`start_rows()` from `256 KiB` default cap) | `SelfCap` (ring capped at `256 KiB` default) | `KINDS` | Bounded at `256 KiB`, **see Bug F4 & F5** |
| 29 | `dcc` | Yes | `warm_span` / `margin_warm_span` start buffers | `MSB-val`, `HeldCap` (span) | `KINDS` | Bounded |
| 30 | `realized` | Yes | `window_rows` / `window_size` return queue, `lm_window_rows` | `MSB-val`, `HeldCap` (clock) | `KINDS`, `DATA_SIZED` | Bounded |
| 31 | `pca` (§5) | Yes | Fixed `O(k * r)` / SVD basis checked against `max_state_bytes` | `MSB-val` | `KINDS` | Bounded (§5 read-only) |
| 32 | `power_variation` | Yes | `window_rows` / `window_size` return queue | `MSB-val`, `HeldCap` (clock) | `KINDS`, `DATA_SIZED` | Bounded |
| 33 | `tdigest` | Yes | Centroids + merge buffer (`8 * delta`) | `MSB-val`, `SelfCap` | `KINDS` | Bounded (refuses decay/windows; see F5) |
| 34 | `ddsketch` | Yes | Dynamic sparse bucket map + `window_size` queue | `MSB-val`, `HeldCap` (buckets + clock) | `KINDS`, `DATA_SIZED` | Bounded |
| 35 | `ewm_moments` | Yes | `window_size` queue + term moments | `MSB-val`, `HeldCap` (clock) | `KINDS`, `DATA_SIZED` | Bounded |
| 36 | `ar` | Yes | Lag ring (`lags`) + hard window `Snapshots` | `MSB-val`, `WinBud` | `KINDS` | Bounded |
| 37 | `spectral` (§5) | Yes | Hard window `Snapshots` + Lomb-Scargle periods | `MSB-val`, `WinBud` | `KINDS` | Bounded (§5 read-only) |
| 38 | `isotonic` | Yes | Dynamic PAV monotone blocks (up to `max_state_bytes`) | `MSB-val`, `HeldCap` (blocks) | `KINDS`, `DATA_SIZED` | Bounded |
| 39 | `vector_ar` | Yes | Lag ring + `(p*m + k + 1)^2` Gram + `Snapshots` | `MSB-val`, `WinBud` | `KINDS` | Bounded |
| 40 | `krls` (§5) | Yes | Dictionary atoms (`max_dict`) + sliding `window_size` | `MSB-val`, `HeldCap` (clock) | `KINDS`, `DATA_SIZED` | Bounded (§5 read-only) |
| 41 | `dependence` | Yes | `window_size`, `bin_warm_span`, rank reservoir (`max_rows`) | `MSB-val`, `HeldCap` (clock/span) | `KINDS`, `DATA_SIZED` | Bounded |
| 42 | `hoeffding_tree_classifier` | Yes | Tree nodes + Gaussian split observers | `MSB-val`, `SelfCap` (observer deactivation, `set_state_cap`) | `KINDS` | Bounded (see F5) |
| 43 | `hoeffding_tree_regressor` | Yes | Tree nodes + QO observers + Wave 3 `LeafLinear` + `DdSketch` quantile leaves | `MSB-val`, `SelfCap` (all accounted in `leaf_extra_bytes()`, `set_state_cap`) | `KINDS` | Bounded (Wave 3 `621` verified; see F5) |
| 44 | `bandit` | Yes | Fixed `arms * (k+1)^2` LinUCB/Thompson matrices | `MSB-val` | `KINDS` | Bounded |
| 45 | `half_space_trees` | Yes | `n_trees * (2^(height+1) - 1)` fixed mass tree nodes | `MSB-val` | `KINDS` | Bounded |
| 46 | `random_cut_forest` | Yes | `n_trees * (2*tree_size - 1)` dynamic nodes + shingle ring | `MSB-val`, `SelfCap` (reservoir eviction) | `KINDS` | Bounded (see F5) |
| 47 | `sarima` | Yes | State-space matrices + start ring (`max_state_bytes`) | `MSB-val`, `SelfCap` | `KINDS` | Bounded (see F5) |

---

## 4. Complete Audit of All Wave 3 Core Models (`615–621`)

All Wave 3 models live in `rheon-core` under `SCHEMA_VERSION = 72`, enforce `DEFAULT_STATE_BYTES = 256 KiB` / `STATE_BYTES_CEILING = 64 MiB` via `clock_span::check_max_state_bytes`, refuse `max_state_bytes < min_state_bytes()` at `new`, maintain `state_bytes() <= reserved_bytes() <= cap()` on every step, and implement `set_state_cap` with immediate shrinking and `sound()` / `validate_restored()` cap verification.

| Task | Model (`rheon-core`) | Dynamic state components | Enforcement mechanism | In-module tight-cap unit test | `v73` `state_cap_contract` TODO |
|---|---|---|---|---|---|
| `621` | `HoeffdingTreeRegressor` (linear + quantile leaves) | Nodes, QO splitters (`max_slots`), `LeafLinear` (Perceptron / Ridge `(k+1)^2`), per-leaf `DdSketch` (`leaf_quantile_max_bins = 64` -> `1,152 B`/leaf) | Exact `leaf_extra_bytes()` in `state_bytes()` & `reserved_bytes()`; `min_state_bytes()` checked at `new`; promise-ranked observer deactivation & `set_state_cap` | `leaf_quantiles_and_heteroscedastic_local_conformal_intervals` (`hoeffding_tree_regressor.rs`) | Already in `KINDS` (`ModelState` unchanged until `v73` options exposed in `spec/tree.rs`) |
| `615` | `ArfClassifier` | `n_models` foreground + background Hoeffding trees, `2 * n_models` bounded ADWIN detectors (`max_width = 2048`) | Equal per-tree budget partitioning including worst-case simultaneous background trees & ADWINs; observer deactivation + `set_state_cap` | `tight_memory_cap_holds_under_growth_and_background_trees` (`arf/classifier.rs`) | Add to `ModelKind::KINDS`, `takes_model_max_state_bytes`, `dynamic_state_bytes` |
| `615` | `ArfRegressor` | `n_targets * n_models` foreground + background trees (`LeafLinear` + QO), `2 * n_models` scale-free ADWINs | Equal per-target/per-tree budget partitioning; observer deactivation + `set_state_cap` | `tight_memory_cap_holds_with_adaptive_linear_leaves` (`arf/regressor.rs`) | Same |
| `616` | `HatClassifier` | Main + alternate subtrees, per-node bounded `Adwin` (`max_width = 2048`, `Fixed(1.0)`) | Per-node ADWIN + alternate-subtree byte accounting, end-of-step dead-subtree `compact()`, observer deactivation + `set_state_cap` | `tight_memory_cap_holds_under_growth_and_alternates` (`hat/classifier.rs`) | Same |
| `616` | `HatRegressor` | `n_targets` main + alternate subtrees (`LeafLinear` + QO), per-node scale-free `Adwin` (`Window`) | Per-target budget partitioning, dead-subtree `compact()`, observer deactivation + `set_state_cap` | `tight_memory_cap_holds_under_adaptive_leaves_and_alternates` (`hat/regressor.rs`) | Same |
| `617` | `AmfClassifier` | `n_estimators` Mondrian trees (`56 + 16k + 8C` B/node) | Closed-form `effective_max_nodes()` from `max_state_bytes`; BFS `prune_to` on `set_state_cap` | `tight_memory_cap_and_max_nodes_bound_growth_and_shrink` (`amf/classifier.rs`) | Same |
| `617` | `AmfRegressor` | `n_targets * n_estimators` Mondrian trees (`64 + 16k` B/node) | Closed-form `effective_max_nodes()`; BFS `prune_to` on `set_state_cap` | `tight_memory_cap_bounds_multi_target_forest_and_shrinks` (`amf/regressor.rs`) | Same |
| `619` | `SgtClassifier` | `1` (binary) or `C` (multiclass) SGT trees + `SgtQoObserver` (`max_bins = 32`) | Per-tree budget partitioning; promise-ranked observer deactivation keeping Newton updates active + `set_state_cap` | **Added now:** `tight_memory_cap_holds_under_growth_and_shrink` (`sgt/classifier.rs`) | Same |
| `619` | `SgtRegressor` | `n_targets` SGT trees + `SgtQoObserver` (`max_bins = 32`) | Per-target budget partitioning; promise-ranked observer deactivation + `set_state_cap` | **Added now:** `tight_memory_cap_holds_under_growth_and_shrink` (`sgt/regressor.rs`) | Same |
| `620` | `AmRules` | `n_targets` rule sets (`default_rule` + spawned rules), `RuleLiteral`s, QO splitters, `LeafLinear`, per-rule `Adwin` (`Window`, `max_width = 2048`), Cantelli feature stats | Per-target budget partitioning; splitter deactivation + rule spawn cap + `set_state_cap` pruning | **Added now:** `tight_memory_cap_holds_under_rule_expansion_and_drift` (`amrules.rs`) | Same |
| `618` | `OnlineBaggingClassifier` / `OnlineBaggingRegressor` | `template` + `n_models` members + `n_models` bounded `Adwin` (`max_width = 2048`) | Equal per-member cap partition `(cap - overhead) / n_models`; **Bug F1 fixed** (`OnlineModelMember` now uses `online_model_bytes`); immediate `set_state_cap` propagation | **Added now:** `tight_memory_cap_holds_for_bagging_trees_and_generic_member` (`ensemble/bagging.rs`) | Same |
| `618` | `OnlineBoostingClassifier` | `template` + `n_models` members + `n_models` bounded `Adwin` + BOLE order/weights | Equal per-member cap partition; immediate `set_state_cap` propagation | **Added now:** `tight_memory_cap_holds_for_boosting_trees` (`ensemble/boosting.rs`) | Same |

---

## 5. Bank Diagnostics, Held-Row Queues, and Window/Stream Operators

| Component | File(s) | Dynamic state | Cap & Enforcement |
|---|---|---|---|
| **Bank-wide total cap (`max_total_bytes`)** | `rheon-polars/src/bank/total.rs` | Sum across all specs, groups, closed rows, notices (`1 GiB` default notice; settable finite bytes or `f64::INFINITY` opt-out) | Warns once at half; refuses new groups/chunks naming largest spec & groups; verified in `state_cap_contract.rs`. See **F5** for self-capping models. |
| **Embargo & `label_clock` held rows** | `rheon-polars/src/stream/state_cap.rs`, `bank/cap_prepass.rs` | `pending` rows + `score_pred` buffers | `max_held_rows` (settings-sized part) or shared slice of `max_state_bytes` (`part_cap()`); pre-pass refuses whole chunk before learning. |
| **Conformal intervals & p-values** | `rheon-core/src/conformal_variants.rs`, `spec/conformal.rs` | `conformal_p_window_rows` / `conformal_p_window_size` rings | Shared slice of `max_state_bytes`; runtime `HeldCap` on clock windows. |
| **Calibration clock HAC** | `rheon-core/src/calibration/clock_hac.rs` | Embargoed error ring | Shared slice of `max_state_bytes`; runtime `HeldCap`. |
| **Feature KS health** | `rheon-core/src/health_ks.rs`, `spec/diagnostics.rs` | `feature_ks_window_rows` + `feature_ks_recent_rows` rings | `settings_parts()` (`feature_ks_bytes`) validated against `max_state_bytes` across all half-life instances. |
| **Drift detectors (`ADWIN`, `KSWIN`)** | `rheon-core/src/drift/adwin.rs`, `spec/drift_tests.rs` | ADWIN exponential histogram buckets; KSWIN sliding window | `ADWIN` `max_width` defaults to `1,000,000` (`1,976 B` fixed range, `3,848 B` windowed range — `O(log max_width)` buckets); `KSWIN` `window_rows` checked against `max_state_bytes` at build time. |
| **Robust SE / ARCH LM / White / NW lags** | `spec/diagnostics.rs`, `spec/count_caps.rs` | Sandwich matrices, lag rings | `settings_parts()` checked against `max_state_bytes` (with legacy `2.0.0` `count_caps.rs` notices). |
| **STL / MSTL seasonal operators** | `rheon-polars/src/windows/seasonal.rs` | Embargo ring of length `W` | Validated at build time: `8W + 24 <= max_state_bytes`. |
| **Rolling extrema / quantile / rank / periodic profile / `ewm_quantile`** | `rheon-polars/src/windows.rs`, `windows_frame.rs` | Clock-window deques / order-statistic structures | Per-operator `max_state_bytes` (warn at half, refuse at cap) + `with_max_total_bytes` (`inf` supported). |
| **Stream operators (`bars`, `merge`, `refresh_time`)** | `rheon-polars/src/{bars.rs,merge.rs,refresh.rs}` | Per-group open bar / tie buffer / refresh grid state | `bars` takes `max_state_bytes = 256 KiB` & `max_total_bytes = 1 GiB`; `merge` holds `<= 1` chunk per input + tie rows; `refresh_time` holds `1` row per group/series. |

---

## 6. PLAN 537 Watchlist Cross-Check & Remaining Work

Every explicit item named in `docs/PLAN.md` task 537 is accounted for:
- **Hawkes time window**: Bounded via `HeldCap` (`DATA_SIZED`, `hawkes_clock_window.rs`).
- **Exact clock lags**: Owned by PLAN 536 (not yet built; spec-time cap for row lags and `HeldCap` for clock lags specified in PLAN 536).
- **ADWIN `max_width`**: Bounded (`DEFAULT_MAX_WIDTH = 1_000_000` -> `1,976 B` / `3,848 B`, verified in `spec/drift_tests.rs`).
- **Hoeffding trees, HST, RCF, and Wave 3 trees/ensembles**: Node/rule/member caps enforced on every step (`state_bytes() <= reserved_bytes() <= cap()`) with in-module tight-cap unit tests across all 12 Wave 3 models.
- **KRLS dictionary cap**: Bounded by `max_dict` and `max_state_bytes` (`DATA_SIZED`).
- **Pre-averaged Hayashi-Yoshida & full quadratic-spectral kernel**: Confirmed not built without a cap (`rcov` bounds all rings to `<= block_rows <= 2^20`).
- **MSTL embargo ring**: Bounded at build time (`8W + 24 <= max_state_bytes` in `windows/seasonal.rs`).
- **GLM / expectile row windows**: Bounded via `HeldCap` + `max_state_bytes` (`DATA_SIZED`).
- **Bank-wide `max_total_bytes` with `inf`**: Shipped in `bank/total.rs` and tested in `state_cap_contract.rs` (see **F5** for self-capping model dynamic bytes).
- **`docs/EXTENDING.md` step & per-model cap tests**: Added in this commit (`#### Bounded state` in `docs/EXTENDING.md` + 5 new Wave 3 tight-cap unit tests).

**Why PLAN 537 remains `part` (unticked) on `delegate/2026-12-06`:**
1. Wave 3 models (`615–620`) still need `ModelState` + `spec` + `state_cap_contract.rs` wiring under the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze.
2. Findings **F4** (`dist_fit` `takes_model_max_state_bytes` + `model_state_cap()`) and **F5** (`Bank::total_bytes()` `dynamic_state_bytes()` for self-capping models) require coordinator sign-off on `v2.1.0` `rheon-polars` / `OnlineModel` trait changes.
3. Exact clock lags (PLAN 536) and `marginal` `bin_warm_span`/`bin_refit_span` (PLAN 538) remain future additions that will enter this standing gate when built.
