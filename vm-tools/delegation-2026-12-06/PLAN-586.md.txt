# PLAN 586 (= task 545): the performance round over everything since 2.0.0

Written 2026-12-04 by a planning agent. I read the code and records listed below and measured nothing.
The method is task 386's performance week: **measure only first, then plan the fixes with the user** (PLAN 545:
"run every new model and feature and change through a full round of performance, instruction count, branch
prediction and cache usage across m4 and intel as we did in the previous round").

The builds:

| name | sha | what it is |
|---|---|---|
| `v200` | `5122b435e` (tag v2.0.0) | the last release before this round. It has 48 instruction cases (its `budgets-baseline.json` is in `.claude/coord/584/rel-budgets/base200/`) |
| `pre584` | `3d174eac1` | the head before review 584, which is the base of the 584 budget bisect (`.claude/coord/584/budgets-bisect.txt`). It is the baseline for every model new since 2.0.0 |
| `v210` | `143eb1f23` (rheon/main = v2.1.0) | the build under study |

Read for this plan:

- CLAUDE.md and `docs/records/AGENT-WORKFLOW.md` (both layouts, the identical-binary control, evidence).
- PLAN tasks 386, 545, 546, 583, 586, 592, 593, 599 and 600, and section 27.
- The perf-week index `.claude/coord/perf-week/results/INDEX.md` and its RUNBOOK.
- `.claude/coord/584/TRACKER.md`, `budgets-bisect.txt`, `rel-budgets/ci-table.txt` and `rel-budgets/bisect.sh`.
- The 137 `[[raised]]` entries in `budgets.toml` since v2.0.0.
- `crates/rheon-bench` (cases, examples, allocation tests).
- `.github/workflows/{budgets,vm-checks,benchmark}.yml` and the throwaway `work/vm-tools/x86-583` branch.
- The memory notes the brief named.

---------------------------------------------------------------------------------------------------

## 0. Rules for every part (each worker reads only this section and its own part)

1. **Measure, never change.**
   - Change nothing on `main` or any task branch. The harness lives only on the throwaway branch
     `vm-tools/perf-586` (part P0); tools and results go under `.claude/coord/586/`.
   - No `cargo mutants`. No gate.
   - A fix that suggests itself is written down as a candidate. It is not built.
2. **The binaries are built once, in P0.** They go to `.claude/coord/586/bin/{v200,pre584,v210}.{default,aligned}`:
   - `aligned` is built with `-C llvm-args=-align-all-functions=6`.
   - Every build uses thin LTO and line tables (perf-harness's profile).
   - A later part does not build. If it must add a case, it asks the coordinator for a rebuild window (about 1 h,
     outside a timing window).
   - The Python envs from P0 sit under `.claude/coord/586/venv/`. Each target/ directory is deleted at give-back
     (memory: clean measurement builds at give).
3. **Two lanes, at most two workers.** This Mac runs at most two building or timing workers at once.
   - **Lane T (timing)** covers every wall-time ABBA and every Instruments recording (CPU Counters, Allocations call
     sites, Processor Trace).
     - It holds the lock `.claude/coord/586/timing.lock`, taken with `mkdir`, held for one part's timing phase and
       removed at its end. Coordination files never go in /tmp.
     - Before each ABBA round or recording, run `uptime; ps -Ao pcpu,comm -r | head -6` and log it beside the
       figure.
     - Time only at a 1-minute load under 8. Otherwise wait 5 minutes and retry. Give up after an hour and record
       that. The user's other project  is the usual cause.
   - **Lane C (count)** covers all other work:
     - allocation counts (a counting allocator: exact, load-free);
     - state bytes and RSS at the fullest state;
     - output digests and proofs that each case reaches its path;
     - reading the Intel artifacts;
     - the write-up.
   - While another worker holds the T lock, Lane C may run only single-threaded count work
     (`RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1`). It runs no `cargo`, `maturin`, pytest or Python bank on a pool.
   - **The coordinator opens timing windows.** While the round's T lock is held, no other Mac worker (tasks
     592-611) builds or runs a gate. Outside the windows the Mac does its ordinary work.
4. **ABBA with control and two layouts** (AGENT-WORKFLOW "Both layouts" and "The control's spread"):
   - Native cases use `ab_583.py --mode bin` from `work/vm-tools/x86-583:vm-tools/stage2-583/`, copied to
     `.claude/coord/586/tools/`. Each round runs A, B, A′ / B, A′, A, where A′ is a copy of A. Use 6 rounds of 5
     fresh setups each and report the minimum and the 25th percentile.
   - Python surfaces use `vm-tools/abba/abba.py` from `origin/vm-tools-abba` (control and `combine`).
   - Both layouts run every time. A ratio is quoted with its control, e.g. "1.06 (identical binary 0.97-1.04,
     load 6)".
   - A slowdown **counts** only if it lies outside the control's spread in both layouts.
   - A case whose instruction count does not move and whose time moves less than about 3% is layout.
5. **Baselines:**
   - A model or operator that was in 2.0.0: `v200` against `v210`.
   - A model new since 2.0.0: `pre584` against `v210`. That gives review 584's cost; the bisect named the merges
     already.
   - Every case also gets its absolute cost at `v210`, beside the nearest 2.0.0 analogue (for example `glm_k20`
     beside `ewridge_k20`, `expectile_k20` beside `quantile`, `bandit` beside `rls`), so a model that is out of line
     shows even with no baseline of its own.
6. **The counters (M4 Pro, arm64, 14 cores, 48 GB).**
   - Tool: Instruments' `polars-cpu-counters` template (in `~/Library/Application Support/Instruments/Templates/`).
   - Command: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun xctrace record --template
     polars-cpu-counters`, run on the harness's `loop` mode for about 4M rows × 3 recordings.
   - Export per function with `counters.py`, ported from `.claude/coord/perf-harness/tools/counters.py` with the new
     process name.
   - Report per row: instructions, cycles, IPC, branch mispredicts (per row and per kilo-instruction), L1D misses.
     Counts come per sample, so the totals are trusted as ratios (task 419's note).
   - Run Processor Trace (`crates/rheon-bench/examples/ptrace.rs`, ad-hoc signed) only on a regression whose
     counters do not name the cause.
   - For each regression, run the counters at both builds. The difference names the cause: more instructions, more
     misses, or more mispredicts.
7. **Allocations per row.**
   - The harness's counting global allocator gives calls and bytes per row over the measured block. The warm-up is
     counted separately, for start costs.
   - A case with any allocation on its row gets one Instruments `Allocations` recording, in Lane T, for the top
     three call sites. This is task 303's Allocations sweep.
8. **Memory at the fullest state.** For every model with a bound:
   - Read the state bytes (the saved msgpack length, and the accountant's figure where one exists) once the state is
     as full as it gets: `max_run` reached, the window full, the tree or forest at its default 256 KiB cap, the sketch
     at its bucket cap, `isotonic` at its distinct-value cap, the held rows at `max_held_rows`.
   - Compare against its `max_state_bytes` (default and cap).
   - Read the time per row near the cap, where the pre-pass copy replays (task H measured about 2x).
9. **Evidence** (AGENT-WORKFLOW): never `| head` a list meant to be complete. Every case proves it reached its path
   (a non-null count, a counter, a refit fired) before its number is used. Raw outputs stay beside each result.

---------------------------------------------------------------------------------------------------

## 1. Inventory: every per-row or per-chunk change since 2.0.0, and its bench case

**Existing cases:**
- **Instruction cases** are the `rheon-bench` cases in `benches/instructions.rs`. CI counts them with Callgrind and
  `scripts/budgets.py` holds them. The native test is `tests/workloads.rs`.
- **Examples:** `winbench` (window core; `WB_*` knobs incl. `WB_REVERSE`, `WB_OPSET=profile`), `factor_bench`,
  `nonlinear_kalman_bench`, `smooth_bench`, `spec_threads`, `ptrace`.
- **Scaling cells:** `scale_<cell>_{small,large}`.
- **Scripts:** `scripts/benchmark.py` (2.0.0 models only), `wide_benchmark.py`, `windows_bench.py`,
  `parallel_bench.py`, `memory_bench.py`, `factor_residuals_bench.py`.
- **Allocation tests:** `crates/rheon-bench/tests/allocations.rs`, `bank_allocations.rs`.

**"needs a case"** means a case that P0 adds to the scratch harness (§3, P0). These cases are not budget cases, and
none is committed to main. The case ids below are the harness's.

### 1a. Models new since 2.0.0 (tasks 485-544, 558, 573, 575, 576 as built)

| task | model, path | existing case(s) | needs a case | part |
|---|---|---|---|---|
| 486 | `ar` (EWLS on own lags; review 584 M12's Cholesky after every learned row, noise gate) | `ar` | `ar_h5` (559 horizons) | P5 |
| 487 | `sarima` (ARMA/SARIMA, RPE step) | `sarima` | — | P5 |
| 488, 559 | `holt` seasonal (additive, multiplicative), damped; horizons | `holt` (level+trend, no season, no horizon) | `holt_seasonal_add`, `holt_seasonal_mul_damped`, `holt_h5`, `holt_3targets_misses` (holtfix's case) | P5 |
| 491 | `spectral` (sliding DFT, Lomb-Scargle) | `spectral` | `spectral_lombscargle` | P5 |
| 495 | `vector_ar` + Granger | `vector_ar` | — | P5 |
| 496 | `kalman` fixed-lag smoother | `kalman_smooth_k5`, `kalman_smooth_k20`; example `smooth_bench` | — | P3 |
| 497 | `kalman` EKF, UKF (`scalar_index`, `merwe`) | `kalman_ekf_k5/_k20`, `kalman_ukf_scalar_k5/_k20`, `kalman_ukf_merwe_k5/_k20`; example `nonlinear_kalman_bench` | — | P3 |
| 519 | `kalman` `coef_prior`, `emit_loglik`, `emit_mahal` | — | `kalman_prior_loglik_mahal_k20` | P3 |
| 498 | `hawkes` (+HAWKES-7 window `last`, M16-3/8) | `hawkes`, `scale_hawkes_by_history_*` | `hawkes_window_events10` | P9 |
| 499 | `realized` (RV, bipower, kernels, TSRV, pre-averaging) | `realized` | `realized_kernel`, `realized_tsrv` | P9 |
| 555 | `power_variation` | `power_variation` | — | P9 |
| 492, 548 | `garch` family (GARCH, EGARCH, GJR, APARCH, FIGARCH; distributions; the start) | `garch`, `garch_figarch`, `scale_garch_by_history_*` | `garch_egarch`, `garch_gjr`, `garch_aparch`, `garch_skewt`, `garch_start` (warm-up block), `garch_h5` | P9 |
| 493, 514 | `dcc`, ADCC | `dcc`, `dcc_margins` | — | P9 |
| 500, 581, 593 | `glm` (Poisson/log, Gamma/inverse, Tweedie/power, binomial/logit; B1b's per-row re-solve; exact proximal step; second-order term) | `glm_k20` (Poisson log only), `scale_glm_by_history_*` | `glm_gamma_inverse_k20`, `glm_tweedie15_k20`, `glm_binomial_k20`, `glm_poisson_k4`, `glm_poisson_k9` (X1-13's 4/9/21 trade-off) | P1 |
| 501 | `expectile` (one pass, window) | `expectile_k20`, `expectile_window`, `scale_expectile_by_history_*` | — | P1 |
| 502 | `krls` (ALD; sliding window) | `krls` (ALD) | `krls_sliding` | P4 |
| 503 | Hoeffding trees (classifier NBA, regressor QO) | `hoeffding_tree_classifier`, `hoeffding_tree_regressor` | `htc_at_cap` (256 KiB default reached) | P4 |
| 504 | `bandit` (`linucb`, `thompson`, `eps_greedy`; Cholesky path from B3c) | **none** (no instruction case, memory budgets only) | `bandit_linucb_k4`, `bandit_linucb_k21`, `bandit_thompson_k21`, `bandit_eps_greedy_k21`, each with and without decay | P4 |
| 505 | `pca` (incremental SVD, Oja, CCIPCA; M19-6 kurtosis critical value) | `pca` (incremental SVD) | `pca_oja`, `pca_ccipca` | P8 |
| 506 | `gmm` (online EM; diag, full) | none | `gmm_diag_k4`, `gmm_full_k4` | P7 |
| 507 | `half_space_trees`, `random_cut_forest` | none | `hst`, `rcf` (default 40 trees × 256 points) | P4 |
| 508 | drift detectors (`drift_kind` = page_hinkley, cusum, adwin, ddm, eddm, kswin) | none | `drift_<kind>` on `seqtest` (×6) | P2 |
| 509 | `audit` HyperLogLog++ and its windows | `audit_continuous` (no distinct counting) | `audit_hll`, `audit_hll_window_rows`, `audit_hll_window_clock` | P13 |
| 510 | `dependence` (MI, MI-MM, Spearman, Kendall, xi; M14-9 re-learn on drift) | `dependence` (all five measures) | `dep_mi`, `dep_spearman`, `dep_kendall`, `dep_xi` (one measure each), `dep_decay` (no window) | P8 |
| 511 | shrinkage on `ew_cov` / `ew_class` (LW, OAS, fixed) | `ew_cov_k5` (control), `ew_cov_lw_k5`, `ew_cov_lw` | `ew_cov_oas`, `ew_cov_fixed_shrink`, `ew_class_lw` | P8 |
| 544 | `ddsketch` (X3-7 collapse at cap), `tdigest` | `ddsketch`, `tdigest` | `ddsketch_at_cap` | P13 |
| 547, 523 | `bocpd` clock hazard; NB hazard, `obs_var`, `HeldCap` | `bocpd`, `bocpd_full` | `bocpd_nb_hazard`, `bocpd_clock_hazard`, `bocpd_noprune` (P3 case of task 389) | P2 |
| 551 | `deco` rho (ratio default; bounded option, B2d's warm-started Newton) | `deco` | `deco_bounded`, `deco_blocks` | P8 |
| 553 | `corrchange` CUSUM monitor, window kind on the clock | `corrchange_monitor_w2500`, `corrchange_window_w100` | `corrchange_window_clock` | P2 |
| 558 | `dist_fit` (normal, t, skew-t, GED, JSU, NIG) | none (memory budgets only) | `dist_fit_<family>` (×6) | P7 |
| 573 | `isotonic` (PAV online, window, decay) | `isotonic` (window 200) | `isotonic_values_{100,1000,8000}` (573's O(n) a row) | P13 |

### 1b. Features and options on existing models (tasks 512-526, 539, 566-576)

| task | feature | existing case(s) | needs a case | part |
|---|---|---|---|---|
| 512 | SE types (HC0-3; huber, quantile, cluster SEs; Hall-Sheather) | none | `ewridge_hc3_k20`, `huber_se_k20`, `quantile_hs_se_k20`, `ewridge_cluster_se` | P12a |
| 513 | streaming scores (`emit_metrics` list: mae, pinball, log...) | none | `ewridge_scores_k20` | P12a |
| 515 | conformal variants (multi-level, asymmetric, `emit_conformal_p`) | benchmark.py "ewridge + conformal" (single level) | `ewridge_conformal_multi` | P12a |
| 516 | linear equality constraints (`ewridge`, `rls`) | none | `ewridge_constraints_k20`, `rls_constraints` | P12a |
| 576 | bounds and a fixed sum on `ewridge` (active-set QP) | benchmark.py "sgd, simplex" is sgd's | `ewridge_qp_bounds_k20` | P12a |
| 517 | `ew_cov` `raw_cov`, `loglik` | none | `ew_cov_raw_loglik` | P8 |
| 520 | ARCH LM, White, Spiegelhalter, Cook's D, DFBETAS | none | `ewridge_arch_lm`, `ewridge_white`, `ewridge_influence` | P12a |
| 522 | `hmm` `smooth_lag`, `spherical`, params, priors (M2 factor-form prior) | `hmm` (k=4) | `hmm_k20`, `hmm_smooth_lag`, `hmm_spherical` | P7 |
| 524 | `ewridge(evidence)` + `pred_std`; `lasso(positive)`; huber redescending norms; averaged `pa`/`sgd`; `sgd` l1/optimal/invariant | none | `ewridge_evidence`, `lasso_positive`, `huber_tukey`, `pa_averaged`, `sgd_l1` | P12a |
| 525 | `kmeans` fixed centers/distances/inertia; `ew_class` priors | `kmeans`, `ew_class` | `kmeans_fixed_centers`, `ew_class_priors` | P7 |
| 526 | `lasso` warm-up under `window_size` | `lasso_k20` (decay) | `lasso_window` | P12a |
| 569 | `standardize` on `ftrl` | `ftrl` | `ftrl_standardize` | P12a |
| 575 | `prior_from` (shrink toward a parent group; DAG order) | none | bank case `bank_prior_from` | P11b |
| 539, 568 | zero-weight rows count in no clock; a null target and `weight_sum` | `bank_ewridge_k5` (no zero weights) | bank case `bank_zero_weight_10pct`, `bank_null_target_10pct` | P11b |
| 566, 571 | `skip_learned` per (spec, group); per-group step-back `on_step_back="skip"` | `bank_seqtest`, `bank_seqtest_groups` (counted via raises) | bank case `bank_step_back_skip`, `bank_skip_learned_equal_clock` | P11b |

### 1c. Window operators and stream operators (tasks 518, 554-565, 572, 579)

| task | operator | existing case(s) | needs a case | part |
|---|---|---|---|---|
| WIN-8, WIN-1 (578, 584) | per-operator anchor, exact mass | `window_ewm_mean_w10k`, `window_ewm_sum_w10k`, `window_ewm_quantile_w10k`, `window_ewm_quantile_running`, `window_ewm_sum_groups10k`, `window_ewm_mean_running`; winbench | winbench 100-group mean (WIN-1's x86 +10%) | P10 |
| 565 | `reverse=True` (forward windows) | winbench `WB_REVERSE=1` (no budget case) | — | P10 |
| 518 | `rolling_quantile`, `rolling_rank`, `ewm_mean(adjust=True)` | none | winbench opsets `rq`, `rank`, `adjust` | P10 |
| 561 | `rolling_max/min` (two-stack), running extremum | none | winbench opset `extrema` | P10 |
| 554 | `ewm_moments` (raw, central, cumulant, standardized; cross) | none (memory budget `memory.ewm_moments`) | winbench opset `moments` | P10 |
| 560 | `ewm_profile` (phase profile; harmonic form) | winbench `WB_OPSET=profile` | — | P10 |
| 557 | `cross_mean/std/rank/quantile/ref` | `formula_target_held1k` carries its per-row check (557's raise) | Python with_windows case `cross_mean_100g` | P10 |
| 563 | `invert` (guarded root), local regression | `window_invert_cubic` | local regression case | P10 |
| 564 | `run_length`, `clock_step`, `clock_drift`, `clock_lag` | `window_clock_step_running` | `run_length`, `clock_drift` cases | P10 |
| 490 | `stl`, `mstl` (embargoed; P1a-13 shared fit) | none (MSTL 427 ms an emission at W=2,353) | `stl_w2353`, `mstl_two_periods` | P10 |
| 562 | `rp.stream.bars` | `bars_volume`, `bars_volume_groups100`; `rss.bars_5m` | — | P11b |
| 541 | `rp.stream.merge` (asynchronous streams by the clock) | none | Rust `merge` module case + Python `merge` of 2 and 8 streams | P11b |
| 556 | carried-forward value and its age (`refresh_time`, `merge`) | `scale_refresh_by_groups_*`, `scale_refresh_by_history_*` | — | P11b |
| 567 | closing a stamp on the caller's word, watermarks | none | with_windows `close` case | P11b |
| 489, 572 | `fourier`, `calendar_fourier`, `bspline`, `natural_spline`, `hinge`, `interactions` (expression level) | none | Python case against hand-written Polars arithmetic | P12b |

### 1d. The bank, the state and review 584's cross-cutting changes

| change | path | existing case(s) | needs a case | part |
|---|---|---|---|---|
| CC5: a Step carries each target's reason and `target_n_eff` | every model's step; the bank's per-row read | every model case (raised: ewridge_k5, seqtest, holt, marginal, audit, ftrl, kmeans, spectral, deco, quantile, poll_*) | — | P6 (2.0.0 models), the family parts (new models) |
| P4a-6: `withheld_reason` a global Categorical (1.125 → 4.125 B/row, 46 memory budgets raised) | Arrow output assembly | `poll_plain_12`, `poll_arrow_12`; memory budgets | Python output-conversion case (Enum at v200 against Categorical at v210) | P11b |
| Linux-only bank memory step (+1.7 to 3.2 MiB a bank run, macOS +0.3, Windows 0) | bank runs, RSS | `rss.*` (CI memory tests) | — | I3 (Linux), P11b (macOS side) |
| CC4, CC9, P5-1, P5-4: one cap resolver, cap defaults from T = 1 GiB, cap at load + pre-pass, bank total | per chunk per group once a cap is given | `scale_bank_by_embargo_*`, `formula_target_held1k` | `bank_caps_default` (every kind at its default cap), `bank_total_cap` | P11a |
| Task H (612): `held_row_bytes_bound`, `max_held_rows` under embargo, replay on the pre-pass copy | per chunk near the bound | `scale_bank_by_embargo_*`, `scale_bank_by_label_clock_*`; taskH-timing's scratch driver (358 → 742 ns/row with `max_held_rows 6000`) | `bank_embargo_near_bound` | P11a |
| PLAN 600: `held_row_bytes()` walks every held row several times a chunk a group | per chunk per group | none | `bank_held_walk_1000g` (1,000 groups, embargo, cap set) | P11a |
| RowPlan 128 → 144 B per held row | held-row memory | `formula_target_held1k` | — (memory read in P11a) | P11a |
| CC1, CC2: the window read at the row's own stamp (hawkes, expectile, realized, power_variation); one span clock | those models | their cases | — | P1, P9 |
| WIN-8, REG-7, COV-4, REG-12, CLOCK-1/STRM-1 (578, before 584) | mean step branch, Kish squared sums, step bound | `ewridge_*`, `sgd`, `pa`, `deco`, `hmm`, `bank_*` | — | P6 |
| 542 (`envelope`, `checkpoint`), schema 71 checksum | save and load; `save_checkpoint` per chunk | none (M9/Q9 of the perf week measured 2.0.0's save) | `bank.save`/`ModelBank.load`/`save_checkpoint` per model at 200k rows; checksum share | P11b |
| 591 `rheon-bank` (public Rust interface) | a thin wrapper over the bank | the bank cases | `bank_via_rheon_bank` (the same frame through `rheon_bank`; it should equal `bank_ewridge_k5`) | P11b |
| 577 `FormulaTarget` S-expression form | bank construction only | — | none: no per-row cost (P11b times one construction) | P11b |

---------------------------------------------------------------------------------------------------

## 2. The known regressions, ranked: the round measures these first

Two units appear below.
- **Linux Ir** is CI's Callgrind count of the 1,000-row block (`.claude/coord/584/rel-budgets/ci-table.txt`).
- **arm64** is the block's wall time from the rel-budgets bisect (`bisect.sh`: `budgettime`, minimum of 5 fresh
  setups, one thread).

"Since 2.0.0" figures come from the release's sign-offs (TRACKER, 2026-12-03). The rank weighs size, certainty and
whether the row is on a default path.

| rank | case(s) | recorded numbers | recorded cause | state | part |
|---|---|---|---|---|---|
| 1 | `bocpd`, `bocpd_full` | **Linux Ir +134.8% / +64.0%** against pre584. arm64 +126.5% / +62.4% (bisect: all of it between 9f50aa107 and a42aeac32). +120.6% / +66.0% since 2.0.0 (signed off). `rss.bocpd_runs.linux` 25.15 → 33.11 MiB (+31.6%, Linux alone; darwin 19.2, windows 17.0) | M16-6 (8d9d78d4c): the warm-up holds the prior's rows to a relative SE of 1/2, so the wider prior keeps more run lengths live on the case's blob stream; each run costs ln/exp (and a 4×4 factor under `full`) a row | raised and signed off; per-row runs not re-measured | **P2** |
| 2 | `glm_k20` | **Linux Ir +89.3%**, arm64 +90.9% (bisect: between 9f50aa107 and a42aeac32). Earlier glm costs, all arm64: exact log-link step +31% / +11% / +2% a row at 4 / 9 / 21 coefficients; second-order term Poisson k=3 +10%, binomial +6-13%; Gamma exact step 108 → 133 ns/row; 581's Tweedie power link +34% at 2 features (x86 never timed); "glm +8-44% ns/row (approved step)" | B1b (5321bb2d7): the fit is re-solved at the row's penalty before scoring, a second factorization of the 21-coefficient system every row under the log link | raised. The user: "glm rank-one update AFTER the release (→ with 586)". Tasks 593 and 607 touch the same path | **P1** |
| 3 | `kalman_ekf_k5`, `_k20`; `kalman_ukf_scalar_k5/_k20`, `_merwe_k5/_k20`; `kalman` | Linux Ir **+45.3%**, +16.0%; UKF +16.0% / +11.6% / +12.9% / +6.5%; linear +4.8%. arm64 +52.7% (ekf_k5) | M1-1: the iterated EKF/UKF step takes Newton steps on the row's curvature until the step reaches the index's rounding (it took one Fisher step); M1 noise estimate; CC5 +0.4-4.9% | raised | **P3** |
| 4 | `bandit` (no instruction case) | arm64 against pre584: LinUCB k=21 **1,102 → 2,846 ns/row (2.6x)**, LinTS 1,578 → 3,302 (2.1x), "1.4-2.6x". The first M7 form was 3x at k=4 and 10x at k=21 (an eigendecomposition per pull) | M7: an exact per-row read under decay. The user took the Cholesky path (B3c; outputs move > 5 ulps). The rank-one eigen update could not hold 5 ulps | raised with a release-notes line, never counted on x86 | **P4** |
| 5 | `ar` | Linux Ir **+23.8%**, arm64 +27.6% (+21.2% at a42aeac32, +11% more at 25ae53c52). B2's report: "ar +18% (noise gate)" | M12 (3898fb900): the Gram's definiteness checked by a Cholesky after every learned row, not only until first definite; the noise gate; CC5 | raised | **P5** |
| 6 | `holt` | Linux Ir **+19.3%** against pre584, **+25.2% since 2.0.0** (signed off at +20.4% as an estimate, then set from CI). arm64 bisect +25.1% (all at 25ae53c52, CC5). holtfix timing: 1 target 14.9 → 17.4 ns/row, 3 targets with misses 30.2 → 31.0 | CC5's per-target weight read and the level-decay skip; 559's horizon buffer and branch (+15.07%), 488's seasonal fields, REG-4/5. Windows: 1.016 allocations a row (rows 1-8 carry their own target weights). 599 is the pending fix (`in_step` flag) | raised. 599 open | **P5** |
| 7 | CC5's spread across models | Linux Ir against pre584: `ewridge_k5` +6.8%, `spectral` +7.9%, `window_ewm_mean_running` +8.0%, `lasso_k20` +6.9%, `pca` +6.4%, `seqtest` +6.1%, `ftrl` +3.1%, `ew_cov_k5` +2.95%, `marginal` +2.9%, `audit_continuous` +2.8%, `bank_seqtest_groups` +2.7%, `window_*` +2.7-5.2%. Since 2.0.0: `ewridge_k5` +12.7%, `bank_ewridge_k5_groups` +10.5%, `deco` +10.8% (signed off). arm64 bisect: `marginal` +17.5% at f062b0e10, then +3.0% after 4bf437a05 took part back | CC5 (f71add18b, merged at 25ae53c52): the step reads its own withheld reason and each target's weight before the row; 4bf437a05 took part back | raised | **P6** (2.0.0 models); each family part for new models |
| 8 | `dependence` | Linux Ir **+19.8%**. B2c/B2d wall time 5.4k → 13.4k → 5.2k ns/row | M14-9 (bin edges re-learned where a margin drifted, checked at the ranks' cadence) and M14-7 (Miller-Madow at Kish's size) | raised | **P8** |
| 9 | `hmm` | Linux Ir +15.3% against pre584 (16% since 2.0.0 at 0b93113c, signed off) | M2 (cd7af8890, 0208f01b8): the prior under `full` targets the pooled within-state covariance, in a factor form; winsorized scales. CI's factor-form oracle tests take 119 min on 3-core macOS runners (task 592) | raised and signed off | **P7** |
| 10 | Linux-only bank memory step | every bank run's Linux peak +1.7 to 3.2 MiB (macOS +0.3, Windows 0) | not pinned. The candidate is the Categorical reason column (P4a-6). It is not the test shards: each standard run is its own child interpreter (memfix) | accepted for 2.1.0; "pinning goes with 586" | **I3** (Linux bisect), P11b |
| 11 | `deco` bounded option | 72k → **811 ns/row** (B2d, 11 ulps) against the ratio default's 215 ns/row (3.8x) | the bounded level by warm-started Newton (M14-6); an option, not the default | built | **P8** |
| 12 | `realized`, `power_variation`, `hawkes`, `expectile_*` | Linux Ir +13.7%, +3.9%, +4.5%, +7.4% / +7.5% | M4-1 (squared weights, Lee-Mykland against t); CC1 (the window at the row's own stamp); M16-8 noise gate; M8 (expectile shares glm's penalty) | raised | P9, P1 |
| 13 | open trade-offs from 583 and 27.6, never timed on x86 | WIN-1 on x86: grouped (100) windowed mean 1.095 / 1.101 across layouts (A30 recovered about 2%). Ledoit-Wolf x1.84-1.94 (OAS x1.32-1.36, fixed x1.20-1.28). MARG-1 1.13x with a window, +38% snapshot memory. HAWKES-7 +3.1% arm64. `expectile_window` about 10 allocations a row. `isotonic` O(n) a row (99 ns → 42 µs on x86 at 10 → 8,000 values) | as recorded in PLAN 27.5 and 27.6 | user trade-offs or follow-ups | P10, P8, P9, P1, P13 |
| — | verify only (fixed before the release) | `hoeffding_tree_classifier` +69% → below pre584 (naive Bayes scored twice a row, fixed). `ddsketch` +20% → +3.3% left after cc742a96b | fixed bit-identically in rel-budgets | confirm on both platforms | P4, P13 |
| — | the wins, to confirm and keep | `sarima` -39%, `tdigest` -62%, `dcc` -14%, `quantile_refit` -6%, `pa` -4%, `bars_*` -3 to -4% (Linux Ir); harmonic variance now faster than pre584 | — | tighten budgets (F) | the family parts |

---------------------------------------------------------------------------------------------------

## 3. The measurement parts

Each part is one model family, about 2-3 hours on the M4. A part has three phases:
1. **C1, count** (Lane C, about 45-60 min): the case proofs, allocations per row, state bytes at the fullest state,
   digests across layouts (the layouts must agree bit for bit), and the Intel artifact rows for its cases.
2. **T, time** (Lane T, about 60-90 min): native ABBA in both layouts with the control, then Instruments CPU
   Counters on `v210` for every case and on the base too for each case the ABBA marks SLOWER or Section 2 lists.
   One Allocations recording where C1 found allocations.
3. **C2, write-up** (no CPU, about 30 min).

Two workers pipeline: while worker A holds the T lock for part N, worker B runs part N+1's C1, then they swap. The T
lane is never idle and never doubled.

Every part writes:
- `.claude/coord/586/results/<ID>.md` in the §5 format, with its raw files beside it as `<ID>.raw.*`;
- one line per finding appended to `.claude/coord/586/findings.md`;
- a tick in `.claude/coord/586/STATUS.md`.

**Suggested workers** (the coordinator decides; memory: pass the effort on every spawn):
- Sonnet, medium, for a measurement part.
- Sonnet, high, for P0 and I0.
- Opus, high, for F, which reads the causes.

### Order, and what runs where

| order | ID | family | lane needs | blocks | est. |
|---|---|---|---|---|---|
| 1 | **P0** | harness, cases, builds, envs (Mac) | builds (Lane C, heavy) | everything on the Mac | 3 h |
| 1 | **I0** | the Intel workflow branch, a proposal for the coordinator (writes YAML and scripts, no local timing) | light | I1-I3 | 2-3 h |
| 2 | P1 | GLM: `glm`, `expectile` | T + C | — | 2.5 h |
| 3 | P2 | change points: `bocpd`, drift detectors, `corrchange`, `seqtest` | T + C | — | 2.5 h |
| 4 | P3 | state space: `kalman` linear, smoother, EKF, UKF, extras | T + C | — | 2.5 h |
| 5 | P4 | decisions and trees: `bandit`, Hoeffding trees, HST, RCF, `krls` | T + C | — | 3 h |
| 6 | P5 | time series: `ar`, `holt`/ETS, `sarima`, `spectral`, `vector_ar` | T + C | — | 3 h |
| 7 | P6 | the 2.0.0 models, v200 against v210 (CC5, 578's REG/COV changes) | T (ABBA-heavy) + C | — | 3 h |
| 8 | P7 | latent classes: `hmm`, `gmm`, `kmeans`, `micro`, `ew_class`, `dist_fit` | T + C | — | 3 h |
| 9 | P8 | multivariate: `dependence`, `deco`, `ew_cov` (shrinkage, raw/loglik, lags), `pca`, `rcov` | T + C | — | 3 h |
| 10 | P9 | volatility and events: `garch` family, `dcc`, `realized`, `power_variation`, `hawkes` | T + C | — | 3 h |
| 11 | P10 | window operators (winbench and Python `with_windows` against Polars) | T + C | — | 3 h |
| 12 | P11a | caps, held rows, embargo, task H, PLAN 600, memory at the fullest state for every kind | C-heavy + T | — | 3 h |
| 13 | P11b | stream and output: merge, checkpoint, refresh, bars, reason column, step-back, prior_from, zero weights, save/load | T + C | — | 3 h |
| 14 | P12a | linear-model features and options (SEs, constraints, QP, conformal, scores, spec tests, 524/525/526/569) | T + C | — | 2.5 h |
| 15 | P12b | Python-level ops and eval (basis, Fourier, classification metrics, DM/GW, interval metrics) | T (Python ABBA) + C | — | 2 h |
| 16 | P13 | sketches and quantiles: `ddsketch`, `tdigest`, `audit` HLL, `isotonic` | T + C | — | 2 h |
| last | **F** | synthesis: the merged index, the ranked table, x86 joined, the fix candidates for the user, budgets to tighten | none | — | 3 h |

**Where each part runs:**
- The M4 runs P0-P13 and F. GitHub's x86 runners run I1-I3, dispatched once by the coordinator after P0's case list
  freezes. They run while the Mac parts run and land in `.claude/coord/586/intel/`.
- Each Mac part copies its cases' Intel rows into its table when they are there. Otherwise it leaves the column
  "pending I1/I2" and F fills it.
- The VM and the cloud sessions are not used (memory: cloud sessions not for critical builds).

### P0: harness, cases and builds (Mac, Lane C; the first part)

1. **Harness.** Take a slot (`scripts/slot.sh take vm-tools/perf-586 143eb1f23`). Write the example
   `crates/rheon-bench/examples/perf586.rs` from three sources:
   - `work/vm-tools/x86-583:vm-tools/stage2-583/abba_583.rs`, which compiles against v2.0.0 and HEAD through
     `rheon_bench`'s public entry points;
   - `.claude/coord/584/rel-budgets/budgettime.rs`;
   - `.claude/coord/perf-harness/src/main.rs`. Its `online_bench::` names predate the rename and are stale; port
     them to `rheon_bench::rheon_budget_*`.

   The harness has five modes:
   - `time <reps> <suite|cases…>` prints the best and p25 ns/row and an output digest, in `ab_583.py`'s `BIN_LINE`
     format;
   - `loop <case> <seconds>` is for Instruments;
   - `allocs <case>` uses a counting `#[global_allocator]`, as `tests/allocations.rs` does, and gives
     calls/row and bytes/row for the block and for the warm-up;
   - `state <case> <rows>` gives the saved state's bytes, the cap and the accountant's figure;
   - `proof <case>` gives the reading `tests/workloads.rs` uses to show that the case reached its path.

   Each new case is `fit(json!({...}), k)` with the case's `Shape`, plus a block function with an unmangled
   `#[inline(never)]` name, so Callgrind's `--toggle-collect` can find it (I1).
2. **Cases.** Add every "needs a case" model-level id from §1a and §1b. Bank, window and Python cases belong to their
   parts' own drivers.
   - Each case must build at `pre584` and `v210`. 2.0.0 cases must build at `v200` too. A spec name that moved
     (589's renames) gets a per-sha spelling in the case table.
   - Print each case's proof.
3. **Builds.** Build 3 shas × 2 layouts, each in its own target dir and with `CARGO_BUILD_JOBS=6`. That is
   `bisect.sh`'s pattern: detached checkout, copy the example in, build.
   - Run `run_x86_583.sh`'s `nm` alignment check on each aligned binary. macOS symbols carry a leading `_`; the
     check already handles it.
   - Write `bin/MANIFEST.md`: sha, flags, rustc version, binary hash.
4. **Python environments.**
   - `venv/v200` holds `rheon==2.0.0` and `venv/v210` holds `rheon==2.1.0`, both from PyPI (the release builds),
     plus numpy for abba.py.
   - Build `aligned` wheels of both shas locally (maturin, `RUSTFLAGS=-C llvm-args=-align-all-functions=6`) into
     `venv/v200a` and `venv/v210a`. These serve the Python-level parts P10-P12b.
5. **Instruments check.**
   - Record one case (`ewridge_k20`) with `polars-cpu-counters` and export it with the ported `counters.py`.
   - Check that the events read cycles, instructions, mispredicts and L1D misses. The perf week's N6 noted that the
     template has no L2 event: say whether one is available and, if so, add a second template (do not change the
     first).
6. **Push.** Push `vm-tools/perf-586` with the harness and the case list only after the coordinator's word, because
   the push triggers I0's workflow. Then delete the slot's target dirs and keep `bin/`.

Output: `results/P0.md`. It holds:
- the manifest;
- the case table: id, spec, shas it builds at, proof, warm-up allocations, block allocations;
- the alignment check;
- the Instruments check.

### Per-family parts P1-P13

Each part has the same metric set:
- **wall** ns/row: min and p25, both layouts, against the base, with the control;
- **instr/row, cycles/row, IPC, mispredicts/row, L1D misses/row**, and the top 8 functions by cycles;
- **allocations/row** and bytes/row;
- **state bytes** at the fullest state, against `max_state_bytes`;
- and from I1/I2: **x86 Ir/row, D1mr/row, Bcm/row**, the top functions, and the ABBA ratios on each runner.

The table below adds what is specific to each part.

| ID | cases (existing + new) | specific to this part | output |
|---|---|---|---|
| P1 | `glm_k20`, `glm_poisson_k4`, `glm_poisson_k9`, `glm_gamma_inverse_k20`, `glm_tweedie15_k20`, `glm_binomial_k20`, `expectile_k20`, `expectile_window`, `scale_glm_by_history_*`, `scale_expectile_by_history_*`; `ewridge_k20` as reference | Factorizations a row, from counters by function (`SpdFactor::of_in` and cholesky share): one or two. The re-solve's share of the row. The 4/9/21 curve of the exact step. `expectile_window`'s allocations and call sites (578j: about 10 a row). Note for F the inputs 593 and 607 need (curvature re-read; `solve_every`) | `results/P1.md` |
| P2 | `bocpd`, `bocpd_full`, `bocpd_nb_hazard`, `bocpd_clock_hazard`, `bocpd_noprune`, `drift_{page_hinkley,cusum,adwin,ddm,eddm,kswin}`, `corrchange_monitor_w2500`, `corrchange_window_w100`, `corrchange_window_clock`, `seqtest` | Runs held per row (mean, p95, max) at pre584 and v210 with `.claude/coord/584/rel-budgets/bocpdprobe.rs`, so that ns per run separates "more runs" from "dearer runs". libm share (ln, exp) as task 419 read it. State bytes at `max_run` and RSS of `rss.bocpd_runs`'s run on macOS | `results/P2.md` |
| P3 | `kalman`, `kalman_prior_loglik_mahal_k20`, `kalman_smooth_k5`, `kalman_smooth_k20`, `kalman_ekf_k5`, `kalman_ekf_k20`, `kalman_ukf_scalar_k5/_k20`, `kalman_ukf_merwe_k5/_k20`; examples `nonlinear_kalman_bench`, `smooth_bench` at both builds | Newton iterations per row in the iterated step (count them with a probe at `v210`; M1-1 runs until the step reaches the index's rounding). The smoother's per-row share (27.4: "the smoother's speedups go to 586"). `take_the_row` and `add_process_noise` shares (V2's x86 profile of 1.5.0) | `results/P3.md` |
| P4 | `bandit_linucb_k4`, `bandit_linucb_k21`, `bandit_thompson_k21`, `bandit_eps_greedy_k21` (decay on and off), `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `htc_at_cap`, `hst`, `rcf`, `krls`, `krls_sliding`; `rls` as reference | Bandit: factorizations a pull; the Philox draws' share. Trees and forests: time per row at the default 256 KiB cap and the state bytes there. Confirm the fix to the classifier's naive Bayes double score on both platforms | `results/P4.md` |
| P5 | `ar`, `ar_h5`, `sarima`, `holt`, `holt_seasonal_add`, `holt_seasonal_mul_damped`, `holt_h5`, `holt_3targets_misses`, `spectral`, `spectral_lombscargle`, `vector_ar` | `ar`: Cholesky calls a row (M12) against the noise gate's share. `holt`: split the +19-25% into CC5 reads, horizons, seasonal and REG-4/5 by reading counters per function. For P5's case `holt_3targets_misses`, record what 599's fix must hold. `holt` and `ar` on the 2.0.0 path too (`holt` was in 2.0.0: base v200) | `results/P5.md` |
| P6 | Every 2.0.0 case not owned by a family part: `ewridge_k5/_k20/_k200/_gram_t10`, `huber_k20*` (4), `sgd`, `sgd_huber`, `sgd_huber_refit`, `pa`, `lasso_k20`, `rls`, `quantile`, `quantile_refit`, `ftrl`, `marginal`, `marginal_bins_huber`, `seqtest`, `kmeans`, `micro`, `deco`, `rcov`, `audit_continuous`, `ew_cov`, `ew_cov_lags`, `ew_class`, `clock_float`, `clock_temporal`, `bank_seqtest*`, `bank_ewridge_k5*`, `bank_ew_cov_wide_t1`, `formula_target_held1k`, `poll_*`; plus `scripts/benchmark.py` and `wide_benchmark.py` through abba.py on `venv/v200` against `venv/v210` (and the aligned pair) | This is 583's Mac question for each model. First read slot 5's `.claude/coord/583/` (`ir_final.txt`, `entries/1_holt.md`…`6_lastrow.md`) and reuse whatever 583 settled. Counters only for cases beyond the control. Each slowdown is attributed to CC5, the 578 REG/COV changes or CLOCK-1 by the bisect columns of `budgets-bisect.txt` | `results/P6.md` |
| P7 | `hmm` (k=4), `hmm_k20`, `hmm_smooth_lag`, `hmm_spherical`, `gmm_diag_k4`, `gmm_full_k4`, `kmeans_fixed_centers`, `micro`, `ew_class`, `ew_class_priors`, `dist_fit_{normal,t,skewt,ged,jsu,nig}` | `hmm` (v200 base): factorizations a row (P2 of the perf week found K a row at about 577 ns each), and the factor-form prior's share. `dist_fit`: the per-row cost of each family (JSU about 62 ns/row after M5b) and the special functions' share | `results/P7.md` |
| P8 | `dependence`, `dep_mi`, `dep_spearman`, `dep_kendall`, `dep_xi`, `dep_decay`, `deco`, `deco_bounded`, `deco_blocks`, `ew_cov_k5`, `ew_cov_lw_k5`, `ew_cov_lw`, `ew_cov_oas`, `ew_cov_fixed_shrink`, `ew_cov_raw_loglik`, `ew_class_lw`, `pca`, `pca_oja`, `pca_ccipca`, `rcov`, `ew_cov_lags` | `dependence`: the share of each measure and how often the re-learn fires (B2d's cadence). `deco_bounded`: Newton iterations per row. LW, OAS and fixed shrinkage against `ew_cov_k5`: the user's open trade-off (27.6) gets numbers on both platforms | `results/P8.md` |
| P9 | `garch`, `garch_egarch`, `garch_gjr`, `garch_aparch`, `garch_skewt`, `garch_figarch`, `garch_start`, `garch_h5`, `scale_garch_by_history_*`, `dcc`, `dcc_margins`, `realized`, `realized_kernel`, `realized_tsrv`, `power_variation`, `hawkes`, `hawkes_window_events10`, `scale_hawkes_by_history_*` | The cost of FIGARCH's O(M) lag pass. The start's cost (one-off, not per row). `realized`'s CC1 read and `pow` calls (499's follow-up: "non-integer powers calling `pow` three times per target per row"). HAWKES-7's x86 timing (owed since 27.5) | `results/P9.md` |
| P10 | `window_*` budget cases (8); winbench over B (backward windowed), F (`WB_REVERSE=1`) and R (running), at 1, 100 and 10,000 keys, with the new opsets (P10 adds `rq`, `rank`, `adjust`, `extrema`, `moments` to winbench in the scratch branch only: a rebuild window); `ewm_profile`; `invert` + local regression; `run_length`, `clock_step`, `clock_drift`, `clock_lag`; `cross_*` and `stl`/`mstl` through Python `with_windows` (abba.py) against Polars' `rolling_*_by` / `ewm_mean_by` where Polars has the operator | Use task 443's matrix method and verdict rule. WIN-1 at 100 groups, both layouts. The decay-memo hit rate. MSTL's time per emission | `results/P10.md` |
| P11a | `scale_bank_by_embargo_*`, `scale_bank_by_label_clock_*`, `formula_target_held1k`, `bank_embargo_near_bound`, `bank_held_walk_1000g`, `bank_caps_default`, `bank_total_cap`; taskH-timing's driver (embargo 5000 + 8 MiB + `max_held_rows` 6000) | Count `held_row_bytes()` calls per chunk per group (PLAN 600 says several) and their share. How often the pre-pass copy replays near the bound, and its cost (task H: about 2x). **Memory at the fullest state for every kind**: run each model case in `state` mode to its fullest and tabulate state bytes against the default cap (CC9: from T = 1 GiB) and the ceiling. RowPlan bytes per held row | `results/P11a.md` |
| P11b | `bars_volume*`, `scale_refresh_by_*`, `poll_*`, `bank_prior_from`, `bank_zero_weight_10pct`, `bank_null_target_10pct`, `bank_step_back_skip`, `bank_skip_learned_equal_clock`, `bank_via_rheon_bank`; Python (abba.py, v200 against v210 where the surface existed): `rp.stream.merge` of 2 and 8 streams, `save_checkpoint`/`load_checkpoint` per chunk, `bank.save`/`ModelBank.load` at 200k rows per model (the checksum's share), `with_windows` close/watermarks, the output conversion of `withheld_reason` (Enum at v200, Categorical at v210: ns/row and `estimated_size`), the one-row `fit_predict` call (Q1: 62 µs at 1.5.0) | macOS peak RSS of the bank runs that CI's memory budgets measure, at v200, pre584 and v210 (the +0.3 MiB side of item 10). Time one `FormulaTarget` construction | `results/P11b.md` |
| P12a | `ewridge_hc3_k20`, `huber_se_k20`, `quantile_hs_se_k20`, `ewridge_cluster_se`, `ewridge_scores_k20`, `ewridge_conformal_multi`, `ewridge_constraints_k20`, `rls_constraints`, `ewridge_qp_bounds_k20`, `ewridge_arch_lm`, `ewridge_white`, `ewridge_influence`, `ewridge_evidence`, `lasso_positive`, `lasso_window`, `huber_tukey`, `pa_averaged`, `sgd_l1`, `ftrl_standardize`; each beside its plain case | Cost over the plain case in ns/row, as the perf week's N2 option table did (ewridge k=20 base, "costs over base"). The QP's active-set iterations per row | `results/P12a.md` |
| P12b | Python: `bspline`, `natural_spline`, `hinge`, `interactions`, `fourier`, `calendar_fourier`, `norm_cdf`, `tick_sign`, `increment` against the same arithmetic written in plain Polars; `rp.eval.classification_metrics`, `reliability_bins`, `interval_metrics`, `diebold_mariano` (HLN), `giacomini_white`, `clark_west`, `mean_seqtest` at 1M and 4M rows, on a frame and on a scan | rows/s and peak memory per call (the perf week's M8 method). These are expression and eval surfaces, so "per row" is per call row | `results/P12b.md` |
| P13 | `ddsketch`, `ddsketch_at_cap`, `tdigest`, `audit_continuous`, `audit_hll`, `audit_hll_window_rows`, `audit_hll_window_clock`, `isotonic`, `isotonic_values_{100,1000,8000}` | Confirm `ddsketch`'s fix (cc742a96b). `isotonic`'s growth with distinct values (573: arm64 0.1 → 16 µs), and the cap's refusal point (605 is open). HLL's per-row cost per column | `results/P13.md` |
| F | all of the above + `intel/` | Merge into `results/INDEX.md` in the perf week's Z2 format, joining the x86 columns. Rank every finding. Mark "counts" (both layouts) and "platform worse". Write the candidate fixes, each with its expected gain, the bit-identity test that would hold it, and which tasks (593, 599, 600, 607) it meets. Then propose a Budgets measuring dispatch at v210 and `scripts/budgets.py apply` for every case under its budget. The coordinator applies; the user plans the fixes | `results/INDEX.md`, `FIXES-FOR-USER.md` |

**The first two parts to start:**
- **P0** (Mac). Every Mac part needs its binaries and cases.
- **I0** (the Intel workflow branch). The x86 numbers take longest to come back, so its runs should start as soon as
  P0 pushes the case list.

**The first timing part after them:** P1, `glm` (the regressions ranked 1 and 2 are P2 and P1; P1 goes first because
its cause is already pinned to one commit and its fix is already on the user's list). P2's count phase runs beside it.

---------------------------------------------------------------------------------------------------

## 4. The Intel side, without the VM

### What exists

| tool | what it gives | what it lacks for this round |
|---|---|---|
| `.github/workflows/budgets.yml` (push, PR, `workflow_dispatch` with `measure`) | Callgrind instructions (gungraun 0.20.0, toolchain 1.99.1, ubuntu-24.04, faketime, one thread) of every instruction case's 1,000-row block, run twice; `first.json`, `second.json`, `measured.json` as artifacts. A release attaches `budgets-baseline.json` (2.0.0's and 2.1.0's exist) | no cache or branch simulation; no per-function profile; HEAD only (the baselines are the releases' JSONs); only the budget cases, so none of the about 90 new cases in §1 |
| `.github/workflows/vm-checks.yml` (`workflow_dispatch`: ref, base, layouts default, aligned, v3) | x86-64 release wheels of a branch and its base in each layout, as artifacts; output digests; tests natively and under `qemu-x86_64 -cpu` | no timing, no counters |
| `.github/workflows/benchmark.yml` | `scripts/benchmark.py` and `scaling_bench.py` on `ubuntu-latest` | one build, no base, no control, no layouts |
| `work/vm-tools/x86-583` (`x86-bench-583.yml`, push-triggered; `vm-tools/stage2-583/{run_x86_583.sh, ab_583.py, abba_583.rs}`) | native ABBA of v2.0.0 against HEAD in both layouts with an identical-binary control and an `nm` alignment check; Python-wheel ABBA of `benchmark.py` and `wide_benchmark.py`; `lscpu`; wheel size | run 46155207249 was **cancelled after 13 h 44 min**: one job did everything, including the Python wheels. Not the new cases, not pre584. No counters |
| `origin/vm-tools-abba` (`vm-tools/abba/abba.py`) | Python-wheel ABBA with control and a two-layout `combine` | — |
| `.github/workflows/release.yml` | already uses a `macos-15-intel` runner (macos-13 left the hosted pool), so an **Intel** CPU is available on GitHub | — |

### What I0 adds: a proposal

The branch is `vm-tools/perf-586`; the coordinator decides whether to push it. The workflow is
`.github/workflows/perf-586.yml`.
- **Trigger:** `on: push: branches: [vm-tools/perf-586]`, as x86-583 had it. A `workflow_dispatch` works only for a
  workflow on the default branch, and this one must not go to main.
- **Scripts** go in `vm-tools/perf-586/`. They reuse `run_x86_583.sh`'s build-and-align steps.
- **Every job** pins `ubuntu-24.04`, not `-latest`: memory "CI ubuntu-26.04 runner change" (tmpfs /tmp quota,
  sudo-rs). Every job logs `lscpu` (or `sysctl machdep.cpu.brand_string`) and the load per round.
- **Shards:** each job is cut into case groups so that no job nears its timeout, which is the x86-583 lesson.
- **Separation:** no Python wheels share a job with native timing.

1. **I1, the counts** (`ubuntu-24.04`; matrix: sha ∈ {v200, pre584, v210} × 4 case shards). Build `perf586` at each
   sha. 2.0.0 cases run at v200; all cases run at pre584 and v210. Then per case:
   - **The run:** `valgrind --tool=callgrind --collect-atstart=no --toggle-collect=<the case's block function>
     --cache-sim=yes --branch-sim=yes`, under `RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1` and faketime, with
     budgets.yml's env.
   - **The counters it reports per row:** Ir, D1mr, D1mw, DLmr, Bc, Bcm, Bi and Bim.
   - **The profiles:** `callgrind_annotate --inclusive=no` and `--inclusive=yes`, top 10.
   - **The cache model:** the simulated cache is whatever the runner's CPU reports. It is logged, and only
     same-job ratios between shas are read. The branch simulator is a model too, so only its relative changes are
     read.
   - **Calibration:** the Ir of each budget case must equal `measured.json` from a `measure=true` Budgets run at
     v210, or be explained.
   - **Allocations:** optionally `valgrind --tool=dhat` on the cases where P-parts found allocations a row, giving
     allocations per row and the top 3 sites under glibc.
2. **I2, the x86 time** (matrix: runner ∈ {`ubuntu-24.04`, `macos-15-intel`} × replica ∈ {1, 2}). Build the three
   shas × two layouts and run the alignment check. Then:
   - Run `ab_583.py --mode bin`: v200 against v210 on the 2.0.0 cases and pre584 against v210 on the new ones, with
     the identical-binary control, 6 rounds × 5 setups, and an absolute ns/row at v210.
   - `ubuntu-24.04` may land on AMD EPYC rather than Intel Xeon, so every figure is labelled with the CPU model it ran
     on. `macos-15-intel` is the real-Intel leg.
   - On x86 a slowdown counts only if both replicas and both layouts are beyond their controls.
   - **perf stat:** a step probes `perf stat -e cycles,instructions,branch-misses,L1-dcache-load-misses true` after
     `sudo sysctl kernel.perf_event_paranoid=-1`. GitHub's virtual machines usually expose no PMU. If the probe
     succeeds, run per case on the harness's `loop` mode. Otherwise record "unavailable"; the cache and branch
     figures then come from I1's simulation alone, and the Mac's Instruments counters are the real-hardware ones.
   - Optionally add a `windows-2022` leg, a deployment target, for time only.
3. **I3, the Linux bank memory step** (`ubuntu-24.04`). Build release wheels at the 584 merge line, from
   `budgets-bisect.txt`'s columns: 3d174eac1, 9f50aa107, a42aeac32, d14470add, 25ae53c52, f062b0e10, 1ecbf8966,
   4bf437a05, e76502a61, 14b9f6c7c and 143eb1f23. That is a matrix over shas, one wheel per job, at about 6-7 min per
   build.
   - Run each `rss.*` standard run from `tests/test_budgets_memory.py` three times in its own child interpreter and
     read the peak RSS.
   - At the two shas around the step, run `valgrind --tool=massif` on one bank run and diff the peaks with
     `ms_print`, to name the allocation site. The candidate is P4a-6's global Categorical, polars' string cache under
     glibc.
   - Confirm that `rss.bocpd_runs.linux`'s +31.6% is the same step plus M16-6's live runs, or something else.

**Outputs:** the artifacts `perf586-counts-<sha>-<shard>`, `perf586-time-<runner>-<replica>` and `perf586-rss`.

**The coordinator's steps:**
1. Push the branch. The push triggers the runs.
2. Read every workflow (memory: check every workflow after a push).
3. `gh run download` into `.claude/coord/586/intel/`.

A Mac Lane-C worker converts the artifacts to one table per case (`intel/TABLE.md`). The parts read it.

---------------------------------------------------------------------------------------------------

## 5. Output format (each `results/<ID>.md`, and F's merged index)

Each results file starts with:
- part ID, date, shas, machine (M4 Pro; x86 runner CPU models from I2);
- load before and after each timed block, and the exact commands;
- for each case, its proof that it reached its path.

Then **one ranked findings table per model**. Rows are ranked by the slowdown that counts, then by absolute cost.

| rank | case | what the row does | arm64 ns/row v210 (default / aligned) | vs base, ratio (control), default / aligned | counts? | instr/row (vs base) | IPC | mispredicts/row (% of cycles at 14 each) | L1D misses/row | allocs/row (bytes) | state bytes at fullest / cap | x86 Ir/row (vs base) | x86 D1mr / Bcm per row | x86 ratio, ubuntu / macos-intel, default / aligned (control) | top functions (% cycles) | verdict | cause, read from the counters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

**Verdict codes** follow task 443's rule:
- **i** (instruction-bound): IPC ≥ 5.5, under 5 L1D misses a row, under 12% of cycles lost to mispredicts.
- **i/l**: IPC 4 to 5.5.
- **br**: mispredicts cost 12% of cycles or more.
- **mem**: 15 or more L1D misses a row, or 5 or more with IPC under 4.5.
- **alloc**: any allocation on a row that should keep its buffers.
- **libm**: libm over 30% of cycles (bocpd's precedent).
- **solve**: factorization over 40%.

**The cause** says what changed between the two builds' counters. Examples: "+1 Cholesky a row: `SpdFactor::of_in`
+38% of cycles, instructions +89%"; "+2.1x runs held, ns per run unchanged". It is a fact read from the counters and
the code, never a proposal.

After the table:
- **Observations**, measured facts only (the three costliest cases, anything 2x off its neighbours, any spread over 5%);
- **Open questions**;
- **Contradictions** with earlier numbers (the perf week's section 15 did this).

`findings.md` takes one line per finding: `<ID> | <case> | <metric> | <number> | <what looks off, one clause>`.

**F's `results/INDEX.md`** has:
- §1, the largest costs found;
- §2, the families, one table each in the format above;
- the platform table (arm64 against x86, both layouts);
- noise (the controls' spreads);
- contradictions;
- the budgets to tighten.

**F's `FIXES-FOR-USER.md`** ranks the candidate fixes. Each gives:
- the evidence and the expected gain on each platform;
- the bit-identity test that would hold it, or the ulps it would move (a move over 5 ulps is settled by oracle first);
- its memory cost (memory: measure cost before deciding);
- the open task it meets (593, 599, 600, 607).

Nothing is built until the user has planned the fixes.
