<!-- kind: record -->
# DELEGATION-2026-12-06

The user, 2026-12-06: "We can get another agent to do a large fraction of these tasks. Delegate half of them to
another agent, push the instructions on a branch that the other agent will push changes to. You will not communicate
with the other agent in the mean time, you will delegate and get the results later."

This record is the whole brief for that agent. **The coordinator will not answer questions while you work**: where a
task needs a decision that is not yours (section 4), write the question in section 6 of this file, do the parts that do
not depend on it, and go on to the next task. The coordinator reads this branch when you are done.

Roles: **the user** owns the project and decides. **The coordinator** is the session that merges waves onto `main`,
runs the full gate and pushes `main`; it is merging a large wave of its own in parallel with you (section 5). **You**
are the delegated agent: you work only on this branch.

## 1. The branch and the base

- Branch: `delegate/2026-12-06` on the remote `rheon` (`https://github.com/rheon-dev/rheon.git`). Push your commits
  here and nowhere else. Never push `main`, never merge `main` into this branch, never open a release or tag.
- Base: `143eb1f23` = `rheon/main` = the v2.1.0 release. If your checkout has a local `main` of its own, do not trust
  it (on the user's Mac the root checkout's local `main` is a stale pre-rename line, 9c1968341); use `rheon/main`.
- One commit per task, its message starting `PLAN <n>: ` (CLAUDE.md rule 7). Tick the task in `docs/PLAN.md` in the
  same commit when it is complete; a part-done task stays unticked and section 6 says what is left.
- Push after each task that passes its checks (section 3), so the work is never only local.

## 2. Read first

CLAUDE.md in full (hard rules 1-9, bounded state, the libm rule, no row counts as fixes, the output-move yardstick,
budgets and oracles only tighten, the Linking rules 10-13, the Style rules, "no reader-facing doc references the
plan"); `docs/TESTING.md`; `docs/records/AGENT-WORKFLOW.md`; `docs/EXTENDING.md` (every place a new model touches);
and each task's entry in `docs/PLAN.md` (sections 4 and 7 below list them; the entries for 614-621 and 668 are not in
this base's PLAN, so section 7 copies them word for word).

## 3. How to work

- Iterate with `scripts/quick.sh`; before each push run `scripts/quick.sh --base 143eb1f23 --extended` and the lints:
  `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -D warnings`, `uv run ruff format --check`,
  `uv run ruff check`, `uv run mypy`, and the Sphinx build with `-W` when docstrings change. Never `scripts/gate.sh`
  (only the coordinator runs the full gate, on the exact sha it pushes to `main`). Never pipe a test run into
  `head`/`tail` while it runs.
- No local `cargo mutants`: CI's changed-lines pass is the check.
- If you run on the user's Mac: at most two building processes, each with `CARGO_BUILD_JOBS=6`, `GATE_WORKERS=4`,
  `RUST_TEST_THREADS=6`, pytest `-n 4`; check `uptime` first; coordination files go in `.claude/coord/`, never `/tmp`;
  take a slot with `POLARS_ONLINE_SLOTS=7 scripts/slot.sh take delegate/2026-12-06 rheon/main` and give it back when
  done. Never a bare `git stash` (the stack is shared): use WIP commits.
- **Fixes**: a failing test first (on 143eb1f23), then the fix. Test both sides of every threshold. No fixed row
  counts: guard by the condition (convergence, conditioning, the estimate's uncertainty) and withhold with a reason.
- **Oracles**: a third-party library wherever one computes the quantity (scikit-learn, scipy, statsmodels in Python;
  `crate::oracle` in Rust tests). A fix that moves outputs past 5 ulps is settled by an oracle first.
- **What moves**: show ordinary streams bit-identical to 2.1.0 with `scripts/compare_release.py --against 2.1.0`.
  Each CHANGELOG `[Unreleased]` entry that moves outputs ends with a `Moves:` clause whose backticked field patterns
  come first (the grammar `compare_release.py` parses), then the conditions in prose.
- **Cost**: a change to a per-row path, a layout or a default carries its measured speed (release build, old and new
  interleaved with an identical-binary control, the machine's load logged) and its memory (bytes as a function of k,
  groups and window). A slowdown counts only if it holds in both the default and a 64-byte-aligned function layout.
- **Docs**: docstrings state the math; no reader-facing doc, docstring or error message cites the plan, a task
  number, a review or a record.

## 4. What is not yours to decide: write it in section 6 and move on

- **Any relaxation of rule 5's frozen-fixture checks** (a previous schema's state that cannot load, continue to the bit
  and re-save as the current fixture's bytes). Exceptions 1-44 are on this base; the coordinator's wave adds 45-50.
  Write the case, the measured gap and the options (switch with a seeded loader, or keep the old rule for old states).
- **Rule 5 layout changes are allowed** under the normal rule: on this branch bump `SCHEMA_VERSION` 72 -> 73 **once**,
  copy the current fixture sets to `v72/`, add one loader step per change, regenerate the current sets and add a case
  that freezes each new form. The coordinator's wave also bumps to 73; it will fold your steps into its single 72
  loader at the merge, so keep each step self-contained and name it after its task.
- A growth of state above the current caps (CLAUDE.md, "State stays bounded"); a new statically linked library (rule
  12); a real loss of accuracy between about 1e-3 and 0.1 of a standard error; a change to a default the user set; any
  `.github/workflows` change (write the proposed diff in section 6 instead). Taste questions in a public API name
  follow "match Polars' API" where Polars has the concept; otherwise propose in section 6.

## 5. What the coordinator is doing at the same time (do not touch)

Its wave holds, on local branches: the 2026-12-05 review's tasks 625-658 and 677-682 (bank priors and caps, `merge`
and `with_windows` crashes, `kalman`, UKF, `glm` multi-target, `expectile`, `gmm`, `spectral`, `hawkes`, `pca`,
`ew_cov` Ledoit-Wolf, `quantile`'s warm-up, `krls`, the GBDT FFI, the numeric range of weights and float clocks,
`label_clock` learned positions), 613, 622-624, and the new window option `ties=` and operators `rp.ops.active_time`
and `rp.ops.in_periods` (675, 676). It keeps the performance tasks 586, 545, 659-666 and 681; 592, 595, 600, 601,
607 and 611 (they overlap its branches); the windows-and-times family 667 and 669-672; 543, 532, 533, 536 and 570
(waiting on the user); and the new-model families 485 and 494. Expect merge conflicts in CHANGELOG, PLAN and the
fixture registries; that is the coordinator's to resolve. Keep your changes out of the files those tasks name where
you can, and say in section 6 where you could not.

## 6. Results (yours to fill, one block per task)

For each task: status (done / part / not started / blocked), commits, what moves (and the `compare_release` result),
oracle numbers, measured cost, fixtures and schema steps, what is left, and questions for the coordinator or the user.

<!-- results start here -->

### Section 8.1 — PLAN 586 Intel side (`I1`, `I2`, `I3`)

- **Status:** `done` — **I3** (`cfca9c77b`), **I2** (`a2b55b942`, `1cb7f9e07`), and **I1 + `intel/TABLE.md`** (this commit) all complete and pushed. No product code changed (PLAN 586 rule 0.1).
- **Host:** `AMD EPYC 9B14` (x86-64, 4 vCPUs / 2 cores x 2 threads, 64 KiB L1d/L1i, 2 MiB L2, 32 MiB L3, KVM), `Linux-7.0.0-1018-gcp-x86_64-with-glibc2.39`, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `lld 18.1.3`, `valgrind 3.22.0`, `libfaketime 0.9.10`. All builds and runs capped to `<= 2` vCPUs (`taskset -c 0,1 nice -n 10`) and `< 7.5 GiB` RAM.
- **I1 — Native x86-64 Callgrind counts (all 247 frozen cases, 590 runs, 0 unexpected errors):**
  - Full report & machine-readable data: `vm-tools/delegation-2026-12-06/intel/I1.md` and `vm-tools/delegation-2026-12-06/intel/i1_counts.json` (`110 KB`).
  - Coverage: `v200` `96/96` ok (`386.8 s`), `pre584` `243/247` ok + `4` expected refused (`deco_bounded`, `huber_se_k20`, `quantile_hs_se_k20`, `ewridge_cluster_se`, `1,655.6 s`), `v210` `247/247` ok (`1,368.0 s`, load `3.12 4.65 4.57 -> 2.68 2.44 2.87`; deterministic simulation).
  - Simulated cache (`desc:`): `I1/D1 32768 B, 64 B, 8-way`, `LL 536870912 B, 64 B, 2-way` (KVM CPUID); read as same-machine `base -> v210` ratios per PLAN 586 section 4.
  - **Calibration against `budgets.toml`:** `86/86` non-poll instruction budget cases match within `+-1.89%` (min `-1.41%`, median `+0.04%`, max `+1.89%`; `64/86` within `+-0.5%`). The two poll cases (`poll_plain_12` `-65.5%`, `poll_arrow_12` `-69.1%`) are lower under Callgrind because `perf586.rs:1605` omits `pool.install(...)` (unlike `benches/instructions.rs:178`), so `--toggle-collect=rheon_budget_poll_rows` counts main-thread framing only; I2 wall time measures both threads.
  - **Open questions settled from arm64 P-parts:**
    - P5 contradiction #44 (`holt` since 2.0.0): x86 `Ir` is `535.0 -> 587.0 -> 670.0` (`+25.2%` vs v200, `+14.1%` vs pre584), matching CI; `v200` arm64 (`442`) had tighter codegen, yet x86 wall time regresses more (`1.51x` vs `1.37x`).
    - P7 `dist_fit_ged` (`libm::pow` vs glibc `pow`): on Linux x86, `libm::pow` reduces `Ir` `-1.3%` (`62,142 -> 61,354`) while raising `Bcm` `+7.8%` (`100.8 -> 108.7/row`) and time `+5.6%` (`1.055/1.057`, half of macOS arm64's `1.114/1.112`).
    - P9 `garch` allocator & `HAWKES-7`: `garch` adds `+185 Ir/row` (`4,279 -> 4,464`, matching arm64 `+192`), with top-3 glibc allocator self functions (`_int_free` `10.3%`, `malloc` `7.1%`, `free` `5.0%`) at `>= 22.4%` of `Ir` (confirming P9's ~30% Linux estimate vs macOS 67.5%); `hawkes` is `1.037 / 1.044` SLOWER both layouts (`Ir +4.5%`), while `hawkes_window_events10` and `scale_hawkes_*` are level.
    - P8 PLAN 27.6 shrinkage ratios on x86 (`v210` wall time / `Ir` vs plain): `ew_cov_lw_k5` `1.68-1.69x / 1.81x` (arm64 `1.86-1.91x`), `ew_cov_oas` `1.32x / 1.38x`, `ew_cov_fixed_shrink` `1.19-1.20x / 1.25x`, `ew_cov_lw` (`k=20`) `1.53-1.54x / 1.68x` (+14 pp dearer relatively than arm64's `1.38-1.40x`), `ew_class_lw` `1.14-1.15x / 1.15x`.
    - P4 `hoeffding_tree_classifier` naive-Bayes fix confirmed on x86 (`-23.8% Ir`, `0.764 / 0.762` FASTER both).
    - P13 (arm64 P13 not attached): `tdigest` `-62.0% Ir` (`0.480 / 0.463` FASTER both); `ddsketch_at_cap` `+14.0% Ir` (`Bcm` 2.6x); `isotonic_values_{100,1000,6000}` `0.42 / 2.83 / 15.83 us/row` (`6.1k / 43.8k / 367.3k Ir`); `isotonic_values_8000` (refused at cap) `+44.2% Ir`, `1.461 / 1.473` SLOWER both.
- **I2 — Native x86-64 ABBA timing (both layouts, 205 timed cases + 4 `v210`-only):**
  - Full report & machine-readable data: `vm-tools/delegation-2026-12-06/intel/I2.md` and `vm-tools/delegation-2026-12-06/intel/i2_both_layouts.json`.
  - Built all 6 release binaries (`{v200,pre584,v210}.{default,aligned}`) with `rustc 1.99.1` and `lld`; 64-byte alignment verified (`0` misaligned `rheon` functions across all 3 aligned binaries: `7,362` / `13,964` / `14,762`, vs `11,161 / 14,769` unaligned in `v210.default`).
  - Hardware `perf stat`: unavailable (`kernel.perf_event_paranoid = 4`, left unmodified per policy); counts come from I1 Callgrind.
  - Interleaved ABBA (`6 rounds x 10 reps`, `default r1/r2` at load `1.1-2.3`, `aligned r1..r4` at load `1.2-4.5`, plus `12 rounds x 15 reps` focused tie-breaker on 29 borderline cases):
    - **`v200 -> v210` (56 cases):** `19` SLOWER in both layouts (all `19` strict best-replica both layouts), `8` FASTER in both layouts, `4` one-layout-only, `25` level. Largest slowdowns: `bocpd` `2.11 / 2.07`, `bocpd_full` `1.61 / 1.63`, `holt` `1.51 / 1.52`, `hmm` `1.37 / 1.42`, `bank_seqtest_groups` `1.29 / 1.25`, `bank_ewridge_k5_groups` `1.12 / 1.26`, `ewridge_k5` `1.13 / 1.14`, `seqtest` `1.11 / 1.11`, `scale_bank_by_label_clock_small` `1.15 / 1.11`, `scale_bank_by_embargo_small` `1.17 / 1.08`, `ftrl` `1.09 / 1.09`, `deco` `1.07 / 1.11`, `lasso_k20` `1.07 / 1.10`. Largest wins: `window_ewm_sum_w10k` `0.81 / 0.81`, `window_ewm_mean_w10k` `0.83 / 0.83`, `corrchange_window_w100` `0.88 / 0.88`, `ewridge_k200` `0.92 / 0.89`, `ew_class` `0.91 / 0.93`.
    - **`pre584 -> v210` (145 runnable + 4 `v210`-only):** `56` SLOWER in both layouts (`52` strict best-replica), `8` FASTER in both layouts, `18` one-layout-only, `63` level. Largest slowdowns: `bandit_eps_greedy_k21` `4.18 / 4.13`, `bandit_linucb_k21` `2.64 / 2.60`, `glm_poisson_k4` `2.36 / 2.28`, `bandit_thompson_k21` `2.13 / 2.13`, `bocpd_clock_hazard` `2.10 / 2.08`, `scale_glm_by_history_large` `2.09 / 2.03`, `bandit_eps_greedy_k21_nodecay` `2.07 / 2.03`, `glm_poisson_k9` `2.04 / 2.00`, `bocpd_nb_hazard` `1.98 / 1.98`, `glm_k20` `1.96 / 1.94`, `kalman_ekf_k5` `1.88 / 1.98`, `dist_fit_jsu` `1.67 / 1.67`, `holt_seasonal_mul_damped` `1.57 / 1.57`, `hmm_k20` `1.47 / 1.46`, `htc_at_cap` `1.39 / 1.40`. Largest wins: `tdigest` `0.48 / 0.46`, `ewridge_conformal_multi` `0.49 / 0.48`, `sarima` `0.57 / 0.58`, `dist_fit_nig` `0.72 / 0.72`, `hoeffding_tree_classifier` `0.76 / 0.76`, `dcc` `0.77 / 0.78`, `dcc_margins` `0.91 / 0.90`.
- **Cross-platform table (`vm-tools/delegation-2026-12-06/intel/TABLE.md`, all 247 cases, P-parts' format):**
  - Across `190` cases timed on both arm64 (`P1..P12a`) and x86 (`I2`), **`34` are marked `platform worse`** (`23` verdict disagreements where x86 counts SLOWER in both layouts while arm64 was level/one-layout/FASTER; `9` magnitude disagreements `>= 8 pp` worse on x86; `2` wins lost on x86), **`19` `platform better`**, and `6` `agree (wide ctl)`.
  - Headline **`platform worse`** cases for Part F:
    - `holt_seasonal_add`: arm64 `1.021 / 1.014` level (+21.6% instr hidden under `fmod`), x86 **`1.229 / 1.220` SLOWER both** (`Ir +21.5%`).
    - `formula_target_held1k`: arm64 `0.973 / 0.961` level/aligned FASTER, x86 **`1.074 / 1.073` SLOWER both** (`Ir +1.1%`, **`D1mr +23.0%`** `58.6 -> 72.2` from `RowPlan` 128 -> 144 B).
    - `bandit_eps_greedy_k21`: x86 **`4.183 / 4.128`** vs arm64 `3.829 / 3.846` (`+32 pp`, `Bcm` 18.3x `80 -> 1,467/row`).
    - `bocpd_clock_hazard` (`2.096/2.075` vs `1.881/1.879`, `+21 pp`), `bocpd` (`2.108/2.071` vs `1.988/1.963`, `+11 pp`), `bocpd_nb_hazard` (`1.984/1.983` vs `1.850/1.911`, `+10 pp`).
    - `holt_seasonal_mul_damped` (`1.568/1.573` vs `1.453/1.383`, `+15 pp`, `Bcm` 1.8x), `holt` (`1.511/1.515` vs `1.370/1.370`, `+14 pp`).
    - `bank_seqtest_groups` (`1.290/1.246` vs `1.124/1.134`, `+14 pp`, `D1mr +27%`, `Bcm +35%`).
    - `hmm` (`1.374/1.422` vs `1.300/1.318`, `+9 pp`, `Bcm` 1.9x), `glm_poisson_k4` (`2.360/2.280` vs `2.232/2.237`, `+9 pp`).
    - `pa` (win lost: arm64 `0.865/0.859` FASTER vs x86 `0.987/0.969` level, `Bcm` 2.5x `2.0 -> 5.0`), `quantile` (win smaller/level: `0.982/0.977` vs `0.959/0.966`).
    - Remaining verdict-worse cases (SLOWER both on x86, level/one-layout on arm64): `lasso_window` (`1.093/1.063`, `Ir +6.3%`, `Bcm +13%`), `lasso_positive` (`1.073/1.093`), `hmm_smooth_lag` (`1.064/1.044`), `garch_h5` (`1.078/1.071`), `scale_bank_by_embargo_small` (`1.169/1.083`), `seqtest` (`1.110/1.114`, `Bcm` 3x), `pca_ccipca` (`1.099/1.094`), `holt_h5` (`1.094/1.094`), `vector_ar` (`1.077/1.070`), `spectral` (`1.076/1.070`), `spectral_lombscargle` (`1.050/1.038`), `power_variation` (`1.066/1.049`), `ew_cov_oas` (`1.049/1.051`), `ew_cov_fixed_shrink` (`1.033/1.033`), `marginal` (`1.041/1.048`), `kalman` (`1.038/1.052`), `hawkes` (`1.037/1.044`), `dep_xi` (`1.042/1.037`), `dep_mi` (`1.039/1.038`), `sgd_huber_refit` (`1.033/1.037`), `glm_gamma_inverse_k20` (`1.035/1.035`).
  - Notable **`platform better`** cases: `bandit_linucb_k4_nodecay` (x86 `0.957/0.957` FASTER both despite `Ir +37.4%` vs arm64 `1.115/1.089` level), `ewridge_conformal_multi` (`0.489/0.484` vs `0.713/0.689`), `ewridge_hc2_k20` (x86 `1.019/1.023` level, `Ir +0.0%` vs arm64 `1.052/1.046` SLOWER), `expectile_window` (`1.054/1.054` vs `1.193/1.123`), `kalman_ekf_k5` (`1.879/1.982` vs `2.156/2.260`), `dist_fit_ged` (`1.055/1.057` vs `1.114/1.112`).
- **I3 — Linux bank memory step (`1ecbf8966`, merge `cc-A`):**
  - Full report: `vm-tools/delegation-2026-12-06/intel/I3.md` (load `3.03 2.56 2.92` -> `2.92 2.72 2.94`, 3 repeats cold + warmed-first + staged + stripped `.so` control + symbolized Massif + Callgrind site diff).
  - **Root cause nailed:** **100% clean file-backed executable code pages (`RssFile`) in `_rheon.abi3.so (r-xp)`, zero anonymous heap growth (`RssAnon`).**
    - `r18` (`f062b0e10`, before `cc-A`) -> `r19` (`1ecbf8966`, merge `cc-A`), cold peak medians (MiB over baseline):
      - `bocpd_runs`: `23.43 -> 26.46` (`RssAnon 11.20 -> 10.98`, **`RssFile 12.22 -> 15.47, +3.25`**, `_rheon (r-xp) +3.13`)
      - `ew_cov_wide`: `418.70 -> 422.03` (`RssAnon 406.61 -> 406.66`, **`RssFile 12.09 -> 15.37, +3.28`**, `_rheon (r-xp) +3.23`)
      - `ewridge_10_targets`: `123.63 -> 127.52` (`RssAnon 110.29 -> 110.48`, **`RssFile 13.37 -> 17.07, +3.70`**, `_rheon (r-xp) +3.65`)
      - `ewridge_window`: `203.05 -> 210.79` (**`RssFile 14.38 -> 17.79, +3.41`**, `_rheon (r-xp) +3.36`)
    - Stripped `.so` control (`100 MiB`, matching shipped wheels): identical step (`bocpd_runs` `+3.48 MiB` `RssFile`, `ewridge_10_targets` `+3.96 MiB` `RssFile`).
    - Warmed-first control (one untimed `fit_predict` before baseline): `delta RssFile = 0.00 MiB` at every sha (`pre584`, `r18`, `r19`, `v210`) and every case; `warm RssAnon` shows zero step.
    - Symbolized heap-only Massif (`bocpd_runs`, `PYTHONMALLOC=malloc`, no `--pages-as-heap`): `28.635 -> 28.645 MiB` (`+0.010 MiB`, Python import only; zero Rust heap growth).
    - Exact site: `crates/rheon-polars/src/bank/total.rs:53` (`fresh_group_bytes`) called from `Bank::built` (`ModelBank([spec])`) executes `Stream::new_for(spec, 0)` and `rmp_serde::to_vec(&s.save())` on every bank construction, faulting `+1.58` to `+2.22 MiB` of `_rheon.abi3.so (r-xp)` before `fit_predict` runs a single row (`96` newly executed functions across `+33` exclusive 64 KiB Linux `fault_around_bytes` clusters = `+2.06 MiB`, led by `<ModelState as Serialize>::serialize::<rmp_serde::...>` at `56.4 KiB` and `Stream::save` at `12.9 KiB`), plus `Bank::note_total` / `AnyModel::held_state` / `AnyModel::state_row_bytes` during `fit_predict`. At `v210` (`143eb1f23`), `+0.92` to `+1.52 MiB` vs `r18` (`+1.58` to `+1.92 MiB` vs `pre584`) remains depending on thin-LTO `.text` placement.
- **What is left for Section 8:** Item 1 (`586` I1-I3 + `TABLE.md`), Item 2 (Wave 2026-12-06 x86-64 ABBA timing), and Item 3 Task `666` are complete; next is Item 3 Task `681`.

### Section 8.2 — x86-64 ABBA timing of Coordinator Wave 2026-12-06 (`d995b0819` vs `v2.1.0` `143eb1f23`)

- **Status:** `done` (no product code changed; report in `vm-tools/delegation-2026-12-06/intel/WAVE-2026-12-06.md`, raw data in `vm-tools/delegation-2026-12-06/intel/wave_2026_12_06.json`).
- **Host & protocol:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 cores x 2 SMT threads), `rustc 1.100.1 (20ddd0171 2026-11-25)`, `Ubuntu LLD 18.1.3`. Both default and 64-byte-aligned (`-C llvm-args=-align-all-functions=6`, verified `0` misaligned across `10,875` / `10,969` `rheon` functions) release builds; balanced ABBA (`A, B, A'` / `B, A', A`, identical-binary control `digest(A) == digest(A')` on every case) pinned to `taskset -c 0 nice -n 10` (`RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1`). Full sweep: `7 rounds x 5 reps` across `44` cases (`default` load `2.74 -> 2.15`, `aligned` load `4.66 -> 2.68`), plus `10 rounds x 9 reps` low-load tie-breaker on `19` borderline/notable cases (`default-tie` load `1.34 -> 1.23`, `aligned-tie` load `1.23 -> 1.27`).
- **Flagged `"platform worse"` (1 case):**
  - `spectral` Lomb-Scargle `F = 1`, 2 targets, unwindowed (PLAN 639): **`1.068x` default / `1.058x` aligned** (`74.7 -> 79.7` / `74.6 -> 79.0 ns/row`, `ctl = [0.998, 1.044]` / `[0.995, 1.008]`, **SLOWER both layouts**, `+2.2 to +2.5 ns/target` vs arm64 `~1 ns/target` / `1.02-1.04x`). `F = 4` (`1.014x / 1.007x`) and `window_size = 100` (`1.022x / 1.030x` at `F = 1`, `best 1.004x / 0.995x` at `F = 4`) are level on x86, agreeing with arm64.
- **Expected both-layout changes matching arm64:**
  - `krls` `rbf` ridge `1e-9`, `window = 100` (PLAN 677): **`2.296x / 2.322x`** SLOWER both (agrees with arm64 `2.37x`). `krls` `rbf` ridge `1` at `50` and `100` rows: level (`0.988x / 1.002x`, `0.991x / 1.001x`, agrees with arm64 `1.01x / 1.02x`). `krls` ALD decayed 50 atoms: **`1.061x / 1.103x`** SLOWER both (agrees with arm64 `1.07x`). `krls` withheld linear window (`4000/4000` withheld `ill_conditioned`): **`0.654x / 0.660x`** FASTER both (smaller win than arm64 `0.53x`).
  - `gmm` tied (PLAN 641): **`k = 20, K = 2` `0.789x / 0.788x`** FASTER both (**platform better** vs arm64 `0.854x`); **`k = 10, K = 3` `0.942x / 0.926x`** FASTER both (agrees with arm64 `0.953x`); `k = 5, K = 2` (`0.921x / 0.942x`), `k = 5, K = 4` (`0.961x / 0.955x`), `k = 2, K = 2` (`1.003x / 0.947x`) level or faster.
  - Bonus `glm` (PLAN 635) `k = 8, m = 4, 30% null`: **`0.883x / 0.877x`** FASTER both (agrees with arm64 `-15%`); `m = 1` and `m = 4` full are level. Bonus `expectile` (PLAN 678) `k = 3, 8, tau = 0.8`: level both (`1.023x / 1.011x`, `1.011x / 1.016x`, agrees with arm64).
- **Level / no both-layout regression across remaining families:**
  - Windowed `hawkes` (`50` and `500` events, PLAN 640): level both (`0.996x / 0.999x`, `0.974x / 0.997x`, vs arm64 `+2%`).
  - `ew_cov` Ledoit-Wolf (`p = 2, 5, 20`, PLAN 646): level both (`1.001x / 1.003x`, `1.015x / 1.010x`, `1.005x / 1.005x`).
  - `pca` `ccipca` (`k = 3, 10`) and `svd` (`k = 3, 10`, PLAN 646/680): level both; `pca_svd_k3` reproduces Task 681 at **`11.35 us/row`** vs `0.90 us/row` at `k = 10` (`12.6x` slower on x86-64 in both `v2.1.0` and `d995b0819`).
  - `quantile` (`k = 3, 8`, unit weights, PLAN 651): level both (`0.996x / 0.968x`, `0.992x / 0.992x`).
  - `ewridge` with sandwich SEs (PLAN 622, no arm64 ref): `hc0 k = 5` `1.026x` default (level) / `1.082x` aligned (aligned-only SLOWER); `hc2 k = 20` (`1.028x / 1.018x`) and `nw4 k = 5` (`1.014x / 1.050x`) level both.
  - Weighted `ewridge` bank (PLAN 657 weight-floor + float clock): level both (`0.991x / 1.013x` row clock, `0.991x / 1.028x` float clock, bit-identical).
  - Window operators under default `ties="instant"` (PLAN 675, 8 cases, all bit-identical): all 8 level in default layout (`0.993x-1.026x`); `rolling_quantile` (`1.051x`), `rolling_rank` (`1.048x`), and `ewm_profile` (`1.079x`) show aligned-only slowdowns (do not count under two-layout rule).

### Section 8.3 — Task `666` (`dot_aug` with several accumulators)

- **Status:** `done` (not ticked in this base's `docs/PLAN.md` because `666` was added after `143eb1f23`; coordinator ticks on `main`).
- **Changes:** `crates/rheon-core/src/solve.rs` (`dot_aug` uses four independent `f64` accumulators over `as_chunks::<4>()` folded pairwise as `rem + ((s0 + s1) + (s2 + s3))` for `n >= 4` slopes, keeping exact serial order for `n < 4`, portable across all architectures with zero `cfg` or extra state); `crates/rheon-core/src/pa.rs` (unifies `!held` `step` & `predict_avg_target` with `dot_aug` for `n >= 4` so `step == predict` to the bit). Zero textual conflict with `origin/main` (only adjacent `use condition::...` line in `solve.rs`).
- **What moves & `compare_release.py --against 2.1.0`:** PASS (`0` undeclared differences across `8,306` fields of `630` specs; `16` `ar.pred_*` / `ar.resid_*` fields moved by `1-2 ulps` and are declared in `CHANGELOG.md` `[Unreleased]`). Streams with `k < 4` are bit-identical.
- **Oracles & unit tests:** `solve::tests::dot_aug_multi_acc_holds_exact_oracle_and_threshold_sides` verifies `k = 0..=256` against 1,024-bit `crate::oracle::exact::dot_aug` within Higham's `((k/4) + 4) eps * cond` bound (strictly tighter mean error than serial on 200-feature positive sums), bit-identity for `k < 4`, and NaN propagation per lane; `pa::tests::pa_predict_matches_step_across_dot_aug_threshold` holds `predict == step` to the bit across `k = 3, 4, 8, 20`.
- **Fixtures & Rule 5:** Zero schema change, zero fixture regeneration, zero Rule 5 exceptions (`rheon-core` `49/49` and `rheon-polars` `28/28` `state_fixtures` pass, including all `v61..v72` continuations).
- **Measured x86-64 cost (`AMD EPYC 9B14`, full report in `vm-tools/delegation-2026-12-06/intel/TASK-666.md` & `task_666.json`):**
  - `7 rounds x 7 reps` ABBA (`taskset -c 0`, default load `3.16 -> 2.76`, aligned load `2.76 -> 1.52`, `0/792` misaligned in aligned build), `0` extra bytes:
  - Direct `EwRidge::predict` (`def / aln` B/A): `k = 1` `1.033 [best 0.958] / 0.932` (same bits), `k = 4` `0.973 / 0.990`, `k = 8` `0.959 / 0.952`, `k = 20` **`0.784 / 0.778`**, `k = 64` **`0.542 / 0.534`**, `k = 100` **`0.509 / 0.508`** (`127 -> 65 ns`), `k = 200` **`0.440 / 0.431`** (`237 -> 103` / `230 -> 100 ns`), `k = 256` **`0.417 / 0.417`** (`287 -> 121 ns`).
  - End-to-end `step_into` (`def / aln` B/A): `pa_k200` **`0.745 / 0.770`** (`-23 to -25%`), `pa_k256` **`0.701 / 0.741`** (`-26 to -30%`), `ewridge_grid20_k100` **`0.888 / 0.937`**, `ewridge_grid20_k200` **`0.920 / 0.944`**, `lasso_p10_k100` **`0.927 / 0.949`**, `lasso_p10_k200` **`0.948 / 0.943`**, `ewridge_k20/100/200`, `rls`, `glm`, `huber`, `expectile` all faster or level (`0.94-1.00x`). Zero slowdowns.
- **Arm64 timing owed by coordinator at merge:** Build release `rheon-core` binaries (default and `-C llvm-args=-align-all-functions=6`) before/after `solve.rs` + `pa.rs` and run ABBA interleaved timing on `EwRidge::predict` (`k = 1, 4, 8, 20, 64, 100, 200, 256`) and end-to-end `pa` (`k = 20, 100, 200, 256`), `ewridge` (single + 5-target x 4-ridge grid at `k = 100, 200`), and `lasso` (10-penalty path at `k = 100, 200`).

### Section 8.3 — Task `681` (`pca` `svd` at `k = 3`, `2` components)

- **Status:** `done` (not ticked in this base's `docs/PLAN.md` because `681` was added after `143eb1f23`; coordinator ticks on `main`).
- **Root cause (confirmed by Callgrind + sweep trace):** `StreamPca::learn_svd` stacks `n = min(n_components + 1, k) + 1` rows in `R^k`. Whenever `n > rank(S)` — every row when `n_components + 1 >= k` (including `k = 3, n_components = 2`, where `n = 4 > k = 3`, `k = 3, r = 3`, and `k = 5, r = 4`) and any rank-deficient stream (`k = 10, r = 2` on rank-2 data) — the dependent singular value is zero, yet after 2-3 Jacobi sweeps its rounding residual (`~1e-16 * ||S||_F`) cannot be orthogonal to a spanning basis (`max_p |cos| >= 1/sqrt(k)`). Hestenes' scale-invariant test `|gamma| <= tol * sqrt(alpha * beta)` never stopped: `beta = dot(rr, rr)` underflowed to `0.0` around sweep 11 while `rr` entries remained nonzero (`~1e-160`), reducing the threshold to `0.0` while `gamma != 0.0` and driving ~500-665 subnormal ops/row until `MAX_SWEEPS = 64` on every row.
- **Changes & §5 overlap note:** Surgical edit to `crates/rheon-core/src/streampca.rs` (`learn_svd` and `orthogonalize_rows_with_norms` only; `origin/main` `d995b0819` touched only `fourth_scale`/`learn_ccipca` in `streampca.rs`, so merge has zero textual conflict) plus unit tests in `crates/rheon-core/src/streampca/tests.rs`. `orthogonalize_rows_with_norms` retires any row whose squared norm is `<= (k * eps)^2 * scale` (`scale = ||S||_F^2`, falling back to `max_i ||s_i||^2` if `||S||_F^2` overflows, floored at `f64::MIN_POSITIVE` when `scale` is normal so the floor itself is never subnormal) to exact zero before the sweeps and immediately after each rotation, and maintains squared norms in `self.scratch.norms` in register (`0` extra state or scratch bytes).
- **Changed at the merge (2026-12-09):** the floor at `(k ε)² ||S||_F²` retired genuine directions small beside a far row (integration's 680 test `a_far_row_reads_the_same_in_any_unit_and_the_scale_comes_home` read a tail factor of 1 at the row after the far one): a row is now retired when the rotations cancel it to within `k` roundings of its own starting length, or its square is below the least normal double. Sweeps a row unchanged (probe over 4,000 rows: 4.0 at `k = 3, r = 2`, 3.76 against 3.55 rank-2, 4.02 at `k = 5, r = 4`, max 6, no subnormals); the delegate's tests now hold dead components below the separation floor, not at exact 0.
- **What moves, oracles & Rule 5:** *Narrowed at the merge (2026-12-09):* bit-identical only where the old sweeps already reached exactly 0. On a stacked matrix of deficient rank (`n_components + 1 >= k`, or `n_components` above the stream's rank) a null component goes from rounding noise to exact 0 and the rest move by rounding: on the Mac the frozen `pca_far` state and its outputs move (1-2 ulps), which the Linux run could not see (the macOS fixtures are held to the bit only on macOS). `pca.*` is now declared in the CHANGELOG. The delegate's claim as written: **Bit-for-bit identical** to `v2.1.0` (`scripts/compare_release.py --against 2.1.0`: `0` `pca` fields moved across `8,306` fields; all `8` benchmark streams bit-identical over `40k-100k` rows; `rheon-core` `49/49` and `rheon-polars` `28/28` `state_fixtures` pass with `0` Rule 5 exceptions; `tests/test_pca.py` and `tests/test_second_opinion_pca.py` pass). New unit tests `streampca::tests::svd_converges_without_sweep_cap_or_subnormals_when_rank_deficient` and `orthogonalize_rows_zero_floor_both_sides_of_threshold` (verified failing before the fix with `max_sweeps = 64`, `265,964` subnormals in 400 rows) verify `max_sweeps <= 12`, `0` subnormals, exact oracle alignment (`<= 1e-12` against `crate::oracle::sym_eigen`), both sides of the rounding floor, decaying dead directions, tiny scales near `f64::MIN_POSITIVE / tol^2`, and underflowed `1e-200` rows.
- **Measured x86-64 cost (`AMD EPYC 9B14`, full report in `vm-tools/delegation-2026-12-06/intel/TASK-681.md` & `task_681.json`):**
  - Callgrind (`2,000` measured rows after `2,000` warm-up, `Ir/row` & `Bcm/row`): `pca_svd_k3_r2` **`67,578.8 -> 6,170.2` (`0.091x`, `10.95x` fewer `Ir`; `Bcm` `345.9 -> 35.7`)**, `pca_svd_k3_r2_rank2` **`63,980.2 -> 4,729.9` (`0.074x`)**, `pca_svd_k5_r4` **`167,989.4 -> 14,805.9` (`0.088x`)**, `pca_svd_k10_r2_rank2` **`102,700.5 -> 6,854.0` (`0.067x`)**, `pca_svd_k3_r1` `4,054.4 -> 3,854.0` (`0.951x`), `pca_svd_k10_r2` `10,617.7 -> 9,671.6` (`0.911x`).
  - `7 rounds x 5 reps` ABBA (`taskset -c 0`, default load `1.34 -> 1.22`, aligned load `1.22 -> 1.33`, `0/29` misaligned `rheon` functions in both aligned builds, `0` extra bytes):
    - `pca_svd_k3_r2` (`def / aln`): `11,382 -> 606 ns` / `10,987 -> 604 ns` (**`0.053x / 0.055x`**, `18-19x` faster, now 32% faster than `k = 10`!)
    - `pca_svd_k3_r2_rank2`: `9,685 -> 443 ns` / `9,388 -> 441 ns` (**`0.046x / 0.047x`**, `21-22x` faster)
    - `pca_svd_k3_r3`: `11,353 -> 662 ns` / `11,153 -> 649 ns` (**`0.059x / 0.058x`**, `17x` faster)
    - `pca_svd_k5_r4`: `20,882 -> 1,818 ns` / `20,841 -> 1,813 ns` (**`0.087x / 0.087x`**, `11.5x` faster)
    - `pca_svd_k10_r2_rank2`: `12,424 -> 549 ns` / `12,261 -> 549 ns` (**`0.044x / 0.045x`**, `22x` faster)
    - `pca_svd_k3_r1`: `0.994x / 0.987x` (level), `pca_svd_k10_r2`: `1.020x / 1.018x` (`872 -> 889 ns` / `868 -> 883 ns`, level), `pca_svd_k20_r2`: **`0.917x / 0.916x`** (`1,365 -> 1,253 ns`). Zero slowdowns.
- **Arm64 timing owed by coordinator at merge:** Build release `rheon-core` binaries (default and `-C llvm-args=-align-all-functions=6`) before/after `streampca.rs` and run ABBA interleaved timing on `StreamPca::step_into` (`method = Svd`, `Decay::Halflife(1000.0)`, `2,000` warm-up + `40,000-100,000` timed rows) for `(k, n_components)` = `(3, 2)` full-rank and rank-2, `(3, 1)`, `(3, 3)`, `(5, 4)`, `(10, 2)` full-rank and rank-2, and `(20, 2)` (expected ~11x speedup on arm64 for `k = 3, r = 2` from `~5.6 us` to `~0.4-0.5 us/row`, matching the `10.95x` `Ir` reduction).

### Task `593` — `glm` inverse and power links re-read curvature after each step

- **Status:** `done`.
- **Changes & §5 overlap note:** `crates/rheon-core/src/glm.rs` (`quad_packed_pair` and pooled-step curvature rescaling in `Glm::prox_learn` + module docs), `crates/rheon-core/src/glm/curvature_tests.rs` (5 unit tests covering exact 1D Gamma `β' G β = w_target` invariant, 10x level shift, diluting outlier past cap across Gamma/Tweedie/decays vs stale curvature, both sides of `w/(w + n) <= 1/16`, `max_step` clamping, zero move, and zero-weight rows), `crates/rheon-core/src/glm/prox_tests.rs` (updated step definition oracle for `G`), `python/rheon/_spec_glm.py` (update equations docstring), `CHANGELOG.md`, `docs/PLAN.md`. **§5 overlap:** `origin/main` PLAN 635 touched `x_square`/`x_weight`/`learn_scales` in `glm.rs`; our edits touch only `quad_packed_pair`, `prox_learn`, and module/Python docs, so merge has minimal/zero textual conflict.
- **Mechanism:** Under canonical inverse/power links, `W(η) = η^(-p/(p - 1)) / (p - 1)^2` implies `β' G(β) β = Σ v_i W_i η_i^2` scales as `c^2` under `β -> c β` (and for Gamma `p = 2`, `β' G(β) β == Σ v_i` identically at every `β`). On pooled steps (`pooled_rows.is_some()`, i.e. `w/(w + n) <= 1/16`), rescaling decayed `G` by `γ = (β₀' G β₀ / β₁' G β₁)^(p / (2 (p - 1)))` (`q0 / q1` for Gamma with zero `powf`) before adding `w min(W(η), W(u)) x̃ x̃'` moves stored curvature with the fit with `0` extra state and guaranteed SPD preservation, while extrapolated rows (`w/(w + n) > 1/16`, e.g. `rare_category_near_0`) and out-of-domain steps (`η <= 0`) remain unrescaled.
- **Oracles (`statsmodels` `GLM`, `tests/test_second_opinion_glm_canonical.py` 21/21 pass, `tests/test_glm.py` + `tests/test_second_opinion_glm.py` 122/122 pass):**
  - `first_y_huge` past `CAP_512` (20 seeds): median drift **`0.917 -> 0.191`** (near the `ln(3000/2500) = 0.182` exact batch-MLE floor), worst drift **`5.257 -> 1.890`**, p95 drift **`4.782 -> 1.202`**, median SE **`0.567 -> 0.026`**.
  - 10x level shift past 512 rows (20 seeds): SE med/max **`12.82/13.38 -> 0.54/1.18`**, drift med/max **`0.604/0.630 -> 0.113/0.116`**.
  - `outlier_at_row_1500` (50 seeds): SE med/max **`0.519/5.296 -> 0.384/5.151`**, drift med/max **`0.033/0.261 -> 0.017/0.258`**.
  - `rare_category_near_0` (100 seeds): SE med/max **`0.079/0.649 -> 0.071/0.620`**, drift **`0.002/0.011`** unchanged.
  - `oracles.py check` on `canonical_links`: `42` entries tightened, `43` ok, `13` small bumps (`0.0002-0.047` on drifts/SEs, e.g. `base_prediction_drift.worst 0.01074 -> 0.01114`, `rare_category_near_0.worst 0.4317 -> 0.4458`, `first_y_huge.worst 0.4766 -> 0.4954`, `eta_to_the_edge.p95 0.2725 -> 0.3194` while `worst 0.412 -> 0.355`, `outlier_at_row_1500_unpredicted.worst 67 -> 68`). Left `oracles.toml` / `oracle_hashes.toml` untouched (macOS hashes) for coordinator's `scripts/oracles.py rerun second_opinion_glm_canonical.canonical_links` at merge.
- **What moves & `compare_release.py --against 2.1.0`:** PASS (`0` undeclared differences across `8,306` fields of `630` specs; log and logit links bit-identical). `Moves: glm.*` declared in `CHANGELOG.md` `[Unreleased]`.
- **Fixtures & Rule 5:** `SCHEMA_VERSION = 72` unchanged (`0` extra state bytes, `0` fixture changes, `0` Rule 5 exceptions).
- **Measured x86-64 cost (`AMD EPYC 9B14`, release, `7x5` ABBA with identical-binary control, `taskset -c 0`, default load `1.98 -> 1.70`, aligned load `1.70 -> 1.62`, `0/64` misaligned `rheon_core` functions in aligned build, `0` extra bytes):**
  - `gamma_inv_k2`: `193.6 -> 213.0 ns` (`1.100x`, ctl `0.992-1.010`) / `191.0 -> 212.6 ns` (`1.113x`, ctl `0.997-1.046`)
  - `gamma_inv_k20`: `2738.2 -> 2921.2 ns` (`1.067x`, ctl `0.996-1.003`) / `2726.8 -> 2929.3 ns` (`1.074x`, ctl `0.996-1.007`)
  - `tweedie_pow15_k2`: `359.9 -> 403.3 ns` (`1.120x`, ctl `0.999-1.008`) / `359.8 -> 404.5 ns` (`1.124x`, ctl `0.990-1.007`)
  - `tweedie_pow15_k20`: `2941.2 -> 3141.3 ns` (`1.068x`, ctl `0.988-1.036`) / `2945.9 -> 3131.5 ns` (`1.063x`, ctl `0.990-1.028`)
  - `tweedie_pow3_k2`: `543.6 -> 585.5 ns` (`1.077x`, ctl `0.995-1.002`) / `542.6 -> 585.7 ns` (`1.079x`, ctl `0.996-1.005`)
  - `poisson_log_k2` (control): `384.4 -> 380.7 ns` (`0.990x`) / `377.5 -> 377.6 ns` (`1.000x`), bit-identical.
- **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `Glm::step_row_into` post-refit for Gamma inverse (`k = 2, 20`), Tweedie power `p = 1.5` (`k = 2, 20`) and `p = 3` (`k = 2`), plus Poisson log control.

### Task `594` — `with_windows(like=spec)` counts no zero-weight row

- **Status:** `done`.
- **Changes & §5 overlap note:**
  - `crates/rheon-core/src/stl_ring.rs`: added `StlOperator::read(&self, ring: &StlRing) -> Option<Components>`.
  - `crates/rheon-polars/src/windows/query.rs` (new): `ZeroRowIn` and `Windows::push_zero_weight` read-only query path across all backward families (plain, moments, extrema, exact quantile/rank, cross, profiles, seasonals), stack-backed scratch up to 16 outputs, `#[inline(never)]`, forward windows kept `NaN` (`accept = false`), per-row `check()` + msgpack round-trip unit test.
  - `crates/rheon-polars/src/windows/cross.rs`: `Cross::query_zero_weight` (`#[inline(never)]`), `zero_weight_seqs` exclusion in `check_row`, `check_rows`, `before_row`, `finish`, `end` with fast path hoisted when `stale.is_empty() && zero_weight.is_empty()`.
  - `crates/rheon-polars/src/windows/profile.rs` & `profile/harm.rs`: `Harm::read_at`, `query_win`, `profile::query_zero_weight` (`#[inline(never)]`).
  - `crates/rheon-polars/src/windows/seasonal.rs`: `seasonal::query_zero_weight` (`#[inline(never)]`).
  - `crates/rheon-polars/src/windows/keys.rs`: `ChunkKeys::existing` (lookup without creating group) and `ChunkKeys::fresh_keys_for` (excludes zero-weight-only unseen groups from `max_total_bytes`).
  - `crates/rheon-polars/src/windows/check.rs` & `windows.rs`: `zero_weight_seqs` (optional serde field, only populated when `self.cross.is_some()`), validation invariants, `damage("zero_weight_oob")` / `damage("zero_weight_open")` test hooks, `find_ungrouped`.
  - `crates/rheon-polars/src/windows_frame.rs` & `windows_frame/rows.rs`: optional `Like::weight`, `Constants::weight`, read-only `step_increments` on zero-weight rows, `#[cold] #[inline(never)] push_zero_row`, `plain_end` cap before next zero-weight row (`windows/plain.rs` and `windows/extrema.rs` left completely untouched).
  - `python/rheon/polars/stream.py`: passes `"weight"` inside `config["like"]` when `like` spec has a weight column; updated `with_windows` docstring.
  - Tests: `tests/test_window_zero_weight.py` (new, 6 suites covering every window family & row op across float/temporal/int/row clocks, exact `0.0`/`-0.0`/`2.225e-308` cut, chunk invariance, save/load), `crates/rheon-polars/tests/window_zero_weight.rs` (new, plain fast-path parity & 500-row unseen-group burst under tight caps), `windows_frame::load_tests::damaged_zero_weight_seqs_and_like_weight_mismatch_are_refused`, updated pre-594 tests in `tests/test_windows.py` and `tests/test_tick_sign.py`.
  - **§5 overlap:** Coordinator's Wave 2026-12-06 (PLAN 675 `ties=`) touched `windows.rs`, `windows/plain.rs`, `windows/extrema.rs`, `windows/profile.rs`, `windows_frame.rs`. We kept `windows/plain.rs` and `windows/extrema.rs` completely untouched and isolated query logic in new `windows/query.rs`; expect minor merge reconciliation in `windows.rs`, `windows/profile.rs`, and `windows_frame.rs`.
- **What moves & `compare_release.py --against 2.1.0`:** PASS (`0` undeclared differences across `8,306` fields of `630` specs). Ordinary streams without `like=weighted_spec` + zero-weight rows are bit-for-bit identical; `Helpers move: rp.stream.with_windows` declared in `CHANGELOG.md` `[Unreleased]`.
- **Fixtures & Rule 5:** Kept `SCHEMA_VERSION = 72` and `WINDOWS_VERSION = 15` using optional serde fields (`#[serde(default, skip_serializing_if = ...)]`) on `Like::weight` and `Windows::zero_weight_seqs`, so all `28/28` `rheon-polars` `state_fixtures` (written on `macos-aarch64`) remain 100% byte-identical and pass without relaxing Rule 5. Note for coordinator at merge: when folding into a macOS `WINDOWS_VERSION` bump, optionally bump `15 -> 16` and freeze a `macos-aarch64` `with_windows_like_zero_weight` fixture (Linux cannot regenerate `rheon-polars` fixtures because `state_fixtures.rs` asserts `current.writer == f.writer`).
- **Measured x86-64 cost (`AMD EPYC 9B14`, release, `7x5` ABBA with identical-binary control, `taskset -c 0`, default load `2.43 -> 2.02`, aligned load `2.02 -> 1.80`, `0/1,430` and `0/1,456` misaligned `rheon` functions in aligned builds, `0` extra state bytes):**
  - `plain_ungrouped_100k`: `217.8 -> 217.1 ns` (`0.997x`, ctl `0.874-1.056`) / `215.7 -> 214.4 ns` (`0.994x`, ctl `0.978-1.047`), bit-identical, `0 -> 0` B
  - `plain_grouped_100k`: `375.9 -> 380.7 ns` (`1.013x`, ctl `0.987-1.062`) / `380.9 -> 376.4 ns` (`0.988x`, ctl `0.985-1.046`), bit-identical, `16,500 -> 16,500` B
  - `like_weighted_all_pos_100k`: `266.2 -> 266.4 ns` (`1.001x`, ctl `0.907-1.000`) / `262.9 -> 266.7 ns` (`1.014x`, ctl `0.981-1.021`), bit-identical, `16,500 -> 16,500` B
  - `cross_grouped_50k`: `120.4 -> 123.7 ns` (`1.027x`, ctl `0.966-1.029`) / `119.2 -> 123.5 ns` (`1.036x`, ctl `0.970-1.023`), bit-identical, `7,460 -> 7,460` B (level under two-layout rule after hoisting `no_excluded` fast path and cold `push_zero_row`; initial unoptimized build was `1.078x / 1.072x`)
  - `profile_grouped_50k`: `645.5 -> 642.1 ns` (`0.995x`, ctl `0.988-1.009`) / `651.4 -> 669.7 ns` (`1.028x`, ctl `0.974-1.010`), bit-identical, `7,460 -> 7,460` B
  - `like_weighted_z20_100k` (20% zero-weight rows, new read-only query path): `265.3 -> 442.6 ns` (`1.668x`) / `262.1 -> 442.0 ns` (`1.687x`), `16,500 -> 16,500` B.
- **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `WindowsRun::feed` across `plain_ungrouped_100k`, `plain_grouped_100k`, `like_weighted_all_pos_100k`, `like_weighted_z20_100k`, `cross_grouped_50k`, and `profile_grouped_50k`.

### Task `602` — `standardize` on a near-constant feature

- **Status:** `blocked` (left unticked in `docs/PLAN.md`; escalated here per §4 — hits a mathematical conflict between a stateless value-resolution guard and Task `101` `crates/rheon-core/tests/held_values.rs`, while the state-tracking fix requires a `SCHEMA_VERSION` `72 -> 73` layout change that cannot regenerate `rheon-polars`'s `macos-aarch64` fixtures on Linux without relaxing `state_fixtures.rs:4965`).
- **Pre-fix reproduction on `143eb1f23`:**
  - `x = 1.0 ± 1e-15` jitter for 500 rows then jump to `2.0` (`y = 2 x0 + noise`): `ewridge(standardize=True)` fits slope `-6.1e12` (jump prediction `-6.1e12`), `rheon.gram.solve(..., standardize=True)` fits `-1.4e18`, `lasso`/`huber`/`quantile`/`sgd`/`pa`/`ftrl`/`kalman`/`kmeans`/`micro`/`deco` all blow up to `1e12..1e15`.
- **Empirical finding & impossibility proof (why a stateless threshold conflicts with Task `101`):**
  - We built and tested the stateless condition `variance_is_usable(var, raw): var > (8 * eps)^2 * |raw|` (`VAR_RESOLUTION = 64 * eps^2 ≈ 3.16e-30`, matching `audit::STEP_ROUNDING = 8`; scaled by history share `a` in `sgd`/`pa`/`ftrl` to preserve 1,000-half-life clock-gap standardization against 2,048-bit `oracle::exact::standardized`) across `ewcov.rs`, `sgd.rs` (scalar + AVX2 SIMD), `warmup.rs`, `cluster/summary.rs`, `deco.rs`, `gramfit`, and `python/rheon/gram.py`.
  - All `4,137` `rheon-core` unit tests, `115/115` goldens, `49/49` `rheon-core` `state_fixtures`, `compare_release.py --against 2.1.0` (`0` undeclared moves), and all 11 standardizing models + `rheon.gram.*` near-constant tests passed; x86-64 release ABBA (`AMD EPYC 9B14`, `7x5`, default + 64B-aligned, load `1.26 -> 1.19`) was level on `sgd`/`ewridge` (`0.997x-1.029x`) and `+1 ns/feature` on `kmeans` (`1.046x / 1.049x` after cold-splitting `step_long`).
  - **HOWEVER, `scripts/quick.sh --extended` failed `9/35` tests in `crates/rheon-core/tests/held_values.rs`** (`a_standardized_ridge_keeps_the_slope_it_learned`, `a_blocked_ridge_keeps_the_slope_it_learned`, `a_blocked_ridge_keeps_its_slope_through_rows_of_no_weight`, `two_targets_under_pairwise_gaps_keep_their_slopes`, `a_standardized_huber_keeps_the_slope_it_learned`, `a_standardized_quantile_keeps_the_slope_it_learned`, `the_lasso_keeps_the_slope_it_learned`, `kalman_predicts_the_same_at_every_level`, `deco_reports_the_same_at_every_level`; `sgd`, `pa`, `ftrl`, `kmeans`, `micro` passed).
  - **Root cause (impossibility on stateless `(W, m, var)`):** In `held_values.rs`, `x2` moves in `[level - 1, level + 1]` (`std = 0.58`) for 300 rows and then holds exact `level + 0.37` for `150` half-lives (`H = 20`) at `level in {0.5, -0.37, 1e3, ±1e8, 1e12}`. Because `comp.rs` pair arithmetic prevents mean stall, `var(x2)` decays cleanly as `0.33 * 2^(-h)` with zero cancellation:
    - At `level = 1e12`, `var(x2)` crosses `(8 * eps)^2 * 1e24` at **`h = 17.5` half-lives (row 649)** and reaches `var / raw = 2.3e-70` at `h = 150`.
    - At `level = 0.5`, `var(x2)` crosses `(8 * eps)^2 * 0.87^2` at **`h = 97.3` half-lives (row 2246)**, where `(W, mean, var, raw) = (29.36, 0.87, 1.5e-30, 0.757)` is **bit-identical** to a pure jitter stream `x = 0.87 ± 1.22e-15`.
    - At `level = -0.37`, `x2 = 0.0`, so `raw = var` and `var / raw = 1.0` forever — breaking level invariance (`kalman` diverges `0.61` vs `0.5`; `deco` is finite at `-0.37` vs `NaN` at `0.5`).
    - Therefore **no stateless predicate `f(W, m, var)`** can simultaneously reject `L ± c * eps * |L|` jitter and satisfy Task `101`'s 150-half-life slope-retention / level-invariance contract in `held_values.rs`.
- **Options for user / coordinator decision:**
  1. **Option A — Stateless `var > (8 * eps)^2 * |raw|` (`SCHEMA_VERSION = 72`, `0` extra state bytes):** Adopt the literal value-resolution rule above (which also works identically in stateless `rheon.gram.solve`), and explicitly narrow Task `101` (`held_values.rs`) so that once a stopped feature's decayed spread falls below value resolution (`8 * eps * |mean|`, i.e., `17.5` half-lives at `level = 1e12`, `97.3` half-lives at `level = 0.5`), standardizing models treat it as zero-spread (note: `level = -0.37` where `x = 0` would still differ from `level = 0.5` unless tested above the resolution horizon).
  2. **Option B — Lazy per-feature sub-resolution variance tracker `jitter: Vec<f64>` in `EwDiag` & `EwCov` (`SCHEMA_VERSION` `72 -> 73`, recommended for mathematical exactness):** Lazily allocate `jitter` (empty = `0` heap bytes and `0` serialized bytes on ordinary streams) on the first row with `0 < |d| <= 8 * eps * max(|x|, |m|)`, updating `jitter[i] = a * jitter[i] + (sub_res ? a * b * d^2 : 0)` alongside `c[i]` (and in `EwCov::merge` / hard-window removal). Usability becomes `var > 0 && var.is_finite() && (jitter == 0 || var > 2 * jitter)`:
     - Passes **all `35/35` `held_values.rs` tests** at every level `-0.37..1e12` for all `150` half-lives (`jitter / var <= 0.002` at `1e12`, `~1e-16` at `0.5`, `0` at `-0.37`), because `d^2` decays as `2^(-2h)` while `var` decays as `2^(-h)`.
     - Rejects pure jitter (`jitter / var == 1.0`), transitions cleanly on a real jump (`jitter / var ~ 1e-29`), drops a previously moving feature the exact moment subsequent jitter overtakes decayed real variance, and needs zero `share`-scaling or `1e100`-weight test edits.
     - Blocked on Linux because `EwDiagWire` uses `#[serde(deny_unknown_fields)]` (requiring a Rule 5 `SCHEMA_VERSION` `72 -> 73` bump + frozen `v73` fixtures), and `crates/rheon-polars/tests/state_fixtures.rs:4965` hard-asserts `current.writer == f.writer` against `v61..v72` `macos-aarch64` fixtures (cannot regenerate on `linux-x86_64` without relaxing Rule 5, forbidden by §4). Also needs a choice for stateless `rheon.gram.solve` (apply Option A on `Gram` dicts or carry optional `jitter`).
- **What is left:** User/coordinator choice between Option A and Option B (if Option B, implement and freeze `v73` on `macos-aarch64` and ABBA-time `EwDiag::update` / `EwCov::update` on both arm64 and x86-64). Code changes reverted so branch stays green (`SCHEMA_VERSION = 72`).

### Task `603` — `conformal_rate`'s default under a delay

- **Status:** `part` (left unticked in `docs/PLAN.md`: the `ModelBank.check()` finding is complete; changing the user-set default `conformal_rate=0.05` is escalated below per §4).
- **Changes & §5 overlap note:**
  - `crates/rheon-polars/src/stream/label_delay.rs`: `Stream::held_count(&self) -> u64` (`self.persisted.pending.len() as u64`, zero new state, zero per-row work; `stream.rs` untouched).
  - `crates/rheon-polars/src/bank.rs`: `Bank::held_counts(&self)` (`self.per_group(Stream::held_count)`).
  - `crates/rheon-py/src/lib.rs`: internal `PyBank::held_counts` (parallel to `solve_attempts`).
  - `python/rheon/polars/_check.py`: added `"conformal_delay"` to `CODES`, `CONFORMAL_DELAY_GAIN = 1.0`, `_conformal_gain` (symmetric `2 * phi(Phi^{-1}(1 - alpha/2))`, half for `conformal_symmetric=False`), `_embargo_rows` (handles row-count, numeric, and temporal duration embargoes), and `_conformal_delay_finding` (`n_held = max(pending, embargo_rows)`, warns when `rate * g_max * n_held >= 1.0` on specs with fixed numeric `conformal_rate` and `rows_learned > 0`, recommending `conformal_rate="auto"` or `rate / (1 + rate * g_max * n_held / 0.5)`).
  - `python/rheon/polars/_bank.py`, `docs/DATA-QUALITY.md` (`## Delayed conformal feedback`, `<a id="conformal_delay"></a>` with executable recipe showing default `0.05` half-width `3.19` vs `"auto"` `1.62`), `tests/check_streams.py`, `tests/test_check.py`, `CHANGELOG.md`, `docs/PLAN.md`.
  - **§5 overlap:** None (`label_delay.rs` / `bank.rs` additions are tiny read-only getters).
- **What moves, cost & Rule 5:** **Zero output moves** (`scripts/compare_release.py --against 2.1.0`: PASS, `0` differences across `8,306` fields), **zero per-row cost** (`check()` runs only after fitting; no per-row path, layout, or default changed, so no ABBA timing needed), **`0` extra state bytes**, `SCHEMA_VERSION = 72` unchanged.
- **Proposal for user decision (changing default `conformal_rate` from `0.05` to `"auto"`):**
  - Per §4 ("a change to a default the user set" is not ours to decide), the default stays `0.05` here.
  - From `docs/records/CONFORMAL-STEP.md` §5 & §8.3: `"auto"` is **bit-identical to `0.05` when nothing waits** (zero undelayed stream moves!), holds `97/100` at 90% (`vs 73/100` for `0.05`), `36/36` at 50% (`vs 23/36`), `34/36` at 99% (`vs 30/36`) on the main grid, and `38/40` (`vs 16/40`) on spread delays; on 2013 NYC flights 90% under 8 h embargo it cuts mean half-width from `203` min (`4.5x`) to `48.0` min (`1.07x` of undelayed `44.9` min).
  - If the user approves making `"auto"` the default (either globally, since undelayed streams are bit-identical, or only when `embargo`/`label_clock`/formula delay is present):
    - Only delayed streams with default `conformal_rate` move; declare in `CHANGELOG.md` `[Unreleased]`: `Moves: *.lo_*, *.hi_*, *.coverage_*` (for delayed specs using default `conformal_rate`).
    - No `SCHEMA_VERSION` bump required (the `held_mean` field already exists since schema 67); `v67..v72` fixtures with explicit `conformal_rate` or no delay are unaffected (check whether any `v72` delayed+conformal fixture relies on default `0.05` and pin it or note Rule 5 exception if needed).
- **What is left:** User decision on changing default `conformal_rate` (`0.05` -> `"auto"`).

### Task `604` — `quantile`'s refit cap in `solve_failures`

- **Status:** `done`.
- **Root causes & review of both convergence points against exact LP (`scipy.optimize.linprog` HiGHS) and `statsmodels.QuantReg` oracles:**
  - The stated contract (`if self.refit[j].status().ran_to_cap() { self.solve_failures += 1; }`) stays intact.
  - Pre-fix sweep on `v2.1.0` (`3,456` streams across 8 data families `gauss`, `zero_inf`, `binary`, `cauchy`, `bimodal`, `collinear`, `jump`, `heavy_x`, `p in {1, 3, 7, 15}`, `tau in {0.01..0.99}`, `half_life in {50, 200, inf}`, `standardize in {False, True}` with default `quantile_refit_rows`): **`332 / 3,456` (`9.6%`)** refits hit the 200-pass cap (`82/576` at `hl = 50` including 5 clean Gaussian tail streams; `45-46/576` at `hl = 200`; `38-39/576` at `hl = inf`), plus a binary `p = 7, tau = 0.99` case where zero MAD on the final rebuild reset the sums to OLS with **`178.7x` excess check loss** (`0.8986` vs LP `0.0050`).
  - **Point 1 (stop test on undamped step):** Moving `damped_step` unconditionally ahead of `refit_done` had zero effect on cap hits (`61/504 -> 61/504`) while moving frozen fixture `quantile_refit_span` by `3.3e-12` (`< REFIT_TOL = 1e-10`), and a single heavy halving on an ill-conditioned band Gram can stop prematurely. Keeping `refit_done` first for full steps preserves bit-identity on ordinary streams, while adding `damped_done` (`pass_move(b, c) <= tol + REFIT_ROUNDING * size && stopped` over two consecutive halved steps) stops line-search-floor loops cleanly without premature early stops.
  - **Point 2 (band recomputed each pass):** Recomputing `h = width * MAD(|r|)` on every pass lacks a Lyapunov function and fails in three ways: (a) discrete `wmedian` 2-cycles (`h_A <-> h_B`); (b) self-similar Zeno's-paradox scale collapse on `zero_inf`/`binary` point-mass faces (`s_m = rho^m s_0 -> 0` with `moved_m / s_m = const >> 1e-10` all the way to subnormal underflow); and (c) zero MAD (`scale_of == None`) mid-refit or at final rebuild resetting the fit to OLS. Freezing `h` only on non-contracting cycles (`8` consecutive reversals with `|dh| >= 0.99 |prev_dh|`, never firing on converging damped oscillations), geometric collapse (`s <= REFIT_TOL * s0 && s > 0.01 * prev_s`, immune to one-step drops from `±1e12` outliers), exact zero MAD mid-refit (with RMS fallback if initial MAD is 0), or `REFIT_PASSES / 2` (`100`) converts the remaining passes into strictly convex fixed-`h` Newton and keeps `h_frozen`/`last_h` for the final rebuild.
  - **Sparse bands (`inside < k`):** After `16` consecutive `Pass::Majorize` passes (`MAJORIZE_ACCEL_RUN = 16`, leaving short 1-15 pass transitions bit-identical), switch to Levenberg-Marquardt blended Newton (`blended_row`, outside weight `alpha` adapted in `[1e-6, 1.0]` with `damped_step`, exact `F_h` gradient and matching `pen_weight`).
- **Changes & §5 overlap note:**
  - `crates/rheon-core/src/robust/quantile_refit.rs`: `blended_row`, `damped_step`, `damped_done`, band-freeze + zero-MAD/RMS-start guard, reused `absr` scratch, test-only `FORCE_CAP` hook.
  - `crates/rheon-core/src/robust/quantile_refit_unit_tests.rs`: `the_blended_row_preserves_the_smoothed_losss_gradient`.
  - `crates/rheon-core/src/robust/quantile_refit_tests.rs`: `zero_inflated_and_binary_targets_converge_without_cap_or_ols_reset`, `sparse_tail_band_converges_without_running_to_cap`, `band_recomputation_oscillation_freezes_and_converges`, `huge_outliers_do_not_trigger_scale_collapse_freeze`, and updated `a_refit_that_runs_to_its_cap_is_counted_once` (proving `rows16` now converges in 36 passes AND verifying the `ran_to_cap() -> solve_failures += 1` contract via `FORCE_CAP`).
  - `tests/test_quantile_refit.py`: `test_refit_converges_against_lp_oracle_on_sparse_zero_inflated_and_binary_streams` (against `scipy.optimize.linprog` HiGHS).
  - `CHANGELOG.md`, `docs/PLAN.md`.
  - **§5 overlap:** Coordinator's Wave 2026-12-06 (PLAN 651) touched `quantile` warm-up in `robust.rs`; our edits are confined to `robust/quantile_refit.rs` and its tests (zero textual conflict).
- **Results, what moves & Rule 5:**
  - `3,456`-stream real-`rheon` sweep: cap hits dropped **`332 / 3,456` (`9.6%`) -> `0 / 3,456` (`0.0%`)** across every `half_life` and `standardize` cell; binary `p = 7, tau = 0.99` check loss dropped from `0.8986` (`178.7x` LP) to near exact LP (`0.005`).
  - `scripts/compare_release.py --against 2.1.0`: PASS (`0` new moves across `8,306` fields of `630` specs).
  - `rheon-core` `49/49` and `rheon-polars` `28/28` `state_fixtures`: PASS (`SCHEMA_VERSION = 72`, `0` extra state bytes, `0` Rule 5 exceptions).
- **Measured x86-64 cost (`AMD EPYC 9B14`, release, 5x ABBA with identical-binary control, `taskset -c 0`, default and 64B-aligned layouts, load `2.01 -> 1.21`, `0` extra state bytes):**
  - `q_ord_k3_n500`: `465.1 -> 450.4 us` (`0.968x`, ctl `1.006x`) / `472.0 -> 454.4 us` (`0.963x`, ctl `0.979x`), `SAME_BITS` (`fails 0 -> 0`)
  - `q_ord_k15_n500`: `1,507.9 -> 1,517.0 us` (`1.006x`, ctl `1.010x`) / `1,518.2 -> 1,526.1 us` (`1.005x`, ctl `0.964x`), `SAME_BITS` (`fails 0 -> 0`)
  - `q_tail_k15_hl50`: `12,058.7 -> 5,977.1 us` (`0.496x`, ctl `0.995x`) / `12,087.0 -> 5,984.9 us` (`0.495x`, ctl `0.999x`), **`2.0x` faster** (`fails 5 -> 0`)
  - `q_zi_k3_n500`: `7,732.1 -> 1,152.4 us` (`0.149x`, ctl `0.995x`) / `7,640.6 -> 1,163.1 us` (`0.152x`, ctl `1.000x`), **`6.7x` faster** (`fails 20 -> 0`)
- **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `Robust::step` (`quantile`, `refit_rows = 500`) for `q_ord_k3_n500`, `q_ord_k15_n500`, `q_tail_k15_hl50`, and `q_zi_k3_n500`.

### Task `605` — `isotonic` on continuous `x`

- **Status:** `done`.
- **Changes & §5 overlap note:**
  - `python/rheon/_spec_isotonic.py`: added a prominent opening paragraph before `.. rubric:: Parameters` explaining that without a window `isotonic` stores every distinct feature value (40 bytes per target, even with `half_life`), stops once a group would exceed `max_state_bytes` (default 256 KB, ~6,500 distinct values for one target), needs upstream rounding (e.g. `pl.col("score").round(3)`) or `window_rows`/`window_size` on continuous `x`, and keeps prior state so a refused bank can be saved and resumed under a larger `max_state_bytes` cap.
  - `docs/MODELS.md`: added the same continuous-feature guidance in the opening section of `### isotonic`.
  - `tests/test_isotonic.py` (`TestTheCap`): added `test_continuous_feature_refusal_is_resumable_under_a_larger_cap` (verifying atomic refusal on continuous `x` past `max_state_bytes` followed by `save_bytes` -> `load_bytes` with a larger cap matches an uninterrupted run to the bit) and `test_isotonic_docstring_warns_about_continuous_x_at_top`.
  - `docs/PLAN.md`.
  - **§5 overlap:** None.
- **What moves, cost & Rule 5:** **Zero code or output moves** (`SCHEMA_VERSION = 72`, `0` extra state bytes, no per-row path/layout/default changed so no ABBA timing needed). Built-in adaptive/fixed binning for continuous `x` remains a future feature if the user wants it (no unrequested API added).

### Task `609` — `Bank::drain_to(clock)`

- **Status:** `done`.
- **Changes & §5 overlap note:**
  - `crates/rheon-core/src/clock.rs`: added `ClockState::row_count`, `ClockState::advance_clock_skipped` (advances `last_clock` to `clock`, folds elapsed gap into `pending`/`skipped_ns`, preserves `exact.rows`, idempotent at same `clock`), and `ClockState::advance_rows_skipped` (O(1) row-count skip advance); exported `ClockValue::delta`.
  - `crates/rheon-polars/src/stream/label_delay.rs`: factored shared `Stream::release_labels_at` out of `Stream::release_labels`.
  - `crates/rheon-polars/src/stream/drain.rs` (new): `Stream::check_drain_clock` (atomic validation for finite, monotonicity, integer/row-count bounds, and finite clock accounting) and `Stream::drain_to` (advances clock, releases matured `embargo` / `label_clock` rows, updates `DataSummary` for already-resolved formula targets, replays matured rows through `build_instances` + `run_instance` with `ChunkOut::new(..., 0)` and re-armed `parent_post` per step for `prior_from`, updates `last_learned` without bumping `rows_seen`).
  - `crates/rheon-polars/src/stream.rs`: registered `mod drain;`, re-exported `IntWidth`, guarded `write_smoothed*` with `if at < inst.n_rows` when `n_rows == 0`.
  - `crates/rheon-polars/src/bank/drain.rs` (new) & `bank.rs`: `Bank::clock_dtypes`, `Bank::drain_to(clock)`, and `Bank::drain_to_selected(clock, spec, keys)` with 3-phase atomic execution (phase 1 clock dtype/width/step-back validation + mixed clocked/unclocked check, phase 2 copy-based pre-pass for `state_over_cap`/`window_over_budget`/`max_total_bytes` including transitive `prior_from` ancestors, phase 3 topological layer mutation releasing `refit_reserved`, emitting `say_notices`, and calling `note_total`).
  - `crates/rheon-bank/src/bank.rs`: exposed `Bank::drain_to(&mut self, clock: Clock) -> Result<u64, Error>`.
  - `crates/rheon-py/src/lib.rs`, `python/rheon/_rheon.pyi`, `python/rheon/polars/_bank.py`, `tests/api_surface.txt`: exposed `ModelBank.drain_to(clock, *, spec=None, group=None) -> int` supporting float, int, `datetime` (naive & tz-aware with exact integer-ns conversion and tz matching), `date`, `timedelta`, and row-count clocks, emitting `ReadinessWarning` notices.
  - Docs & tests: `docs/how-to/learn-targets-known-late.md`, `CHANGELOG.md`, `writing_ratchet.toml` (`0` findings on both new `drain.rs` files), `crates/rheon-core/src/clock.rs` unit test, `crates/rheon-bank/tests/parity.rs` test, `tests/test_label_delay.py::TestDrainTo` (7 suites covering uninterrupted-stream bit-identity, sentinel-row oracle parity + clean `settled_frac`, partial vs full drain, `label_clock`, temporal/int/row clocks, `group=`/`spec=` filters, atomic step-back/dtype/cap refusals, `prior_from`, `kalman smooth_lag`, and mixed banks).
  - **§5 overlap:** Kept `stream.rs` and `bank.rs` changes minimal (new logic isolated in `stream/drain.rs` and `bank/drain.rs`, staying under `MAX_SOURCE_BYTES`).
- **What moves, cost & Rule 5:** **Zero output moves** (`scripts/compare_release.py --against 2.1.0`: PASS, `0` new moves), **zero per-row hot-path change** (only an off-path method, so no ABBA timing needed), **`0` extra state bytes**, `SCHEMA_VERSION = 72` unchanged.

### Task `610` — `dist_fit` on lattice data, and positive families

- **Status:** `part` (left unticked in `docs/PLAN.md`: `Start::fit` lattice/half-tied robustness & `O(1)` amortized backoff are complete under `SCHEMA_VERSION = 72`; the two new user-facing features — interval-censored lattice likelihood and positive families — require public API design choices per §4 and a `SCHEMA_VERSION` `72 -> 73` `macos-aarch64` fixture freeze blocked on Linux by `rheon-polars/tests/state_fixtures.rs:4965`).
- **Pre-fix diagnosis across 6 existing families on 11 lattice / zero-inflated datasets (verified against `scipy.stats.{t,gennorm,johnsonsu,norminvgauss}.fit`):**
  1. **`MAD == 0` permanent stall (`start.rs:349`):** Whenever `>= 50%` of buffered weight sat at one value (e.g., 60% zero-inflated returns, `N(0, 1.3)` rounded to tick `2.0`, trinary/binary), `self.median(Some(loc)) == 0.0` made `lik.guess(loc, 0.0)` return `None` before `self.wait` was set — blocking even families whose continuous MLE is finite (`skewt` for point mass `p < 2/3`, `ged`) AND running two `O(N log N)` median sorts on every row (`O(N^2 log N)` time).
  2. **Waiting-row `O(N)` scan (`start.rs:323`):** Even while `self.wait > 0` with no warm candidate (`cand.is_empty()`), `Start::fit` ran `make_contiguous()` and two full `O(N)` buffer scans on every row.
  3. **Continuous point-density singularity on coarse lattice data (also present in `scipy.stats.fit`):** For Student's `t(nu)` on a point mass of share `p`, `ll(c, s) ~ ((1 - p) * nu - p) * ln(s) -> +inf` as `s -> 0` whenever `p > nu / (1 + nu)` (`p > 0.50` for `t` at `df = 1`, `p > 0.667` for `skewt` at `df = 2`). Even `scipy.stats.{t,gennorm,johnsonsu,norminvgauss}.fit` collapses to `scale = 0.0` on `tick_2.0_t4` and `two_ticks_0.01`, whereas interval-binned likelihood `sum w_i ln(F(y_i + h/2) - F(y_i - h/2))` stays bounded `<= 0` and recovers true `(loc, scale, df)` cleanly (`tick_2.0_t4`: `scale 0.000 -> 1.069, df 5.36`; `two_ticks_0.01`: `scale 0.000 -> 0.00501` vs truth `0.005`).
- **What landed now (`SCHEMA_VERSION = 72`, `0` extra state bytes, `0` moves on continuous streams):**
  - `crates/rheon-core/src/dist_fit/start.rs`:
    1. Early exit `if self.wait > 0 && !warm { return None; }` before `make_contiguous()` and `O(N)` scans.
    2. When `mad == 0.0` and `kappa < 0.25` (provably impossible on distinct continuous values, since `kappa < 0.25 => max_i (w_i / W) < 0.5`), fall back to scaled mean absolute deviation `sqrt(pi/2) * sum (w_i / W) |y_i - loc|`, which is robust to heavy tails and strictly positive iff the buffer is non-constant; on failed `guess` with `kappa < 0.25`, set `self.wait = ceil(1.0 / kappa)` for geometric backoff.
  - `crates/rheon-core/src/dist_fit/start/tests.rs`: `mad_zero_fallback_activates_below_kappa_quarter_and_backs_off_on_constants` (tests both sides of `kappa = 0.25` and `<= 20` guess calls over 1,000 constant rows).
  - `tests/test_dist_fit.py`: `test_lattice_and_half_tied_streams_start_without_mad_zero_stall_or_quadratic_cost` (`skewt`/`ged` recover `> 300..942` rows on 60% zero-inflated and `sigma = 1.3` tick-2.0 data, chunk & save/load bit-identity, `t` at `p = 0.60 > 0.5` and `skewt` at `p = 0.68 > 2/3` stay safely withheld as `not_converged`, constant stream stays `degenerate_variance`).
  - `docs/MODELS.md` (`#### Tied and lattice values` under `dist_fit`), `CHANGELOG.md`, `docs/PLAN.md`.
  - **§5 overlap:** None.
- **What moves, Rule 5 & x86-64 release ABBA (`AMD EPYC 9B14`, 5x ABBA with identical-binary control, `taskset -c 0`, default and 64B-aligned layouts, load `1.78 -> 1.52`, `0` extra state bytes):**
  - `compare_release.py --against 2.1.0`: PASS (`0` new moves); `49/49` core + `28/28` polars `state_fixtures` pass (`SCHEMA_VERSION = 72`).
  - `t_cont_2k`: `18,882.0 -> 18,805.8 us` (`0.996x`, ctl `0.998x`, `SAME_BITS`) / `18,869.8 -> 18,951.8 us` (`1.004x`, ctl `1.002x`, `SAME_BITS`)
  - `skewt_cont_2k`: `34,642.7 -> 34,500.8 us` (`0.996x`, ctl `0.996x`, `SAME_BITS`) / `34,605.2 -> 34,662.1 us` (`1.002x`, ctl `0.995x`, `SAME_BITS`)
  - `t_zero_inf_4k` (`hl = 10,000`): `192.6 -> 142.0 ms` (`0.737x`, ctl `1.007x`) / `191.9 -> 139.8 ms` (`0.729x`, ctl `1.006x`); Python end-to-end flat `2.29 us/row` through `n = 16,000` (was `O(N^2 log N)`).
  - `t_const_4k` (`hl = inf`): `66,929.8 -> 306.5 us` (`0.005x`, **`218x` faster**) / `67,042.1 -> 311.1 us` (`0.005x`, **`215x` faster**).
- **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `DistFit::step_into` for `t_cont_2k`, `skewt_cont_2k`, `t_zero_inf_4k`, and `t_const_4k`.
- **Proposals for user / coordinator decision (remaining features needing API choices + `SCHEMA_VERSION` `72 -> 73` `macos-aarch64` fixture freeze):**
  1. **Lattice / interval-censored likelihood feature:**
     - Add an optional positive step parameter (proposed name: `step: float | None = None`, or `tick: float | None = None`) in `DistFitCfg` (`SCHEMA_VERSION` `72 -> 73`).
     - When set (`h > 0`), fit the interval likelihood `sum w_i ln(F(y_i + h/2; theta) - F(y_i - h/2; theta))` (bounded `<= 0`, no `scale -> 0` spike on any lattice), report `log_score = ln(F(y + h/2) - F(y - h/2))`, and decide whether `pit` reports mid-PIT `0.5 * (F(y - h/2) + F(y + h/2))` (Czado et al. 2009) or continuous `F(y)`, and whether `quantiles`/`es_levels` remain continuous latent values.
  2. **Positive families (`DistFamily` additions, `SCHEMA_VERSION` `72 -> 73`):**
     - **Recommended initial set** (all with `floc` defaulting to `0.0`, since 3-parameter free-`loc` MLE is unbounded as `loc -> min(y)` for `shape <= 1`, and user-supplied finite `floc` shifting support to `(floc, +inf)`):
       - **`lognormal`** (`scipy.stats.lognorm(s, loc=floc, scale=exp(mu))`): **exact one-pass `O(1)` weighted MLE** via `EwDiag` on `ln(y - floc)` (`32` B/target, zero start buffer, matches `scipy.stats.lognorm.fit(..., floc=floc)` to machine precision; closed-form `ppf`/`cdf`/`lower_es`/`log_score` via `libm::erfc` + `ndtri`).
       - **`gamma`** (`scipy.stats.gamma(a, loc=floc, scale=mean/a)`): **exact one-pass `O(1)` weighted MLE** via two `EwDiag`s on `x = y - floc` and `ln x` (`64` B/target, zero start buffer), solving strictly concave 1D `ln(a) - psi(a) = ln(mean(x)) - mean(ln x)` via Halley/Newton (`digamma`/`trigamma` + incomplete gamma already exist in `rheon-core` for `ged`!).
       - **`weibull`** (`scipy.stats.weibull_min(c, loc=floc, scale=scale)`): 2D `(ln scale, ln c)` recursive Newton/Fisher fit with `Start` + `Trusted` and closed-form expected Fisher information `I(theta)` (`c^2`, `1 - gamma_E`, `(pi^2/6 + (1 - gamma_E)^2)/c^2`), closed-form `ppf`/`cdf`/`log_score` and incomplete-gamma `lower_es`.
       - Optional exact one-pass additions: **`exponential`** (`32` B/target, `scale = mean(y - floc)`) and **`invgauss`** (`64` B/target, exact sufficient stats `mean(x)` and `mean(1/x)`).
     - **Open API decisions needed from user:** (a) family names (`lognormal` vs `lognorm`, `weibull` vs `weibull_min`, include `exponential`/`invgauss`?); (b) shape field names (`s`/`a`/`c` matching `scipy.stats` vs `sigma`/`shape`/`k`); (c) behavior on `y <= floc`: refuse the chunk (matching `glm` Gamma/log) vs skip row and emit a withheld reason (`non_positive`); (d) freeze new `v73` fixtures on `macos-aarch64` alongside the coordinator's single `72 -> 73` schema bump.

### Task `596` — CC-D's leftovers from review 584

- **Status:** `part` (left unticked in `docs/PLAN.md`: `X5-7` and 5/6 non-§5 `X5-9` twin oracle grids are complete; `X5-9` `gmm` is §5-deferred, `X2-4` is open on young `cusum_sq` + Rule 5, and the remaining review-584 item definitions exist only in untracked `.claude/coord/584/` on the coordinator's Mac).
- **Completed now:**
  - **`X5-7` (core config defaults registry test):**
    - Added `crates/rheon-core/tests/config_defaults.rs`: scans `crates/rheon-core/src/**/*.rs` exhaustively to verify all `53` `pub struct *Cfg` types and all `9` `Default`-implementing `*Cfg` structs (`AdwinCfg`, `AuditDistinctCfg`, `ClockCfg`, `DependenceCfg`, `EvidenceCfg`, `HoeffdingTreeClassifierCfg`, `HoeffdingTreeRegressorCfg`, `HoltCfg`, `KswinCfg`) plus auxiliary default extensions (`BocpdCfgExtras`, `EwClassOpts`, `HmmCfgExtras`, `KalmanObs`, `SarimaEstimate`), pinning every documented default field, validating/constructing each default config, and verifying named msgpack round-trips.
    - Added `core_default_configs_align_with_resolved_spec_defaults` in `crates/rheon-polars/tests/spec_defaults.rs`, asserting alignment between `rheon_core::*Cfg::default()` and `rheon_polars::resolved_defaults` on minimal specs (`dependence` at `half_life="inf"`, `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `holt` with `min_weight=1.0`, and `ewridge(evidence=True)`).
  - **`X5-9` (50-seed twin oracle grids for all 5 non-§5 `LEDGER_PENDING` kinds):**
    - Added 5 registered 50-seed `@pytest.mark.oracle_grid` groups (`13` new ledger cases) to `tests/test_second_opinion_grids.py` with `ledger.guard` + `ledger.record`, applied native `linux-x86_64` numbers to `oracles.toml`, recorded their 24-bit quantized hashes in `oracle_hashes.toml` (preserving `[meta] platform = "darwin-arm64"`), updated `docs/records/ORACLE-COVERAGE.md`, and shrank `LEDGER_PENDING` in `tests/test_oracle_ledger.py` from `6` to `1` (`{"gmm"}` only; fixed `has_group` so `vector_ar` does not spuriously satisfy `ar`):
      - `second_opinion_grids.dist_fit` (`scipy 1.18.1`, `n=4,000`): `t_ll_gain` worst `0.131428` / p95 `0.117931` (`49` reported, `t_withheld = 1`), `nig_ll_gain` worst `10.1828` / p95 `0.435712` (`48` reported, `nig_withheld = 2`).
      - `second_opinion_grids.tdigest` (`tdigest 0.5.2.2`, `numpy 2.5.2`, `n=10,000` Student-t(3)): `rank_err_vs_exact` worst `0.0021` / p95 `0.0015`, `rank_gap_vs_package` worst `0.0024` / p95 `0.0015`.
      - `second_opinion_grids.ddsketch` (`ddsketch 3.0.1`, `numpy 2.5.2`, `n=10,001` Pareto(2.5), `alpha=0.01`): `exact_rel_err` worst `0.00998266` / p95 `0.00995819`, `package_rel_gap` worst `1.66155e-16` / p95 `1.66155e-16` (derived floor `4 eps`).
      - `second_opinion_grids.vector_ar` (`statsmodels 0.15.0`, `k=3, p=2, h=8, n=600`): `irf_rel_gap` worst `3.10862e-15`, `orth_irf_rel_gap` worst `3.42019e-15`, `stderr_rel_gap` worst `4.41453e-15`, `fevd_rel_gap` worst `1.77636e-15` (derived floor `1e-12`).
      - `second_opinion_grids.random_cut_forest` (`rrcf 0.4.4`, `400` batch trees vs `1,000` forest trees): `codisp_z_gap` worst `2.49269` / p95 `2.28352` (all 50 seeds within `4.5 SE`).
- **What moves, cost & Rule 5:** **Zero product code or output moves** (`scripts/compare_release.py --against 2.1.0`: PASS, `0` new moves; `SCHEMA_VERSION = 72` unchanged; `0` extra state bytes; no per-row path changed so no ABBA timing needed). `scripts/oracles.py raises`: PASS (`66` committed versions read).
- **What is left for coordinator / user (not in git or §5-deferred):**
  - `X5-9` `gmm` twin grid: deferred because `gmm` is in coordinator's §5 wave (PLAN 641); once merged, add `second_opinion_grids.gmm` and drop `"gmm"` from `LEDGER_PENDING`. Also verify the 5 new 24-bit hashes on `darwin-arm64` via `oracles.py rerun` at merge.
  - `X2-4` (`breaks.rs` `SCALE_ROWS`): reverted in `9be87243c` because replacing `SCALE_ROWS = 10` with `t_as_normal(v / s, nu)` from `nu = 1` induces positive correlation among early `z_t^2` (shared early `v_1^2, v_2^2` in `s_t^2`), oversizing `young_cusum.rs` `cusum_sq` (`8.4%` vs `5.3%`), and moving `breaks` alters `bank_diagnosed` (`macos-aarch64` fixture / Rule 5 decision needed).
  - Untracked `.claude/coord/584/` items with no specification in git: `X5-11 (c)` and `(d)` (note `(a)`/`(b)` landed in `690045569`/`9be87243c`; `rheon-polars/tests/state_fixtures.rs:4965` still hard-asserts `current.writer == f.writer` and was NOT relaxed per §4), `X2-2`, `X2-3`, `X2-6`, `X2-7`, `M2-7`, `P7-8a` (note `P7-8` random-walk / `few_values` landed in `225f14f2d`/`a309fed43`), any follow-ups beyond already-landed `M15-9` (`164b8f4e1`), `M8-4` / `M8-5` (`335703345`/`8af8e4db7`, also §5-overlapping on `expectile`/`glm`), and Fable's review of the 15 oracle drifts against `2.0.0`.

### Task `598` — X4's leftovers from review 584

- **Status:** `part` (left unticked in `docs/PLAN.md`: incomplete-gamma docstring + 50-digit `mpmath` pin, `X4-5`'s keyword test, and `X4-3`'s comparison-script scope docs/test are complete; `X4-10..13` and `X4-16..18` "code and naming" definitions exist only in untracked `.claude/coord/584/`).
- **Completed now:**
  - **Incomplete gamma docstring & 50-digit `mpmath` verification (`tests/test_second_opinion_special.py`):**
    - Measured `gamma_p` and `gamma_q` near `a = 1/2` against 50-digit `mpmath`: below the `x = 1.5` cutoff (`gamma_p` small-`a` series), `gamma_q(0.5, 0.72)` is `0.24 ulp` (`scipy` `123 ulps`), `gamma_q(0.5, 1.08338)` is `4.42 ulps` (`scipy` `156 ulps`), rising to `14.5 ulps` at `x = 1.46`; past `x = a + 1 = 1.5` (continued fraction reading `ln_gamma(a)`'s 20-step shift recurrence below 20), `gamma_q(0.5, 1.8498)` is `13.4 ulps` (`gamma_p` `1.0 ulp`), peaking at `48.1 ulps` at `x = 1.74` (and `43-71 ulps` at nearby `a ≈ 0.5`).
    - Replaced the inaccurate "within 4 half-ulps" claim in `TestSpecialFunctionsAreScipys`'s docstring with the exact measured mechanism and bounds, and pinned `(0.5, 1.8498)` (`gamma_p <= 4`, `gamma_q <= 16`) and `(0.5, 1.74)` (`gamma_p <= 4`, `gamma_q <= 52`) directly against 50-digit `mpmath` in `test_the_definitions_at_fifty_digits`.
  - **`X4-5` keyword test (`tests/test_changelog_shape.py`):**
    - Added `api_surface_symbols`, `unnamed_new_keywords`, and `test_every_new_public_keyword_since_the_last_release_is_in_the_changelog`, verifying every new public keyword, spec constructor, `ModelBank` method/parameter, frame-namespace method, and helper function added in `tests/api_surface.txt` since the last release tag appears in `CHANGELOG.md` above that tag (`229/229` in `v2.0.0 -> v2.1.0` and `1/1` `drain_to` in `v2.1.0 -> HEAD`, plus synthetic failing-case self-test; skips git-tag checks gracefully in shallow clones).
  - **`X4-3` comparison script scope (`docs/RELEASE-READINESS.md`, `docs/TESTING.md`, `scripts/compare_release.py`, `tests/test_release_compare.py`):**
    - Verified `release_probe.py` already covers all `47/47` `ModelKind::KINDS`, added the missing `garch predicts a variance` and `dcc predicts a correlation` rows to `docs/TESTING.md`'s `PATHS` table, and explicitly documented all surfaces outside `compare_release.py` (all six helper modules `rheon.gram`, `rheon.corr`, `rp.eval`, `rp.ops`, `rp.stream`, `rp.sim`, internal GBDT helpers, non-`fit_predict` `ModelBank` methods, `threads=`, and `rheon-cli`/`rheon-bank`).
    - Added `test_the_comparison_scope_docs_match_the_probe_and_helper_modules` in `tests/test_release_compare.py` to keep `docs/TESTING.md` aligned with `release_probe.PATHS` and `docs/RELEASE-READINESS.md` aligned with all non-`spec` public helper modules.
- **What moves, cost & Rule 5:** **Zero product code or output moves** (`scripts/compare_release.py --against 2.1.0`: PASS, `0` new moves; `SCHEMA_VERSION = 72` unchanged; `0` extra state bytes; no per-row path changed so no ABBA timing needed).
- **What is left for coordinator (not in git):** Exact finding specifications for `X4-10`, `X4-11`, `X4-12`, `X4-13`, `X4-16`, `X4-17`, and `X4-18` ("code and naming"), which exist only in untracked `.claude/coord/584/`.

### Task `599` — A target seen on every row reports the shared weight exactly

- **Status:** `part` (left unticked in `docs/PLAN.md`: all schema-72-compatible parts — windowed `ddsketch`, windowed `power_variation`, and windowed `realized` — are implemented and verified with `SCHEMA_VERSION = 72`; `holt`, unwindowed `power_variation` / `realized`, `ew_class`, and lowering `crates/rheon-bench/tests/allocations.rs:335` from `1.02` back to `1.0` strictly require a `SCHEMA_VERSION` `72 -> 73` layout bump blocked on Linux by `crates/rheon-polars/tests/state_fixtures.rs:4965`).
- **Completed now (`SCHEMA_VERSION = 72`, `0` extra state bytes):**
  - **Windowed `ddsketch` (`crates/rheon-core/src/ddsketch_model.rs`, `crates/rheon-core/src/ddsketch/model_tests.rs`):**
    - Unwindowed `ddsketch` already performs the exact same `* f; += weight` operations on `w_sum` and `target_w[j]` for every in-step target (including zero-weight rows).
    - Windowed `ddsketch` already persists `ring: Option<Ring>` (`ring.w.len()`) and `target_n: Vec<u64>`, verified by `has_shape()`. Added `DdSketchModel::fill_target_weights`: whenever `target_n[j] == ring.w.len() as u64` (target `j` present on every row currently in the window), both `read_into` and `target_n_eff_into` now report `self.w_sum` directly, eliminating rounding divergence after a `w²`/bucket `sum_again` resum or after a missed row ages out of the window.
    - Verified by `a_windowed_in_step_target_reports_the_shared_weight_exactly` (explicitly triggers `target_w[0].to_bits() != w_sum.to_bits()` via `cancels(w * w, tw2)` while proving `step.target_n_eff.is_empty()` and exact bit agreement on both `window_rows` and `window_clock` with `stamp_next`).
  - **Windowed `power_variation` (`crates/rheon-core/src/power_variation.rs`, `power_variation/series.rs`, `power_variation/tests.rs`) & Windowed `realized` (`crates/rheon-core/src/realized.rs`, `realized/series.rs`, `realized/window_tests.rs`):**
    - Both already persist `window.rows: VecDeque<Held>` and `series[j].held: VecDeque<Entry>` (strictly increasing `seq` subsequence of `window.rows`, verified by `has_shape()`), so `s.held_len() == w.rows.len()` holds iff target `j` was present on every row currently in the window.
    - Added `Window::rebuild_weight` and cancellation / `f64::MAX` rebuild checks in `drop_oldest` matching `Series::take` / `Series::rebuild(NW)`, so a huge weight leaving a window cannot leave `w.weight()` less accurate than `s.weight()`.
    - Added `target_weight(&self, s: &Series) -> f64` returning `w.weight()` when `s.held_len() == w.rows.len()`, used in `read_here`, `target_n_eff_into`, and the `min_weight` gate in `Series::read` (preserving hard rule 8 without moving `count()` / `period` / `tq_raw`).
    - Verified by `a_windowed_in_step_target_reports_the_shared_weight_exactly` in both `power_variation::tests` and `realized::window_tests`.
- **What moves, cost & Rule 5:**
  - `scripts/compare_release.py --against 2.1.0`: PASS (`8,306` fields of `630` specs, `0` new moves).
  - `rheon-core` `49/49` and `rheon-polars` `28/28` `state_fixtures`: PASS (`SCHEMA_VERSION = 72`, `0` extra state bytes, `0` Rule 5 exceptions).
  - **Measured x86-64 cost (`AMD EPYC 9B14`, release, 5x ABBA with identical-binary control, `taskset -c 0`, default load `1.75 -> 1.69`, aligned64 load `1.69 -> 1.63`, `50,000` rows, `window_rows = 200`, `2` targets, `step_into`):**
    - `ddsketch_win_rows_50k`: `1,632.11 -> 1,690.55 ns` (`1.036x`, ctl `1.000x`) / `1,696.81 -> 1,737.76 ns` (`1.024x`, ctl `1.001x`), `11,184 -> 11,184` B, `SAME_BITS`
    - `pv_win_rows_50k`: `219.49 -> 227.42 ns` (`1.036x`, ctl `1.003x`) / `218.82 -> 226.87 ns` (`1.037x`, ctl `0.998x`), `22,600 -> 22,600` B, `SAME_BITS`
    - `realized_win_rows_50k`: `273.69 -> 276.71 ns` (`1.011x`, ctl `1.002x`) / `272.34 -> 276.19 ns` (`1.014x`, ctl `1.001x`), `25,960 -> 25,960` B, `SAME_BITS`
  - **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `step_into` for windowed `ddsketch`, `power_variation`, and `realized` (`window_rows = 200`, 2 targets).
- **Linux `state_fixtures.rs` `writer` blocker & exact `SCHEMA_VERSION` `72 -> 73` design for remaining parts (owed on `macos-aarch64`):**
  - **Why `72 -> 73` cannot freeze on this Linux host:** Bumping `SCHEMA_VERSION` `72 -> 73` requires freezing `v72/` fixtures and regenerating all current fixtures at `schema = 73` in both `crates/rheon-core/tests/state_fixtures.rs` and `crates/rheon-polars/tests/state_fixtures.rs:4635` (`assert_eq!(bank.schema, SCHEMA_VERSION)`). Unlike `rheon-core/tests/state_fixtures.rs:1256` (which skips the exact-byte check with a warning when `current.writer != f.writer`), **`crates/rheon-polars/tests/state_fixtures.rs:4965` hard-asserts `assert_eq!(current.writer, f.writer)`** against every archived `v61..=v72` fixture (all written on `"macos-aarch64"`). Regenerating `rheon-polars` current fixtures on Linux writes `writer = "linux-x86_64"` and fails line 4965 across all 12 kept schemas; per §4 we did NOT spoof `writer` or relax line 4965. (This same blocker governs any `72 -> 73` layout bump in Wave 3 such as new `ModelState` tree/ensemble variants or Task 602 Option B.)
  - **Exact design for the remaining 4 models under the coordinator's single `72 -> 73` bump on `macos-aarch64`:**
    1. **`holt` (`crates/rheon-core/src/holt.rs`, `holt/ets.rs`) + `crates/rheon-bench/tests/allocations.rs:335`:** Root cause of the Windows-2022 `1.016` allocations/row in `allocations.rs:129` is the zero-weight sizing row (`d_clock = 1.0, weight = 0.0`): `w_sum` decays immediately (`w_sum * decay(1.0)`) while `w_level[j]` defers decay into `since[j]` and applies `decay(2.0)` on the next row, parting ways by 1 ulp on Windows `exp2`. Add persisted `#[serde(default)] in_step: Vec<bool>` (initialized `vec![true; m]`, cleared to `false` on any positive-weight row where target `j` is absent or rejected by the multiplicative positivity guard, and cleared on `fit_start` if any replayed row was rejected; restored schema `< 73` defaults to empty = legacy `w_level[j]` path so `v61..v72` continue identically). When `in_step.get(j) == Some(&true)`, `target_n_eff_into` reports `self.w_sum` (to the bit), add a `holt` fixture exercising both `in_step = true` and `false` (after a missed row), declare `Moves: holt.weight_sum_*` if any probe moves by 1 ulp, and lower `("holt", 0.0, 1.02, 1.0)` back to `("holt", 0.0, 1.0, 1.0)` in `crates/rheon-bench/tests/allocations.rs:335` (kept at `1.02` now so Windows-2022 CI stays green).
    2. **Unwindowed `power_variation` & unwindowed `realized`:** `w_sum` is plain `f64` (`f * w_sum + w`) while `Series::weight()` is Knuth TwoSum (`hi[NW] + lo[NW]`), and neither persists a row count in unwindowed mode. Add persisted `#[serde(default)] in_step: Vec<bool>` on `PowerVariation` and `Realized` (or `Series::in_step: Option<bool>`, defaulting to `None`/`false` on schema `< 73`), initialized `true` on `new()`, cleared on any positive-weight unwindowed row where `y[j]` is absent, and checked in `target_weight` before falling back to `s.weight()`.
    3. **`ew_class` (`crates/rheon-core/src/ewclass.rs`):** `n_eff` tracks all accepted rows (labelled or unlabelled) while `target_n_eff_into` sums `classes[c].n_eff()` (rounding differs across classes). Add persisted `accepted_rows: u64` on `EwClass` (and in `ClassMoments` for windowed `ew_class`, or `in_step: bool` for unwindowed + `unlabelled_rows: u64` in `ClassMoments` so a windowed `ew_class` recovers exact shared weight once an unlabelled row ages out of the window); when every accepted row in scope was labelled (`accepted_rows == sum(class.rows_learned())`, windowed difference matching), report `self.n_eff()` to the bit.

### Task `597` — The `libm` audit (`X1-8`)

- **Status:** `part` (left unticked in `docs/PLAN.md`: complete 59-file production audit across `rheon-core` and `rheon-polars`, exhaustive Rust table test `crates/rheon-core/tests/libm_audit.rs`, `//!` case documentation across all 42 non-§5 kept files, `docs/TESTING.md` update, and immediate migration of 3 zero-fixture-conflict files to platform `f64::*` are done; 6 non-§5 files + 2 mixed-file per-row calls are queued for platform migration alongside a `macos-aarch64` fixture refresh, and 8 coordinator-owned §5 files are left untouched until merge).
- **Complete 59-file production inventory (`crates/rheon-core/src` + `crates/rheon-polars/src`):**
  - **Moved to platform `f64::*` now (`3` files, verified free of production `libm::` by `MOVED_TO_PLATFORM` in `libm_audit.rs`):**
    1. `crates/rheon-core/src/robust/norms.rs` (`libm::sin`, `libm::exp` -> `f64::sin`, `f64::exp`; per-row IRLS weights for `Andrews`/`Ramsay`, zero fixtures hit them). **Reverted at the merge (2026-12-09):** these weights drive the redescending IRLS refit, whose `converged()` stop compares at the rounding, and feed the saved Gram: case 1 of the libm rule. `norms.rs` keeps `libm` and is in `AUDIT` as `DiscreteOutcome`.
    2. `crates/rheon-core/src/vector_ar.rs` (`libm::log1p` -> `f64::ln_1p`; continuous Granger LR statistic, zero fixtures hit `GrangerKind::Lr`).
    3. `crates/rheon-core/src/vector_ar/reads.rs` (`libm::exp` -> `f64::exp`; read-only FPE display while `vector_ar/fit.rs` stays in log-space with `libm::log`, zero fixtures hit `Fpe`).
  - **Kept under the 4-case rule with explicit `//!` module-doc case statements (`40` non-§5 files):**
    - **Case 1 (`DiscreteOutcome`, `28` files):** `ar.rs`, `audit/hll.rs`, `boundary.rs`, `conformal_variants.rs` (`ceil()` discrete ring size), `corrchange.rs`, `corrchange/crit_table.rs`, `dcc.rs`, `dcc/mat.rs`, `dist_fit.rs` + 10 submodules (`fit4.rs`, `ged.rs`, `ged/fit.rs`, `johnson_su.rs`, `nig.rs`, `skew_t.rs`, `skewt_fit.rs`, `start.rs`, `student_t.rs`, `t_fit.rs`, also Case 2 recursive Fisher state), `garch/math.rs`, `hoeffding_tree_classifier.rs`, `hoeffding_tree_classifier/observer.rs` (also Case 4 `erf`), `hoeffding_tree_regressor.rs`, `realized/series.rs` (`lm_jump` Case 1 + `erfc` Case 4; per-row `cbrt` queued below), `sarima/est.rs`, `vector_ar/fit.rs`, and `rheon-polars/src/spec/conformal.rs` (`ceil()` discrete ring size).
    - **Case 2 (`AccumulatesWithRows`, `1` file):** `family.rs` (`LibmMath` only, for recursive clipped nonlinear filters; `StdMath` uses platform `f64`).
    - **Case 3 (`BytesCompared`, `2` files):** `clock.rs` (`Decay::portable_factor` only, for Arrow window bytes compared byte for byte; `Decay::factor` uses platform `exp2`/`powf`), `philox.rs` (deterministic cross-OS PRNG draws).
    - **Case 4 (`NoPlatformCounterpart`, `9` files):** `ewm_moments/layout.rs` (`scalbn`), `garch/horizons.rs` (`erfc`), `health_ks.rs` (Smirnov asymptotic KS survival + series stop), `power_variation/series.rs` (`frexp`/`scalbn`/`tgamma`; per-row `pow` queued below), `root.rs` (`scalbn`), `special.rs`, `special/bessel.rs`, `special/beta.rs`, `special/gamma.rs`, `special/normal.rs` (note: `special` is 5 files, total 40 across Cases 1-4).
  - **Kept as setup-only / zero per-row cost (`CostsNothingSetup`, `2` files, `"unless a timing shows the copy costs nothing there"`):**
    - `deco/level.rs` (`Nodes::new` runs once per distinct column count `n` and caches the quadrature table).
    - `power_variation.rs` (`PvKernel::TukeyHanning` `libm::cos` runs once at `Plan::of` construction).
  - **Queued for platform migration when `macos-aarch64` fixtures can refresh (`PendingPlatformMoveMacOsFixtures`, `6` whole files + `2` per-row calls in mixed files — NOT migrated on Linux because committed `"macos-aarch64"` fixtures hold `tol = 0.0` on macOS and `rheon-polars/tests/state_fixtures.rs:4965` enforces `current.writer == f.writer`):**
    1. `rheon-core/src/holt/ets.rs` (`libm::expm1` x2 in `damped_steps`; line 585 already calls platform `exp2`; hits `holt_season_mul_damped.rs`).
    2. `rheon-core/src/scores.rs` (`libm::log` x2 in `binary_log_loss`; hits `rheon-polars` `bank_diagnostics_ext.rs`).
    3. `rheon-core/src/sgd/variants.rs` (`libm::expm1` in `invariant_scale`; hits `sgd_variants.rs` + `bank_regression_variants.rs`).
    4. `rheon-core/src/sandwich.rs` (`libm::exp`, `libm::cbrt` x3 in `hall_sheather`; hits `bank_robust_se_types.rs`).
    5. `rheon-core/src/dependence/mi.rs` (`libm::log` x5; hits `golden.rs:1842` `check_bits` + 7 `dependence*.rs` fixtures).
    6. `rheon-polars/src/windows/profile/harm.rs` (`libm::cos`, `libm::sin` in `basis`, whose comment notes state already uses platform `exp2`; hits `with_windows_profile*.rs`).
    - Plus per-row non-Case-4 calls in mixed files: `rheon-core/src/realized/series.rs:297` (`libm::cbrt`, hits `realized_window` `check_bits` + 5 `realized*.rs` fixtures) and `rheon-core/src/power_variation/series.rs:150,643` (`libm::pow`, hits `power_variation_window` `check_bits` + 4 `power_variation*.rs` fixtures).
  - **Deferred for Section 5 coordinator overlap (`DeferredOverlap`, `8` files — untouched to avoid merge conflicts, all registered in `libm_audit.rs`):**
    - `cluster/gmm.rs` (`log` — Case 1 BIC), `kalman/innovation.rs` (`log` — candidate to move to `f64::ln`), `kalman/nonlinear.rs` (`exp`/`expm1`/`log`/`pow` — Case 2), `krls/ald.rs` (`hypot` — review vs `f64::hypot`), `krls/kernel.rs` (`exp` — review vs `golden.rs` `check_bits`), `krls/window.rs` (`hypot` — review vs `f64::hypot`), `spectral.rs` (`cos`/`sin` — Case 2 running phase), `streampca.rs` (`log` — Case 1 eigenvalue gap test).
- **Table test & docs:**
  - Added `crates/rheon-core/tests/libm_audit.rs`: scans every non-test `.rs` file in `crates/rheon-core/src` and `crates/rheon-polars/src`, enforces 1-to-1 file & exact sorted `libm::*` function-set equality with `AUDIT`, ensures `MOVED_TO_PLATFORM` stays `libm`-free, and verifies every kept audited file names `libm` and its case in its `//!` module doc.
  - Updated `docs/TESTING.md#the-math-librarys-last-bits` to cite `crates/rheon-core/tests/libm_audit.rs`.
- **What moves, cost & Rule 5:**
  - `scripts/compare_release.py --against 2.1.0`: PASS (`8,306` fields of `630` specs, `0` new moves).
  - `rheon-core` `115/115` `golden`, `49/49` core + `28/28` polars `state_fixtures`, and `libm_audit`: PASS (`SCHEMA_VERSION = 72`, `0` extra state bytes).
  - **Measured x86-64 cost (`AMD EPYC 9B14`, release, 5x ABBA with identical-binary control, `taskset -c 0`, default load `1.73 -> 1.73`, aligned64 load `1.73 -> 1.75`):**
    - `ramsay_weight_200k`: `11.91 -> 6.49 ns` (**`0.545x`**, ctl `1.008x`) / `11.82 -> 6.22 ns` (**`0.526x`**, ctl `1.000x`), `SAME_BITS` (`1.8-1.9x` faster)
    - `andrews_weight_200k`: `20.38 -> 19.32 ns` (**`0.948x`**, ctl `1.002x`) / `27.05 -> 19.20 ns` (**`0.710x`**, ctl `1.006x`), `SAME_BITS`
    - `huber_ramsay_k5_50k`: `539.66 -> 528.58 ns` (`0.979x`, ctl `0.995x`) / `530.00 -> 504.48 ns` (`0.952x`, ctl `0.999x`)
    - `huber_andrews_k5_50k`: `546.62 -> 553.23 ns` (`1.012x`, ctl `0.996x`) / `536.82 -> 523.45 ns` (`0.975x`, ctl `1.000x`)
  - **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `HuberNorm::Andrews`/`Ramsay` (`weight` and `Robust::step_into`), plus any of the 6 `PendingPlatformMoveMacOsFixtures` files migrated on `macos-aarch64`.

### Task `614` — Trees and ensembles: oracle-library scan and design note

- **Status:** `done` (not in this base's `docs/PLAN.md` because `614–621` were added after `143eb1f23`; coordinator ticks on `main`).
- **Deliverables:**
  - `docs/records/TREES-AND-ENSEMBLES-DESIGN.md` (`<!-- kind: record -->`), linked in `docs/README.md` beside `HOEFFDING-TREES-DESIGN.md`.
- **Oracle scan summary (`river 0.26.1` inspected directly in `.venv` + reproduced live; MOA/CapyMOA cited from papers since JVM is absent on this host):**
  - Scanned all 7 families (`ARFClassifier`/`ARFRegressor`, `HoeffdingAdaptiveTreeClassifier`/`Regressor`, `AMFClassifier`/`AMFRegressor`, `Bagging*`/`ADWINBagging*`/`LeveragingBagging*`/`AdaBoost*`/`ADWINBoosting*`/`BOLE*`, `SGTClassifier`/`SGTRegressor`, `AMRules`, `HoeffdingTreeRegressor` linear leaves + existing bank `conformal=`) plus `EFDT` and `SRP` context.
  - Verified and reproduced 10 upstream `river 0.26.1` bugs/departures (never to replicate): `ADWINBaggingClassifier` (feeds accuracy `y_pred == y`, triggers on accuracy increase, resets highest-accuracy member, in-sample `predict_one`), `ADWINBoostingClassifier` (same + hardcodes `poisson(1)`), `LeveragingBaggingClassifier` (`me` `AttributeError: rand`, `half` `TypeError: randint(2)`, in-sample `predict_one`), `AdaBoostClassifier` (`model_weight = 1.0` when `epsilon > 0.5`), `ARFRegressor` (weighted-mean divides by `n_models` twice: predicts `2.0` on constant `y = 10.0` at `n_models = 5`; omits `min_samples_split` in `_new_base_model`), `HATC`/`HATR` (`_alternate_tree.learn_one` passes main branch's `parent`/`parent_branch` so first alternate split overwrites main branch bypassing `switch_significance`; `traverse` calls `.append()` instead of `.extend()`; `HATR` `z`-test lacks zero-variance guard), `AMFClassifier` (increments `n_samples` before computing log-loss predictive probability), `SGTClassifier`/`SGTRegressor` (double-sigmoid `sigmoid(sigmoid(logit))` in `BinaryCrossEntropyLoss`, `left_dlms +=` across bins, asymmetric `gamma` comparison, null-split `reset()` quadratic grace-period slowdown `20 -> 60`, `StaticQuantizer` `ZeroDivisionError` on constant warm-start), `AMRules` (`int(w)` truncation, `hash(rule)` dict collisions, unbounded rules), and `BaseSRPEnsemble._VALID_TRAINING_METHODS` typo.
- **Design questions settled:**
  1. **`half_life`/decay vs drift-replacement (jointly with `606`):** Keep orthogonal (`half_life = "inf"` default; optional exponential forgetting via Kish effective sample size $n_{\text{kish}} = W^2 / W_2$, exact Hoeffding exponent for weighted bounded sums with asymptotic ceiling $(1+f)/(1-f)$, reliability-weights variance $S / (W - W_2 / W)$, and monotonic cumulative weight for `grace_period`; ADWIN remains row-observation-based per `SPAN-INVENTORY.md`).
  2. **Ensemble size inside `max_state_bytes` & `stream.rs` headroom:** Bounded `Adwin` (`max_width = 2048` -> `1.2–2.4 KiB`), exact per-family byte formulas showing `M = 10` ensembles fit default `256 KiB` cleanly (`ARF` observes only `sqrt(k)` features per leaf -> `26.9–39.0 KiB` min for clf, `73.5–137.5 KiB` for reg; `AMF` derives `max_nodes` in closed form), graceful at-cap degradation without `HeldCap` row refusal, and mandatory `stream/any_model.rs` extraction before Wave 3B (`stream.rs` is `254,356 B` vs `MAX_SOURCE_BYTES = 260_000`).
  3. **Testing random draws:** Deterministic `rheon_core::philox` lanes `4..=8` (pure integer + `libm` Poisson/Exponential/subspace), structural invariance tests modeled on `tests/test_bandit.py::TestPoliciesAndPhilox`, direct goodness-of-fit tests (mean/var/$\chi^2$/KS over 20k draws), and 20–50 seed accuracy/calibration grids against unbugged `river` paths + paper references in `oracles.toml`.
  4. **Linux `SCHEMA_VERSION` `72 -> 73` staging:** Keep `SCHEMA_VERSION = 72` untouched on Linux (`rheon-polars/tests/state_fixtures.rs:4965` asserts `current.writer == f.writer` against `"macos-aarch64"` `v61..=v72`), build complete oracle-verified `rheon-core` models first, and stage clean `v72 -> v73` wiring for the coordinator's single macOS fixture freeze.
- **Recommended implementation order:** `614` -> `606` -> `608` -> (`stream.rs` split + `621` shared `LeafLinear` & intervals) -> `615` (ARF) -> `616` (HAT) -> `617` (AMF) -> `619` (SGT) -> `620` (AMRules) -> `618` (Online Bagging/Boosting wrappers).
- **Questions for user / coordinator (detailed in `TREES-AND-ENSEMBLES-DESIGN.md` §7.3):** (1) Confirm building `621` shared `LeafLinear` right before `615` ARF so `ARFRegressor` defaults to `"adaptive"` from day one; (2) keep `hoeffding_tree_regressor` default `leaf_prediction = "mean"` (zero `v2.1.0` moves) while defaulting new kinds (`arf_regressor`, `hat_regressor`, `am_rules`) to `"adaptive"`; (3) polymorphic `online_bagging`/`online_boosting` wrapper specs vs separate classifier/regressor constructors for `618`; (4) binary + softmax multi-class support (`C >= 2`) for `sgt_classifier` (`619`).
- **What moves, cost & Rule 5:** Docs-only (`0` code/output/state/fixture changes; `SCHEMA_VERSION = 72`).

### Task `606` — Hoeffding trees under weights and decay

- **Status:** `part` (left unticked in `docs/PLAN.md`: complete empirical `river 0.26.1` oracle study, mathematical design + `v72 -> v73` layout/loader specification in `docs/records/TREES-AND-ENSEMBLES-DESIGN.md` §3, `docs/MODELS.md` frequency-weight scaling & Hellinger range clarifications, and `river` frequency-weight parity + extreme-weight finiteness tests are done under `SCHEMA_VERSION = 72`; implementing persisted `Decay` + `w2` + `last_clock` requires a user decision on undecayed weight semantics per §4 and a `SCHEMA_VERSION` `72 -> 73` `macos-aarch64` fixture freeze blocked on Linux by `crates/rheon-polars/tests/state_fixtures.rs:4965`).
- **Empirical oracle findings (`river 0.26.1` vs `v2.1.0` vs exact Kish/decayed):**
  - `river 0.26.1` treats `w` strictly as frequency weights (`rheon` `merit_preprune=False` matches `river` to `< 1e-11` across `w * 0.05` and `w * 10.0`). At `w = 0.05`, `GaussianSplitter` / `GaussianObs` has zero variance until $\sum w > 1.0$ (row 33 in `river`); at `w = 1e-3`, regressor never splits (`tail MAE 0.9847` vs `0.1239` at `w = 1`); at `w = 1e4`, regressor splits every row and degrades `2.8x` (`MAE 0.3519`). Across `w in {1e-10, 1e-3, 1e4, 1e100}`, `v2.1.0` emits `0` NaNs.
  - **Pure-noise false splits (20 seeds, `n = 1500, k = 4, grace_period = 50, delta = 1e-4, merit_preprune = True`):**
    - `w = 1`: `0/20` everywhere.
    - `w = 100`: `20/20` false splits under frequency weights (`247` leaves in `river`, regressor `max_diff = 2.90`) -> **`0/20`** under Kish $n_{\text{kish}} = W^2 / W_2$ (both clf & reg).
    - Skewed `E[w] = 1` (`90%` at `0.1`, `10%` at `9.1`, $n_{\text{kish}} = N / 8.29$): `3/20` clf false splits & reg `max_diff = 2.24` (`t^2` inflated `8.29x`) -> **`0/20`** under Kish (both clf & reg).
    - Decayed `hl = 100, w = 100`: `20/20` with raw decayed $W$ -> **`0/20`** with Kish $n_{\text{kish}}$.
  - **Abrupt drift recovery (regime flip at row 1,500; rows 1,700–3,000, 10 seeds):**
    - Classifier accuracy: `hl = inf` (`v2.1.0`/`river`) **`0.0561`** -> `hl = 500` `0.8055` -> `hl = 150` **`0.9956`** -> `hl = 50` `0.9930`.
    - Regressor MAE (noise $\sigma = 0.25$, Bayes `0.20`): `hl = inf` **`1.9597`** -> `hl = 500` `1.0433` -> `hl = 150` `0.3780` -> `hl = 50` **`0.2575`**.
  - **Weight-scale invariance (`0.001*w`, `1*w`, `100*w` on uneven exponential clock `dt ~ Exp(1.5)`, `hl = 150`):** `0/800` clf diffs, `4.44e-16` max reg diff, identical leaf counts.
- **Exact mathematical design (`TREES-AND-ENSEMBLES-DESIGN.md` §3.2–3.4):**
  - Exact weighted Hoeffding exponent $n_{\text{kish}} = W^2 / W_2$ ($W \leftarrow f W + w$, $W_2 \leftarrow f^2 W_2 + w^2$), reliability-weights variance $S / (W - W_2 / W)$ ($n_{\text{kish}} > 1$), Kish two-sample $t$-test (`df = n_L + n_R - 2`, `ss_L = n_L * S_L / W_L`), positive-weight row `grace_period` (avoiding steady-state stall when $W_{\infty} < \text{grace\_period}$), `min_child_weight`/`nb_threshold` on $n_{\text{kish}}$, lazy $O(1)$ per-slot decay on `QoSlot` (`last_clock: f64`, exact Chan merge `w2 = a.w2 + b.w2`), lazy leaf decay + decayed pooled `mean +/- 3*sd` candidate range clipping on `GaussianObs`, and internal `(weight, multiplicity)` updates for Poisson bagging in ARF/HAT/618. Reduces bit-for-bit identically to `v2.1.0`/`river` on unweighted undecayed streams.
- **Changes landed now (`SCHEMA_VERSION = 72`, `0` output/state/fixture moves):**
  - `docs/records/TREES-AND-ENSEMBLES-DESIGN.md` (§3.3–3.4), `docs/MODELS.md` (frequency-weight scaling note & Hellinger `R = sqrt(2)` fix), `tests/test_hoeffding_tree_classifier.py` (`test_frequency_weights_match_river_across_scales`, `test_extreme_weight_scales_stay_finite`), `tests/test_hoeffding_tree_regressor.py` (`test_frequency_weights_match_reference_across_scales`, `test_extreme_weight_scales_stay_finite`), `docs/PLAN.md`.
- **What moves, cost & Rule 5:** **Zero product code or output moves** (`scripts/compare_release.py --against 2.1.0`: PASS, `0` new moves; `SCHEMA_VERSION = 72`, `0` extra state bytes, no per-row path changed so no ABBA timing needed).
- **Decisions needed from user / coordinator (`DELEGATION-2026-12-06.md` §4):**
  1. **Undecayed weighted streams (`half_life = inf`):**
     - **Option A (Recommended):** Switch `merit_preprune = True` (default) to Kish importance weights ($n_{\text{kish}} = W^2 / W_2$, removing both kinds from `tests/test_weight_scale.py::EXCEPTIONS`, keeping unweighted streams bit-identical to `v2.1.0`/`river`, and keeping `merit_preprune = False` on `river`'s frequency-weight rule for parity). Moves weighted `v2.1.0` streams and all 5 frozen `v72` `hoeffding_tree_*` fixtures -> requires Rule 5 continuation choice (`w2 = w` seeded loader vs legacy frequency flag on loaded `v72` states) and `Moves:` clause.
     - **Option B (Conservative):** Keep frequency weights when `half_life = inf` (zero `v2.1.0`/`v72` moves) and activate Kish only when `half_life < inf` (or via an opt-in `weight_kind = "importance"`).
  2. **`SCHEMA_VERSION 72 -> 73` freeze on `macos-aarch64`:** Add persisted `decay`/`clock`/`w2`/`last_clock`/`since_attempt` (`GaussianObs` `40 -> 48` B, `ClfLeaf` `+16 + 8*C` B, `TargetVar` `24 -> 32` B, `QoSlot` `40 -> 56` B, `RegLeaf` `35 -> 51` B) with `load_v72_task_606` and freeze `v73` decayed fixtures on `macos-aarch64`.

### Task `608` — Hoeffding classifier's adaptive leaf on sparse, unbalanced data

- **Status:** `part` (left unticked in `docs/PLAN.md`: completed the empirical `river 0.26.1` oracle study across 40+ sparse/unbalanced regimes and 4 bundled real datasets in `docs/records/TREES-AND-ENSEMBLES-DESIGN.md` §3.5, and landed the `SCHEMA_VERSION = 72` cold `-inf` overflow fallback in `hoeffding_tree_classifier.rs` with Rust + Python tests matching `river 0.26.1`; the full sparse/unbalanced statistical fix — Zero-Inflated Hurdle Gaussian NB with exact Welford nonzero observers `(nz_n, nz_mean, nz_s)` and optional Brier adaptive switch — requires user approval per §4 on observer state growth / default behavior and the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` fixture freeze blocked on Linux by `crates/rheon-polars/tests/state_fixtures.rs:4965`).
- **Empirical oracle findings (`river 0.26.1` taken first vs `v2.1.0` vs Zero-Inflated Hurdle NB):**
  - Under `merit_preprune = False`, `v2.1.0` matches `river 0.26.1` row-by-row to `< 1e-11` except on two `river` upstream defects (`do_naive_bayes_prediction` setting `votes[c] = 0.0` for `class_weight == 0` and permanent leaf deactivation past `max_share_to_split`). Under `merit_preprune = True`, `v2.1.0`'s review 584 fixes (`M20-3`, `M20-10`) already prevent `river`'s worst collapses (`1%` minority `S8` `bal 0.797` vs `river 0.500`; 5-class mixed `bal 0.582 / ll 0.361` vs `0.386 / 0.748`; `Shuttle` `acc 0.9939 / ll 0.0617` vs `0.9905 / 0.0775`).
  - **`rheon`-only defect fixed now (`SCHEMA_VERSION = 72`):** Under `merit_preprune = True`, a sparse feature with tiny positive variance (`~1e-290` from rare `1e-145` values) overflowing `log_pdf` to `-inf` on a spike (`1e10`) wiped out all other informative features and caused `score_into` to emit `NaN` (`withheld_reason = "not_identified"`), whereas `river` skipped `-inf` and emitted `[0.9998, 0.0002]`. Fixed via `#[cold]` `nb_log_score_finite_terms` / `score_nb_overflow_fallback` / `nb_class_finite_terms`: omits any feature whose `log_pdf(xf)` overflows `-inf` for every seen class (preserving M20-10 shared terms and matching `river` to `< 1e-11`), keeps one-sided `-inf` exact, and falls back to leaf majority shares (returning `None` so `nb_correct` is not falsely credited) if cross-feature `-inf` still leaves no finite score.
  - **Shared statistical pathology (`river 0.26.1` + `v2.1.0`) & Hurdle-EB design (`TREES-AND-ENSEMBLES-DESIGN.md` §3.5):**
    - Heteroscedastic Gaussian `log_pdf` creates an $O(1/p_0)$ variance-ratio explosion on sparse features (`+40` to `+150` nat false log-odds swings toward the minority class on pure noise: `p_true = 8.3e-53`; `+72.8` nats vs true `+3.62` on Zipf one-hot), collapsing `adaptive` either to `majority` (`bal = 0.50`) or to `2–4x` worse log-loss. Plus `M20-10`'s all-classes `var > 0` check drops informative features whenever one rare class is identically `0.0`.
    - 10-seed averages (`acc / bal / ll`) of `v2.1.0` -> **`h64` Zero-Inflated Hurdle NB** (exact Welford `(nz_n, nz_mean, nz_s)` + Empirical-Bayes Beta prior `m = 2` + nonzero variance shrinkage `nu_0 = 5`): `sparse_bin` `0.919/0.500/0.282 -> 0.954/0.735/0.151`; `dense_plus_sparse` `0.941/0.743/0.739 -> 0.982/0.924/0.052` (`14x` lower ll); `sparse_burst` `0.950/0.525/0.243 -> 0.982/0.862/0.073`; `zipf_onehot` `0.963/0.687/0.592 -> 0.965/0.723/0.132`; `3class_zero_rare` `0.908/0.505/0.316 -> 0.975/0.931/0.068`; `shifted_1e9` `0.950/0.500/0.198 -> 0.980/0.828/0.094`. Full-tree real datasets (`v2.1.0` -> `h64` + `brier`): `Phishing` `0.893/0.373 -> 0.906/0.268`, `Shuttle(5k)` `0.992/0.090 -> 0.994/0.095`, `ImageSegments` `0.804/1.640 -> 0.818/1.146`, `Bananas` (dense) bit-identical (`0.665/0.655` under `acc_ge`). Compact `h48` (`nz_n` algebraic subtraction) fails via cancellation on binary `{0, 1}` and `1e9` offsets; naive `ll` switching collapses `ImageSegments` to `11.7%` accuracy whereas Brier (`nb_brier < mc_brier`) never collapses.
- **Changes landed now (`SCHEMA_VERSION = 72`):**
  - `crates/rheon-core/src/hoeffding_tree_classifier.rs` (`nb_class_finite_terms`, `nb_log_score_finite_terms`, `score_nb_overflow_fallback`, `write_majority_into`), `crates/rheon-core/src/hoeffding_tree_classifier/tests.rs` (`nb_overflow_skips_all_inf_features_and_never_emits_nan` covering below/above overflow, one-sided `-inf`, cross-feature `-inf`, `use_nb == false`, and `k = 70 > 64`), `tests/test_hoeffding_tree_classifier.py` (`test_adaptive_leaf_survives_sparse_tiny_variance_overflow_matching_river`, `test_adaptive_leaf_cross_feature_overflow_falls_back_to_majority`), `docs/records/TREES-AND-ENSEMBLES-DESIGN.md` (§3.5), `docs/MODELS.md`, `CHANGELOG.md`, `docs/PLAN.md`.
- **What moves, cost & Rule 5:**
  - `scripts/compare_release.py --against 2.1.0`: PASS (`0` undeclared differences; `0` fields moved on the release probe; `Moves: hoeffding_tree_classifier.*` declared in `CHANGELOG.md` `[Unreleased]` for all-`-inf` overflow rows only).
  - `SCHEMA_VERSION = 72`, `0` extra state bytes, `49/49` core + `28/28` polars `state_fixtures` + `115/115` `golden` + `libm_audit` pass unchanged.
  - **Measured x86-64 cost (`AMD EPYC 9B14`, release, `7x` ABBA with identical-binary control, `taskset -c 0`, default load `3.34 -> 3.39`, aligned64 load `3.39 -> 3.36`, `0` extra bytes):**
    - `htc_dense_k5_c3`: `412.21 -> 413.23 ns` (`1.0025x`, ctl `1.0000x`) / `412.71 -> 413.10 ns` (`1.0010x`, ctl `1.0023x`), `SAME_BITS`
    - `htc_dense_k20_c2`: `855.88 -> 864.32 ns` (`1.0099x`, ctl `0.9976x`) / `862.72 -> 864.15 ns` (`1.0017x`, ctl `1.0075x`), `SAME_BITS`
    - `htc_dense_k70_c2`: `3044.16 -> 3040.87 ns` (`0.9989x`, ctl `0.9962x`) / `3040.76 -> 3049.75 ns` (`1.0030x`, ctl `0.9967x`), `SAME_BITS`
    - `htc_sparse_k20_c2`: `721.23 -> 730.01 ns` (`1.0122x`, ctl `0.9987x`) / `725.26 -> 734.63 ns` (`1.0129x`, ctl `1.0002x`), `SAME_BITS`
  - **Arm64 timing owed by coordinator at merge:** Release ABBA (default + 64B-aligned) on `HoeffdingTreeClassifier::step_row_into` (`adaptive`, `merit_preprune = true`) across `k = 5 C = 3`, `k = 20 C = 2`, `k = 70 C = 2`, and sparse `k = 20 C = 2`.
- **Decisions needed from user / coordinator (`DELEGATION-2026-12-06.md` §4):**
  1. **Zero-Inflated Hurdle Gaussian NB (`GaussianObs` `40 -> 64` B, or `72` B combined with Task `606`'s `w2`):**
     - **Option A (Recommended):** Enable automatically under `merit_preprune = True` whenever a feature has observed both exact `0.0` and non-zero values (bit-identical to `v2.1.0` on all dense non-zero streams and all 5 `v72` dense fixtures via `load_v72_task_608` setting `nz = (n, mean, s)`; keeps `merit_preprune = False` on exact `river` parity). Note per §4: raises `clf_obs_reserve` from `40*k*C` to `64*k*C` (`+60%` observer reserve -> `37.5%` fewer active leaves under default `256 KiB`), and moves sparse/zero-containing `v2.1.0` streams (needs `Moves: hoeffding_tree_classifier.*`).
     - **Option B:** Gate behind an opt-in parameter (e.g., `zero_inflated_nb: bool = False`) so `40 B` `GaussianObs` and `v2.1.0` caps stay unchanged unless enabled.
  2. **Adaptive leaf switch criterion:** Keep `nb_correct >= mc_correct` (bit-identical switching on dense streams) vs switch `merit_preprune = True` to bounded Brier score `nb_brier < mc_brier` (better calibration on `Phishing` / `Shuttle` / `zipf_onehot`, never collapses on `ImageSegments`, moves dense `v72` fixtures requiring Rule 5 choice).
  3. **`SCHEMA_VERSION 72 -> 73` freeze on `macos-aarch64`:** Fold `load_v72_task_608` (and `load_v72_task_606`) into the coordinator's single `v73` macOS fixture freeze.

### Task `621` — Shared online linear leaf (`LeafLinear`) & regressor leaf prediction intervals

- **Status:** `part` (not in this base's `docs/PLAN.md` because `614–621` were added after `143eb1f23`; `rheon-core` implementation, `HoeffdingTreeRegressor` integration, `river 0.26.1` + batch-ridge oracle verification, and Python bank `conformal=` tests are complete under `SCHEMA_VERSION = 72`; `rheon-polars` spec keywords / `rheon-py` exposure and freezing `hoeffding_tree_regressor_linear` / `hoeffding_tree_regressor_quantiles` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `libm::` calls in `leaf_linear.rs`):**
  - `crates/rheon-core/src/leaf_linear.rs` (new, re-exported in `crates/rheon-core/src/lib.rs`):
    - `RegLeafPrediction` (`Mean`, `Model`, `Adaptive`), `LeafLinearKind` (`Perceptron`, `Ridge`), `LeafLinearCfg` (`Default`, validated, registered in `config_defaults.rs`), and `LeafLinear`:
      - `Perceptron` (`standardize = true` default): online weighted Welford feature/target standardization with closed-form proximal (implicit) squared-loss SGD step `alpha = (2*lr*w) / (1 + 2*lr*w*(1 + ||z||^2))` and proximal L2 shrinkage (affine-invariant in `x` and `y`, unconditionally finite up to `INPUT_BOUND = 1e100`); `standardize = false` matches `river.linear_model.LinearRegression(SGD(lr), l2=l2)` to `< 1e-12`.
      - `Ridge`: exact centered mean-form Welford covariance lower triangle (`k(k+1)/2`) solved via zero-alloc (for `k <= 16`) jittered Cholesky; `standardize = false` matches exact weighted batch ridge (`faer` partial-pivot LU) to `< 1e-11`, and child splits reset local covariance while inheriting the parent slope vector as a MAP ridge prior (`(C_xx + (ridge/W) I) beta = C_xy + (ridge/W) beta_parent`) so sibling regimes never contaminate child leaves.
      - `Adaptive`: faded out-of-sample MSE selector (`fmse <- decay * fmse + w * (y - y_hat)^2`, inherited on split) + online out-of-sample residual scale tracking (`resid_stats: TargetVar`).
    - `LeafQuantileCfg` (`Default`, validated, registered in `config_defaults.rs`) and `LeafQuantiles` (bounded per-leaf `DdSketch` of out-of-sample residuals capped at `max_bins`, exact `64 + 20 * max_bins` B reserve, `refill`/`sound` on serde round-trip).
    - `LocalConformalInterval` (composable heteroscedastic wrapper over `ConformalSlot`, scaling adaptive symmetric/asymmetric multi-level conformal offsets by local per-leaf residual scale `sigma_leaf(x)`).
  - `crates/rheon-core/src/hoeffding_tree_regressor.rs` & `qo.rs`: added optional `#[serde(default, skip_serializing_if = ...)]` `leaf_prediction` (default `Mean`), `leaf_model`, and `leaf_quantiles` on `HoeffdingTreeRegressorCfg`, parallel `leaf_models` / `leaf_quantiles` vecs on `RegTree` (empty and zero-byte in default `Mean` mode — `RegLeaf` layout untouched and `v72` msgpack byte-identical!), `reg_struct_bytes_with`, `predict_scales`, `predict_interval`, exact `state_bytes()`/`reserved_bytes()` accounting, `restore` sketch refill, and full `has_shape()` corruption checks.
  - Tests: `crates/rheon-core/src/leaf_linear.rs` unit tests, `crates/rheon-core/src/hoeffding_tree_regressor/tests.rs` (linear leaves, quantile leaves, heteroscedastic local conformal, corruption checks, `no_platform_math_library_is_called`), `crates/rheon-core/tests/leaf_linear_oracle.rs` (exact `< 1e-12` `river 0.26.1` SGD parity, 20-seed `river 0.26.1` piecewise-linear grid, 32-case `proptest` contract suite), `crates/rheon-core/tests/config_defaults.rs`, `tests/test_hoeffding_tree_regressor.py::TestConformalIntervals` (symmetric 90%, asymmetric non-crossing `[50%, 90%]`, `emit_conformal_p`, chunk & save/resume bit-identity), `writing_ratchet.toml` (`0` findings).
- **Oracle metrics (`river 0.26.1` & `crate::oracle::solve`):**
  - Exact single-leaf `Perceptron(lr=0.01, l2=0.05, standardize=false)` vs `river.linear_model.LinearRegression(SGD(0.01), intercept_lr=0.01, l2=0.05)` over 200 rows: max error **`< 1e-12`** across all checkpoints (`step 199: 0.4577362542580369`).
  - Exact weighted `Ridge(ridge=2.5, standardize=false)` vs `crate::oracle::solve` (faer LU) over 250 weighted rows: max error **`< 1e-11`**.
  - 20-seed piecewise-linear 3-feature benchmark (`n = 2,000`, tail `1,000..2,000`, `grace_period = 40, delta = 1e-2`):
    - `river 0.26.1` `HoeffdingTreeRegressor`: `mean = 0.5272`, `model = 0.3468`, **`adaptive = 0.3462`**
    - `rheon-core` `HoeffdingTreeRegressor`: `mean = 0.5537`, `adaptive(raw SGD) = 0.3491`, **`adaptive(std Perceptron) = 0.1214`** (`2.85x` lower MAE than `river`), **`adaptive(Ridge) = 0.1278`** (`2.71x` lower MAE than `river`).
  - Intervals: heteroscedastic `LocalConformalInterval` (10x noise jump) holds 90% coverage within `0.04` with `> 5x` local width ratio; `LeafQuantiles(max_bins=64)` holds 90% coverage within `0.05`; bank `conformal=` on skewed noise holds symmetric 90% and asymmetric non-crossing `[50%, 90%]` within `0.04–0.05` with bit-exact save/resume.
- **What moves, Rule 5 & x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `2.70 -> 2.64`, `20k` timed rows after `2k` warm-up, default `256 KiB` cap):**
  - `scripts/compare_release.py --against 2.1.0`: PASS (`0` moves; default `leaf_prediction = Mean` and `leaf_quantiles = None` preserve exact `v2.1.0` outputs and `v72` fixture bytes).
  - `htr_mean` (`k = 5 / 10 / 20`): `190.9 / 314.3 / 260.5 ns/row`, `state_B = 46.9 / 55.7 / 57.6 KiB`, `reserved_B <= 260.8 KiB`.
  - `htr_adaptive_perceptron` (`k = 5 / 10 / 20`): `495.8 / 581.1 / 903.5 ns/row`, `state_B = 59.0 / 72.3 / 86.1 KiB`, `reserved_B <= 257.0 KiB`.
  - `htr_adaptive_ridge` (`k = 5 / 10 / 20`): `698.0 / 1,051.7 / 3,316.5 ns/row`, `state_B = 68.9 / 98.5 / 158.1 KiB`, `reserved_B <= 256.3 KiB`.
  - `htr_adaptive_ridge_quantiles(64)` (`k = 5 / 10 / 20`): `871.6 / 1,246.3 / 3,511.7 ns/row`, `state_B = 140.3 / 159.1 / 185.4 KiB`, `reserved_B <= 259.9 KiB`.
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add optional `leaf_prediction`, `leaf_model`, `leaf_learning_rate`, `leaf_ridge`, `leaf_l2`, `leaf_standardize`, `model_selector_decay`, `leaf_quantiles` fields to `HoeffdingTreeRegressorSpec` (`crates/rheon-polars/src/spec/tree.rs`) and `python/rheon/_spec_tree.py` (keeping `leaf_prediction="mean"` default on `hoeffding_tree_regressor` for zero `v2.1.0` moves).
  2. Optionally wire `predict_scales` into `rheon-polars` bank conformal score normalization (`conformal_scale="local"`) and/or `leaf_quantiles` interval output columns (`lo_*`, `hi_*`).
  3. Freeze `hoeffding_tree_regressor_linear` and `hoeffding_tree_regressor_quantiles` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` (and run arm64 ABBA timing on `htr_mean` / `htr_adaptive_*`).

### Task `615` — Adaptive Random Forest (`ArfClassifier`, `ArfRegressor`)

- **Status:** `part` (`rheon-core` production implementations, frozen Philox lanes `4..=8` + exact `libm` Poisson/exponential/subspace draws, `river 0.26.1` oracle parity & drift-recovery verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{ArfClassifier, ArfRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/philox.rs`: froze lanes `LANE_ARF_POISSON = 4`, `LANE_ARF_SUBSPACE = 5`, `LANE_HAT_BOOTSTRAP = 6`, `LANE_AMF_CUT = 7`, `LANE_ENSEMBLE_DRAW = 8`; added `LaneReader::{next_exponential, next_poisson, sample_without_replacement}` (exact Knuth for `lambda <= 30`, Hoermann PTRS for `lambda > 30`, pure integer + `libm::{exp, lgamma, log}` cross-OS bit-exact) plus Tier 1 distribution GOF tests (`poisson` chi-square across `0.5..100`, `exponential` KS, `sample_without_replacement` exact marginals & pairs).
  - `crates/rheon-core/src/arf.rs`, `arf/classifier.rs`, `arf/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `ArfMaxFeatures` (`Sqrt`, `Log2`, `All`, `Count`, `Fraction`), `ArfAggregation` (`Median`, `Mean`), `DEFAULT_ARF_ADWIN_MAX_WIDTH = 2048`.
    - `ArfClassifier` / `ArfClassifierCfg` (`Default`, Gomes et al. 2017): `n_models = 10`, `max_features = Sqrt`, `lambda = 6.0`, `weighted_vote = true`, `drift_delta = Some(0.001)`, `warning_delta = Some(0.01)` on `AdwinRange::Fixed(1.0)` 0/1 error, subspace leaves observing only `m = max_features.resolve(k)` features (`40 * m * C` B instead of `40 * k * C`), dynamic 50/50 (or headroom-bounded) background tree cap split guaranteeing `state_bytes() <= reserved_bytes() <= cap()` unconditionally, Task `608` cold `-inf` NB overflow fallback, `validate_restored()` + `sound()`.
    - `ArfRegressor` / `ArfRegressorCfg` (`Default`, Gomes et al. 2018): multi-target (`n_targets >= 1`), `n_models = 10`, `max_features = Sqrt`, `lambda = 6.0`, `aggregation = Median`, `weighted_vote = false`, `leaf_prediction = Adaptive` reusing Task `621`'s `LeafLinear` + `QoObserver` subspaces, fixing all 3 verified `river 0.26.1` bugs (`sum_i w_i * y_i` weighted mean with no double division by `n_models`, honors `min_child_weight`, and feeds scale-free `|y - y_hat|` into `AdwinRange::Window` ADWIN — bit-identical drift counts under power-of-two target rescaling).
  - Audits & tests: registered `ArfClassifierCfg` / `ArfRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `philox.rs`, `arf.rs`, `arf/classifier.rs`, `arf/regressor.rs` in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 6 unit tests in `arf/{classifier,regressor}.rs` + `crates/rheon-core/tests/arf_oracle.rs` (4 10-seed `river 0.26.1` benchmarks, seed/group/slot independence, validation refusals, 24-case proptests for clf & reg).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Stationary Clf** (`4` features, `1,500` rows, tail `500..1,500`, 5% label noise): `river 0.26.1` `acc = 0.9039, ll = 0.3312` vs `rheon-core` **`acc = 0.8999, ll = 0.3333`**.
  - **S2 Abrupt Drift Clf** (`2,000` rows, reversal at `1,000`, tail `1,200..2,000`): `river 0.26.1` `ARF = 0.9451` (static HT `0.6531`) vs `rheon-core` **`ARF = 0.9356`** (static HT `0.6115`, `160` warnings, `136` drifts).
  - **S3 Stationary Piecewise-Linear Reg** (`1,500` rows, tail `500..1,500`): `river 0.26.1` `adaptive = 0.2593, mean = 0.3592` vs `rheon-core` **`adaptive(Perceptron) = 0.2114`, `adaptive(Ridge) = 0.1688`, `mean = 0.3487`**.
  - **S4 Abrupt Drift Reg** (`2,000` rows, symmetric ±3 sign flip at `1,000`, tail `1,300..2,000`): `river 0.26.1` `adaptive = 0.6120, mean = 2.5112` (empirical-rule normalizer misses symmetric flip) vs `rheon-core` **`adaptive = 0.1794` (`183` drifts), `mean = 0.1616` (`181` drifts)** (`3.4x` / `15.5x` lower MAE).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `1.57 -> 3.55`, `10k` rows with mid-stream flip, default `256 KiB` cap):**
  - `arf_clf` (`M = 5`, `k = 5/10/20`): `2.78 / 3.43 / 5.23 us/row`, `state = 57.4 / 61.5 / 112.2 KiB` (`reserved <= 120.8 KiB`).
  - `arf_clf` (`M = 10`, `k = 5/10/20`): `5.95 / 7.43 / 11.32 us/row`, `state = 99.2 / 133.8 / 199.6 KiB` (`reserved <= 213.0 KiB`).
  - `arf_reg_mean` (`M = 10`, `k = 5/10/20`): `4.13 / 4.37 / 4.09 us/row`, `state = 105.5 / 101.9 / 94.4 KiB` (`reserved <= 242.1 KiB`).
  - `arf_reg_adapt_perc` (`M = 10`, `k = 5/10/20`): `6.95 / 9.14 / 12.32 us/row`, `state = 163.4 / 129.9 / 124.6 KiB` (`reserved <= 242.3 KiB`).
  - `arf_reg_adapt_ridge` (`M = 10`, `k = 5/10/20`): `7.10 / 13.39 / 35.73 us/row`, `state = 228.4 / 227.2 / 199.1 KiB` (`reserved <= 249.6 KiB`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Split `AnyModel` out of `crates/rheon-polars/src/stream.rs` into `stream/any_model.rs` (`MAX_SOURCE_BYTES` headroom, per `TREES-AND-ENSEMBLES-DESIGN.md` §4.3).
  2. Add `ModelState::ArfClassifier(Box<ArfClassifier>)` and `ModelState::ArfRegressor(Box<ArfRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating directly to the inherent `predict_into` / `step_into` / `validate_restored` / `set_state_cap` methods), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  3. Add `ArfClassifierSpec` / `ArfRegressorSpec` in `crates/rheon-polars/src/spec/tree.rs` (or `ensemble.rs`), bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_tree.py` builders, `docs/MODELS.md` entries, and `tests/test_arf.py`.
  4. Freeze `arf_classifier` and `arf_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### Task `616` — Hoeffding Adaptive Tree (`HatClassifier`, `HatRegressor`)

- **Status:** `part` (`rheon-core` production implementations, per-node bounded ADWIN drift detection, alternate-subtree growth/swap/prune lifecycle with dead-subtree compaction, `river 0.26.1` oracle parity & drift-recovery verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{HatClassifier, HatRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/hat.rs`, `hat/classifier.rs`, `hat/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `DEFAULT_HAT_ADWIN_MAX_WIDTH = 2048`, `DEFAULT_HAT_ADWIN_MAX_BUCKETS = 5`, `MIN_HAT_ADWIN_MAX_WIDTH = 32`.
    - `HatClassifier` / `HatClassifierCfg` (`Default`, Bifet & Gavaldà 2009): `grace_period = 200.0`, `delta = 1e-7`, `tau = 0.05`, `bootstrap_sampling = true` (MOA/river `Poisson(1)` leaf weight via frozen `LANE_HAT_BOOTSTRAP = 6`), `drift_window_threshold = 300`, `drift_delta = 0.002`, `adwin_max_width = 2048`, `switch_significance = 0.05`, per-node `AdwinRange::Fixed(1.0)` error tracking, pooled-variance Hoeffding/Bernstein swap/prune bound, monotone inverse-squared-error leaf voting (`1 / clamp(e, 1e-2, 1)^2`, fixing `river`'s `e == 0` inversion), Task `608` cold `-inf` NB overflow fallback, end-of-step dead-subtree `compact()`, exact `state_bytes() <= reserved_bytes() <= cap()`, and `validate_restored()` + `sound()`.
    - `HatRegressor` / `HatRegressorCfg` (`Default`, Bifet & Gavaldà 2009): multi-target (`n_targets >= 1`, `cap / n_targets`), `leaf_prediction = Adaptive` reusing Task `621`'s `LeafLinear` + `QoObserver`, per-node scale-free `AdwinRange::Window` on `|y - y_hat|`, zero-variance-guarded two-sided Welch `z`-test (`2 * special::norm_cdf(-|z|)`) for swap/prune, end-of-step `compact()`.
    - Fixes all 3 verified `river 0.26.1` HAT bugs: (1) splits inside an alternate subtree attach cleanly via `ParentLink::Alternate(bi)` rather than overwriting the main branch (`river` gets `switches = 0` on S4 because the alternate leaf's first split destroys the main branch prematurely); (2) flat recursive `collect_leaves` avoids `river`'s `.append()` nested-list bug; (3) zero-variance guard prevents `ZeroDivisionError` in Welch's `z`-test on noiseless piecewise-constant regimes.
  - Audits & tests: registered `HatClassifierCfg` / `HatRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `hat/classifier.rs` and `hat/regressor.rs` in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 4 unit tests in `hat/{classifier,regressor}.rs` + `crates/rheon-core/tests/hat_oracle.rs` (4 10-seed `river 0.26.1` benchmarks, alternate split ownership & pruning tests, seed/group/slot independence, validation refusals, 24-case proptests for clf & reg).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Stationary Clf** (`4` features, `2,000` rows, tail `800..2,000`, 5% noise): `river 0.26.1` `acc = 0.8885, ll = 0.4897` vs `rheon-core` **`acc = 0.8942, ll = 0.4011`**.
  - **S2 Abrupt Drift Clf** (`3,000` rows, tree-concept flip at `1,500`, tail `1,900..3,000`): `river 0.26.1` `acc = 0.8791` (`alts = 45, switches = 7`) vs `rheon-core` **`acc = 0.8805`** (static HT `0.6654`, `alts = 43, switches = 11`).
  - **S3 Stationary Piecewise-Linear Reg** (`2,000` rows, tail `800..2,000`): `river 0.26.1` `adaptive = 0.3121, mean = 0.4137` vs `rheon-core` **`adaptive(Perceptron) = 0.1394` (`2.24x` lower MAE), `adaptive(Ridge) = 0.0957` (`3.26x` lower MAE), `mean = 0.3404`**.
  - **S4 Abrupt Drift Reg** (`3,000` rows, ±3 sign flip at `1,500`, tail `1,900..3,000`): `river 0.26.1` `adaptive = 0.1915, mean = 0.1767` (`switches = 0` due to parent-overwrite bug) vs `rheon-core` **`adaptive = 0.1534` (`switches = 10/10`), `mean = 0.1428` (`switches = 10/10`)**.
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `0.57 -> 2.00`, `20k` rows with mid-stream flip, default `256 KiB` cap):**
  - `hat_clf` (`k = 5/10/20`): `1.08 / 1.28 / 2.19 us/row`, `state = 51.3 / 53.1 / 73.3 KiB` (`reserved <= 73.3 KiB`, `sw = 1/1/2`).
  - `hat_reg_mean` (`k = 5/10/20`): `730.1 / 786.2 / 916.4 ns/row`, `state = 255.3 / 236.5 / 171.8 KiB` (`reserved <= 260.7 KiB`, `sw = 1/1/2, pr = 5/5/2`).
  - `hat_reg_adapt_perc` (`k = 5/10/20`): `1.18 / 1.61 / 2.45 us/row`, `state = 257.9 / 232.3 / 220.1 KiB` (`reserved <= 259.8 KiB`, `sw = 2/2/3, pr = 0/2/4`).
  - `hat_reg_adapt_ridge` (`k = 5/10/20`): `1.06 / 1.69 / 4.26 us/row`, `state = 254.9 / 242.6 / 211.0 KiB` (`reserved <= 260.3 KiB`, `sw = 1/1/1`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::HatClassifier(Box<HatClassifier>)` and `ModelState::HatRegressor(Box<HatRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `HatClassifierSpec` / `HatRegressorSpec` in `crates/rheon-polars/src/spec/tree.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_tree.py` builders, `docs/MODELS.md` entries, and `tests/test_hat.py`.
  3. Freeze `hat_classifier` and `hat_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### Task `617` — Aggregated Mondrian Forest (`AmfClassifier`, `AmfRegressor`)

- **Status:** `part` (`rheon-core` production implementations, exact Context Tree Weighting Bayesian averaging over all tree prunings, frozen Philox `LANE_AMF_CUT = 7` exponential/coordinate/threshold draws, closed-form `effective_max_nodes` + dynamic BFS cap pruning, `river 0.26.1` oracle parity/calibration verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{AmfClassifier, AmfRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/amf.rs`, `amf/classifier.rs`, `amf/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `AmfClassifier` / `AmfClassifierCfg` (`Default`, Mourtada, Gaïffas & Scornet 2021): `n_estimators = 10`, `step = 1.0`, `use_aggregation = true`, `dirichlet = 0.5`, `split_pure = false`, `max_nodes = None`, closed-form `effective_max_nodes()` from `max_state_bytes` (`56 + 16*k + 8*C` B/node), single-pass allocation-free top-down CTW prediction matching bottom-up aggregation to `4.4e-16`, fixes `river 0.26.1` bug #7 (evaluates prequential Dirichlet probability `(count_c + alpha) / (w_sum + alpha * C)` before incrementing node weight/counts), BFS `prune_to` on `set_state_cap`, full acyclic topology + box + numeric `sound()` & `validate_restored()`.
    - `AmfRegressor` / `AmfRegressorCfg` (`Default`, Mourtada, Gaïffas & Scornet 2021): multi-target (`n_targets >= 1`, independent forests sharing `cap / (n_targets * n_estimators)` so missing targets leave unaffected forests untouched), `64 + 16*k` B/node, squared-loss CTW log-weights (`0.5 * (mean - y)^2`, floored safely at `-1e290` against overflow), weighted Welford node means, BFS `prune_to`, `sound()` & `validate_restored()`.
  - Audits & tests: registered `AmfClassifierCfg` / `AmfRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `amf.rs` and `amf/classifier.rs` in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 6 unit tests in `amf/{classifier,regressor}.rs` + `crates/rheon-core/tests/amf_oracle.rs` (4 10-seed `river 0.26.1` benchmarks + noisy CTW shrinkage check, seed/group/slot independence, validation refusals, tight-cap & `max_nodes` checks, 24-case proptests for clf & reg).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Binary Nonlinear Clf** (`[0, 1]^3` circle, 5% noise, `1,500` rows, tail `500..1,500`): `river 0.26.1` `acc = 0.8599, ll = 0.3838, brier = 0.1146, ece = 0.0957` vs `rheon-core` **`acc = 0.8639, ll = 0.3799, brier = 0.1131, ece = 0.0918`** (beats `river` on all 4 metrics after fixing `river` bug #7).
  - **S2 3-Class Clf** (`[0, 1]^3`, `dirichlet = 1/3`, `1,500` rows, tail `500..1,500`): `river 0.26.1` `acc = 0.9464, ll = 0.2523` vs `rheon-core` **`acc = 0.9490, ll = 0.2507`**.
  - **S3 Smooth Nonlinear Reg** (`sin(pi x0) + 1.5 (x1 - 0.5)^2`, `1,500` rows, tail `500..1,500`): `river 0.26.1` `agg MAE = 0.1414, no-agg MAE = 0.0524` vs `rheon-core` **`agg MAE = 0.1368, no-agg MAE = 0.0514`**.
  - **S4 XOR-Quadrant Reg** (`[0, 1]^2`, `1,500` rows, tail `500..1,500`): `river 0.26.1` `agg MAE = 0.1024` vs `rheon-core` **`agg MAE = 0.1016`**.
  - **Noisy Signal Reg (5 seeds, CTW vs unaggregated leaf MSE against true signal):** `agg = 0.2005` vs `no-agg = 0.3054` (`1.52x` lower MSE).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `1.86 -> 2.97`, `20k` rows, default `256 KiB` cap):**
  - `amf_clf` (`M = 5`, `k = 5/10/20`): `4.47 / 4.64 / 4.73 us/row`, `state = 254.7 / 255.0 / 254.7 KiB` (`max_nodes = 344 / 225 / 133`).
  - `amf_clf` (`M = 10`, `k = 5/10/20`): `7.37 / 7.70 / 7.88 us/row`, `state = 254.0 / 251.7 / 249.0 KiB` (`max_nodes = 172 / 112 / 66`).
  - `amf_reg` (`M = 5`, `k = 5/10/20`): `3.77 / 3.69 / 3.86 us/row`, `state = 255.4 / 255.0 / 253.3 KiB` (`max_nodes = 363 / 233 / 136`).
  - `amf_reg` (`M = 10`, `k = 5/10/20`): `5.97 / 6.40 / 6.26 us/row`, `state = 254.8 / 251.8 / 251.5 KiB` (`max_nodes = 181 / 116 / 68`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::AmfClassifier(Box<AmfClassifier>)` and `ModelState::AmfRegressor(Box<AmfRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `AmfClassifierSpec` / `AmfRegressorSpec` in `crates/rheon-polars/src/spec/tree.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_tree.py` builders, `docs/MODELS.md` entries (documenting coordinate-scale sensitivity of `eta(x)`), and `tests/test_amf.py`.
  3. Freeze `amf_classifier` and `amf_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### Task `619` — Stochastic Gradient Trees (`SgtClassifier`, `SgtRegressor`)

- **Status:** `part` (`rheon-core` production implementations, exact Chan-Pébay gradient/Hessian statistics, bounded dynamic QO quantizer, binary log-loss + multi-class softmax + multi-target squared-error Newton updates, one-sided `F_{1, W - 1}` split tests, promise-ranked observer deactivation under `max_state_bytes`, `river 0.26.1` oracle verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{SgtClassifier, SgtRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/sgt.rs`, `sgt/classifier.rs`, `sgt/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - Shared `GradHessStats` (exact weighted Welford + zero-subtraction Chan-Pébay parallel merge for `(W, g_mean, g_s, h_mean, h_s, gh_c)`), bounded `SgtQoObserver` (Mastelini & de Carvalho 2021 dynamic QO capped at `max_bins = 32` using exact upper bin edge `radius * (idx + 1)` with midpoint fallback and `std_prop` child-radius adaptation), `SgtTree` arena with promise-ranked observer deactivation (`promise = g_s`) keeping null-split Newton updates active after observer deactivation, and exact `crate::special::f_sf` one-sided `F_{1, W - 1}` test.
    - Fixes all 5 verified `river 0.26.1` SGT bugs (plus zero-variance stall): (1) single sigmoid in binary cross-entropy (`g = p - y, h = p(1 - p)`, no double sigmoid); (2) fresh per-threshold `left_dl` (no `left_dlms +=` accumulation across cuts) with zero-subtraction prefix/suffix merges; (3) consistent `+ 2 * gamma / W` penalty applied before candidate ranking; (4) `last_split_attempt_at = 0.0` reset on null-split leaf updates (eliminating quadratic `gp, 2*gp, 3*gp` slowdown); (5) constant-feature safety without `ZeroDivisionError` and zero-variance `F = +inf -> p = 0` handling on noiseless constant targets.
    - `SgtClassifier` / `SgtClassifierCfg` (`Default`, Gouk et al. 2019): binary (`C = 2`, 1 logit tree) and multi-class softmax (`C > 2`, `C` per-class logit trees sharing `cap / C`), `delta = 1e-7`, `grace_period = 200.0`, `lambda = 0.1`, `gamma = 1.0`, `radius = 0.5`, `std_prop = 0.25`, `max_bins = 32`, `sound()` & `validate_restored()`.
    - `SgtRegressor` / `SgtRegressorCfg` (`Default`, Gouk et al. 2019): multi-target (`n_targets >= 1`, `cap / n_targets`), squared error (`g = f_hat - y, h = 1`), `sound()` & `validate_restored()`.
  - Audits & tests: registered `SgtClassifierCfg` / `SgtRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `sgt/classifier.rs` (`exp`) in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 6 unit tests in `sgt/{classifier,regressor}.rs` + `crates/rheon-core/tests/sgt_oracle.rs` (exact `GradHessStats` & `delta_loss` parity `< 1e-12`, 4 multi-seed benchmarks vs `river 0.26.1`, validation refusals, tight-cap deactivation, 24-case proptests for clf & reg).
- **Oracle metrics (identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Binary Clf** (`4` features, `2,000` rows, tail `500..2,000`, 5% noise, 10 seeds): `river 0.26.1` (bugged) `acc = 0.7418, ll = 0.9818` vs `rheon-core` **`acc = 0.9179, ll = 0.2807`** (`+17.6 pp` accuracy, `3.50x` lower log-loss).
  - **S2 3-Class Softmax Clf** (`3` features, `2,500` rows, tail `800..2,500`, 10 seeds; unsupported in `river`): `rheon-core` **`acc = 0.9945, ll = 0.0289`**.
  - **S3 Piecewise Reg** (`3` features, 4 regions, `2,000` rows, tail `500..2,000`, 10 seeds, Bayes floor `0.0500`): `river 0.26.1` `MAE = 0.0537` vs `rheon-core` **`MAE = 0.0508`**.
  - **S4 Multi-Target Nonlinear Reg** (`2` features, `sin(pi x0)` & `1.5 x0^2 - x1 + 0.5 x0 x1`, `2,500` rows, tail `1,000..2,500`, 5 seeds): `river 0.26.1` `MAE0 = 0.0947, MAE1 = 0.1926` vs `rheon-core` **`MAE0 = 0.0663, MAE1 = 0.1836`**.
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `0.73 -> 1.41`, `20k` rows, default `256 KiB` cap):**
  - `sgt_clf` (`C = 2`, `k = 5/10/20`): `290.4 / 381.6 / 489.5 ns/row`, `state = 81.1 / 98.6 / 85.7 KiB` (`reserved <= 250.1 KiB`, `active = 24/12/6`).
  - `sgt_clf` (`C = 3` softmax, `k = 5/10/20`): `1.36 / 2.11 / 3.42 us/row`, `state = 40.0 / 98.6 / 88.6 KiB` (`reserved <= 247.4 KiB`).
  - `sgt_reg` (`k = 5/10/20`): `270.1 / 300.1 / 305.5 ns/row`, `state = 108.8 / 100.4 / 108.4 KiB` (`reserved <= 251.6 KiB`, `active = 24/12/6`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::SgtClassifier(Box<SgtClassifier>)` and `ModelState::SgtRegressor(Box<SgtRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `SgtClassifierSpec` / `SgtRegressorSpec` in `crates/rheon-polars/src/spec/tree.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_tree.py` builders, `docs/MODELS.md` entries, and `tests/test_sgt.py`.
  3. Freeze `sgt_classifier` (binary + multi-class) and `sgt_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### Task `620` — AMRules (`AmRules`, `AmRulesCfg`, `RuleLiteral`)

- **Status:** `part` (`rheon-core` production implementation, Hoeffding variance-ratio rule spawning and expansion over bounded QO splitters, shared `LeafLinear` `Perceptron`/`Ridge` `Mean`/`Model`/`Adaptive` consequents, monotone Cantelli per-rule anomaly filter, bounded scale-free per-rule `Adwin` drift pruning, exact `state_bytes()` / `reserved_bytes() <= cap()` accounting with splitter deactivation and rule cap enforcement, `river 0.26.1` oracle verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::AmRules` variant, `OnlineModel` trait impl, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/amrules.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `AmRules` / `AmRulesCfg` / `RuleLiteral` (`Default`, Almeida et al. 2013; Duarte et al. 2016): multi-target (`n_targets >= 1`, independent rule sets sharing `cap / n_targets`), ordered (`ordered_rule_set = true`) and unordered rule-set modes, Hoeffding variance-ratio expansion (`n_min = 200`, `delta = 1e-7`, `tau = 0.05`, `min_samples_split = 5`) over bounded `QoObserver` (`radius = 0.25`, the code's default as in the Hoeffding tree regressor; corrected 2026-12-09 from `0.1`, `max_slots = 32`), reusing `crate::leaf_linear::{LeafLinear, LeafLinearCfg, RegLeafPrediction}` (`Adaptive` default with `Perceptron` or `Ridge` and `inherit()` across expansion), bounded scale-free `Adwin` (`AdwinRange::Window`, `drift_delta = Some(0.002)`, `adwin_max_width = 2048`) per rule, monotone Cantelli anomaly filter (`anomaly_threshold = Some(-0.75)`, `m_min = 30.0`, per-feature continuity across expansion), `rule_literals()`, `anomaly_score()`, `sound()`, and `validate_restored()`.
    - Fixes four verified `river 0.26.1` AMRules issues: (1) fractional sample weights `w < 1.0` update linear consequents smoothly instead of truncating `int(w) == 0`; (2) anomaly scoring uses monotone non-positive Cantelli log-probability `mean_j log(min(1, 2*var / (var + d^2)))`, eliminating both MOA/`river`'s `+inf` pole as `p -> 1-` (which masked 30-sigma spikes whenever another feature sat near `1 * sd`) and `0 < proba < 1` underflow skipping of extreme outliers (`1e100`); (3) anomalous rows covered by an established rule never fall through to poison `default_rule`; (4) fresh `default_rule` after spawning preserves a finite `fallback_mean` instead of emitting `NaN` on uncovered rows.
  - Audits & tests: registered `AmRulesCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `amrules.rs` (`log`) in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entry (`0` findings); added 3 unit tests in `amrules.rs` + `crates/rheon-core/tests/amrules_oracle.rs` (10-seed piecewise-linear & abrupt-drift benchmarks vs `river 0.26.1`, anomaly spike protection vs clean zero-spike reference and unguarded control, validation refusals, tight-cap deactivation & `set_state_cap` shrink, 24-case proptest).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Piecewise-Linear** (`4` features, `2,000` rows, tail `600..2,000`): `river 0.26.1` `ord = 0.5512, unord = 0.9036, mean = 0.8889` vs `rheon-core` **`ord(Perceptron) = 0.3781, ord(Ridge) = 0.2405, unord = 0.5929, mean = 0.6428`** (beats `river` across every mode).
  - **S2 Abrupt Drift at row 1,500** (`4` features, `3,000` rows, tail `1,900..3,000`): `river 0.26.1` `ADWIN MAE = 0.7347 (drifts = 33)` vs `rheon-core` **`ADWIN MAE = 0.6678 (drifts = 19)`** (static no-drift control `MAE = 0.9286`).
  - **Anomaly Spike Protection** (`26` extreme `x[2] = 30, y = -500` spikes over `1,500` rows, `Ridge` consequents): clean zero-spike reference `MAE = 0.0073` vs anomaly-guarded **`MAE = 0.0083`** (`489x` lower MAE than unguarded `MAE = 4.0579`).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `0.77 -> 0.77`, `20k` rows with mid-stream drift, default `256 KiB` cap):**
  - `amrules_mean` (`k = 5/10/20`): `409.3 / 627.0 / 984.6 ns/row`, `state = 19.8 / 27.8 / 76.7 KiB` (`reserved <= 250.3 KiB`).
  - `amrules_adapt_perc` (`k = 5/10/20`): `639.4 / 924.3 / 1,963.5 ns/row`, `state = 22.8 / 36.0 / 79.5 KiB` (`reserved <= 233.6 KiB`).
  - `amrules_adapt_ridge` (`k = 5/10/20`): `864.9 / 1,488.0 / 4,545.9 ns/row`, `state = 35.9 / 29.5 / 93.6 KiB` (`reserved <= 253.3 KiB`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::AmRules(Box<AmRules>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on `AmRules` (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `AmRulesSpec` in `crates/rheon-polars/src/spec/tree.rs`, bank fields (target predictions + optional rule count / anomaly score), `python/rheon/_spec_tree.py` builder, `docs/MODELS.md` entry, and `tests/test_amrules.py`.
  3. Freeze `amrules` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### Task `618` — Online Bagging & Boosting Wrappers (`OnlineBaggingClassifier`, `OnlineBaggingRegressor`, `OnlineBoostingClassifier`)

- **Status:** `part` (`rheon-core` generic ensemble wrappers over any `rheon-core` learner via `EnsembleMember` + `OnlineModelMember`, frozen Philox `LANE_ENSEMBLE_DRAW = 8` Poisson/uniform draws, Oza–Russell bagging & AdaBoost, ADWIN bagging & boosting, Leveraging Bagging with all 5 resampling rules, BOLE error-ordered boosting, partitioned per-member `max_state_bytes` accounting & immediate `set_state_cap` shrink, `river 0.26.1` oracle parity and bug-fix verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState` wrapper variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` nested spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/ensemble.rs`, `ensemble/bagging.rs`, `ensemble/boosting.rs` (re-exported in `crates/rheon-core/src/lib.rs`) + `pub(crate)` `shrink_to_cap` / `is_sound` helpers on `HoeffdingTreeClassifier` & `HoeffdingTreeRegressor` (zero behavioral change to `OnlineModel`):
    - `EnsembleMember` trait + zero-overhead `OnlineModelMember<M>` adapter + direct impls for `HoeffdingTree{Classifier,Regressor}`, `Hat{Classifier,Regressor}`, `Arf{Classifier,Regressor}`, `Amf{Classifier,Regressor}`, `Sgt{Classifier,Regressor}`, `AmRules`, `EwClass`, `Sgd`, `Pa`, `Ftrl`, `EwRidge`, `Rls`, `Lasso`, `Glm`, `Robust`, `Expectile`, `Krls`, and `Isotonic` (supporting both `1 + C` multi-class and `1`-output binary probability learners, and tracking per-member `pending_d_clock` so clock-decayed learners experience exact true elapsed clock time and bit-identical `predict == step` parity).
    - `OnlineBaggingClassifier<M>` / `OnlineBaggingClassifierCfg` & `OnlineBaggingRegressor<M>` / `OnlineBaggingRegressorCfg` (`Default`, Oza & Russell 2001 / Oza 2005; Bifet et al. 2009; Bifet et al. 2010): `BaggingMethod::{Oza, Adwin, Leveraging(LeveragingRule)}` with all 5 Leveraging rules (`Bag`, `Me`, `Half`, `Wt`, `Subag`), multi-target `Mean`/`Median` regression aggregation, bounded per-member `Adwin` (`restart = false`, `max_width = 2048`, `Fixed(1.0)` clf / `Window` reg) monitoring **out-of-sample** error before learning and replacing `argmax(estimation)` on error-increase drift.
    - `OnlineBoostingClassifier<M>` / `OnlineBoostingClassifierCfg` (`Default`, Oza & Russell 2001 / Oza 2005; Bifet et al. 2009; Barros et al. 2016): `BoostingMethod::{Oza, Adwin, Bole}`, exact `Poisson(lambda)` sequential boosting updates, SAMME-compatible `libm::log((1 - eps) / eps) + libm::log(C - 1)` vote weight with `0.0` floor for `eps >= error_bound`, and out-of-sample ADWIN replacement resetting both member and `(correct_weight, wrong_weight)`.
    - Fixes all 4 verified `river 0.26.1` ensemble bugs: (1) `ADWINBaggingClassifier` feeding accuracy instead of error, evaluating in-sample, and resetting the best member; (2) `ADWINBoostingClassifier` hardcoding `poisson(1)` plus the same accuracy/best-member bug; (3) `LeveragingBaggingClassifier` crashing on `me` (`AttributeError`) and `half` (`TypeError`) and evaluating ADWIN in-sample after `k` updates; (4) `AdaBoostClassifier` assigning full vote weight `1.0` to worse-than-random (`eps > 0.5`) learners instead of `0.0`.
  - Audits & tests: registered `OnlineBaggingClassifierCfg`, `OnlineBaggingRegressorCfg`, `OnlineBoostingClassifierCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `ensemble/boosting.rs` (`log`) in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 4 unit tests in `ensemble/{bagging,boosting}.rs` + `crates/rheon-core/tests/ensemble_oracle.rs` (Tier 1 seed/group/slot independence, Tier 2 exact `< 1e-13` Oza boosting equations + all 5 Leveraging rules + 7 base-learner types, Tier 3 10-seed E1–E4 benchmarks vs `river 0.26.1`, validation refusals, dynamic `set_state_cap` shrink, 24-case proptests).
- **Oracle metrics (10-seed identical SplitMix64 streams over `HoeffdingTree*` vs `river 0.26.1`):**
  - **E1 Stationary Nonlinear Clf** (`4` features, `2,000` rows, tail `500..2,000`, 5% noise):
    - `oza_bag`: `river` `acc = 0.7661, ll = 0.4921` vs `rheon-core` **`acc = 0.7669, ll = 0.4903`**.
    - `oza_boost`: `river` `acc = 0.7679, ll = 0.5859` vs `rheon-core` **`acc = 0.7724, ll = 0.5820`**.
    - `bole`: `river` `acc = 0.7591, ll = 0.6101` vs `rheon-core` **`acc = 0.7627, ll = 0.6046`**.
    - `lev_bag`: `rheon-core` **`acc = 0.8095, ll = 0.4388`** (`river` `0.8272, 0.4228`); all 5 Leveraging rules (`bag`, `me`, `half`, `wt`, `subag`) pass cleanly (whereas `river` crashes on `me`/`half`).
  - **E2 Abrupt Drift Clf at row 1,500** (`4` features, `3,000` rows, tail `1,900..3,000`):
    - **`adwin_bag`**: `river` (bugged) `acc = 0.5262, ll = 0.7132` vs `rheon-core` **`acc = 0.9128, ll = 0.3394`** (`+38.7 pp` accuracy, `2.10x` lower log-loss, `81` drift replacements).
    - **`lev_bag`**: `river` `acc = 0.7891, ll = 0.5003` vs `rheon-core` **`acc = 0.8965, ll = 0.3937`** (`+10.7 pp` accuracy).
    - **`adwin_boost`**: `river` (bugged) `acc = 0.5526, ll = 0.7074` vs `rheon-core` **`acc = 0.8970, ll = 0.4360`** (`+34.4 pp` accuracy, `1.62x` lower log-loss, `145` drift replacements).
  - **E3 Stationary Nonlinear Reg** (`3` features, `2,000` rows, tail `500..2,000`): `river` `single_ht = 0.4259, bagging_reg = 0.3568` vs `rheon-core` **`mean MAE = 0.3602, median MAE = 0.3723`**.
  - **E4 Abrupt Drift Reg at row 1,500** (`3` features, `3,000` rows, tail `1,900..3,000`): `river` `bagging_reg = 1.7243` (`rheon-core` static `1.4480`) vs `rheon-core` **`ADWIN MAE = 0.5558`** (`3.10x` lower MAE than `river`, `98` drift replacements).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `1.69 -> 1.79`, `20k` rows with mid-stream drift, default `256 KiB` cap, over `HoeffdingTree*`):**
  - `adwin_bag_clf` (`M = 5`, `k = 5/10/20`): `3.91 / 5.97 / 10.32 us/row`, `res = 30.8 / 54.3 / 85.0 KiB`.
  - `adwin_bag_clf` (`M = 10`, `k = 5/10/20`): `8.47 / 12.51 / 20.32 us/row`, `res = 66.8 / 112.7 / 207.3 KiB`.
  - `lev_bag_clf` (`M = 5`, `k = 5/10/20`): `12.70 / 18.93 / 27.80 us/row`, `res = 143.8 / 244.1 / 253.2 KiB`.
  - `lev_bag_clf` (`M = 10`, `k = 5/10/20`): `24.50 / 31.84 / 45.55 us/row`, `res = 250.9 / 251.6 / 248.6 KiB`.
  - `adwin_boost_clf` (`M = 5`, `k = 5/10/20`): `5.52 / 7.76 / 15.13 us/row`, `res = 25.5 / 49.4 / 83.5 KiB`.
  - `adwin_boost_clf` (`M = 10`, `k = 5/10/20`): `10.28 / 17.05 / 25.41 us/row`, `res = 62.5 / 152.8 / 171.8 KiB`.
  - `adwin_bag_reg` (`M = 5`, `k = 5/10/20`): `1.56 / 1.61 / 1.63 us/row`, `state = 51.2 / 54.4 / 40.1 KiB` (`res <= 237.2 KiB`).
  - `adwin_bag_reg` (`M = 10`, `k = 5/10`): `2.70 / 2.67 us/row`, `state = 62.1 / 52.6 KiB` (`res <= 220.9 KiB`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::{OnlineBaggingClassifier, OnlineBaggingRegressor, OnlineBoostingClassifier}` variants (wrapping boxed enum-dispatched `ModelState` base learners or concrete inner `AnyModel`) in `crates/rheon-core/src/model.rs`, implement `OnlineModel`, and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add nested-base-spec builders (`online_bagging_classifier`, `online_bagging_regressor`, `online_boosting_classifier`) in `crates/rheon-polars/src/spec/tree.rs` and `python/rheon/_spec_tree.py`, `docs/MODELS.md` entries, and `tests/test_ensemble.py`.
  3. Freeze ensemble fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### Task `668` — `po.gbdt`: fewer reads of the source, no disk copies, fewer boosting rounds (measure first)

- **Status:** `part` (`x86-64` measurements across all four pillars on `1e7 x 50`, `2e6 x 50` era-drifting, wide `5e5–2e6 x 500`, and `1e6 x 20` margin regimes + analytical `1e8 x 50` scaling + ranked build proposal complete; live `1e8 x 50`, live `2e6 x 500` XGBoost, and `arm64` measurements owed on a `>= 48 GiB` / `arm64` machine before build approval; `668` is not in base `docs/PLAN.md`).
- **Scope & §5 overlap:** **Zero edits to `crates/` or `python/rheon/`** (zero §5 GBDT FFI overlap; measure-first only). Deliverables:
  - `docs/GBDT-ADAPTER.md` §9 (results section and ranked build proposal, zero PLAN/task/record citations).
  - `vm-tools/delegation-2026-12-06/intel/TASK-668.md` and `vm-tools/delegation-2026-12-06/intel/task_668.json` (full x86-64 tables, load/RSS logs, and raw JSON).
- **Environment (`AMD EPYC 9B14`, 4 vCPUs / 15 GiB RAM):** All runs capped to `<= 2` vCPUs (`taskset -c 0,1 nice -n 10`, `threads=2`) and strictly `< 7.0 GiB` subprocess peak RSS (`rheon 2.1.0` `--release`, `polars 2.1.0`, `pyarrow 25.0.1`, `xgboost-cpu 3.4.1`, `lightgbm 4.7.0`).
- **Key measured results across Pillars (1)–(4):**
  - **Baseline & Pillar (3) Pushdown Audit:** `1e7 x 50` plain Parquet (`3.87 GB`, 2 vCPUs) took `4.67 s` for 1 pass, `38.34 s` (`15.30 GB` `rchar`, `3.93 GiB` RSS; 50-round boost `82.81 s` = `1.66 s/rd`) for 4-pass `po.gbdt` XGBoost, and `30.70 s` (`7.65 GB`, `2.63 GiB`; 50-round boost `65.65 s` = `1.31 s/rd`) for 2-pass LightGBM. Polars 2.1.0 pushes projections and static/dynamic predicates down on every pass, but `_CHUNK = 262,144` in `_gbdt.py` is width-blind (1.05 GB/batch at `p = 500`, thrashing page cache: `12.92 GB` physical disk reads on `1e6 x 500`); sizing `chunk_size` to `32,768` cut `2e6 x 500` single-pass time from **`47.97 s -> 25.44 s` (`1.89x` faster)** and peak RSS from **`3.12 -> 1.34 GiB` (`2.34x` less RAM)**. Pass 0 (`sample_ref`/`sampled`) also needlessly computes `label` and `base_margin`/`init_score` (costing `2.13 s` extra on a `595k x 20` lazy `rheon` bank query).
  - **Pillar (1) — Sample Without a Full Pass:** Polars `pl.concat([lf.slice(...)])` failed to skip Parquet pages even with `OffsetIndex` present (`97.4%` read) and spiked RSS to `4.07–12.63 GiB`. Direct sequential row-group reading cut sample I/O **`4–10x`** at `0.49–1.80 GiB` RSS: `1e7 x 50` (`100` RGs) dropped from `9.64 s` (`3,825 MB`) to **`1.10 s` warm / `2.78 s` cold (`375 MB`, `0.49 GiB`, 10 RGs)**; pushing 20 stratified RGs below `derived_join` / `heavy_derived_join` cut sampling to **`0.76 s` / `0.85 s`** (`8.7–24x` faster); `2e6 x 500` dropped from `49.60 s` to **`9.44 s` (`1.80 GiB`, `4.0x` less I/O)**. On time-sorted era-drifting `2e6 x 50` (50 rounds, 5 seeds), naive prefix sampling blew up RMSE by **`+83%` (`1.4979` vs `0.8196`)**, while direct stratified RG sampling (`0.8055..0.8213`, `0.18 s`) stayed strictly inside today's bottom-k §4.5 spread (`0.8123..0.8234`). **LightGBM exact `LGBM_SampleIndices` proof:** `200,000` uniform indices hit **`100.0%` of row groups and `100.0%` of `8 KiB..1 MiB` data pages** at `2e6` and `1e7` (`99.999992%` of `64 KiB` pages at `1e8`), so exact LightGBM trees cannot skip Parquet pages/RGs (only column projection helps exact trees; stratified RG sampling via `LGBM_DatasetCreateFromSampledColumn` stays inside LightGBM's seed spread). Selective Parquet sampling is safe for raw Parquet, projections, elementwise expressions, and `many_to_one` left joins when `weight=None`; arbitrary filters, stateful windows/banks, and unbounded `weight=` keep the full pass.
  - **Pillar (2) — In-Memory `u8` Bin-Code Cache (XGBoost):** Native branchless quantizer (`125–210M vals/s` on 2 vCPUs) stores `1 B/val` `u8` codes + 1-bit validity bitmaps on nullable columns + `f32` labels (`562.5 MB` at `1e7 x 50`, **`5.63 GB` at `1e8 x 50` vs `41 GB` disk spill**), closes Polars after Pass 1, decodes Passes 2 & 3 via L1 LUT (`0.50 s` total at `1e7 x 50`, `~2.0B vals/s`), and frees chunks progressively on Pass 3. **100% exact tree-hash bit-identity verified** on `2.5e6 x 50`, `1e7 x 50`, `5e5 x 500`, `1e6 x 500`, and `derived_join` with `maintain_order="left"`. Bonus correctness win: Polars default `join(how="left")` emits non-deterministic row order across passes, which Pillar (2) eliminates by reading once. Pre-boost wall time and `bin` peak RSS dropped on every measured query: `1e7 x 50` plain `38.71 s -> 36.34 s` P2 / **`31.98 s` (`-17.4%`) P1+P2** (`3.66 -> 3.44 / 3.58 GiB`, `3.34x` less I/O); `1e7 x 50` `dj` `45.31 -> 35.77 s` (`-21.1%`, `4.44 -> 3.88 GiB`); `1e7 x 50` `hdj` `59.26 -> 47.08 s` (`-20.6%`, `5.95 -> 4.72 GiB`); `1e6 x 500` plain `87.29 -> 50.04 s` (**`-42.7%`**, `5.26 -> 4.02 GiB`, `3.33x` less I/O); `1e6 x 500` `dj` `52.93 -> 37.06 s` (**`-30.0%`**, `6.55 -> 4.69 GiB`).
  - **Pillar (4) — `rheon` `ModelBank` `base_margin`/`init_score` + Temporal Early Stopping (`1e6 x 20`, 600k/200k/200k split):** Strictly out-of-sample `rheon` `ewridge` / `glm(binomial)` predictions cut boosting rounds to cold-start's best validation error by **`-74.6%` XGB / `-82.0%` LGB** on stationary linear+nonlinear regression (`127 / 90` vs `500` rounds, better final test RMSE `0.5225 / 0.5261` vs `0.5368 / 0.5429`), **`-63.7%` XGB / `-54.6%` LGB** on stationary binary classification (`81 / 69` vs `223 / 152` rounds), and beat cold-start at **round 1** while cutting test error **`14x`** (`RMSE 0.564` vs `7.878`) on drifting regression and **`-46.8%`** (`LL 0.293` vs `0.551`) on drifting binary classification; pure-nonlinear negative control stays neutral-to-better (`0.5112` vs `0.5126`) when also included as a feature. Streaming `rheon` `ewridge` across `1e7 x 50` took `20.00 s` (`2.00 us/row`, `2.92 GiB` RSS; break-even `13–16` rounds saved -> **`480–640 s` net saved at `1e7 x 50`**, projected **`~950–1,350 s` net saved at `1e8 x 50`**). Live 4-pass test (`595k x 20`: `8.49 s` vs `1.91 s` single-pass `rheon`) confirmed Pillars (2)+(3) are required to run a lazy `rheon` margin **once** (`+0.40 GB` at `1e8`) without writing a `predicted.parquet` disk copy.
- **Not reopened without new evidence:** Feeding bin codes directly to the library, external memory (`ExtMemQuantileDMatrix`), and LightGBM forced bins remain closed.
- **Ranked build proposal for user approval (after live `1e8 x 50` + `arm64` confirmation):**
  1. **Rank 1 — Pillar (3a+3b):** width-scaled `_CHUNK` + Pass-0 projection dropping `label`/`base_margin`/`init_score` (~40 lines, `1.89x` faster & `-1.78 GiB` on `2e6 x 500`, bit-identical).
  2. **Rank 2 — Pillar (2):** bounded in-memory `u8` bin-code + label/margin cache for XGBoost (~400 lines Rust, `-12%` to `-37%` pre-boost, lower `bin` peak RSS, eliminates `41 GB` spill & `3x` redundant `rheon` runs, fixes unordered-join pass drift, bit-identical).
  3. **Rank 3 — Pillar (4):** zero-disk-copy `rheon` `ModelBank` `base_margin`/`init_score` + temporal early-stopping workflow/helper (largest end-to-end gain: `-55%` to `-82%` boosting rounds and up to `14x` drift accuracy win).
  4. **Rank 4 — Pillar (1):** native Rust `polars-parquet` stratified RG / `OffsetIndex` selective sampler (`4–10x` less Pass-0 I/O, within §4.5 spread, default XGBoost / opt-in LightGBM).
- **Owed on coordinator's Mac (`>= 48 GiB` / `arm64`) before building:** Live `1e8 x 50` and `2e6 x 500` XGBoost baseline vs `u8`-cache & selective-sample runs (confirming peak RAM `~29–33 GB` vs §7.4's `35.3 GB` and `arm64` quantizer / `rheon` streaming throughput), plus user sign-off on the ranked build order.

### Task `483` — ClickHouse integration (`rheon.clickhouse`)

- **Status:** `part` (left unticked in `docs/PLAN.md`: complete design record, live ClickHouse `24.8.14.39` benchmark across routes `(a)`, `(b)`, `(d)`, exact `rheon-cli` stdio `ArrowStream` delta for `(c)`, and license/Rule 12 audit are in `docs/records/CLICKHOUSE-DESIGN.md`; no product code or `pyproject.toml` extras changed; awaits user decisions below).
- **Deliverables:** `docs/records/CLICKHOUSE-DESIGN.md` (`<!-- kind: record -->`), registered in `docs/README.md` under Records, pointer in `docs/PLAN.md`.
- **Live measurements (`AMD EPYC 9B14`, ephemeral `clickhouse/clickhouse-server:24.8-alpine` strictly bounded to `--cpus=1 --cpuset-cpus=1 --memory=2g --memory-swap=2g`, client on `taskset -c 0`, `max_threads=1`, load `1.50 -> 2.10`; container, image, and temp dirs pruned immediately after):**
  - Workload: `20` groups (`sym`), `k = 8` features (1% nulls in `x0`), `1` target `y` (2% nulls), `Float64` uneven clock `t`, `MergeTree ORDER BY (sym, t)` (`10` active parts), `ewridge(standardize=True, half_life=500.0, gap_cap=100.0, min_weight=5.0)` (`84,472` B state).
  - **1,000,000 rows (`rheon 2.1.0` `--release`, `polars 2.1.0`, `pyarrow 25.0.1`):**
    - `(d1)` Parquet baseline (`INTO OUTFILE` `0.944 s` / `75.5 MB` -> lazy `rheon.polars` `sink_parquet` `0.868 s` -> `FROM INFILE` `0.312 s`): **`2.123 s`** (`471k rows/s`, client `VmHWM 272.8 MiB`), **bit-for-bit identical** (`0` diffs, exact state SHA-256).
    - `(d2)` Parquet baseline via `rheon-cli --output-layout flat`: **`3.736 s`** end-to-end (`2.480 s` CLI alone keeping all 11 input + 7 flat output columns incl. `coef` lists, `204.8 MiB` Max RSS; IPC File CLI `(d3)` `1.801 s` / `555k rows/s`), **bit-for-bit identical**.
    - `(a1)` Zero-dep HTTP `ArrowStream` read (`http.client` + `pa.ipc.open_stream` -> `ModelBank.fit_predict_arrow`, `16` batches, `optimize_read_in_order=1`): **`0.783 s` (`1.277M rows/s`)**, first batch `85.9 ms`, client `VmHWM 193.2 MiB` (`RssAnon 115.2 MiB`), CH server read mem `69.5 MiB` (vs `95.2 MiB`, `+37%` with `optimize_read_in_order=0`), exact state SHA-256 (`(a2)` via `pl.scan_arrow_c_stream`: `0.797 s`, `VmHWM 270.7 MiB`).
    - `(a)+(b)` Full HTTP `ArrowStream` round-trip (`SELECT ... ORDER BY sym, t FORMAT ArrowStream` -> `fit_predict_arrow` -> chunked `POST INSERT INTO ... FORMAT ArrowStream`, `51.6 MB` wire): **`0.914 s` (`1.094M rows/s`)** — **`2.32x` faster than `(d1)` and `4.09x` faster than `(d2)`**, zero disk copies, client `VmHWM 202.8 MiB`, **`0` bit diffs** on read-back from ClickHouse, exact state SHA-256.
  - **Memory flatness across 8x data growth (`(a)+(b)`, isolated child processes):** client `VmHWM = 204.2 MiB` (`250k`, `0.295 s`, `846k/s`) -> `202.8 MiB` (`1M`, `0.914 s`, `1.09M/s`) -> `205.9 MiB` (`2M`, `1.745 s`, `1.15M/s`), strictly flat `O(batch + state)`. ClickHouse per-`INSERT` server memory grows with rows in one transaction (`18.8 -> 77.8 -> 98.5 MiB`), so route `(b)` must roll over `INSERT`s every `flush_rows` (e.g. `1M–5M` rows).
  - **Four empirical ClickHouse `24.8` traps verified live:**
    1. Omitting `ORDER BY` on a 10-partition `MergeTree` (`200k` rows, `max_threads=2`) causes `183` within-group step-backs: immediately refused when `clock="t"`, and silently corrupts `197,644 / 200,000` (`98.8%`) predictions (`max_abs_diff = 128.36`) when clockless.
    2. **ClickHouse `24.8` default `output_format_parquet_use_custom_encoder = 1` reorders blocks inside a Parquet row group EVEN WITH explicit `ORDER BY sym, t`, `max_threads = 1`, `output_format_parallel_formatting = 0`, and `output_format_parquet_parallel_encoding = 0`** (`15` within-group step-backs on `1M` rows starting at `G19`, `3` on `200k` rows); `output_format_parquet_use_custom_encoder = 0` restores exact order, while `FORMAT ArrowStream` stays strictly ordered by default.
    3. `ArrowStruct` exports `withheld_reason` as `dictionary<values=string_view, indices=uint32>` (Arrow type `24`): rejected by ClickHouse `24.8` (`Unrecognized type: 24`) and by `pyarrow 25.0.1` `.cast(pa.string())` (`array_take(string_view, uint32)` unimplemented); normalizing to `dictionary<values=string, indices=int32>` succeeds directly into `LowCardinality(Nullable(String))`, `large_list<double>` (`coef`) inserts into `Array(Float64)` (null -> `[]`), and sub-`Struct` inserts into `Tuple(...)`.
    4. `DateTime64(9, 'UTC')` (`timestamp[ns, tz=UTC]`) and `DateTime64(6, 'UTC')` (`timestamp[us, tz=UTC]`) run bit-identically over `100k` rows (`half_life="10s"`), but 32-bit `DateTime('UTC')` emits raw `uint32` epoch seconds (must cast `toDateTime64(ts, 0, 'UTC')` for temporal durations).
- **Route `(c)` (`rheon-cli` in-server `executable` / `ExecutablePool`) & Rule 12:** Zero new Rust crates — `polars-arrow = "=0.55.2"` is already linked with `features = ["io_ipc"]` (`StreamReader` / `StreamWriter`). Delta: add `Format::IpcStream` (normalizing `Utf8View` dictionaries to `Utf8`), accept `--input -` / `--output -` bypassing `AtomicFile`/`check_parent`, and divert CLI stdout summaries to stderr when `--output -`. Stateful learning requires single-process `executable(...)` over an `ORDER BY` subquery; `ExecutablePool` is safe only for stateless `--predict --load-state`.
- **What moves, cost & Rule 5:** Docs-only (`0` code, `pyproject.toml`, output, state, or fixture changes; `SCHEMA_VERSION = 72`).
- **Questions for the user (full detail in `docs/records/CLICKHOUSE-DESIGN.md` §8):**
  1. Build order across `(a)–(d)` (recommended: `(d)` docs + `(a)+(b)` streaming adapter first, then `(c)` CLI stdio `ArrowStream`).
  2. Client library: `clickhouse-connect[arrow]` (`Apache-2.0`) vs zero-dep stdlib HTTP `ArrowStream` + `pyarrow` (or native `polars-arrow` `io_ipc`), or duck-typing a `clickhouse-connect` client beside a minimal HTTP helper.
  3. Approval to widen `pyproject.toml` extras (`tests/test_dependency_policy.py:75`) with `rheon[clickhouse]`, and whether `rheon.clickhouse` should run without `rheon[polars]` (which requires landing `docs/ARROW-SOURCES.md` §4 / task `86`'s native Arrow PyCapsule input on `PyModelBank`, zero new crates).
  4. CI test backend: dedicated Linux job with `clickhouse/clickhouse-server:24.8-alpine` (`Apache-2.0`) + cross-OS HTTP `ArrowStream` mock server (recommended) vs `chdb` (`Apache-2.0`, `~350 MB` unpacked, no Windows wheels).

### Task `484` — kdb+ integration (`rheon.kdb`)

- **Status:** `part` (left unticked in `docs/PLAN.md`: complete design record, licensing & Rule 11/12 audit, open-source Parquet/IPC/CSV HDB baseline, and zero-license open kdb+ IPC v3 mock server benchmark are in `docs/records/KDB-DESIGN.md`; **zero commercial kdb+/PyKX binaries or dependencies pulled**; no product code or `pyproject.toml` extras changed; awaits user decisions below).
- **Deliverables:** `docs/records/KDB-DESIGN.md` (`<!-- kind: record -->`), registered in `docs/README.md` under Records, pointer in `docs/PLAN.md`.
- **Licensing & policy findings:**
  - `pykx` (`kxsystems/pykx`) is dual-licensed (Apache-2.0 Python wrapper bundling proprietary `q.so`/`e.so` binaries) with PyPI classifier **`Other/Proprietary License`**, which `tests/test_dependency_policy.py` (`PARKED`) explicitly rejects. It cannot enter `[dependency-groups] dev` or package dependencies; at most a user-installed `pykx.SyncQConnection` can be duck-typed.
  - Pure open kdb+ IPC v3 protocol (8-byte little-endian framing, typed vectors `1h..16h`, `flip = 98h`, keyed `dict = 99h`, `2000-01-01` epoch `+946_684_800_000_000_000 ns` offset, `0Nj`/`0Np`/`0n` null sentinels) requires zero KX binaries, is 100% OSI-clean (`Apache-2.0`), and beats legacy unmaintained `qpython` by reading contiguous `<i8`/`<f8` buffers straight into NumPy/Arrow.
  - Route `(c)` (`2:` dynamic C-API load into a `q` tickerplant subscriber's `upd`) uses `KxSystems/kdb` `c/c/k.h` (`Apache-2.0`, symbols resolved dynamically from `q` on Linux/macOS via `dynamic_lookup`; Windows needs KX's `q.lib` stub), keeps Rust's allocator isolated from `q`'s `m9` heap, and is explicitly raised under **CLAUDE.md Rule 11** (unavoidable C ABI shim for `2:`) and **Rule 12** (new ~50–70 MB shipped `cdylib` carrying statically linked `rheon-bank` / `polars = "=0.55.2"`).
- **Measured open-source baselines (`AMD EPYC 9B14`, `taskset -c 0,1 nice -n 10`, 2 threads, load `1.60`, `5` trading days = `1,000,000` ticks, `20` `sym`s, `k = 8`, `Datetime("ns", "UTC")`, `ewridge(standardize=True, half_life="60s", gap_cap="30s", min_weight=5.0)`, `84,363` B state):**
  - Oracle in-memory `rheon.polars`: `0.443 s` (`2.26M rows/s`).
  - `(d1)` Day-by-day 5-partition HDB Parquet loop with `save`/`load` between trading days: **`0.396 s` (`2.53M rows/s`)**, **bit-for-bit identical** (`0` diffs, exact state SHA-256).
  - `(d2)` Lazy `pl.scan_parquet(5 daily files).rheon.fit_predict(...).sink_parquet(...)`: **`0.504 s` (`1.98M rows/s`)**, **bit-for-bit identical**.
  - `(d3)` `rheon-cli` release (`flat`, 2 threads): Parquet (`69.9 MB`) **`1.294 s` (`773k rows/s`, `238.7 MiB` Max RSS)** and Arrow IPC (`91.8 MB`) **`1.496 s` (`668k rows/s`, `266.3 MiB`)**, both **bit-for-bit identical**; CSV (`192.5 MB`, `2.75x` larger) exposes two caveats: `LazyCsvReader` reads ISO timestamps as `String` (requiring numeric integer-ns clock) and CSV output refuses `List(Float64)` `coef` (`--no-output` `1.047 s`, `332.0 MiB`).
  - `(a)+(b)` Public-CI-safe pure-Python open kdb+ IPC v3 mock server + client (date-by-date pull with `2000-01-01` epoch & `0Np`/`0n` null translation -> `ModelBank.fit_predict_arrow` -> keyed-table `99h` write-back): `200k` (`1` day) `0.605 s` (`331k/s`), **`1M` (`5` days) `1.972 s` (`507k rows/s`, `82.0 MB` R / `37.2 MB` W, exact state SHA-256 match to `rheon.polars`!)**, `2M` (`10` days) `3.630 s` (`551k rows/s`, `VmHWM` flat `513.3 -> 514.9 MiB`, `+1.6 MiB` across `2x` days).
- **What moves, cost & Rule 5:** Docs-only (`0` code, `pyproject.toml`, output, state, or fixture changes; `SCHEMA_VERSION = 72`).
- **Questions for the user (full detail in `docs/records/KDB-DESIGN.md` §7):**
  1. Priority across `(a)–(d)` (recommended: `(d)` Parquet/Arrow HDB docs + `(a)+(b)` open IPC v3 adapter first; defer `(c)` `2:` `cdylib` unless in-process tickerplant latency is needed).
  2. Transport client: zero-dep open kdb+ IPC v3 protocol (recommended — OSI-open, passes `test_dependency_policy.py`) vs optional duck-typed `pykx.SyncQConnection` (never in `pyproject.toml` / `dev`).
  3. CI licensing policy: confirm public CI tests exclusively against the zero-data in-process open IPC v3 mock server (Linux/macOS/Windows, hard rule 1 compliant), with no licensed kdb+/PyKX in CI.
  4. CLAUDE.md Rule 11 & Rule 12 sign-off for route `(c)` (`2:` `cdylib` C ABI shim over `rheon-bank` + new ~50–70 MB artifact statically linking Polars; Linux/macOS CI only due to Windows `q.lib`).

### Task `530` — Kafka integration (design gate verification)

- **Status:** `blocked` (explicitly gated by PLAN `530` & `533`: *"no stream-processor integration is built this round; the research (531) continues and its results are discussed first (533). Nothing in 530 or a sibling is built before that discussion."* Confirmed `docs/records/STREAM-PROCESSORS.md` from task `531` does not exist on this base; zero product code, tests, or `pyproject.toml` edits made; left unticked in `docs/PLAN.md`).
- **Pre-existing invariant verification (non-committed check + existing suite):**
  - `tests/test_skip_learned.py` and `tests/test_checkpoint.py`: **`35/35` passed** (`1.86 s`, `2` workers).
  - Non-committed 4-partition Kafka consumer simulation (`20` groups hashed 5/partition, `20,000` events, `Datetime("ns", "UTC")` clock, `ewridge(standardize=True)`):
    - **Partition-by-group:** each partition owns a disjoint `ModelBank` (and optionally upstream `rp.stream.with_windows` / `refresh_time` / `merge` stages inside the same `save_checkpoint` envelope).
    - **Checkpoint-before-offset-commit & crash-replay:** saved durable atomic checkpoint via `rp.stream.save_checkpoint` (`16,136` B, median `2.94 ms` incl. `fsync` + atomic rename + dir sync), simulated crash **before** Kafka offset commit, restarted on a new consumer replaying `500` overlapping rows through `ModelBank.skip_learned`, then simulated **partition rebalance** (`on_revoke` -> `save_checkpoint` -> `on_assign` -> `load_checkpoint`).
    - **Result:** **`0` differing IEEE-754 bits** across `pred_y`, `resid_y`, `weight_sum`, and `withheld_reason` across all `20,000` rows and **exact state SHA-256 identity** against an uninterrupted run.
  - **Verified boundary-tie caveat (must handle in `rheon.kafka` if approved after `533`):** `ModelBank.skip_learned` drops `t <= last_clock` (verified on `[10.0, 10.0, 11.0]` cut after the first `10.0`: `skip_learned` returns `[11.0]`, dropping the second tied `10.0`!). Therefore exactly-once replay via `skip_learned` alone requires strictly increasing per-group timestamps, OR aligning checkpoint cuts between distinct timestamps, OR persisting the partition's exact committed Kafka offset beside the checkpoint (exact per-offset replay skips `offset <= saved_offset` without depending on clock uniqueness, while `skip_learned` stays the defense-in-depth guard).
- **Architecture & dependency / Rule 12 summary (for task `533` discussion):**
  - **Python adapter (`rheon.kafka` or recipe):** `confluent-kafka` (`Apache-2.0` Python wrapper; PyPI wheels bundle `librdkafka` `BSD-2-Clause` — OSI-open under `tests/test_dependency_policy.py`), declared ONLY as an optional extra `rheon[kafka]` (requires widening `pyproject.toml` extras) + dev/CI test dependency (containerized Redpanda or Apache Kafka KRaft in a Linux CI job). Consumer loop: poll batch -> `skip_learned` on first batch after assign -> `fit_predict` -> produce predictions -> `save_checkpoint` (durable atomic file / object store) -> `commit(offsets)` synchronously; rebalance callbacks flush & `save_checkpoint` in `on_revoke` and restore in `on_assign`; separate serving tier calls `ModelBank.load_bytes` + `predict` read-only. Note that multi-stage pipelines (`with_windows` / `merge` / `refresh_time`) already compose atomically in `rp.stream.save_checkpoint` (task `542`), while stateless Polars `shift` / feature ops wait on task `532`.
  - **Rust CLI Kafka consumer (deferred after Python adapter):** Rust `rdkafka` crate (`MIT`) uses `rdkafka-sys` which **statically links `librdkafka` C library by default** — explicit **CLAUDE.md Rule 12 raise** required before adding to `rheon-cli` (alternative: `rdkafka` `dynamic-linking` feature against system `librdkafka`, or a pure-Rust Kafka client crate such as `rskafka` `Apache-2.0`/`MIT`, noting `rskafka` lacks consumer-group rebalancing).
- **What moves, cost & Rule 5:** Docs-only (`0` code, `pyproject.toml`, output, state, or fixture changes; `SCHEMA_VERSION = 72`).
- **What is left:** Complete task `531` (`docs/records/STREAM-PROCESSORS.md`) and hold the user review in task `533` before building anything in `530` (including deciding `rheon.kafka` extra vs recipe, offset-tracked vs `skip_learned`-only replay across tied timestamps, and Rule 12 sign-off if a Rust CLI consumer is wanted).

### Task `534` — .NET wrappers for the model bank (design & Rule 11/12 raise)

- **Status:** `blocked` (deprioritized hold per PLAN `534`: *"Raise before building: hard rule 11... Deprioritized: planned, not scheduled."* Complete design record and explicit Rule 11/12 raise filed in `docs/records/DOTNET-DESIGN.md`; zero product code, Cargo crates, C# projects, or `pyproject.toml` edits built; left unticked in `docs/PLAN.md`).
- **Deliverables:** `docs/records/DOTNET-DESIGN.md` (`<!-- kind: record -->`), registered in `docs/README.md` under Records, pointer in `docs/PLAN.md`.
- **Design summary (`docs/records/DOTNET-DESIGN.md`):**
  - **Minimal C ABI (`crates/rheon-ffi`, `crate-type = ["cdylib"]`, ~22 `extern "C"` symbols) over `rheon-bank`:**
    - Opaque `RheonBank*` handle, JSON spec creation via `rheon_bank::Spec::list_from_json` (preserving bare `Infinity` handling), `rheon_abi_version` / `rheon_schema_version` (`72`), `RheonStatus` (`0..13` mapping `rheon_bank::ErrorKind` + FFI/panic codes) + stack-passed `RheonError` freed via `rheon_error_free`, with `std::panic::catch_unwind` at every FFI boundary.
    - **Arrow C Data Interface batch feed & export:** input `RecordBatch` (`+s` `ArrowSchema` + `ArrowArray`) imported zero-copy via `import_field_from_c` + `std::ptr::replace(in_array, ArrowArray::empty())` + `import_array_from_c` (proved on pinned `polars-arrow = "=0.55.2"` in `crates/rheon-polars/tests/arrow_capsule_import.rs`) -> `rheon_polars::chunk_from_frame_rows` (preserving zoned `Datetime(unit, tz)` and exact refusal messages); per-spec outputs exported via `rheon_bank::arrow::export_to_c` carrying Rust release callbacks, with an explicit `RHEON_ARROW_COMPAT_LEGACY` fallback if pinned `Apache.Arrow` .NET lacks C Data Interface import for `Dictionary(UInt32, Utf8View)` (`withheld_reason`) or `LargeList<Float64>` (`coef`).
    - **State & lifecycle:** `save_bytes` / `load_bytes` / atomic `save_file` / `load_file` (`rheon_bytes_free`), `drain_to_{f64,i64,ns}`, `set_threads`, `set_max_total_bytes`, JSON metadata getters (`specs`, `groups`, `solve_failures`, `take_notices`, `drop_groups`).
    - **Allocator & threading:** `std::alloc::System` inside `rheon-ffi` (no `PolarsAllocator`, no extra C allocator, avoids Linux `dlopen` TLS slot issues with `jemalloc`); C# `SafeHandle` + `ReaderWriterLockSlim` allowing concurrent `Predict` reads while serializing `FitPredict`/`Fit`/`Dispose`; notes Windows x86-64 `faer` `private-gemm-x86` ~960 MiB/thread packing slab (`Cargo.toml`).
  - **C# wrapper & NuGet packaging:** `Rheon` (`Apache-2.0`, `net8.0+`, source-generated `[LibraryImport]`, `Apache.Arrow` `Apache-2.0` dependency only) paired with split per-RID native packages `Rheon.Native.{win-x64,osx-arm64,linux-x64,linux-arm64}` (~20–27 MB compressed each, keeping well under NuGet.org's 250 MB limit vs ~55–75 MB uncompressed per `cdylib`).
  - **Free macOS + Windows + Linux CI matrix:** Free MIT `.NET SDK` locally on macOS arm64 + free GitHub Actions `macos-latest`, `windows-latest`, and `ubuntu-latest` runners (zero Windows dev box or paid Microsoft licenses; zero tracked data files per hard rule 1), testing Python↔C# bit-identical outputs and state continuation, chunk invariance across the C ABI, error codes, disposal races, and Arrow release leak counts.
- **Explicit CLAUDE.md Rule 11 & Rule 12 raise (required before any build):**
  - **Rule 11:** .NET CLR (`P/Invoke`) cannot link a Rust `dylib` (no stable Rust ABI), so a minimal C ABI `cdylib` shim is unavoidable if .NET bindings are built.
  - **Rule 12:** Zero new third-party static libraries are introduced (links the exact same `polars = "=0.55.2"` + `faer` already in `rheon-py`/`rheon-cli`, with `std::alloc::System`), **but** adds a new ~55–75 MB shipped native artifact per RID carrying statically linked Polars plus a second Arrow C Data Interface boundary (`Apache.Arrow` .NET).
- **What moves, cost & Rule 5:** Docs-only (`0` code, `pyproject.toml`, output, state, or fixture changes; `SCHEMA_VERSION = 72`).
- **Open user decisions (when un-deprioritized; full detail in `docs/records/DOTNET-DESIGN.md` §7):**
  1. Schedule (keep deprioritized vs schedule slice 1) and explicit **Rule 11 & Rule 12 sign-off** for `crates/rheon-ffi`.
  2. Keep `rheon-ffi` internal to .NET NuGet packages vs expose it as a general versioned C API reusable across C/C++, Go, Java FFM, Julia, and task `484` route `(c)` (`kdb+` `2:`).
  3. Confirm split `Rheon` + `Rheon.Native.<rid>` NuGet layout (`win-x64`, `osx-arm64`, `linux-x64`, `linux-arm64`, `net8.0` LTS minimum) and Arrow export compatibility policy.

### Task `529` — Research: exact or principled merges where merging is not exact today

- **Status:** `done` (read-only research task; ticked `- [x]` in `docs/PLAN.md`; full record in `docs/records/MERGE-RESEARCH-529.md`, registered in `docs/README.md` under Records).
- **Key findings by family (all 47 existing + Wave 3 models classified into `exact` / `bounded error` / `heuristic` / `none` against the `256 KiB` per-group default cap):**
  - **Exact merges uncovered outside Task 528's original list (`529-A`, `0` extra state):** `ddsketch` (sparse bucket addition + max collapse floor, Masson et al. 2019 — promotes cleanly into Task `528`), `isotonic` (unwindowed/undecayed `(x, W, S)` key sum + single PAV pass, cap-checked), `ewm_moments` (unlagged/undecayed `Summary::merge` already in core), `spectral` (undecayed/unwindowed Lomb-Scargle phase-aligned to common origin `+8 B`), `bandit` (undecayed per-arm ridge Grams for post-merge serving policy only, NOT sequential regret), and `seqtest` (independent-shard e-value product $\ln E = \sum \ln E_s$, Vovk & Wang 2021, exact Type-I validity though different stopping time).
  - **Robust regression, GLMs & robust cov (`huber`, `quantile`, `expectile`, `glm`, `rcov`, `deco`, non-exp `dist_fit`):** One-shot Hessian-weighted averaging / CSL (Jordan–Lee–Yang 2019, Battey et al. 2018) is `bounded error` $O_p(\sqrt{k/N} + S k / N)$ matching centralized rates for $S = o(\sqrt{N/k})$ with `0` extra bytes (`H_s` already stored); exact 2-pass Huber already exists as `rheon.gram` Algorithm H; `quantile` has a stricter one-shot ceiling $S = o((N/k)^{1/5})$ (Chen et al. 2019); `rcov` & `deco` are `none` across unordered shards (`rcov` merges only across disjoint complete time blocks).
  - **Online convex optimization (`sgd`, `pa`, `ftrl`):** $n_{\text{eff}}$-weighted parameter averaging (`0` extra bytes, re-projected across Chan-merged `EwDiag` when standardized, leveraging `average=True` Polyak–Ruppert) achieves $O(k/N + S^2 k / N^2)$ for strongly convex losses ($S \le \sqrt{N}$, Zinkevich et al. 2010; Zhang et al. 2013) and $O(\sqrt{S/N})$ for general convex; `ftrl` surrogate $(z, d)$-sum merge preserves L1 sparsity (`exact` for linear loss only, `bounded error` for squared/logistic); EASGD requires mid-training round-trips (not one-shot).
  - **Clustering, mixtures, PCA & kernels (`kmeans`, `micro`, `gmm`, `hmm`, `pca`, `krls`):** `micro` CF summaries (`ClusterSummary::merge_plain`) + weighted `lloyd` re-clustering yield $(1+\varepsilon)$ mergeable coresets (Feldman & Langberg 2011; BICO) fitting `256 KiB` up to `~1,365` micro-clusters at $d=20$; `gmm` Hungarian alignment / Goldberger–Roweis KL-EM reduction is `heuristic`; `hmm` is `none` for unordered shards (Markov transition counts require consecutive time steps); `pca` delegates exact merge to `ew_cov` ($k \le 180$) or **Frequent Directions** (`bounded error` deterministic $\|A^\top A - B^\top B\|_2 \le \|A - A_r\|_F^2 / (\ell - r)$ in `8 \ell k` B = `136 KiB` at $k=500, \ell=32$); `krls` ALD union is `heuristic` while Random Fourier Features give exact $O(D^2)$ Gram merge.
  - **Quantile, median & tail sketches (`tdigest`, `psquared`, `held_median`, `tails`, `dependence`):** `tdigest` centroid merge is `heuristic` (`0` extra bytes, no adversarial merge-tree bound); **KLL / Compactor sketch** (Karnin–Lang–Liberty 2016) provides provable $(\varepsilon, \delta)$ uniform-rank bounds across arbitrary merge trees in `~5–15 KiB` (`datasketches` oracle), also unlocking bounded-memory distributed split conformal (`conformal_rate = 0`); `psquared` is `none`; `held_median` is exact only while union fits cap; `tails.rs` is Pébay 4th-order moments (exact on fixed inputs, `none` on live recursive residuals).
  - **Trees, rules, forests & sequential diagnostics (`615–621`, `bocpd`, `drift`, `breaks`, `corrchange`, `ACI`, time-series):** Single trees (`hoeffding_tree_*`, `hat_*`, `sgt_*`), `online_boosting_*`, `bocpd`, `drift`, `breaks`, `corrchange`, `ACI` (`conformal_rate > 0`), `holt`, `sarima`, `garch`, `dcc`, `hawkes`, `ar`/`vector_ar` (without overlap halos) are **`none`** across unordered shards; forest/bagging union (`arf_*`, `amf_*`, `hst`, `rcf`, `online_bagging_*`) and unordered `amrules` union are `heuristic` and must subsample/shrink to obey `max_state_bytes`.
- **What moves, cost & Rule 5:** Docs-only (`0` code, output, state, or fixture changes; `SCHEMA_VERSION = 72`).
- **Proposed follow-up tasks for the user (`docs/records/MERGE-RESEARCH-529.md` §9):** `529-A` (fold `ddsketch`, `ewm_moments`, `isotonic`, `bandit`, `seqtest` into Task `528` exact merges), `529-B` (`0`-byte approximate merges for `sgd`/`pa`/`ftrl`/`micro`/`kmeans`/`tdigest`/`huber`/`glm`/`expectile`), `529-C` (bounded-error Philox KLL sketch for quantiles & split conformal), `529-D` (Frequent Directions mergeable high-$k$ PCA), `529-E` (budget-preserving forest union after Wave 3 `v73` wiring).

### Task `528` — Shard by merging saved states, with shard invariance

- **Status:** `part` (measured design note filed in `docs/records/SHARD-MERGE-DESIGN.md` + schema-72-safe `rheon_core::shard_merge` implemented & verified; left unticked in `docs/PLAN.md` awaiting §4 user decision between Option A vs Option B and Polars/Python API + `v73` `macos-aarch64` wiring).
- **Changes & §5 overlap:**
  - New: `crates/rheon-core/src/gramfit/shard_merge.rs` (re-exported as `pub use gramfit::shard_merge;` in `crates/rheon-core/src/lib.rs`, keeping all `shard_merge` tests covered automatically under `gramfit::` in Intel SDE CPU-path runs without editing `.github/workflows/cpu-paths.yml`) implementing `SuperAcc` (exact 34-word `[u64; 34]` = `272 B` fixed-point IEEE-754 superaccumulator with exact ties-to-even rounding), `ExactGramAcc`, and exact merge-only Shewchuk `Expansion` multi-shard parallel Chan/Pébay utilities: `merge_ewcovs`, `merge_ewcov_diags`, `merge_grams`, `merge_ewridges`, `merge_lassos`, `merge_rls`, `merge_ewclasses`, `merge_ddsketches`, `merge_ddsketch_models`, `merge_marginals`, `merge_audits`, `merge_calibrations`, `merge_isotonic`.
  - Minimal `pub(crate)` accessors/constructors added ONLY in non-§5 files: `crates/rheon-core/src/{ewridge,lasso,rls,ewclass,ddsketch,ddsketch_model,marginal,margbins,calibration,isotonic,audit}.rs`.
  - **Zero §5 files touched:** `ewcov.rs`, `ewcov/diag.rs`, `kalman.rs`, `spectral.rs`, `stream.rs`, `bank.rs` left completely untouched (`EwCov`, `EwCovDiag`, and `TargetMoments` reconstructed via a self-contained zero-dep `serde` value bridge inside `shard_merge.rs`; `kalman` no-drift, `ew_cov` Ledoit-Wolf, and `spectral` plain DFT deferred until §5 merge).
  - Design record: `docs/records/SHARD-MERGE-DESIGN.md` (`<!-- kind: record -->`), registered in `docs/README.md` under Records.
- **Measured x86-64 cost & ULP audit (`AMD EPYC 9B14`, `--release`, `taskset -c 0`, load `1.14 -> 1.11`, median of 5 runs over `20,000` rows; full tables in `docs/records/SHARD-MERGE-DESIGN.md` §3):**
  - **Memory vs `256 KiB` cap:** `ExactGramAcc` (`SuperAcc`, `272 B`/scalar = `34x` `f64`) takes `5.98 KiB` (`k=5`), `63.1 KiB` (`k=20`), `257.6 KiB` (`k=42`, max fitting `256 KiB`), **`269.6 KiB` (`k=43`, breaches `256 KiB` cap!)**, `1.40 MiB` (`k=100`), `8.60 MiB` (`k=250`, where plain `EwCov` still fits in `255 KiB`). Merge-only adds **`0` bytes**.
  - **Per-row update latency (`EwCov` no-runs vs `SuperAcc` vs `ExpGram`):** `k=5`: `21.3` vs **`294.7 ns` (`13.9x`)** vs `2,000 ns` (`94.1x`); `k=20`: `91.7` vs **`3,784 ns` (`41.3x`)** vs `25.3 us` (`276x`); `k=50`: `373.3` vs **`22.0 us` (`58.9x`)** vs `152.5 us` (`408x`); `k=100`: `1,246` vs **`87.5 us` (`70.2x`)** vs `591.9 us` (`475x`). Merge-only adds **`0%` (`1.00x`)** per-row overhead.
  - **One-time merge latency (`7 / 1,000` shards):** `SuperAcc` `58 us / 9.3 ms` (`k=20`), `350 us / 56.5 ms` (`k=50`); `merge_ewcovs` (`Expansion`) `2.0 ms / 160 ms` (`k=20`), `11.6 ms / 986 ms` (`k=50`); `merge_ewridges` `2.2 ms / 178 ms` (`k=20`), `12.1 ms / 1,005 ms` (`k=50`).
  - **ULP & relative divergence (`1` vs `7` vs `1,000` shards, `k=5`, `N=20,000`):**
    - **Permutation bit-identity (fixed shards, fwd/rev/shuffled):** **`0` ULP** everywhere for merge-only (`merge_ewcovs`, `merge_ewridges`, `merge_rls`, `merge_lassos`, `merge_ewclasses`, `merge_ddsketch_models`, `merge_marginals`, `merge_audits`, `merge_calibrations`, `merge_isotonic`, `merge_grams`).
    - **True split bit-identity (`1` == `7` == `1,000` shards):** `ExactGramAcc` (`SuperAcc`) achieves **`0` ULP** across all streams (`standard_N01`, `offset_1e8`, `illcond_1e10`). Merge-only gives `standard_N01` cov rel `2.8e-14..4.6e-14` (`ridge=1e-3` rel `1.0e-12..1.2e-12`), `offset_1e8` cov rel `1.3e-13..5.4e-13` (`ridge` rel `2.8e-13..3.6e-13`), and `illcond_1e10` ($\kappa \approx 10^{10}$) cov rel `4.1e-14`, `ridge=1e-3` rel `1.2e-11`, **unregularized `ridge=1e-12` rel `2.4e-4` (`~1.8e12` ULP)**.
- **What moves, Rule 5 & verification:** Zero existing behavior, output, state, or fixture changes (`SCHEMA_VERSION = 72`, `0` Rule 5 exceptions, `0` `libm::` calls, `0` `unsafe`, `scripts/compare_release.py --against 2.1.0` PASS with `0` undeclared moves; all 5 new `shard_merge` unit tests pass).
- **§4 decisions for user / coordinator:**
  1. **Option A (recommended default) vs Option B (opt-in `exact_shards=True`):** Merge-only exact accumulation gives `0`-ULP permutation invariance at `0` extra bytes, `0%` per-row slowdown, and `SCHEMA_VERSION = 72`; true `1`-vs-`7`-vs-`1,000` split bit-identity on ill-conditioned unregularized solves requires opt-in per-row `SuperAcc` (`34x` state breaching `256 KiB` at `k = 43`, `14x..70x` slower per row, `SCHEMA_VERSION` `72 -> 73`).
  2. Polars/Python `rp.merge_states(paths)` / `ModelBank.merge_states(...)` API shape and post-§5 inclusion of `kalman` (no-drift), `ew_cov` (Ledoit-Wolf), `spectral` (plain DFT), and `529-A` exact models (`ewm_moments`, `bandit`, `seqtest` fixed-$\lambda$).

### Task `527` — Mutation testing over `rheon-polars` (CI proposal ONLY — zero `.github/workflows/` edits)

- **Status:** `part` (complete CI rollout proposal, module/mutant sizing, and ready-to-apply unified diffs filed below and in `docs/records/MUTANTS-POLARS-PROPOSAL-527.md`, registered in `docs/README.md` under Records; zero edits made to `.github/workflows/` per §4 & §7.5; left unticked in `docs/PLAN.md` pending coordinator workflow merge and first `weekly-polars` backlog triage).
- **Current baseline on `143eb1f23`:**
  - `.github/workflows/mutants.yml` **already** includes `--package rheon-polars --file crates/rheon-polars/src/**` in `CHANGED_SCOPE` (using `linux-build-prep`, `TMPDIR="$RUNNER_TEMP/mutants-tmp"`, `MUTANTS_MEMORY_MAX=12G`, `nextest`, `-j 2 --minimum-test-timeout 30`).
  - `scripts/mutants_report.py:55-56` holds `ADVISORY = ("crates/rheon-polars/src/",)` and `FAILING_IN_ADVISORY = ("crates/rheon-polars/src/span.rs",)`.
  - `weekly` runs `--package rheon-core` only (`96` shards, `-j 4`, no `linux-build-prep`); `rheon-py` stays out (no Rust unit tests, and building it links `libpython` via `pyo3-ffi`, violating `TestTheRustTestsLinkNoPython` in `tests/test_ci_cost_policy.py`).
- **Quantified `rheon-polars` distribution & updated budget (`crates/rheon-polars/src/`: `173` files, `70,244` prod LoC, `2,448` fns, `30,303` binary/comparison ops = `0.38x` of `rheon-core`'s `79,346` ops; `507` unit tests + `578` integration tests across `63` files in `crates/rheon-polars/tests/`):**
  - **Growth since 2026-10-13 pilot (`6,145` mutants / `~48 CPU-hours`):** `rheon-polars` roughly doubled as `windows/`, `spec/`, `stream/`, `bank/`, `windows_frame/`, `gbdt/`, `formula/`, `bars/`, `refresh/`, `merge/`, `checkpoint/` shipped. Current estimate: **`~11,500–13,500` mutants** (`~105–140 CPU-hours` total at `30–40 s/mutant` under `-j 2` -> **`~65–88 min/shard`** across **96 shards**, safely inside the `325m` stop / `350m` job timeout with `>3.5x` headroom).
  - **Coverage tiers:**
    - **Tier 1 — Rust-heavy (`~55%` of ops):** `windows/` (`17.7%`, 111 unit tests), `spec/` (`17.0%`, 52 unit + `spec_refusals` 50 + `spec_defaults` 18), `windows_frame/` (`5.0%`, 63 unit), `formula/` (`3.4%`, 24 unit + 16 int), `bars/` (`2.4%`, 24 unit), `refresh/` (`2.1%`, 39 unit), `merge/` (`2.1%`, 34 unit), `window_quantile` (`1.2%`), `summary` (`1.0%`), `rows`, `span` (already blocking), `envelope`/`checkpoint`/`atomic`/`checksum`/`pool`/`targets`/`column`/`resid_window`/`wrong_type`/`defaults`/`age`. Promote first into `FAILING_IN_ADVISORY`.
    - **Tier 2 — Mixed (`~34%` of ops):** `stream/` (`15.9%`, 10 unit + `bank`/`state_fixtures`/`zero_weight`/`model_contract` + pytest), `bank/` (`15.2%`, 80 unit + `bank` 37 + `state_cap_contract` 26 + `label_clock` 18 + pytest), `runner.rs` (`2.4%`, 5 unit + 31 int), `checks.rs` (`1.0%`).
    - **Tier 3 — Pytest/FFI-heavy (`~11%` of ops):** `gbdt/` (`4.0%`, Rust binner tested, C-API adapters pytest-only), `arrow.rs` (`2.1%`, `arrow_chunk`/`arrow_capsule_import` + pytest), `resolvers.rs`/`gramfit.rs`/`spec_diff.rs`/`totals.rs`/`timing.rs` (`2.0%`, 0 unit tests, pytest-covered).
- **Phased rollout:** (1) Land `weekly-polars` + `weekly-polars-report` (using `linux-build-prep`, `-j 2 --minimum-test-timeout 30`, `needs: weekly` to prevent saturating the 20-job Free runner pool, and `inputs.suite` dispatch selector) + add `kind = "pytest"` to `scripts/mutants_tolerated.toml` & `tests/test_mutants_report.py::KINDS`; run one `workflow_dispatch -f suite=polars` to measure exact mutant count and survivor backlog. (2) Add Rust tests for genuine gaps and `kind = "pytest"` entries (naming the killing pytest node) for Python-only lines; promote modules Tier 1 -> Tier 2 -> Tier 3 into `FAILING_IN_ADVISORY`. (3) Clear `ADVISORY = ()` and `FAILING_IN_ADVISORY = ()` in `scripts/mutants_report.py` so every push/PR touching `crates/rheon-polars/src/**` gates like `rheon-core`.
- **Ready-to-apply unified diffs (also recorded in `docs/records/MUTANTS-POLARS-PROPOSAL-527.md` §5):**

```diff
--- a/.github/workflows/mutants.yml
+++ b/.github/workflows/mutants.yml
@@ -102,6 +102,13 @@ on:
           ref's head instead of the weekly pass. Empty runs the weekly pass.
         required: false
         default: ""
+      suite:
+        description: >-
+          Weekly pass target when `base` is empty: `all` (core then polars),
+          `core`, or `polars`.
+        required: false
+        default: "all"
 
 permissions: {}
 
@@ -335,7 +342,7 @@ jobs:
     name: mutants, rheon-core, shard ${{ matrix.shard }} of 96
     if: >-
       (github.event_name == 'schedule' && github.event.repository.private == false)
-      || (github.event_name == 'workflow_dispatch' && inputs.base == '')
+      || (github.event_name == 'workflow_dispatch' && inputs.base == '' && inputs.suite != 'polars')
     runs-on: ubuntu-latest
     # The stop below is 325 minutes inside this 350 (GitHub's limit is 360).
     timeout-minutes: 350
@@ -425,3 +432,96 @@ jobs:
       # did not finish fails here, since its counts leave mutants out.
       - name: report
         run: python3 scripts/mutants_report.py shards/* --expect-runs 96 --fail-on-incomplete
+
+  weekly-polars:
+    name: mutants, rheon-polars, shard ${{ matrix.shard }} of 96
+    needs: weekly
+    if: >-
+      !cancelled() && (
+        (github.event_name == 'schedule' && github.event.repository.private == false)
+        || (github.event_name == 'workflow_dispatch' && inputs.base == '' && inputs.suite != 'core')
+      )
+    runs-on: ubuntu-latest
+    timeout-minutes: 350
+    permissions:
+      contents: read
+    strategy:
+      fail-fast: false
+      max-parallel: 16
+      matrix:
+        shard: [
+          0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
+          16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
+          32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
+          48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
+          64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
+          80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95
+        ]
+    steps:
+      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
+      - name: free disk and use a leaner linker
+        uses: ./.github/actions/linux-build-prep
+      - uses: dtolnay/rust-toolchain@89b12181fb390509a0842a86cc55eeb8eb928c1d # stable
+        timeout-minutes: 10
+      - uses: Swatinem/rust-cache@d1527c8f67ef9af357290475d4af4b0fab8f12e0 # v2
+        with:
+          key: mutants-weekly-polars
+          cache-on-failure: true
+      - name: install cargo-mutants
+        run: cargo install --locked cargo-mutants --version 27.1.0
+      - name: install cargo-nextest
+        run: cargo install --locked cargo-nextest --version 0.9.148
+      - name: cargo mutants, this shard
+        run: |
+          set +e
+          args=(--package rheon-polars --file 'crates/rheon-polars/src/**' --shard ${{ matrix.shard }}/96 --sharding round-robin)
+          export TMPDIR="$RUNNER_TEMP/mutants-tmp"
+          mkdir -p "$TMPDIR"
+          df -h / "$TMPDIR"; findmnt /tmp || true
+          cargo mutants --list "${args[@]}" > listed.txt
+          code=$?
+          if [ "$code" -ne 0 ]; then exit "$code"; fi
+          disk_peak="$RUNNER_TEMP/disk-peak"
+          ( while :; do df --output=used -B1M "$TMPDIR" | tail -1; sleep 30; done > "$disk_peak" ) &
+          sampler=$!
+          bash scripts/memory_scope.sh "$MUTANTS_MEMORY_MAX" -- \
+            timeout --signal=INT --kill-after=2m 325m cargo mutants "${args[@]}" \
+            --test-tool nextest --cargo-test-arg=--tests --cargo-test-arg=--run-ignored=all \
+            --timeout-multiplier 10 -j 2 --minimum-test-timeout 30 --output shard
+          code=$?
+          kill "$sampler"
+          echo "disk used: $(head -n 1 "$disk_peak") MiB at the start, $(sort -n "$disk_peak" | tail -n 1) MiB at most"
+          mkdir -p shard/mutants.out && cp listed.txt shard/mutants.out/
+          case "$code" in 0|2|3|124|137) exit 0 ;; *) exit "$code" ;; esac
+      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
+        if: always()
+        with:
+          name: mutants-polars-shard-${{ matrix.shard }}
+          path: shard/mutants.out
+          if-no-files-found: ignore
+
+  weekly-polars-report:
+    name: mutants, rheon-polars, the week's report
+    needs: weekly-polars
+    if: always() && needs.weekly-polars.result != 'skipped'
+    runs-on: ubuntu-latest
+    timeout-minutes: 15
+    permissions:
+      contents: read
+    steps:
+      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
+      - uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2
+        with:
+          pattern: mutants-polars-shard-*
+          path: shards
+      - name: report
+        run: python3 scripts/mutants_report.py shards/* --expect-runs 96 --fail-on-incomplete
```

Companion diffs for `scripts/mutants_tolerated.toml` (adding `kind = "pytest"`), `tests/test_mutants_report.py` (`KINDS`), `tests/test_ci_cost_policy.py` (`LONGER`, `SHARDED`, `cargo-mutants` count `3 -> 4`, `cargo-nextest` job set, `linux-build-prep` caller list, `weekly-polars` checks — note the single `||` condition in `weekly`/`weekly-polars` preserves `test_a_longer_job_runs_only_on_linux_while_public_or_by_hand`), and Phase 2–3 `scripts/mutants_report.py` (`ADVISORY` -> `()`) are in `docs/records/MUTANTS-POLARS-PROPOSAL-527.md` §5.2–§5.3.
- **What moves, cost & Rule 5:** Docs-only (`0` code, workflow, output, state, or fixture changes; `SCHEMA_VERSION = 72`).

### Task `538` — Every model works on rows and on the clock where it can

- **Status:** `part` (updated complete inventory across all 47 `v2.1.0` models, diagnostics, window/stream operators, and all Wave 3 `615–621` models in `docs/records/SPAN-INVENTORY.md` Part 3; verified `corrchange` and `bocpd` already closed; filed reconciled `marginal` `bin_warm_span`/`bin_refit_span` design + `v73` wire layout; left unticked in `docs/PLAN.md` awaiting §4/§5/`v73` wiring for `marginal` bin spans and `smooth_lag` output-shape decision).
- **Direct verification against `143eb1f23` + Wave 3 (`crates/rheon-polars/src/spec/clock.rs`, `spec.rs`, `corrchange.rs`, `hmm.rs`, `dependence.rs`, `margbins.rs`, `marginal.rs`, and Wave 3 core Cfg structs):**
  - **Already closed:** `corrchange` `window_rows`/`window_size` & `monitor_rows`/`monitor_span` (closed by task `553`), `bocpd` `hazard_rows`/`hazard` (closed by task `547`), `hmm` `warm_rows` budget check (closed by review `584 M2-5` in `hmm.rs:492-514`).
  - **All 20 post-2026-11-22 models audited:** `conformal_p_window_*`, `holt` (`period`, `seasonal_half_life`, `damping_half_life`, `forecast_spans`), `audit` (`distinct_window_*`), `garch`, `dcc`, `realized` (`window_*`), `power_variation`, `pca`, `ddsketch`, `ewm_moments`, `ar`, `vector_ar`, `spectral` (§5 read-only), `isotonic`, `krls` (§5 read-only), `dependence` (`window_*`, `bin_warm_*`, `rank_every*`), `dist_fit`, `sarima`, `gmm` (§5 read-only), `bandit` all support both rows and clock spans (`tdigest` refuses decay/windows by design; `random_cut_forest` `tree_size`/`shingle_size` are reservoir/shingle counts; `hoeffding_tree_*` and all Wave 3 `615–621` models use sample/weight counts required by Hoeffding/ADWIN/Cantelli bounds, with zero unbounded clock windows).
  - **Remaining open row-only gaps (detailed in `docs/records/SPAN-INVENTORY.md` Part 3):**
    1. **`marginal` `bin_warm_rows` / `bin_refit_rows` (reconciled design filed):** Use `effective_cap = min(max_state_bytes.unwrap_or(256 KiB), bin_budget_bytes)` under `clock_span::HeldCap` for `bin_warm_span` / `bin_refit_span` (leaving row-count `bin_warm_rows`/`bin_refit_rows` on `bin_budget = 256 MiB` unchanged for wide `2.x` specs), and have `Marginal::refit_reservation()` reserve `effective_cap` (`256 KiB` default, identical to `sgd`/`glm`/`expectile`) so `refit_budget = 320 MiB` admits `1,280` concurrent groups and `bank/refit_release.rs` returns reservations on completion. Deferred to `v73` `macos-aarch64` freeze + post-§5 `stream.rs`/`bank.rs` merge.
    2. **`kalman.smooth_lag` (§5 overlap — untouched) & `hmm.smooth_lag`:** Both fixed-lag RTS smoothers require a §4 output-shape decision (1 row = 1 `smoothed_*` slot vs 0..many completions per row on an irregular clock span).
    3. **Small post-2026-11-22 row-only spans uncovered by audit:** `feature_ks_window_rows`/`feature_ks_recent_rows` (Task `525` diagnostic — could add `feature_ks_window_size`/`feature_ks_recent_span` under `HeldCap`), `half_space_trees.window_rows` (could add `window_size` swap period via `Since` with `0` extra state), and `realized.lm_window_rows` (Lee-Mykland local bipower return count; low-priority).
    4. **Exact clock lags (`ew_cov`/`marginal` lags, `resid_autocorr_lag`, `robust_se_lags`, `ljung_box_lags`, `arch_lm_lags`, `horizon_rows`):** Owned by Task `536`.
- **What moves, cost & Rule 5:** Docs-only (`0` code, §5, output, state, or fixture changes; `SCHEMA_VERSION = 72`).

### Task `537` — Review every new model for state that can grow without bound

- **Status:** `part` (full bounded-state audit across all 47 `v2.1.0` `ModelKind` variants, all 12 Wave 3 `615–621` core models, bank diagnostics/held-row queues, and stateful window/stream operators filed in `docs/records/STATE-BOUNDS-AUDIT-537.md`; closed Wave 3 `OnlineModelMember::member_state_bytes` accounting bug, added 5 missing in-module Wave 3 tight-cap growth+shrink unit tests, and added the `#### Bounded state` checklist step to `docs/EXTENDING.md`; left unticked in `docs/PLAN.md` awaiting coordinator `v73` `state_cap_contract.rs` wiring for Wave 3 models and two newly surfaced `v2.1.0`/`v73` findings below).
- **Verdict:** **Zero models in `v2.1.0` (`47/47`) and zero Wave 3 core models (`12/12`) can grow without bound per group.** All PLAN 537 watchlist items (`hawkes` clock window, `adwin` `max_width`, Hoeffding/HST/RCF/Wave 3 node/rule/member caps, `krls` dictionary cap, `rcov` refusal of unbounded preavg-HY/full QS, `mstl` `8W + 24 <= max_state_bytes` embargo ring, `glm`/`expectile` clock windows, `hmm` `warm_rows`/`warm_span`, and bank-wide `max_total_bytes` with `inf` opt-out) were verified directly in source.
- **Changes (`SCHEMA_VERSION = 72`, zero §5 files touched, zero output/state changes on `v2.1.0` models):**
  - `crates/rheon-core/src/ensemble.rs:222`: Fixed `OnlineModelMember<M>::member_state_bytes` to call `online_model_bytes(&self.0)` instead of `held_state() + window_bytes()` (which returned `0` for fixed-state wrapped learners like `EwRidge`, `Sgd`, `Ftrl`, `Pa`, `EwClass`).
  - Added 5 in-module tight-cap growth + refusal + `set_state_cap` shrink unit tests (matching `arf`, `hat`, `amf`, `hoeffding_tree_regressor` so `cargo mutants` sees every Wave 3 model's cap enforcement):
    - `crates/rheon-core/src/sgt/classifier.rs`: `tight_memory_cap_holds_under_growth_and_shrink` (binary & 3-class).
    - `crates/rheon-core/src/sgt/regressor.rs`: `tight_memory_cap_holds_under_growth_and_shrink` (2-target).
    - `crates/rheon-core/src/amrules.rs`: `tight_memory_cap_holds_under_rule_expansion_and_drift` (2-target `Adaptive` + `Ridge` + `Adwin` + Cantelli).
    - `crates/rheon-core/src/ensemble/bagging.rs`: `tight_memory_cap_holds_for_bagging_trees_and_generic_member` (clf + reg over `HoeffdingTree*` with ADWIN drift + `OnlineModelMember(EwRidge)` byte accounting check).
    - `crates/rheon-core/src/ensemble/boosting.rs`: `tight_memory_cap_holds_for_boosting_trees` (`BoostingMethod::Bole` over `HoeffdingTreeClassifier` with ADWIN drift).
  - `docs/EXTENDING.md`: Added `#### Bounded state` subsection under Step 1 documenting fixed-size validation, `clock_span::HeldCap`, self-capping `state_bytes()`/`reserved_bytes()`/`set_state_cap`, `takes_model_max_state_bytes()` + `spec.model_state_cap()`, `max_total_bytes` dynamic accounting, per-model tight-cap unit tests, and `crates/rheon-polars/tests/state_cap_contract.rs` (zero PLAN/task/review/record references).
  - `docs/records/STATE-BOUNDS-AUDIT-537.md` (registered in `docs/README.md` under Records): Complete 47 + 12 model audit tables, diagnostics/operators table, and exact fix designs for open findings **F4** and **F5**.
- **Two newly surfaced `v2.1.0` / `v73` findings for coordinator review (§4):**
  1. **Finding F4 (`dist_fit` cap plumbing):** `DistFitCfg` bounds its non-normal start ring to `max_state_bytes` (default `256 KiB`, so it cannot grow unbounded), **but** `ModelKind::DistFit` was omitted from `ModelKind::takes_model_max_state_bytes()` (`spec/diagnostics.rs:195`), `dist_fit_cfg()` (`stream/model_cfgs.rs:2367`) passes raw `spec.max_state_bytes` instead of `spec.model_state_cap()`, and `DistFit` does not override `OnlineModel::set_state_cap`. Plain `dist_fit(..., max_state_bytes=...)` is refused today, while a multi-half-life grid with a diagnostic gives each instance the full unsplit cap. Untouched on `v2.1.0` `rheon-polars` spec validation per §4; exact 4-line fix documented in `STATE-BOUNDS-AUDIT-537.md` §2.1.
  2. **Finding F5 (`Bank::total_bytes()` blind spot for self-capping models):** `Bank::total_bytes()` (`bank/total.rs:66,101`) counts `fresh_group_bytes * n_groups + m.held_state() + m.window_bytes()`. Self-capping models that start near-empty (~200 B at row 0) and grow up to `256 KiB`–`64 MiB` per group without `HeldCap` (`hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `random_cut_forest`, `dist_fit`, `gmm`, `sarima`, `micro`, `tdigest`, and Wave 3 `615–620` once wired) return `None` from `held_state()`, so `max_total_bytes` under-counts their post-growth footprint across many groups. Recommended `v73` fix: add `OnlineModel::dynamic_state_bytes(&self) -> u64` (defaulting to `held_state().map_or(0, |(b, _)| b)`) so `Bank::total_bytes()` counts dynamic growth without conflating it with `HeldCap` load-time refusal (`STATE-BOUNDS-AUDIT-537.md` §2.2).
- **What moves, cost & Rule 5:** Zero `v2.1.0` output, state, fixture, or per-row timing changes (`SCHEMA_VERSION = 72`, `compare_release.py --against 2.1.0` clean).

## 7. The tasks delegated to you

Work them in this order (it puts the self-contained ones first). Each entry is in `docs/PLAN.md` on this base except
614-621 and 668, which are copied below.

1. **2.1.0 leftovers**: 593, 594, 602, 603, 604, 605, 609, 610; then 596, 598, 599, 597 (the broad ones, in that
   order; 597, the libm audit, touches many modules: do it last). For 599, the user's ruling of 2026-12-03 was "bound
   now, fix after": the exact shared weight for in-step targets in `holt`; a draft was on a local branch `rel-holt`
   (d640b5d14) that is not on GitHub, so start from the PLAN entry.
2. **Trees and ensembles**: 614 first (the scan and design note, ending in a record with a recommendation and an
   order), then 606 and 608 (the Hoeffding trees this base has), then 615-621 in the order 614 recommends. Read
   `docs/records/HOEFFDING-TREES-DESIGN.md` and PLAN 470 first. Each new model is a new `ModelState` variant: a layout
   change under section 4's single bump.
3. **`po.gbdt`**: 668.
4. **Integrations**: 483 (ClickHouse), 484 (kdb+), 530 (Kafka), 534 (.NET wrappers). Read each entry's conditions; a
   licensed library stays out (kdb+'s q is licensed: test against what the entry allows); no new static linking.
5. **Scaling and checks**: 528 (shard by merging saved states), 529 (exact or principled merges), 527 (mutation testing
   over `rheon-polars`, as a CI proposal in section 6, not a workflow change), 537 (state that can grow without
   bound), 538 (every model on rows and on the clock).

### Entries not on this base's PLAN (copied from the coordinator's PLAN, 2026-12-06)

- 614. **Trees and ensembles: the oracle-library scan and design note first** (the user, 2026-12-05: "Add them", after "What more can be done with learning models like trees"). Scan river (`forest`, `tree`, `ensemble`, `rules`), capymoa/MOA and the papers for 615-621; settle how `half_life`/decay maps onto drift-replacement (with task 606), how an ensemble's size sits inside `max_state_bytes`'s accountant, and how random draws are tested (distributions and accuracy against the oracle, as the Thompson-sampling bandit test). Ends in a record with a recommendation and an order. After the performance round (586).
- 615. **Adaptive Random Forest** (Gomes et al. 2017): Hoeffding trees with online bagging (Poisson weights), random feature subspaces, and per-tree drift detection (ADWIN) with background trees; classifier and regressor. Oracle: river `forest.ARFClassifier` / `ARFRegressor`. First to build after 614.
- 616. **Hoeffding Adaptive Tree**: a drift detector at each node, an alternate subtree grown on drift and swapped in when better. Oracle: river `tree.HoeffdingAdaptiveTreeClassifier` / `Regressor`.
- 617. **Aggregated Mondrian Forest**: online forest averaging over all prunings in closed form; calibrated probabilities, no split threshold. Oracle: river `forest.AMFClassifier` / `AMFRegressor`.
- 618. **Online bagging and boosting wrappers** (Oza–Russell bagging and boosting, ADWIN bagging, leveraging bagging) over any rheon learner. Oracle: river `ensemble.*`.
- 619. **Stochastic Gradient Trees** (Gouk et al. 2019): gradient-boosting-style trees learned online, the streaming counterpart of the GBDT builder. Oracle: river `tree.SGTClassifier` / `SGTRegressor`.
- 620. **AMRules**: adaptive model rules with linear consequents and per-rule drift detection. Oracle: river `rules.AMRules`.
- 621. **Tree predictions with intervals, and model trees with linear leaves**: quantile leaves or conformal intervals (our conformal machinery) for the regressor; leaf models (ridge/perceptron) where the regressor does not already have them — check first. Oracle: river `tree.HoeffdingTreeRegressor(leaf_model=...)` and the conformal oracles.
- 668. **`po.gbdt`: fewer reads of the source, no disk copies, fewer boosting rounds — measure first** (2026-12-05, the user: "reduce the number of iterations required by xgboost and lightgbm and also avoid disk copies out of parquet for large data even if we cannot prevent multiple iterations by the libraries"). Today XGBoost reads the source 4 times (our bottom-k sample pass + its 3 with `ref`) and LightGBM 2 (sample rows, push); each pass re-runs the query (no spill: 105 s vs 160 s at 1e8 x 50, GBDT-ADAPTER §5). Measure, on 1e7 x 50, 1e8 x 50 (larger than memory) and 2e6 x 500, a plain `scan_parquet` and a query that joins/computes features, arm64 and x86, before building: (1) **sample without a full pass**: selective page/row-group reads through the parquet indexes, many small slices across every row group (sorted-by-time data must not sample eras), LightGBM's `LGBM_SampleIndices` rows fetched exactly; accuracy of the trees against today's sample by the §4.5 spread; a query that cannot be read selectively keeps the full pass. (2) **in-memory bin-code cache**: the first read stores each value as its u8 bin code under the planted cuts, and XGBoost's later passes read the codes (5 GB at 1e8 x 50 vs a 41 GB spill); peak memory against XGBoost's own binned matrix, freed after its last pass; trees identical to today's by hash. (3) cheapest remaining passes: projection and predicate pushdown checked per pass; derived features computed once into (2). (4) **fewer boosting rounds**: `base_margin`/`init_score` from a rheon bank's out-of-sample predictions (no target leak by construction) plus early stopping on a later-in-time validation set; rounds and accuracy against a cold start. Deliverable: a results section in GBDT-ADAPTER.md and a ranked build proposal to the user with measured time, memory and accuracy; nothing built before that. Not again without new evidence: feeding bin codes to the library, external memory, LightGBM forced bins.

## 8. Intel work (added 2026-12-06: the user, "The other agent runs on intel and can take any intel work")

You run on an Intel x86-64 machine; the coordinator's machine is an arm64 Mac. Everything that needs x86 is yours.
Attachments copied from the coordinator's files are in `vm-tools/delegation-2026-12-06/` on this branch:
`PLAN-586.md.txt` (the 2.1.0 performance round's plan; its section 4 is the Intel side), `findings.md.txt`, `STATUS.md.txt` and
`586-results/P*.md.txt` (the arm64 parts; Markdown kept as `.txt` so the repository's document checks skip them). Put your results under `vm-tools/delegation-2026-12-06/intel/` and summarise
them in section 6. Log the CPU model (`sysctl machdep.cpu.brand_string` or `lscpu`) and the load with every figure.
Rules for timing: release builds, ABBA with an identical-binary control, the default layout and a 64-byte-aligned
function layout; on x86 a slowdown counts only if it holds in both layouts beyond the control (CLAUDE.md, "no
platform worse").

These come **before** section 7's tasks, in this order:

1. **586's Intel side, I1-I3, natively** (PLAN-586.md section 4). The GitHub-runner form failed (runs on
   `vm-tools/perf-586` of `rheon`, head 07e2a47a5; its scripts are in `vm-tools/perf-586/`, and the older native
   harness is `vm-tools/stage2-583/` on `work/vm-tools/x86-583` of `rheon-dev/rheon-work`). Run them on your machine:
   I1 the counts (Callgrind instructions, cache and branch simulation per row, at v200 = v2.0.0, pre584 and v210 =
   143eb1f23, the case list frozen in P0.md), I2 the x86 time (ABBA, both layouts), I3 the Linux bank memory step
   (only if you are on Linux; otherwise say so). Then write the x86 columns into a table per case
   (`intel/TABLE.md`) in P-parts' format, marking "platform worse" where x86 disagrees with arm64. The coordinator
   writes the synthesis (part F) from it.
2. **x86 timing of the coordinator's wave**, once `rheon/main` moves past 143eb1f23 with the wave (its CHANGELOG
   `[Unreleased]` will name 639-682). Until then do other work and check back between tasks. Against 2.1.0, per row:
   `spectral` Lomb-Scargle (1 and 4 frequencies, with a window), windowed `hawkes` (50 and 500 events), `gmm`
   tied (k = 2, 5, 10, 20), `ew_cov` Ledoit-Wolf (p = 2, 5, 20) and `pca` ccipca and svd (k = 3, 10), `quantile`
   (k = 3, 8, unit weights), `ewridge` with sandwich standard errors, a weighted `ewridge` bank (the new weight-floor
   check), `krls` (rbf ridge 1 at 50 and 100 rows; rbf ridge 1e-9 at 100 rows; a withheld linear window), and the
   window operators under the default `ties`. Each was timed on arm64 only; the arm64 figures are in the CHANGELOG
   entries and their commit messages.
3. **666** (`dot_aug` with several accumulators) and **681** (`pca` svd at k = 3 with 2 components takes about
   5.6 us a row against 0.49 us at k = 10, in 2.1.0 too; suspected subnormals in the zero-variance direction: profile,
   then fix by the condition, outputs bit-identical or within 5 ulps). Build and time both on x86; the coordinator
   times the arm64 side at its merge, so say in section 6 what it should run.
4. Any task in section 7 whose cost check needs x86: time it on x86 yourself, and note that arm64 is owed.

If your machine restarts often, work in parts of 20-30 minutes and push each finished part, so nothing is lost.
