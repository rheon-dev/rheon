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

- **Status:** `part` — **I3 complete** (`cfca9c77b`), **I2 complete (both layouts)**; `I1` (Callgrind counts) and `intel/TABLE.md` in progress next.
- **Host:** `AMD EPYC 9B14` (x86-64, 4 vCPUs / 2 cores x 2 threads, 64 KiB L1d/L1i, 2 MiB L2, 32 MiB L3, KVM), `Linux-7.0.0-1018-gcp-x86_64-with-glibc2.39`, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `lld 18.1.3`, `valgrind 3.22.0`, `libfaketime 0.9.10`. All builds and runs capped to `<= 2` vCPUs (`taskset -c 0,1 nice -n 10`) and `< 7.5 GiB` RAM.
- **I2 — Native x86-64 ABBA timing (both layouts, 205 timed cases + 4 `v210`-only):**
  - Full report & machine-readable data: `vm-tools/delegation-2026-12-06/intel/I2.md` and `vm-tools/delegation-2026-12-06/intel/i2_both_layouts.json`.
  - Built all 6 release binaries (`{v200,pre584,v210}.{default,aligned}`) with `rustc 1.99.1` and `lld`; 64-byte alignment verified (`0` misaligned `rheon` functions across all 3 aligned binaries: `7,362` / `13,964` / `14,762`, vs `11,161 / 14,769` unaligned in `v210.default`).
  - Hardware `perf stat`: unavailable (`kernel.perf_event_paranoid = 4`, left unmodified per policy); counts come from I1 Callgrind.
  - Interleaved ABBA (`6 rounds x 10 reps`, `default r1/r2` at load `1.1-2.3`, `aligned r1..r4` at load `1.2-4.5`, plus `12 rounds x 15 reps` focused tie-breaker on 29 borderline cases):
    - **`v200 -> v210` (56 cases):** `19` SLOWER in both layouts (all `19` strict best-replica both layouts), `8` FASTER in both layouts, `4` one-layout-only, `25` level. Largest slowdowns: `bocpd` `2.11 / 2.07`, `bocpd_full` `1.61 / 1.63`, `holt` `1.51 / 1.52`, `hmm` `1.37 / 1.42`, `bank_seqtest_groups` `1.29 / 1.25`, `bank_ewridge_k5_groups` `1.12 / 1.26`, `ewridge_k5` `1.13 / 1.14`, `seqtest` `1.11 / 1.11`, `scale_bank_by_label_clock_small` `1.15 / 1.11`, `scale_bank_by_embargo_small` `1.17 / 1.08`, `ftrl` `1.09 / 1.09`, `deco` `1.07 / 1.11`, `lasso_k20` `1.07 / 1.10`. Largest wins: `window_ewm_sum_w10k` `0.81 / 0.81`, `window_ewm_mean_w10k` `0.83 / 0.83`, `corrchange_window_w100` `0.88 / 0.88`, `ewridge_k200` `0.92 / 0.89`, `ew_class` `0.91 / 0.93`.
    - **`pre584 -> v210` (145 runnable + 4 `v210`-only):** `56` SLOWER in both layouts (`52` strict best-replica), `8` FASTER in both layouts, `18` one-layout-only, `63` level. Largest slowdowns: `bandit_eps_greedy_k21` `4.18 / 4.13`, `bandit_linucb_k21` `2.64 / 2.60`, `glm_poisson_k4` `2.36 / 2.28`, `bandit_thompson_k21` `2.13 / 2.13`, `bocpd_clock_hazard` `2.10 / 2.08`, `scale_glm_by_history_large` `2.09 / 2.03`, `bandit_eps_greedy_k21_nodecay` `2.07 / 2.03`, `glm_poisson_k9` `2.04 / 2.00`, `bocpd_nb_hazard` `1.98 / 1.98`, `glm_k20` `1.96 / 1.94`, `kalman_ekf_k5` `1.88 / 1.98`, `dist_fit_jsu` `1.67 / 1.67`, `holt_seasonal_mul_damped` `1.57 / 1.57`, `hmm_k20` `1.47 / 1.46`, `htc_at_cap` `1.39 / 1.40`. Largest wins: `tdigest` `0.48 / 0.46`, `ewridge_conformal_multi` `0.49 / 0.48`, `sarima` `0.57 / 0.58`, `dist_fit_nig` `0.72 / 0.72`, `hoeffding_tree_classifier` `0.76 / 0.76`, `dcc` `0.77 / 0.78`, `dcc_margins` `0.91 / 0.90`.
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
  - **What is left for 8.1:** run I1 (Callgrind instruction, cache, and branch simulation across `v200`, `pre584`, `v210`), write `vm-tools/delegation-2026-12-06/intel/TABLE.md` with x86 vs arm64 `"platform worse"` markings, and finalize Section 6.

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
