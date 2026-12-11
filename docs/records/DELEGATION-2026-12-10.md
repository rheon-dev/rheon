<!-- kind: record -->
# DELEGATION-2026-12-10

The user, 2026-12-10: "Delete the last branch delivering from the other agent and then make a new
branch delegating work".

This record is the whole brief for the agent on the other computer. The coordinator will not answer
questions while you work. Where a task needs a decision that is not yours (section 4), do three things:
- write the question in section 6 of this file;
- do the parts that do not depend on it;
- go on to the next task.

The coordinator reads this branch when you are done, reviews it and merges it. The previous rounds'
records, `docs/records/DELEGATION-2026-12-06.md` and `DELEGATION-2026-12-09.md`, have the same shape,
and section 6 of the 2026-12-09 record shows the level of evidence that was wanted. Your 2026-12-09
branch was reviewed and merged: two defects were found and fixed (gamma's `ln a - psi(a)` series was cut
at r^12 and was 2.6e-12 off for 8 <= a < 16; Weibull under `resolution` scored a boundary bin far below
the scale as `-inf` and skipped the row). Read commits ace44bd4c and 37ff8971e for what the review
looks for.

Roles:
- **The user** owns the project and decides.
- **The coordinator** is the session on the user's Mac. It merges waves, runs the full gate and pushes
  `main`.
- **You** work only on this branch.

## 1. The branch and the base

- **Branch:** `delegate/2026-12-10` on the remote `rheon` (`https://github.com/rheon-dev/rheon.git`).
  Push your commits here and nowhere else. Never:
  - push `main`;
  - merge `main` into this branch;
  - open a release or a tag;
  - change `.github/workflows`. Write a proposed diff in section 6 instead.
- **Base:** `84dd77df6`, the coordinator's integration branch. It is ahead of `rheon/main` (13dacf055)
  by: your 2026-12-09 branch with its review fixes, PLAN 688 and 671 (running-sum windows cut at the
  row predicted, rule 5's fifty-seventh exception), the CI fixes of 13dacf055, and PLAN 690-692.
  Use `scripts/quick.sh --base 84dd77df6`. Never trust a local `main`.
- **Commits:** one per task, with a message starting `PLAN <n>: ` (CLAUDE.md rule 7). Tick the task in
  `docs/records/PLAN.md` in the same commit when it is complete, as one line linking
  `docs/records/PLAN-ARCHIVE-8.md#task-N`, with the detail moved to that archive: PLAN.md is near its
  920,000-byte cap (`tests/test_repo_hygiene.py`). A part-done task stays unticked, and section 6 says
  what is left.
- Push after each task that passes its checks, so the work is never only local.
- **Before each push:**
  - `scripts/quick.sh --base 84dd77df6 --extended`;
  - `cargo fmt --check`;
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`;
  - `uv run ruff format --check`, `uv run ruff check` and `uv run mypy`;
  - the Sphinx build with `-W` when docstrings change.

  Never run `scripts/gate.sh` and never run local `cargo mutants`.

## 2. Read first

- CLAUDE.md, in full, above all rule 5's three tiers, "No row counts as solutions to early-data
  problems" and "Output-moving speed changes are judged in three steps";
- `docs/TESTING.md`;
- `docs/records/AGENT-WORKFLOW.md`;
- `docs/EXTENDING.md`;
- each task's entry in `docs/records/PLAN.md` (690, 691, 692, 664, 665).

## 3. The tasks, in order

### 3.1 PLAN 690: `t`'s lattice information kept in its state

Your own code from 610. Under a coarse `resolution` (`h >= 0.15 * scale`), `t` recomputes
`phase_avg_info` three times a row: `i_old` and `i_new` in `learn_lattice`, and again in
`status_lattice`. You measured 1.68 ms/row at `h = 2`.

- Keep I(theta) in `t_fit::State`, as `Fit2` does, and reuse it in the status read.
- Schema 73 is unreleased (2.1.0 wrote 72), so regenerate the current fixtures with
  `PRINT_STATE_FIXTURES=1`; no exception is needed. `layouts.rs` must hold the new field non-empty in
  some fixture.
- Outputs to the bit if the cached matrix is the one the recompute would give. If they move, apply the
  three-step rule and settle the move against scipy as your 610 tests do.
- Report the new ns/row in both layouts beside the old, and the state's bytes before and after.

### 3.2 PLAN 691: `glm`'s first fits under `standardize=True`

Found by CI's `test_the_feature_order_moves_no_number[glm-41]` (now with a 1e-10 bound and its reason).
The slope penalty is `ridge` times the spread of the rows in hand. On four rows of counts 0-6 the
Poisson fit is nearly unpenalized: seed 41 predicts 115 and 7929 on rows 4 and 5 (a one-ulp move of the
input moves it 3e-11; with `standardize=False` 1e-15).

- First establish whether these predictions are what the model should say. Fit the same rows with
  statsmodels' GLM (the same family, link, weights and penalty, if it can take the penalty; otherwise
  the unpenalized fit, said so) and compare.
- If the fit is genuinely unidentified at those rows, guard by the condition, never by a row count:
  the information matrix's conditioning, a likelihood-ratio test against the intercept-only model (as
  `garch`'s start does), or the Newton decrement. Withhold with a reason while it fails. A new reason
  string is a public name: use the existing ones (`not_identified` and the rest in `docs/OUTPUTS.md`)
  where one fits.
- A fix that moves outputs past 5 ulps is settled by the oracle first, and declared in the CHANGELOG
  entry's `Moves:` clause (`scripts/compare_release.py` checks it). Golden files that move are
  regenerated in the same commit with the reason.
- If the right answer is a change to `standardize`'s default, or to how `ridge` scales, that is the
  user's: write it in section 6 with the measured cases.

### 3.3 PLAN 692: `check()`'s uncentred limits for `glm` and `expectile`

`_UNCENTRED_LIMITS` in `python/rheon/polars/_check.py` was measured on the uncentred form, and both kinds
now centre by default. Re-measure under the default, or drop the kinds from the uncentred table where
they centre, and say which in the docstring and in the data-quality guide's ridge finding.
`tests/test_check.py` holds the limits.

### 3.4 PLAN 664: evaluation kernels out of Python loops

`giacomini_white`'s per-row mode (a Python loop and a Cholesky every row) to Rust or Polars
expressions, and the interval metrics as Polars expressions. Outputs equal today's form (to the bit
where the arithmetic is the same; otherwise the three-step rule). Time before and after on a realistic
size (state the rows and groups), and keep the package's only dependency `polars`.

### 3.5 PLAN 665: per-group memory at very high group counts (measure first)

Measure `size_of` of `Stream` and `EwRidge`, and per-group RSS at 10k and 100k groups, on the bank and
the CLI. Then:
- inside `rheon-core` (`EwRidge` and its cfg): box cold optional parts and share the cfg only if the
  numbers justify it; the state file must not change;
- inside `rheon-polars`'s `Stream` and `stream/`: **propose only**, in section 6, with the measured
  saving. The coordinator is changing that code for PLAN 670 (section 5).

### 3.6 x86 timing, only if your machine is x86-64

Same protocol as 2026-12-09 §3.3: release builds, both layouts (default and
`-C llvm-args=-align-all-functions=6`), balanced interleaved rounds, an identical-binary control, the
host load logged.

1. **PLAN 688** (base `fb0beef54` against head `ce208b436`, both reachable from this branch). The
   harness is in the appendix: put it at `crates/rheon-polars/tests/perf688.rs` in a scratch checkout of
   each sha (do not commit it), build with `cargo test --release -p rheon-polars --test perf688
   --no-run`, and run each case as `PERF_CASE=<case> PERF_REPS=3 POLARS_MAX_THREADS=1 <binary>
   perf688 --ignored --nocapture --test-threads=1`. Cases: `ew10`, `ew100`, `masked`, `predict`, `lasso`,
   `plain`. The arm64 ratios to compare with: `ew10` 1.04, `ew100` 1.02, `masked` 1.47, `predict`
   1.17, `lasso` 1.09, `plain` about 1.01. The limits the coordinator set: ordinary streams within 10%,
   masked and predict within 2x.
2. **PLAN 606 and 621 on the trees:** `hoeffding_tree_regressor` and `hoeffding_tree_classifier`
   between `2bab3ed55` (before 606) and `aa4bab99a` (606 merged), and the regressor between `63c62d0d0`
   and `51559cc99` (621's linear leaves; the default mean leaf). CI's instruction counts moved +5.5%
   (606) and +1.47% (621).

Write each result in section 6 with the ratios, the controls and the load, as last time.

## 4. What is not yours to decide

These rules are as in the 2026-12-06 record, section 4:
- Any relaxation of rule 5's frozen-fixture checks. Exceptions 1-57 are on this base. A new one is the
  user's.
- State growth above the caps.
- A new statically linked library (rule 12).
- A real loss of accuracy.
- A change to a default the user set (691's `standardize` default above all).
- Any workflow change.
- A public name where Polars has no concept to match.

Write each such question in section 6 with the measured case and the options.

## 5. What the coordinator is doing at the same time (do not touch)

- **602's budgets:** `comp::resolved`'s threshold, `EwCov`'s per-row check, the blocked merge's
  allocations (`EwCov::merge_block`), and `budgets.toml`. Do not edit `rheon-core`'s `comp` module or
  `ewcov.rs`, and do not edit `budgets.toml`.
- **670:** windows under `label_clock` keep a row by its label time. This is the stream and window code
  in `rheon-polars` (`stream/`, `stream.rs`, the snapshot ring) and the windowed models' `settle` code
  in `rheon-core`.
- **689:** the time rules' doc items (`docs/explanation/time-and-decay.md`, the operators' docs).
- **Next, in order:** 608 (the opt-in sparse leaf); the first tree wave (621's leaf options, the ARF
  models, `hoeffding_tree_regressor` to "adaptive"); the second tree wave; 538 (`smooth_lag` on a
  clock); 528 (shard merge, option A); 592.

Do not edit the tree, ensemble, rules or AMF modules, the stream and window code, `smooth_lag`, or the
shard merge. If your task needs one of them, say so in section 6.

## 6. Questions and results (the agent writes here)

### Section 3.1 — PLAN 690: Cache `t`'s lattice expected Fisher information in `t_fit::TState`

- **Status:** `done` (`PLAN 690` ticked in `docs/records/PLAN.md` as a one-line link to `docs/records/PLAN-ARCHIVE-8.md#task-690`). `SCHEMA_VERSION` stays `73`; every existing `v73` and `v72` `dist_fit_t*` fixture keeps its exact serialized bytes.
- **Design & state accounting:**
  - Added `#[serde(default, skip_serializing_if = "Option::is_none")] info: Option<[f64; 6]>` at the end of `t_fit::TState` (mirroring `Fit2`'s cached `info`).
  - Continuous `t` (`resolution = None`) leaves `info = None` (zero wire overhead, zero `target_bytes` change, zero cache-line intrusion on the first 128 B of `TState`).
  - Lattice `t` (`resolution = Some(h)`) captures `info` directly from `Start::fit`'s already-computed `(theta, info)` in `try_start_lattice`, reuses `st.info` for `i_old` in `learn_lattice` and in `status_lattice` (with `.or_else(|| info_lattice(&st.theta, h))` fallback for any pre-690 unreleased v73 state lacking `info`), skips recomputing `i_new` on stationary rows (`!any_moved`), and writes `st.info = Some(i_new)` after each step.
  - Updated `DistFitCfg::target_bytes()` for `(DistFamily::StudentT, true)` from `192` to `240` B/target (`+48 B` for the 6 cached `f64`s; continuous `t` remains `192` B/target so `v72/dist_fit_t_bound` and all other `v72` continuous `t` fixtures convert byte-for-byte).
  - Updated `TFit::sound(has_resolution)` to reject misplaced `info: Some(...)` on continuous `t`, non-finite entries in any of the 6 packed slots, and negative diagonals (`info[0]`, `info[3]`, `info[5]`).
- **State fixtures & layouts (`v73`, no schema bump):**
  - Added `dist_fit_t_resolution` (`StudentT`, `resolution = Some(1.0)`, `Targets::HeavyTailed(2)`, 150 rows) to `crates/rheon-core/tests/cases/mod.rs` and generated `crates/rheon-core/tests/state_fixtures/dist_fit_t_resolution.rs` (`PRINT_STATE_FIXTURES=dist_fit_t_resolution`, leaving all 335 existing fixtures untouched).
  - Added assertions in `crates/rheon-core/tests/state_fixtures_parts/layouts.rs` holding `dist_fit_t_resolution`'s `cfg.resolution`, `t.0.fit.info`, and `t.1.fit.info` non-empty, and holding `dist_fit_t` (continuous `t`) to omit `t.0.fit.info`.
- **Verification & activation proof:**
  - Rust unit tests in `crates/rheon-core/src/dist_fit/t_fit/tests.rs` and `state_tests.rs`: proved via test-only call counter (`INFO_LATTICE_CALLS`) that on a started lattice `t` model, `predict_with`/`status_lattice`, zero-weight rows, and stationary rows make **0** calls to `info_lattice`, and moving `learn_lattice` rows make **1** call (down from **3**); verified bit-exact parity against uncached recomputation across coarse `h = 2.0`, fine `h = 0.05`, `floc = Some(0.5)`, coarse-to-fine-to-coarse scale transitions crossing `h / 0.15`, mid-stream msgpack save/restore, legacy `info = None` fallback/repopulation, corrupt/misplaced cache refusals, and aged-out history resets.
  - `libm_audit`, `golden` (`dist_fit`), `model_contract` (`dist_fit`), `rheon-core` full suite (`--include-ignored`, `5,167` passed, `0` failed excluding the pre-existing `vector_ar_window.rs` check noted below), `rheon-polars` `state_fixtures` (`33/33`) + `state_portability` (`6/6`), `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` (`0` warnings), `ruff format --check`, `ruff check`, `mypy`, `scripts/writing_checks.py check`, `scripts/doc_structure.py`, `tests/test_plan_references.py`, `tests/test_repo_hygiene.py`, `tests/test_no_plan_references.py`, `tests/test_changelog_shape.py`, `tests/test_dist_fit.py`, `tests/test_dist_fit_infinite.py`, `tests/test_second_opinion_dist.py` (`scipy` interval MLE oracle, `303` passed), and the full `scripts/quick.py --base 84dd77df6 --extended` Python plan (166 files + all 120 oracle hash guards: `15,022` passed, `0` failed, `20` skipped, `18` xfailed) all pass.
- **Measured x86-64 Release 2-Layout ABBA (`028ba7501` vs PLAN 690):**
  - **Host & toolchain:** `AMD EPYC 9B14` (x86-64, 4 vCPUs, 15 GiB RAM), `rustc 1.100.1 (20ddd0171 2026-11-25)`, release profile (`lto = "thin"`, `codegen-units = 1`, `CARGO_PROFILE_RELEASE_STRIP=none` for `nm` verification), 1 target, `quantiles = [0.05, 0.95]`, `es_levels = [0.05]`, `half_life = 200`, `taskset -c 0 nice -n 10`, 6 balanced interleaved rounds (`A, B, A'` / `B, A', A`) + identical-binary control (`A'/A`). **Note:** arm64 timing is owed by the coordinator.
  - **Alignment (`nm` on `rheon_core::dist_fit` functions):** `base.default` `176/238` misaligned, `head.default` `177/240` misaligned; `base.aligned` `0/238` misaligned, `head.aligned` `0/240` misaligned.
  - **Host load (`uptime`):** default `2.81, 3.16, 3.33 -> 2.65, 3.06, 3.29` (`64.9 s`); aligned `2.65, 3.06, 3.29 -> 2.74, 2.99, 3.25` (`65.3 s`).

| Case (`DistFit`, `StudentT`, 1 target) | Default `base -> head` (ns/row) | Default `B/A` (ctl range) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (ctl range) | Output bits | State (`msgpack` / `target_bytes` / `held_state`) |
|---|---:|---|---:|---|---|---|
| `t` (`resolution=2.0`, coarse `step_into`) | `1,610,895.9 -> 534,103.3` | **`0.3272x`** (`3.06x` faster; ctl `0.9856x`, `0.838–1.073`) | `1,525,909.1 -> 536,166.3` | **`0.3437x`** (`2.91x` faster; ctl `1.0040x`, `0.939–1.136`) | `SAME_BITS` | `499 -> 559 B` (`+60 B`) / `192 -> 240 B` (`+48 B`) / `208 -> 256 B` |
| `t` (`resolution=2.0`, coarse `predict_with`) | `507,471.4 -> 9,174.8` | **`0.0184x`** (`54.3x` faster; ctl `0.9997x`, `0.828–1.012`) | `489,904.8 -> 9,149.7` | **`0.0187x`** (`53.5x` faster; ctl `1.0154x`, `0.921–1.141`) | `SAME_BITS` | `499 -> 559 B` / `192 -> 240 B` / `208 -> 256 B` |
| `t` (`resolution=0.05`, fine `step_into`) | `23,077.6 -> 25,236.8` | `1.0312x` (level; ctl `1.0418x`, `0.962–1.142`) | `25,383.3 -> 23,643.7` | `0.9914x` (level; ctl `0.9583x`, `0.874–1.073`) | `SAME_BITS` | `499 -> 559 B` / `192 -> 240 B` / `208 -> 256 B` |
| `t` (continuous, `resolution=None`, `step_into`) | `11,526.9 -> 12,124.9` | `1.0115x` (level; ctl `0.9949x`, `0.902–1.035`) | `12,213.5 -> 11,333.6` | `0.9615x` (level; ctl `0.9244x`, `0.892–1.138`) | `SAME_BITS` | `479 -> 479 B` (`+0 B`) / `192 -> 192 B` (`+0 B`) / `208 -> 208 B` |

- **Pre-existing base (`028ba7501`) observations (left untouched per §5):**
  - `crates/rheon-core/tests/state_fixtures.rs::the_committed_fixtures_are_what_this_build_writes` reports a pre-existing Linux x86-64 vs `macos-aarch64` floating-point drift on `vector_ar_window.rs` (`fit.beta[0][0]`: `1.1651929501721583` vs `1.1651915233030483`, diff `1.4e-6`, unrelated to `dist_fit`); all `335` other committed fixtures (including all `28` `dist_fit*` fixtures and `dist_fit_t_resolution.rs`) pass, as do all `58/58` other `state_fixtures` tests (including `every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes` and `layouts::every_layout_a_schema_moved_is_written_by_a_fixture`).

### Section 3.2 — PLAN 691 (`glm`'s first fits under `standardize=True`) — Branch A

- **Decision gate:** **Branch A** (genuinely unidentified early extrapolations + `rescale` intercept-hold poisoning under `cfg.keeps_means()`; solved cleanly without changing `standardize`'s default `True`, `ridge` scaling `R * s_i`, `SCHEMA_VERSION = 73`, or any `v72` fixture; zero Rule 5 exceptions, zero new `Reason` strings, zero row counts).
- **Mandatory `statsmodels.GLM` investigation (seed 41 of `test_common_parameters.py`, Poisson log link, `ridge = 1`, `half_life = 50`, `standardize = True`):**
  - **Root cause (two interacting mechanisms):**
    1. **Two-row tiny spread + `rescale`'s `intercept_hold` bug:** On seed 41 rows 0–1 (`x1 = [0.8461, 0.8191]`, `|Δx1| = 0.0270`, 2-row variance `s₁ = 1.82e-4`), the slope penalty `R s₁ = 1.82e-4` allowed a benign standardized slope `γ₁ = -0.222` to map to `β₁ = [+12.87, +0.50, -16.44]` (exact penalized batch GLM on rows 0–1 gives `[+28.94, +1.11, -36.26]`, predicting `1.07e13` on row 2). On row 2 (`x1 = -0.2984`), `s₁` jumped `1,570x` to `0.286`. `Glm::rescale` re-solves `(λG + P') β' = (λG + P) β`, which with `H = 0` cleanly unwinds `β'` to `[-1.08, +0.80, -0.015]` (`μ(x₂) = 0.90`). Previously `Glm::rescale` added `H = intercept_hold(R, G₀₀) = R²/(R + G₀₀) = 0.428` on the intercept, anchoring `β₀` near `+12.87` (`β' = [+7.78, -2.46, -6.47]`, `μ(x₂) = 839`) and injecting `W₂ = 839`, `W₃ = 8,350`, `W₅ = 7,780` into `G`, permanently poisoning `G` for 60 rows (`115`, `7,929`, `351,400` on rows 4, 5, 42; `2.57e-11` feature-order drift) until the adaptive refit finally committed at row 64.
    2. **Scale-invariance theorem for early query extrapolation:** Any fit-only diagnostic on rows `0..t-1` (`ridge_share`, `edf`, `LR`, standardized `cond`) is invariant to rescaling a feature, so it cannot detect a query point `x_t` extrapolating 80–112 sample SDs outside an early tight cluster (e.g., seed 41 row 2 and Poisson seed 20 row 3 where both exact penalized batch and `statsmodels.GLM` predict `1.07e13`). Only a query-point predictive-variance diagnostic detects this while remaining invariant to `x`-scale, `x`-shift, `y`-scale (including Tweedie `y * 1e±4`), and dispersion `φ`, and reading `0` on constant-then-varying features (`v = q - Σ P_i a_i²`).

| Seed 41 row (`y`) | `rheon` old (`pred` / `rel_fw_bw`) | `rheon` new (`pred` / `reason` / `rel_fw_bw`) | Exact penalized batch Poisson (`R s_i`) | `statsmodels.GLM` unpenalized |
|---|---:|---|---:|---:|
| Row 2 (`y=4`, `mw=0`) | `839` (after bad rescale) | `withheld` (`not_identified`) | `1.07e13` (unidentified, `q = 4,710`) | `2.87e10` |
| Row 4 (`y=2`, `mw=3`) | `115.3` / `1.4e-13` | `withheld` (`not_identified`) / `0` | `0.1448` (`sm_fit_reg = 0.1467`) | `0.0449` |
| Row 5 (`y=0`, `mw=3`) | `7,929` / `1.6e-12` | `6.5547` / `None` / `0` | `6.913` (`sm_fit_reg = 6.87`) | `9.492` |
| Row 6 (`y=2`, `mw=3`) | poisoned | `0.9498` / `None` / `4.68e-16` | `1.04` | `0.88` |
| Row 7 (`y=3`, `mw=3`) | poisoned | `1.7271` / `None` / `1.29e-15` | `1.81` | `1.72` |
| Row 42 (`mw=3`) | `351,400` / `2.57e-11` | `3.22` / `None` / `<1e-15` | `3.221` | `3.242` |

- **Implementation (`crates/rheon-core/src/glm.rs`, `crates/rheon-core/src/glm/cadence.rs`):**
  - Under `cfg.keeps_means()` (`standardize == Some(true) && fit_intercept`), `Glm::rescale` and `cadence_solve` solve unheld (`H = 0`) via `solve_held` whenever `gram[j][0] >= RESCALE_MIN_G00 = f64::MIN_POSITIVE / f64::EPSILON`, falling back to holding the intercept by `R` only below normal precision or on Cholesky failure (`standardize: None` keeps `intercept_hold` untouched, preserving every `v72` fixture and `budgets.toml` `glm_k20`).
  - Under `cfg.keeps_means() && cfg.link.defined_at_zero()` (`log` / `logit`), `identified_at_mut` / `identified_at_ref` check the dimensionless mean-curvature variance inflation `h̄(x) = (G₀₀ / w_target) · x̃' A G A x̃ <= PRED_VAR_INFLATION_CUT` (`4.0`, i.e. `SE(η̂(x)) <= 2 σ_obs`, with an `O(k²/2)` forward-solve fast path `W̄ q <= 4.0`). On per-row steps `learn` caches its Cholesky factor in non-state `Work` (`l_cache`, `l_held`, `l_valid`), allocated only when `uses_var_inflation_gate()` is true (zero per-row heap allocations, zero wire-state change); on cadence steps it reads `Held::factor` against the co-decayed `gram[j][0] / w_target`. Rows past `4.0` withhold with `Reason::NotIdentified` and are still learned; well-identified rows past `ETA_CLIP` keep `Reason::OutsideLinkRange`.
- **Sweeps & oracle settlement:**
  - **200 seeds of `test_common_parameters.py` (`glm`):** `pred > 100` dropped `5/200 -> 0/200` (worst `7.44e12 -> 26.1`); `rel_fw_bw > 1e-12` dropped `4/200 -> 0/200` (worst `5.25e-5 -> 1.099e-14`; seed 41 `2.57e-11 -> 1.286e-15`). Tightened `ORDER_RTOL_BY_KIND` in `tests/test_common_parameters.py` back to default `ORDER_RTOL = 1e-12` (50/50 seeds pass).
  - **100 seeds × 10 family/width combinations (default adaptive refit, `min_weight = 0.0`, `standardize = True`):**

| Family / link | `k` | Max `pred / ȳ` | Streams `> 100× ȳ` | `outside_link_range` | `not_identified` rows (of 10k) | Max feature-order `rel` |
|---|---:|---:|---:|---:|---:|---:|
| `poisson` (`log`) | 2 / 5 | `22.09` / `24.63` | `0/100` / `0/100` | `0` / `0` | `82` / `136` | `2.43e-14` / `5.17e-14` |
| `gamma` (`log`) | 2 / 5 | `7.92` / `13.66` | `0/100` / `0/100` | `0` / `0` | `61` / `88` | `7.47e-15` / `1.26e-12` |
| `tweedie(1.5)` (`log`) | 2 / 5 | `19.90` / `22.90` | `0/100` / `0/100` | `0` / `0` | `76` / `84` | `1.02e-14` / `6.83e-14` |
| `tweedie(2.5)` (`log`) | 2 / 5 | `9.42` / `11.31` | `0/100` / `0/100` | `0` / `0` | `60` / `81` | `1.53e-13` / `1.05e-13` |
| `binomial` (`logit`) | 2 / 5 | `2.39` / `2.25` | `0/100` / `0/100` | `0` / `0` | `26` / `42` | `6.82e-15` / `1.31e-13` |

  - **One-pass shift invariance (`10⁴` spreads, 3,000 rows, `refit_rows = 200`):** improved `1,740×` from `3.4e-5` to `1.952e-8` (matching `standardize=False`'s `3.8e-8`).
  - **`tests/test_golden_pipeline.py` (`glm`, Gamma log, `refit_rows = 30`, `x1` mean `+2.0`, std `3.0`):** 6 `glm` keys moved (rows 25/60/119 `pred_y0_sq`: `10.9041 -> 10.7278`, `1.7345 -> 1.8073`, `3.94162 -> 3.94165`; exact penalized Gamma `10.9009`, `2.0044`, `4.2287`; unpenalized `statsmodels.GLM` `75.04`, `1.9425`, `4.1595`). Rows 60 and 119 moved closer to both oracles, and `+1000` shift on `x1` moves rows 25/60/119 by at most `6.1e-10` / `1.1e-11` / `5.9e-12` (row 25's old value had an origin-dependent intercept-hold offset).
  - **Fixtures & oracle ledger:** All 9 `v72` GLM fixtures and all 33 `rheon-polars` bank fixtures are byte-identical (`every_previous_fixture_loads_goes_on_and_converts_to_the_current_bytes` and `every_fixture_goes_on_to_the_bit` pass); regenerated unreleased `v73` `glm_standardized.rs` alone (`335` other fixtures untouched); `glm_k20` allocations unchanged (`0.000` / `step_into`, `1.000` / `step`). On `tests/test_oracle_ledger.py`, `second_opinion_glm.glum_twenty`, `second_opinion_glm.log_link_guard`, and `second_opinion_glm_canonical.canonical_links` kept their exact hashes; `convergence.glm` moved hash and passed all 6 oracle grid tests (`18/18` `ok` against `oracles.toml` on Linux x86-64, zero raises). **Owed by coordinator on macOS arm64 at merge:** run `uv run python scripts/oracles.py rerun convergence.glm` to record the new `darwin-arm64` hash in `oracle_hashes.toml`.
- **Verification:** `rheon-core` (`--include-ignored`, excl. pre-existing `vector_ar_window.rs` check): `5,170` passed, `0` failed (`135` `glm::` unit tests including 3 new tests in `glm/standardize_tests.rs`, `6/6` `model_contract` `glm`, `3/3` `golden` `glm`); `rheon-polars` `state_fixtures` (`33/33`) + `state_portability` (`6/6`); full `scripts/quick.py --base 84dd77df6 --extended` Python plan (`167` test files + all `120` oracle hash guards): `15,070` non-serial + `8` serial = **`15,078` passed, `0` failed** (`20` skipped, `18` xfailed); `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `ruff format --check`, `ruff check`, `mypy`, `scripts/writing_checks.py check`, `scripts/doc_structure.py`, `sphinx-build -W -q -E docs/reference`, `tests/test_plan_references.py`, `tests/test_repo_hygiene.py`, `tests/test_no_plan_references.py`, `tests/test_changelog_shape.py`, and `tests/test_outputs_doc.py` all green. `docs/records/PLAN.md` size: `902,223 / 920,000` B.

### Section 3.3 — PLAN 692 (`check()`'s uncentred limits for `glm` and `expectile`)

- **Status:** `done` (`PLAN 692` ticked in `docs/records/PLAN.md` as a one-line link to `docs/records/PLAN-ARCHIVE-8.md#task-692`). Zero Rust changes, zero output moves, `SCHEMA_VERSION` unchanged at `73`.
- **Empirical measurement protocol (mirroring PY-13):** `N = 2,000` rows, evaluated on the final half (rows `1,000–2,000`), `5–10` seeds, half-lives `20, 200, inf`, comparing out-of-sample R² (`glm`) or asymmetric expectile skill score `1 - L_τ(y, ŷ) / L_τ(y, c_τ)` (`expectile`) against the `L = 0, S = 1` baseline. For `fit_intercept=False`, two elevated features `x0 = L + z0, x1 = L + z1` feed a well-specified through-origin target (`eta = b (z0 - z1)` for `glm`, `y = z0 - z1 + 0.5 ε - e_τ(0.5 ε)` for `expectile`).
- **Measured `glm` tables (default `ridge = 1.0`, adaptive refit, Poisson/log, Binomial/logit, Gamma log/inverse, Tweedie `p = 1.5` log/power):**
  - **`glm` keeps an uncentred Gram `G = Σ w W x̃ x̃'` with unpenalized intercept (`P₀ = 0`).** Under `standardize=True, fit_intercept=True`, centring the slope penalty (`P_i = R · Var(x_i)`) makes the fit scale-free (`0.0000` loss to `S = 1e8` across all 6 family/link pairs), while the uncentred Gram degrades past `L = 1e6`:

| `glm` mode | Sweep | Tightest family (`k`) | Safe point (mean `hl=20/200/inf`, max) | First crossing > `0.05` (mean / max / nulls) | Adopted limit |
|---|---|---|---|---|---|
| `standardize=True, fit_intercept=True` (default) | Level `L` | `gamma/inv`, `tweedie/pow` (`k=2`); `poisson/log` (`k=5`) | `L = 1e6`: `k=2` log/logit `<= 0.0002`, `k=5` `<= 0.027` (`0` nulls) | `L = 3e6`: `k=5` Poisson max `+0.096`, `gamma/inv` & `tweedie/pow` `1000/1000` nulls; `L = 1e7–3e7` all links blow up (`k=5` Gamma `+14.5`, `k=2` Poisson `+2,869`) | **`1e6`** (`warning`) |
| `standardize=True, fit_intercept=True` (default) | Spread `S` | all 6 family/link pairs | `S = 1e8`: `+0.0000 / +0.0000 / +0.0000` (max `+0.0000`) | none through `1e8` | **`inf`** (none) |
| `standardize=True, fit_intercept=False` | Level `L` | `binomial/logit` (`k=2`) | `L = 8`: `+0.0022 / +0.0364 / +0.0174` (max `+0.0490`) | `L = 9`: max `+0.0617`; `L = 10`: mean `+0.0590`, max `+0.0750` (Gamma/Tweedie cross at `15`, Poisson at `20`) | **`8.0`** (`warning`) |
| `standardize=True, fit_intercept=False` | Spread `S` | all 4 log/logit pairs | `S = 1e8`: `+0.0000 / +0.0000 / +0.0000` | none through `1e8` | **`inf`** (none) |
| `standardize=False` (`fit_intercept=True` / `False`) | Level `L` | `gamma/inv` (`k=2`); `poisson`/`gamma` (`k=4, 5`) | `L = 1e6`: `k=2` log/logit `<= 0.0000`, `k=4` noint `<= 0.015` (`0` nulls) | `L = 3e6`: `gamma/inv` `1000/1000` nulls; `L = 3e7` all log/logit links blow up (`k=4` Poisson `+1.8e10`, Gamma `+1.2e18`) | **`1e6`** (`warning`) |
| `standardize=False` (`fit_intercept=True` / `False`) | Spread `S` | `binomial/logit` (10 seeds) | `S = 15`: `+0.0116 / +0.0477 / +0.0266` (all means `<= 0.05`; `S = 12` max `+0.0445`) | `S = 16`: mean `+0.0526`, max `+0.0690`; `S = 20`: mean `+0.0699` (Gamma crosses at `20`, Tweedie `20–30`, Poisson `30`) | **`15.0`** (`warning`, suggests `standardize=True`) |
| Legacy `standardize=None, fit_intercept=True` | Level `L` | `binomial/logit` (`k=2`) | `L = 10`: `-0.0045 / +0.0289 / +0.0118` (max `+0.0392`) | `L = 15`: mean `+0.0647`, max `+0.0777` (Gamma/Tweedie cross at `20`, Poisson at `30`) | **`10.0`** (`warning`, suggests `standardize=True`) |
| Legacy `standardize=None, fit_intercept=True` | Spread `S` | all 6 family/link pairs | `S = 1e8`: `+0.0000 / +0.0000 / +0.0000` | none through `1e8` | **`inf`** (none) |
| Legacy `standardize=None, fit_intercept=False` | Level `L` / Spread `S` | identical to `standardize=True, fit_intercept=False` | `L = 8` / `S = 1e8` | `L = 9–10` / none | **`8.0` / `inf`** |

  - **`ridge_shrinks` (`_RIDGED`) for `glm`:** confirmed `glm` stays OUT of `_RIDGED` because its ridge (`1.0` default) sits on the sum scale `G + R I`, not the mean scale (`ridge / var = 1.0 >= 0.25` on unit-variance features would false-alarm on clean streams).
- **Measured `expectile` tables (`tau = 0.1, 0.5, 0.9`, default `ridge = 1e-6` and `ridge = 0.0`, one-pass and `window_rows = 200`):**
  - **With `fit_intercept=True` (default), `expectile` always centres its moments** via Welford's recursion (and `centred_wls` in refits/windows) with per-diagonal Cholesky pivot floors (`chol_solve_floor::<true>`):

| `expectile` mode | Sweep | Measured behavior (mean `hl=20/200/inf`, max) | Crossing / pivot floor | Adopted limit |
|---|---|---|---|---|
| `fit_intercept=True, standardize=True` (default) | Level `L` | `L = 1e12`: `+0.0000` across `tau = 0.5, 0.9` (one-pass and `window_rows=200`); `L = 1e14`: `+0.004` (`tau=0.5`), `+0.171` (`tau=0.9, hl=inf`) | none through `1e12` | **`None`** (`info` past `1e6`) |
| `fit_intercept=True, standardize=True` (default) | Spread `S` | `S = 1e8`: `+0.0000` across `tau = 0.5, 0.9` (one-pass and `window_rows=200`) | none through `1e8` | **`None`** (no warning) |
| `fit_intercept=True, standardize=False` | Level `L` / Spread `S` | `L = 1e12`: `+0.0000` (`ridge=1e-6` & `0`); `S = 1e8`: `+0.0000` (`ridge=0`); with `ridge=1e-6`, `S = 500` (`ridge/var = 0.25`) loses `+0.017–0.043` and `S = 1000` loses `+0.07–0.11`, caught by `ridge_shrinks` (`_RIDGED`) | raw ridge only (`_RIDGED`) | **`None`** (`info` `L > 1e6`; `ridge_shrinks` when `ridge/var >= 0.25`) |
| `fit_intercept=False, standardize=True` (`ridge=1e-6`, 10 seeds) | Level `L` | `tau = 0.9`: `L = 250` `+0.0401/+0.0355/+0.0345` (max `+0.0476`); `tau = 0.1`: `L = 250` max `+0.0454`; `tau = 0.5`: `L = 350` max `+0.0415` | `L = 300`: `tau=0.9` mean `+0.0687` (max `+0.0762`), `tau=0.1` mean `+0.0699`; `tau=0.5` crosses at `L = 400` (`+0.0569`) | **`250.0`** (`warning`) |
| `fit_intercept=False, standardize=True` | Spread `S` | `S = 1e6`: max `+0.0016` (`tau=0.5`), `+0.0070` (`tau=0.9`), `0` nulls | `S = 1.5e6`: `1000/1000` nulls (`1e-12` largest-diagonal pivot floor) | **`1e6`** (`warning`) |
| `fit_intercept=False, standardize=False` (or `ridge=0.0`) | Level `L` / Spread `S` | `L = 1e6`: max `+0.0005` (`tau=0.5`), `+0.0016` (`tau=0.9`), `0` nulls; `S = 1e6`: `0` nulls | `L = 1.5e6` & `S = 1.5e6`: `1000/1000` nulls (`1e-12` pivot floor) | **`(1e6, 1e6)`** (`warning`) |

- **Changes made:** `python/rheon/polars/_check.py` (`_UNCENTRED_LIMITS`, `_NO_INTERCEPT_STANDARDIZED_LEVEL`, `_GLM_LEGACY_LEVEL`, `_uncentred`, `level_over_spread` and `scales_apart` warning messages), `python/rheon/polars/_bank.py` (`ModelBank.check.__doc__` including `expectile` and `glm` sum-scale note in `ridge_shrinks`), `docs/DATA-QUALITY.md` (`#level_over_spread`, `#scales_apart`, `#ridge_shrinks`, per-model table, and `standardize=True` defaults list), `tests/test_check.py` (comprehensive coverage of all `glm` and `expectile` `standardize × fit_intercept` modes and both sides of every threshold), `CHANGELOG.md`, `docs/records/PLAN.md`, and `docs/records/PLAN-ARCHIVE-8.md`.
- **Verification:** `scripts/quick.sh --base HEAD --extended` (`174` mapped Python test files + all `120` oracle hash guards: `15,532` non-serial + `8` serial = **`15,540` passed, `0` failed**, `20` skipped, `18` xfailed) plus the `4` remaining `--base 84dd77df6 --extended` Python test files (`test_dist_fit.py`, `test_dist_fit_infinite.py`, `test_doc_structure.py`, `test_mutants_report.py`: **`87` passed, `0` failed**; total `178` files + `120` oracle guards = **`15,627` passed, `0` failed**); zero Rust changes (zero new oracle hash moves); `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `.venv/bin/ruff format --check`, `.venv/bin/ruff check`, `.venv/bin/mypy`, `.venv/bin/python scripts/writing_checks.py check` (`the ratchet holds`), `.venv/bin/python scripts/doc_structure.py` (`0` errors), `.venv/bin/sphinx-build -W -q -E docs/reference /tmp/rheon-sphinx-692` (`0` warnings/errors, temp build removed), and targeted hygiene/check suite (`tests/test_check.py`, `tests/test_data_quality.py`, `tests/test_no_plan_references.py`, `tests/test_writing_checks.py`, `tests/test_doc_structure.py`, `tests/test_plan_references.py`, `tests/test_repo_hygiene.py`, `tests/test_changelog_shape.py`: **`479` passed, `0` failed**) all green. `docs/records/PLAN.md` size: `901,985 / 920,000` B.

### Section 3.4 — PLAN 664 (evaluation kernels out of Python loops)

- **Status:** `done` (`PLAN 664` ticked in `docs/records/PLAN.md` as a one-line link to `docs/records/PLAN-ARCHIVE-8.md#task-664`). `SCHEMA_VERSION` unchanged at `73`, `polars` remains the package's only runtime dependency, zero new Rust crates, zero `unsafe`, zero `libm::` calls, zero public API surface changes (`tests/test_api_surface.py` clean).
- **Implementation:**
  1. **`giacomini_white` (per-row and summary modes):**
     - Added pure-Rust `crates/rheon-core/src/gw_metrics.rs` (`GwState`, `GwWork`, `GwRunner`, `cholesky_quad_form`, `cholesky_quad_form_in`, `gw_state_bytes`, `GW_CAP_BYTES = 256 KiB`), storing `gam` as flat `(lags + 1) * q * q`, `ring_d` and `zring` as fixed-capacity circular buffers, sharing one `GwWork` scratch workspace across all groups (zero per-row heap allocations), reading only the symmetric lower triangle of `Ω`, and testing `cholesky_quad_form` and `GwRunner` against `crate::oracle::quad_form` (`faer` LU).
     - Exposed privately via PyO3 in `crates/rheon-py/src/gw_metrics.rs` as `_rheon.GwRunner` (typed in `python/rheon/_rheon.pyi`), accepting Polars `PySeries` directly (`step_per_row`, `step_summary`, `summary`).
     - Replaced `_GwState`, `_cholesky_quad_form`, and per-row `.to_list()` loops in `python/rheon/polars/_eval_compare.py` with `_native.GwRunner` and `_KeyRegistry` (vectorized Polars `unique` + `join(..., nulls_equal=True, maintain_order="left")` mapping arbitrary Polars group key columns—including `Datetime("ns")`, `Categorical`, `Enum`, composite keys, `null`, `NaN`, and `-0.0`/`+0.0`—to dense `UInt32` group IDs across streaming chunks without per-row Python loops).
  2. **Interval metrics & quantile pinball / D² (`python/rheon/polars/_eval_intervals.py`):**
     - Replaced `_score_interval_arrays` and the per-group/per-window Python `.to_list()` loops in `compute_interval_metrics` with pure Polars expressions (`li`/`ui` uncrossing, hit/width/Winkler sums, `window_rows` via `int_range().over(gkeys) // window_rows`, and tie-preserving size-stratified coverage `ssc` via `_stratum_from_rank`: moving every equal-count cut `P_b` past any tie run leaves `P_b <= a` invariant for each tie run's 0-based `a = rank(method="min") - 1`, so every row's stratum is the equal-count bin of `a`, computed together with main metrics in a single `group_by`).
     - Replaced Python per-group `.to_list()` / `_pinball_loss_arr` loops in `pinball_and_d2_frame` with pure Polars expressions (O(1) unweighted averaged-inverted-CDF quantile via sorted list indexing; `O(log n)` weighted quantile via `search_sorted` over precomputed cumulative weights; joining the `G`-row null quantiles back for one vectorized pinball + D² pass; `_weighted_percentile_avg` retained for `tests/test_weighted_quantile.py`).
- **Measured Single-Core Before/After Timings (`AMD EPYC 9B14`, Linux x86-64, `taskset -c 0 nice -n 10`, `POLARS_MAX_THREADS=1`, `OMP_NUM_THREADS=1`, 1 warmup + 3 baseline / 5 post-change reps):**
  - **Host load (`uptime`):** baseline `1.48, 2.56, 3.29 -> 2.47, 2.58, 3.20`; post-change `dev-wheel` (`opt-level=3, lto=false`) `0.39, 1.20, 1.75 -> 0.52, 1.21, 1.75`; post-change `--release` (`opt-level=3, lto="thin", codegen-units=1`) `1.35, 2.28, 2.22 -> 1.35, 2.28, 2.22`.

| Workload | Rows × Groups × Params | Baseline med (min) ms | `dev-wheel` med (min) ms | `--release` med (min) ms | Speedup (`--release` / `dev-wheel`) |
|---|---|---:|---:|---:|---:|
| `giacomini_white` per-row (`df`) | `100k × 1g`, `L=0, il=1, q=2, hl=100` | `944.72` (`911.35`) | `7.43` (`7.24`) | `7.71` (`7.50`) | **`122.5×` / `127.1×`** |
| `giacomini_white` per-row (`df`) | `100k × 1g`, `L=4, il=1, exog=2, q=4, hl=100` | `4,609.00` (`4,375.18`) | `23.32` (`22.89`) | `23.78` (`22.81`) | **`193.8×` / `197.6×`** |
| `giacomini_white` per-row (`df`) | `200k × 5g`, `L=4, il=1, exog=2, q=4, hl=100` | `9,524.88` (`8,761.91`) | `53.11` (`51.17`) | `61.40` (`54.22`) | **`155.1×` / `179.3×`** |
| `giacomini_white` per-row (`lf`) | `200k × 5g`, `L=4, il=1, exog=2, q=4, hl=100` | `9,195.64` (`8,911.94`) | `54.49` (`53.10`) | `62.06` (`52.99`) | **`148.2×` / `168.8×`** |
| `giacomini_white` summary (`df`) | `200k × 5g`, `L=4, il=1, exog=2, q=4` | `2,858.53` (`2,842.97`) | `24.22` (`24.05`) | `30.04` (`24.13`) | **`95.2×` / `118.0×`** |
| `interval_metrics` unweighted | `200k × 1g`, `3 lvls [0.8, 0.9, 0.95], bins=5` | `1,557.62` (`1,546.55`) | `72.59` (`71.74`) | `74.80` (`70.49`) | **`20.8×` / `21.5×`** |
| `interval_metrics` weighted | `200k × 10g`, `3 lvls, 5% w=0, 1% crossed, bins=5` | `1,005.76` (`981.95`) | `94.06` (`93.78`) | `93.72` (`92.54`) | **`10.7×` / `10.7×`** |
| `interval_metrics` windowed | `200k × 10g`, `1 lvl (0.9), win=2000 (100 wins), w, bins=5` | `289.59` (`285.57`) | `35.90` (`35.48`) | `37.07` (`36.74`) | **`7.8×` / `8.1×`** |
| `interval_metrics` tied widths | `200k × 5g`, `1 lvl (0.9), 20 discrete widths, bins=5` | `395.11` (`382.07`) | `20.43` (`20.35`) | `21.68` (`21.25`) | **`18.2×` / `19.3×`** |
| `metrics(quantiles=...)` ungrouped | `200k × 1g`, `quantiles=[0.1, 0.5, 0.9]` | `1,668.01` (`1,552.74`) | `35.88` (`34.51`) | `36.06` (`35.09`) | **`46.3×` / `46.5×`** |
| `metrics(quantiles=...)` grouped | `200k × 10g`, `quantiles=[0.1, 0.5, 0.9]` | `936.49` (`875.56`) | `61.94` (`59.70`) | `63.28` (`62.70`) | **`14.8×` / `15.1×`** |
| `pinball_and_d2_frame` weighted | `200k × 10g`, `quantiles=[0.1, 0.5, 0.9], w` | `774.64` (`746.50`) | `72.84` (`71.94`) | `75.08` (`74.30`) | **`10.3×` / `10.6×`** |

- **Output Parity & Three-Step Rule Verification:**
  - `gw_pr_1g_L0_q2`: `0` ULP (bit-exact). `gw_pr_3g_L4_q4_h3` (`L=4, il=2, h=3, exog=2`): `<= 3` ULP (`max_rel = 4.37e-16`, Step 1). `gw_sum_3g_L4_q4_h3`: `gw` `<= 1` ULP (`3.55e-15`, Step 1; `p_value` at `5.4e-5` shifts `11` ULP = `5.96e-19` due to `chi2_sf` tail slope `gw/2`).
  - `metrics(quantiles=[0.1, 0.5, 0.9])` across 4 groups: `0` ULP (bit-exact across all columns). Weighted `pinball_and_d2_frame` across 4 groups: `pinball_q*` `0` ULP, `d2_pinball_q*` `<= 4` ULP (`max_abs = 2.22e-16`, Step 1).
  - `interval_metrics` (`mean_width`, `winkler`): Polars SIMD/pairwise `.sum()` differs from Python's sequential `+=` loop by `10–15` ULP (`<= 7.1e-15`; `coverage` `0–5` ULP, `ssc` `0–1` ULP). Evaluated against exact rational arithmetic (`fractions.Fraction`, Step 2):
    - `iv_4g_3lvl_w` (12 cells): `mean_width` max error `5.77e-15 -> 4.44e-16` (`13×` closer), `winkler` max error `6.22e-15 -> 8.88e-16` (`7×` closer).
    - `iv_3g_tied` (3 cells): `mean_width` max error `6.66e-15 -> 0.00` (exact), `winkler` max error `4.89e-15 -> 4.44e-16` (`11×` closer).
  - **Oracle ledger (`oracles.toml` / `oracle_hashes.toml`):** Both `scores.scores_oracles` (`bits=52`, `d6ffed3ef42034de...`) and `features_2a_grids.forecast_comparison` (`bits=24`, `3b8b9fe6eddf3de0...`) kept their exact recorded hashes in `tests/test_oracle_ledger.py` (**zero** new oracle hash moves across all 120 groups; only PLAN 691's `convergence.glm` remains owed on macOS arm64). Both 50-seed oracle grids also passed `22/22` `ok` in `scripts/oracles.py check` (zero raises).
- **Verification:** `rheon-core` (`--include-ignored`, excl. pre-existing `vector_ar_window.rs` check): `5,169` passed, `0` failed (`4,543` unit incl. `3/3` new `gw_metrics` tests against `crate::oracle::quad_form` faer LU, `1/1` `libm_audit`, `58/59` `state_fixtures`, `2/2` `state_repairs`, `2/2` `window_refusal`, `6/6` `window_weight`); `rheon-polars` `state_fixtures` (`33/33`) + `state_portability` (`6/6`); full `scripts/quick.py --base 84dd77df6 --extended` Python plan (`180` files + all `120` oracle hash guards): `15,675` non-serial + `8` serial = **`15,683` passed, `0` failed** (`20` skipped, `18` xfailed); targeted eval/typing/hygiene suite (`tests/test_eval*.py`, `tests/test_forecast_comparison_ext.py`, `tests/test_scores.py`, `tests/test_weighted_quantile.py`, `tests/test_dependency_policy.py`, `tests/test_api_surface.py`, `tests/test_plan_references.py`, `tests/test_no_plan_references.py`, `tests/test_repo_hygiene.py`, `tests/test_changelog_shape.py`, `tests/test_exception_types.py`, `tests/test_kwargs_typing.py`, `tests/test_writing_checks.py`): **`1,008` passed, `0` failed**; `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` (`0` warnings), `.venv/bin/ruff format --check` (`593` files), `.venv/bin/ruff check`, `.venv/bin/mypy` (`68` files), `.venv/bin/python scripts/writing_checks.py check` (`the ratchet holds`, `0` held findings on both new `gw_metrics.rs` files in `writing_ratchet.toml`), `.venv/bin/python scripts/doc_structure.py` (`286` files, `0` errors), and `.venv/bin/sphinx-build -W -q -E docs/reference /tmp/rheon-sphinx-664` (`0` warnings/errors, temp build removed) all green. `docs/records/PLAN.md` size: `901,768 / 920,000` B (`docs/records/PLAN-ARCHIVE-8.md`: `167,815 / 240,000` B).

### Section 3.5 — PLAN 665 (per-group memory at very high group counts — measure first)

- **Status:** `partial` (`rheon-core` `EwRidge` / `Acc` optimization landed; `rheon-polars` `Stream`/`stream/` and coordinator-owned `ewridge/settle.rs` `win` boxing proposed below — `PLAN 665` intentionally left unticked in `docs/records/PLAN.md`). `SCHEMA_VERSION` stays `73`; **0 byte changes** across all `v73` and `v72` state fixtures; zero coordinator-owned files (`stream.rs`, `stream/*`, `ewridge/settle.rs`, `window.rs`, `ewcov.rs`, `comp*`, `budgets.toml`) touched.
- **Step 1 — Exact `std::mem::size_of` Breakdown (Linux x86-64, `rustc 1.100.1`):**
  - **`rheon-polars`:** `AnyModel` = `16 B` (every variant is already `Box<T>`, so shrinking `EwRidge` directly shrinks heap allocation); `(String, AnyModel)` = `40 B`; `GroupKey(Option<String>)` = `24 B`; `Stream` = **`2,928 B`** (align 16; `IndexMap` bucket entry = `2,960 B`, plus `~14.7%` empty-bucket slack at `100k` groups -> `114,688` slots = `3,395 B/grp` for `IndexMap` backing storage alone); `StreamState` = `2,592 B`.
    - `Stream.persisted: Persisted` = **`2,560 B`** (`sum = 2,559 B`, `1 B` pad): `last_row: Option<LastRow>` **`936 B`** (39 `Vec`s × 24 B; ~30+ always empty on plain `ewridge`), `clock: ClockState` `256 B`, `restart_fold: Option<ClockState>` **`256 B`** (cold: only `Some` mid-skip under `drift_action="reset"`), `label_learned: Option<ClockState>` **`256 B`** (cold: only `Some` under `label_clock`), `pending: HeldRows` **`136 B`** (cold: only used under `embargo`/`label_clock`/formula targets), `summary: Option<DataSummary>` `112 B` (+ heap `columns: Vec<ColumnStats>`, `48 B/col`, `288 B` at `k=5+y`), 13 cold diagnostic/delay `Vec` headers (`drift`, `resid_q`, `autocorr`, `metrics`, `scores`, `interval_scores`, `conformal`, `conformal_multi`, `conformal_p`, `checks`, `pending_clock`, `score_pred`, `resid_win`) **`312 B`** (`13 × 24 B`), `coef_cadence: CoefCadence` **`48 B`** (cold without cadence), `label_newest: Option<(Stamp, f64)>` **`48 B`** (cold: `label_clock` only), core scalars/small `Vec`s (`resid_var`, `resid_w`, `decay_time`, `restarted`, `notified`, `last_session`, `last_learned`, `rows_seen`, `fed`, `labels_missing`, `labels_dropped`, `held_break`, 4× `bool`) `200 B`.
    - Non-persisted `Stream` fields = **`368 B`**: `models` (`24 B`), `decays` (`24 B`; `Decay = 16 B`), `min_weight` (`24 B`), `scratch` (`24 B`; heap **`Scratch = 688 B` inline** + `~380 B` runtime vecs!), `embargo: Option<Embargo>` (`48 B`), `exact_caps: ExactCaps` (`32 B`), `check_cfgs` (`24 B`; heap `CheckCfg = 240 B` + `combo_features` `64 B`), `counter: Option<Counter>` (`56 B`), `counter_over: Option<CounterOver>` (`48 B`), `label_max_age: Option<f64>` (`16 B`), plus 8 small flags/counters (`48 B` incl. pad).
    - **Major `Stream` heap findings:** `resid_win: Vec<Option<ResidWindow>>` (`stream.rs:1595`, `Option<ResidWindow> = 496 B`) is built via `.collect::<Result<Vec<_>, _>>()` with Rust's default `cap = 4` even on non-windowed specs, wasting **`1,984 B/grp` (`189.2 MiB` at 100k groups)** just to store `vec![None]`; `scratch: Vec<Scratch>` permanently holds **`~1,068 B/grp` (`~102 MiB` at 100k groups)** on idle groups instead of worker/thread-local scratch; `score_pred: Vec<HeldPreds>` (`stream.rs:1659`) allocates `64 B/grp` even when `!spec.holds_rows()`.
  - **`rheon-core` (`EwRidge`, `EwRidgeCfg`, `Acc`):**
    - `EwRidgeCfg`: `408 B` (align 8: `constraint` 64, `constraints` 48, `evidence` 40, `ridge` 24, `feature_sets` 24, `coef_prior` 24, 8×16 B options, 5×8 B scalars, `max_rows_between_solves` 4, 5×1 B + 7 B pad).
    - `EwRidge` **before**: **`2,416 B`** (align 16; jemalloc slab `2,560 B`): `win: Option<Windowed>` **`848 B`** (in coordinator-owned `ewridge/settle.rs`; proposed below), `acc: Acc` **`568 B`** (`grams` 72, `wj` 24, `cross` 208, `tm` 120, `held` 120, `scratch` 24), `cfg` **`408 B`**, `ready: Readiness` **`128 B`**, `since_solve: Since` `112 B`, `factors: Factors` `56 B`, `step_prior: StepPrior` `56 B`, 7 `Vec`/optional headers (`wsig`, `sig2`, `beta`, `target_min_weight`, `evidence`, `dynamic_prior`, `zbuf`) `168 B`, 6×8 B (`slow`, `view`, `spare_fit`, `weight_since_solve`, `solve_failures`, `solves`) `48 B`, plus 4 B + 5×1 B + 14 B pad.
    - `EwRidge` **after**: **`1,744 B`** (`-672 B`, `-27.8%`; jemalloc slab `1,792 B`, **`-768 B` slab**); `Acc` **after**: **`432 B`** (`-136 B`, also benefits `Lasso`, `Ar`, `VectorAr`).
- **Step 2 — Landed `rheon-core` Changes (`crates/rheon-core/src/ewridge.rs`, `crates/rheon-core/src/gaps.rs`, `crates/rheon-core/src/ewridge/prior.rs`, plus `crates/rheon-core/src/ewridge/footprint_tests.rs`):**
  1. **Shared `Arc<EwRidgeCfg>` + `EwRidge::new_shared(cfg: Arc<EwRidgeCfg>)`:** moves `408 B` out of `EwRidge` (`408 -> 8 B`, `-400 B` inline; drops `Box<EwRidge>` across two jemalloc slabs `2,560 -> 1,792 B`) and lets `rheon-polars` share one `Arc<EwRidgeCfg>` across all groups of a spec once `stream/` lands. Added `predict_at_floor_into` (and `min_weight` parameter to `predict_evidence_extra`) so `step_row_into`, `predict_with_floor`, and `predict_settled_with_floor` avoid mutating `self.cfg.min_weight`; `set_solve_share` uses `Arc::make_mut` only on change; `from_merged_acc` clones the `Arc`. Serde `"rc"` serializes `Arc<EwRidgeCfg>` identically to inline `EwRidgeCfg` (0 wire bytes changed).
  2. **Boxed cold optional sub-structs (0 edits to `ewridge/settle.rs`, 0 wire bytes changed):** `Held(Option<Box<HeldInner>>)` in `gaps.rs` (moving `Scratch` into `HeldInner`, shrinking `Acc` `568 -> 432 B`); `StepPrior(Option<Box<StepPriorInner>>)` (`56 -> 8 B`); `Factors { kept: Option<Box<KeptFactors>>, work: Option<Box<FactorWork>> }` (`56 -> 16 B`); `evidence: Option<Box<EvidenceState>>` (`24 -> 8 B`); `dynamic_prior: Option<Box<Fit<Vec<Vec<f64>>>>>` (`24 -> 8 B`); `Readiness.systems: Systems(Option<Box<Vec<Option<System>>>>)` (`24 -> 8 B`, custom serde writing `[]` when `None`); `Readiness.spare: KeptSpare(Option<Box<Spare>>)`.
  3. **Fixed `!keep_factor` unconditional allocation bug in `EwRidge::solve_in`:** `ready.systems`, `factors`, and `factor_projs` were previously resized to `n_systems` (`cap = 4`, `704 B + 352 B = 1,056 B/grp`!) on every solve even when `keep_factor = false` and immediately cleared; now guarded by `if keep_factor`, freed on `set_keep_factor(false)`, and `refactor()` exits early without allocating `Box<FactorWork>` when `ready.systems.is_empty()`.
  4. **Returned idle solve scratch to thread-local `SOLVE_BUFS` in `EwRidge::settle_readiness()`:** parks `factors.work`, `spare_fit`, and `ready.spare` on the thread-local pool at chunk settle and borrows them back on the first solve after settle (eliminating `1,032 B/grp` and `14` heap allocations/group at rest while preserving single-model in-chunk scratch reuse and all `factor_work_tests`/`solve_scratch_tests` invariants).
  5. **Exact initial capacities + stack `z` buffer (`STACK_Z = 32`):** uses `reserve_exact(slots)` for `beta` and `ready.{edf, support, system_of, pending}` (avoiding Rust's `cap = 4` default on 1-slot models, `-216 B/grp`), and constructs `z = [1, x]` in a stack buffer ahead of `predict_at_floor_into` for `k_total <= 32` (and passes `x` directly when `!fit_intercept`), keeping `zbuf` unallocated (`-48 B` raw / `-64 B` jemalloc slab, `-1` alloc/group).
- **Measured Counting-Allocator Exact Live Heap (`ewridge(k=5, half_life=200)`, 1 target, 20 rows, settled):**

| Scope | Baseline (`dc3d8989d`) | After PLAN 665 (`rheon-core`) | Delta |
|---|---:|---:|---:|
| `size_of::<EwRidge>()` | `2,416 B` (`2,560 B` jemalloc) | `1,744 B` (`1,792 B` jemalloc) | **`-672 B` (`-27.8%`)** |
| Fresh `Box<EwRidge>` (unshared `new`) | `3,592.2 B` (`27` allocs) | `3,296.2 B` (`27` allocs) | `-296.0 B` (`-8.2%`) |
| Solve + settle delta (`Box<EwRidge>`) | `+2,472.7 B` (`+22` allocs) | `+176.2 B` (`+8` allocs) | **`-2,296.5 B` (`-92.9%`, `-14` allocs)** |
| Solved + settled `Box<EwRidge>` (unshared `new`) | `6,064.9 B` (`49` allocs) | `3,472.4 B` (`35` allocs) | **`-2,592.5 B` (`-42.7%`, `-14` allocs)** |
| Solved + settled `Box<EwRidge>` (`new_shared` `Arc`) | `6,064.9 B` (`49` allocs) | **`3,040.0 B` (`33` allocs)** | **`-3,024.9 B` (`-49.9%`, `-16` allocs)** |
| Full `Bank` (`10k` groups × 20 rows, live net) | `153.79 MiB` (`16,125.8 B/grp`, `91.51` allocs) | `129.07 MiB` (`13,533.8 B/grp`, `77.51` allocs) | **`-24.72 MiB` (`-2,592.0 B/grp`, `-14.0` allocs)** |

- **Measured Real RSS (`ewridge(k=5, half_life=200)`, 20 rows/group, 50k chunks, jemalloc on Linux x86-64, `taskset -c 0,1 nice -n 10`):**
  *(Baseline unsolved 2 rows/group at 10k groups: Bank `273.01 MiB`, CLI `187.10 MiB`, confirming solving alone previously added `+32.85 MiB` / `+38.03 MiB` per 10k groups before the settle/keep_factor fixes.)*

| Mode & Groups | Baseline Live `VmRSS` / Peak `MaxRSS` (wall) | Post-Change Live `VmRSS` / Peak `MaxRSS` (wall) | Delta |
|---|---|---|---|
| **Bank** `1,000` | `123.60 MiB` / `123.86 MiB` (`0.50 s`) | `119.78 MiB` / `120.23 MiB` (`0.82 s`) | `-3.82` / `-3.63 MiB` |
| **Bank** `10,000` | `305.86 MiB` / `306.17 MiB` (`0.91 s`) | `278.62 MiB` / `279.12 MiB` (`0.92 s`) | **`-27.24` / `-27.05 MiB`** |
| **Bank** `100,000` | `1,535.61 MiB` / `1,539.57 MiB` (`5.55 s`) | **`1,258.19 MiB` / `1,271.45 MiB`** (`5.25 s`) | **`-277.42 MiB` (`-18.1%`) / `-268.12 MiB` (`-17.4%`)** |
| **Bank** marginal `10k -> 100k` | `14,327.6 B/grp` live / `14,370.1 B/grp` peak | **`11,412.8 B/grp` live / `11,561.5 B/grp` peak** | **`-2,914.8 B/grp` live / `-2,808.6 B/grp` peak** |
| **CLI** `1,000` | `72.30 MiB` peak (`0.09 s`) | `69.09 MiB` peak (`0.08 s`) | `-3.21 MiB` |
| **CLI** `10,000` | `225.13 MiB` peak (`0.66 s`) | `196.23 MiB` peak (`0.61 s`) | **`-28.90 MiB`** |
| **CLI** `100,000` | `1,503.71 MiB` peak (`8.11 s`) | **`1,228.97 MiB` peak** (`6.50 s`) | **`-274.74 MiB` (`-18.3%`), `19.9%` faster** |
| **CLI** marginal `10k -> 100k` | `14,896.5 B/grp` peak | **`12,032.3 B/grp` peak** | **`-2,864.2 B/grp` peak** |

- **Measured Release 2-Layout x86-64 ABBA (`dc3d8989d` vs HEAD on `EwRidge`, `AMD EPYC 9B14`, `rustc 1.100.1`, `lto = "thin"`, `codegen-units = 1`, `taskset -c 0 nice -n 10`, 6 balanced interleaved rounds + identical-binary control):**
  - **Alignment (`nm` on `rheon_core::ewridge`):** default `base 96/125`, `head 104/135` misaligned; aligned-64 `base 0/125`, `head 0/135` misaligned.
  - **Host load (`uptime`):** default `2.76, 2.13, 2.33 -> 3.04, 2.30, 2.38`; aligned `3.04, 2.30, 2.38 -> 3.06, 2.40, 2.41`.
  - **Output & state parity:** `SAME_BITS` and `SAME_STATE` on all 5 cases (`1776 B`, `1779 B`, `6648 B`, `6657 B`, `1776 B`).

| Case | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) |
|---|---:|---|---:|---|
| `k5_solve` (`150k` rows, every row) | `1,679.12 -> 1,595.74` | **`0.9619x`** (`0.838–0.968`; ctl `0.9765x`) | `1,649.82 -> 1,665.04` | **`0.9974x`** (`0.725–1.176`; ctl `0.9793x`) |
| `k5_update` (`1.5M` rows, 1/1000 solve) | `261.96 -> 278.84` | `1.0885x` (`0.772–1.653`; ctl `1.0179x`, `0.747–1.555`) | `264.69 -> 275.83` | `1.0714x` (`0.861–1.167`; ctl `0.9900x`, `0.816–1.049`) |
| `k20_solve` (`40k` rows, every row) | `4,679.79 -> 4,719.99` | **`0.9997x`** (`0.927–1.035`; ctl `1.0096x`) | `5,077.27 -> 5,088.68` | **`1.0019x`** (`0.725–1.177`; ctl `0.9761x`) |
| `k20_update` (`400k` rows, 1/1000 solve) | `726.79 -> 716.54` | **`0.9948x`** (`0.879–1.016`; ctl `0.9987x`) | `490.21 -> 483.58` | **`0.9906x`** (`0.975–0.996`; ctl `0.9896x`) |
| `k5_10k_groups` (`10k × 20r`, settled) | `2,921.74 -> 2,477.17` | **`0.8370x`** (`0.362–0.874`; ctl `0.9807x`) | `2,883.13 -> 2,458.91` | **`0.8577x`** (`0.799–1.075`; ctl `0.9917x`) |

  - *Note on `k5_update`:* On an uncontended aligned-64 causal probe (`base = 127.91 ns/row`), moving `cfg` behind `Arc<EwRidgeCfg>` alone accounts for `+4.27 ns/row` (`1.0334x`, heap `zbuf`), and stack `z` adds `+0.92 ns/row` (`1.0405x` total) while improving `k20_update` from `1.0518x` (`zbuf`) to `1.0039x` (`0.9906x` in ABBA). Multi-group workloads (`k5_10k_groups` `-14%` to `-16%`, 100k-group CLI `-19.9%`) are substantially faster from lower cache pressure and 14 fewer heap allocations per group.
- **Concrete Proposal for `rheon-polars` `Stream`/`stream/` and `EwRidge::win` (for coordinator after PLAN 670 — NOT implemented here):**
  After today's `rheon-core` reduction (`11.4–12.0 KiB/grp` at `100k` groups), **`rheon-polars`'s `Stream` owns ~74% of remaining per-group RAM** (`~8.5 KiB/grp` vs `EwRidge`'s `~3.0–3.5 KiB/grp`). The following five surgical items preserve 100% bit-identical state wire encoding (`SCHEMA_VERSION = 73`, `rmp_serde::to_vec_named`):

| # | Target (`crates/...`) | Concrete Change | Exact Saved / Group | Projected Saved / `100k` Groups |
|---|---|---|---:|---:|
| 1 | `rheon-polars/src/stream.rs:1595` (`Persisted::resid_win`) | Keep `resid_win = Vec::new()` when `!spec.model.keeps_window_ring()` (or store `Vec<Option<Box<ResidWindow>>>` with `#[serde(skip_serializing_if = "Vec::is_empty")]` matching existing wire form); eliminates `cap = 4 × 496 B` heap waste on non-windowed specs | **`-1,984 B`** (`-1` alloc) | **`-189.2 MiB`** |
| 2 | `rheon-polars/src/stream.rs:1008` (`Stream::scratch`) | Move `Vec<Scratch>` (`688 B` inline + `~380 B` runtime vecs per group) out of per-group `Stream` into a worker/thread-local scratch pool borrowed during `run_chunk` | **`~-1,068 B`** (`~-10` allocs) | **`~-101.9 MiB`** |
| 3 | `rheon-polars/src/stream.rs` (`Persisted` & `score_pred`) | Box cold optional `Persisted` fields (`last_row: Option<Box<LastRow>>` + box/sparse-pack `LastRow`'s ~30 unused `Vec`s; `restart_fold: Option<Box<ClockState>>` `-248 B`; `label_learned: Option<Box<ClockState>>` `-248 B`; `pending: Option<Box<HeldRows>>` `-128 B`; bundle the 13 cold diagnostic/delay `Vec`s into `diags: Option<Box<PersistedDiags>>` `-304 B`; `label_newest: Option<Box<(Stamp, f64)>>` `-40 B`; `coef_cadence: Option<Box<CoefCadence>>` `-40 B`) and keep `score_pred = Vec::new()` when `!spec.holds_rows()` (`-64 B`). Shrinks `size_of::<Stream>()` `2,928 B -> ~520 B` (`-2,408 B` inline + `~-353 B/grp` `IndexMap` empty-bucket slack at `100k` groups) + `~-720 B` inside `LastRow` when `Some` | **`~-2,825 B`** (`~-3,545 B` w/ sparse `LastRow`) | **`~-269 MiB`** (`~-338 MiB` w/ sparse `LastRow`) |
| 4 | `rheon-polars/src/stream.rs` (`StreamShared` + `EwRidge::new_shared`) | Share spec-constant fields across all groups of a spec via one `Arc<StreamShared>`: `check_cfgs` (`304 B`), `decays` (`16 B`), `min_weight` (`8 B`), `embargo` (`48 B`), `exact_caps` (`32 B`), `counter` (`56 B`), plus pre-built `Arc<EwRidgeCfg>` per decay instance passed into `EwRidge::new_shared` (`-432 B` raw / `-512 B` jemalloc slab per group) | **`~-900 B`** (`~-6` allocs) | **`~-85.8 MiB`** |
| 5 | `rheon-core/src/ewridge.rs` + `ewridge/settle.rs` (`EwRidge::win`) | Box `win: Option<Box<Windowed>>` when coordinator edits `ewridge/settle.rs` for PLAN 670 (`848 B -> 8 B`, `-840 B` inline; drops `size_of::<EwRidge>()` `1,744 B -> ~904 B`, jemalloc slab `1,792 B -> 1,024 B`) | **`-768 B`** (slab) | **`-73.2 MiB`** |
| | **Combined projected steady-state RSS (`100k` groups, `k=5`)** | Baseline `1,504–1,536 MiB` (`14.3–14.9 KiB/grp`) -> today's landed `1,229–1,258 MiB` (`11.4–12.0 KiB/grp`, `-275 MiB`) -> with items 1–5 | **`~4.5–5.0 KiB/grp`** | **`~440–500 MiB` (`~-1.0 GiB`, `~3.1×` lower)** |

- **Verification:** `rheon-core` (`--include-ignored`, excl. pre-existing `vector_ar_window.rs` check): **`5,175` passed, `0` failed** (`4,545` unit incl. `2/2` new tests in `ewridge/footprint_tests.rs`, `1/1` `libm_audit`, `58/59` `state_fixtures`, `2/2` `state_repairs`, `2/2` `window_refusal`, `6/6` `window_weight`, `276/276` `model_contract`, `115/115` `golden`, `4/4` doc-tests); `rheon-polars` `state_fixtures` (`33/33`, incl. `the_committed_fixtures_are_what_this_build_writes`) + `state_portability` (`6/6`); full `scripts/quick.py --base 84dd77df6 --extended` Python plan (`182` files + all `120` oracle hash guards, zero new hash moves): `15,790` non-serial + `8` serial = **`15,798` passed, `0` failed** (`20` skipped, `18` xfailed); `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings` (`0` warnings), `.venv/bin/ruff format --check` (`593` files), `.venv/bin/ruff check`, `.venv/bin/mypy` (`68` files), `.venv/bin/python scripts/writing_checks.py check` (`the ratchet holds`), `.venv/bin/python scripts/doc_structure.py` (`286` files, `0` errors), and targeted hygiene/mutants/ewridge/oracle-ledger suite (`555` passed, `0` failed) all green. `docs/records/PLAN.md` untouched (`665` remains unticked).

### Section 3.6 — x86-64 Release ABBA Timing (PLAN 688, 606, 621)

- **Status:** `done` (measurements and record only — zero product code changes, zero temporary harnesses committed).
- **Host, toolchain & protocol:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores × 2 SMT threads, 15 GiB RAM, Linux KVM), `rustc 1.100.1 (20ddd0171 2026-11-25)` / `cargo 1.100.1`. All release binaries built serially (`CARGO_BUILD_JOBS=1`, `lto = "thin"`, `codegen-units = 1`, `CARGO_PROFILE_RELEASE_STRIP=none` for `nm` alignment verification; zero instruction change) in both default (`RUSTFLAGS=""`) and 64-byte-aligned (`RUSTFLAGS="-C llvm-args=-align-all-functions=6"`) layouts. Every ABBA run pinned to a single logical core (`taskset -c 0 nice -n 10`, `POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RHEON_MAX_THREADS=1`) with balanced interleaved rounds (`A, B, A'` on even rounds, `B, A', A` on odd rounds) and an identical-binary control (`A'/A`) on every case.

#### PLAN `688` (`fb0beef54` base vs `ce208b436` head, Appendix `perf688.rs`, `PERF_REPS=3`)

- **Alignment (`nm` on `rheon_polars::` / `rheon_core::` text symbols):** default `base 6,611/8,832`, `head 6,637/8,957` misaligned (`addr % 64 != 0`); aligned-64 `base 0/8,832`, `head 0/8,957` misaligned.
- **Host load (`uptime`):**
  - Primary 6-round sweep: default `2.17, 2.37, 2.03 -> 2.75, 2.53, 2.11` (`76.4 s`); aligned-64 `2.75, 2.53, 2.11 -> 3.29, 2.73, 2.21` (`72.0 s`).
  - Confirmation 10-round sweep (higher unrelated VM load on CPU 0): default `2.71, 2.63, 2.19 -> 4.25, 3.12, 2.42` (`132.2 s`); aligned-64 `4.25, 3.12, 2.42 -> 4.77, 3.79, 2.81` (`184.9 s`).

| Case (`perf688`) | Default `base -> head` (ns/row, 6r med) | Default `B/A` (range; ctl; 10r confirm) | Aligned-64 `base -> head` (ns/row, 6r med) | Aligned-64 `B/A` (range; ctl; 10r confirm) | arm64 ref / Limit | Verdict |
|---|---:|---|---:|---|---|---|
| `ew10` | `2,631.6 -> 2,925.7` | `1.0645x` (`0.903–1.243`; ctl `0.9682x`; 10r `1.0621x`) | `2,624.9 -> 2,681.8` | `1.0066x` (`0.994–1.057`; ctl `0.9769x`; 10r `1.0452x`, ctl `0.9929x`) | `1.04x` / `<= 1.10x` | **PASS** (within limit both layouts) |
| `ew100` | `33,117.8 -> 42,554.8` | `1.0561x` (`0.897–1.687`; ctl `1.0628x`; 10r `1.0943x`, ctl `1.1396x`) | `32,234.7 -> 32,487.9` | `1.0002x` (`0.845–1.089`; ctl `1.0454x`; 10r `1.0054x`, ctl `0.9836x`) | `1.02x` / `<= 1.10x` | **PASS** (aligned `1.00–1.01x`) |
| `masked` | `1,318.3 -> 2,106.5` | **`1.5883x`** (`1.491–1.745`; ctl `0.9948x`; 10r `1.5383x`) | `1,372.6 -> 2,245.2` | **`1.6013x`** (`1.512–2.225`; ctl `0.9958x`; 10r `1.5554x`, ctl `0.9989x`) | `1.47x` / `<= 2.0x` | **PASS** (`+8–13 pp` vs arm64, well under `2x`) |
| `predict` | `979.2 -> 1,177.4` | **`1.2032x`** (`1.139–1.359`; ctl `1.0052x`; 10r `1.1990x`) | `991.8 -> 1,131.4` | **`1.1416x`** (`0.397–1.187`; ctl `1.0057x`; min-basis `1.1925x`; 10r `1.1716x`, ctl `0.9893x`) | `1.17x` / `<= 2.0x` | **PASS** (matches arm64 `1.17x`) |
| `lasso` | `3,097.9 -> 3,277.6` | `1.0555x` (`1.020–1.105`; ctl `1.0046x`; 10r `1.0743x`) | `3,204.9 -> 3,453.0` | `1.0918x` (`1.011–1.145`; ctl `0.9849x`; 10r `1.0601x`, ctl `0.9739x`) | `1.09x` / `<= 1.10x` | **PASS** (`1.06–1.09x`, matches arm64) |
| `plain` | `920.4 -> 1,001.9` | `1.0975x` (`1.055–1.129`; ctl `1.0344x`; 10r `1.0618x`, ctl `0.9029x`) | `958.8 -> 969.4` | `1.0169x` (`0.935–1.036`; ctl `0.9957x`; 10r `1.0264x`, ctl `1.0086x`) | `~1.01x` / `<= 1.10x` | **PASS** (default `+6–10%` is layout shift; aligned `1.02–1.03x`) |

- **Verdict (PLAN `688`):** **All 6 cases pass coordinator limits on x86-64 in both layouts** (ordinary streams `<= 1.10x`, `masked` `1.54–1.60x <= 2.0x`, `predict` `1.14–1.20x <= 2.0x`). Under 64-byte function alignment every case closely tracks arm64 (`ew10` `1.01–1.05x` vs `1.04x`, `ew100` `1.00–1.01x` vs `1.02x`, `predict` `1.14–1.17x` vs `1.17x`, `lasso` `1.06–1.09x` vs `1.09x`, `plain` `1.02–1.03x` vs `~1.01x`), with only `masked` running slightly higher on x86-64 (`1.56–1.60x` vs `1.47x`).

#### PLAN `606` (`2bab3ed55` before 606 vs `aa4bab99a` 606 merged, Hoeffding trees)

- **Workload:** exact `crates/rheon-bench/src/lib.rs` `Lcg(7)` generator (`k = 8`, `grace_period = 200.0`, `Shape::Linear` for `hoeffding_tree_regressor`, `Shape::Labelled` / 3 classes for `hoeffding_tree_classifier`), stepping `OnlineModel::step_into` directly in `rheon-core` across: (a) the exact `rheon-bench` `2,000` warm + `1,000`-row measured block (`200` / `100` fresh replays of the post-warmup tree, timing only the `1,000`-row loop, matching CI Callgrind's `+5.5%` instruction count workload), and (b) `200,000`-row continuous streams after `2,000` warm rows with unit weights (`w = 1.0`) and varying weights (`w in [0.25, 4.0]`, matching the coordinator's M4 Pro `200k` runs).
- **Alignment (`nm`):** default `base 47/73` `hoeffding_tree_` (`74/109` `rheon_core`), `head 51/73` (`73/109`) misaligned; aligned-64 `base 0/73` (`0/109`), `head 0/73` (`0/109`) misaligned.
- **Host load (`uptime`, `10` balanced rounds × `5` reps):** default `1.10, 2.03, 2.54 -> 1.34, 1.92, 2.47` (`56.5 s`); aligned-64 `1.30, 1.81, 2.37 -> 1.45, 1.77, 2.32` (`56.1 s`; an earlier aligned pass under a brief load spike `1.34 -> 1.89` agreed within `1–2 pp` on all min-basis ratios).

| Case (`PLAN 606`, `k=8`, `grace_period=200`) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Output bits | CI / arm64 ref & Verdict |
|---|---:|---|---:|---|---|---|
| `reg_bench_1k` (exact `rheon-bench` `2k+1k`, `w=1`) | `206.75 -> 221.25` | **`1.0600x`** (`0.869–1.117`; ctl `0.9713x`; min `1.0603x`, ctl `0.9958x`) | `201.26 -> 215.88` | **`1.0723x`** (`0.996–1.170`; ctl `1.0013x`; min `1.0706x`, ctl `1.0024x`) | `SAME_BITS` | **SLOWER both** (`+6.0%` def / `+7.2%` aln, `+15 ns/row`; closely matches CI `+5.5%` instructions) |
| `clf_bench_1k` (exact `rheon-bench` `2k+1k`, `w=1`) | `619.92 -> 719.50` | **`1.1653x`** (`1.123–1.249`; ctl `0.9998x`; min `1.1561x`, ctl `1.0010x`) | `642.91 -> 723.25` | **`1.1209x`** (`0.757–1.242`; ctl `0.9954x`; min `1.1527x`, ctl `0.9982x`) | `SAME_BITS` | **SLOWER both** (`+12.1%–16.5%`, `+80–100 ns/row`; `~2.5×` arm64's `+5.6%`) |
| `reg_200k_unit` (`200k` rows, `w=1`, `256 KiB` cap) | `186.31 -> 189.43` | `1.0074x` (`0.939–1.086`; ctl `1.0009x`) | `186.51 -> 185.36` | `0.9954x` (`0.978–1.220`; ctl `0.9919x`) | `DIFF` (cap) | **Level** (arm64 `+2.5%`, `118 -> 121 ns`; `QoSlot` `40 -> 48 B` hits `256 KiB` cap earlier) |
| `reg_200k_weighted` (`200k` rows, `w in [0.25, 4]`) | `187.30 -> 176.69` | `0.9432x` (`0.925–0.965`; ctl `0.9977x`) | `187.15 -> 177.48` | `0.9497x` (`0.911–1.063`; ctl `1.0057x`) | `DIFF` (Kish) | **Faster** (`-5.0%` to `-5.7%`; Kish `W^2/W2 < W` yields fewer splits + earlier cap) |
| `clf_200k_unit` (`200k` rows, `w=1`) | `387.32 -> 450.40` | **`1.1633x`** (`1.092–1.191`; ctl `0.9983x`) | `387.83 -> 445.69` | **`1.1416x`** (`1.007–1.176`; ctl `1.0060x`) | `SAME_BITS` | **SLOWER both** (`+14.2%–16.3%`, `+58–63 ns/row`; arm64 `+5.6%`, `124 -> 131 ns`) |
| `clf_200k_weighted` (`200k` rows, `w in [0.25, 4]`) | `373.04 -> 478.60` | **`1.2760x`** (`0.856–1.546`; ctl `1.0018x`) | `373.14 -> 470.88` | **`1.2649x`** (`1.191–1.398`; ctl `1.0077x`) | `DIFF` (Kish) | **SLOWER both** (`+26.5%–27.6%`, `+98–106 ns/row`; Kish keeps more leaves active) |

- **Interpretation (PLAN `606`, reported only — no code changed):**
  - On `hoeffding_tree_regressor`, the exact `rheon-bench` block slows `+6.0%` default / `+7.2%` aligned-64 (`+15 ns/row`, bit-identical outputs), closely tracking CI's `+5.5%` instruction count (`QoSlot` grew `40 -> 48 B` and updates `slot.w2 += w * w` per feature per row); over `200k` rows at the default `256 KiB` cap, earlier leaf deactivation offsets this to level (`1.007x` / `0.995x`).
  - On `hoeffding_tree_classifier`, **x86-64 shows a genuine both-layout slowdown of `+14.2%–16.5%`** on unit-weight workloads (`clf_bench_1k` `+80–100 ns/row`, `clf_200k_unit` `+58–63 ns/row`, both `SAME_BITS`) — roughly `2.5×` larger than arm64 M4 Pro's `+5.6%` (`124 -> 131 ns/row`). Root cause: `GaussianObs::var_w2(w2)` (`crates/rheon-core/src/hoeffding_tree_classifier/observer.rs`) executes a second dependent `f64` division (`let d = self.n - w2 / self.n; let v = self.s / d`) on every `log_pdf_w2` call (`8 features × 3 classes = 24` observers per row under Naive Bayes Adaptive), where Zen 4's `divsd` latency (`~13–14` cycles) adds `~60–90 ns/row` that Apple M4 Pro's pipeline hides. (Since `w2` is shared across all `k` features of a class, `w2_c / n_c` or `var_w2`'s fast path is a clear future target if the coordinator wants to recover x86-64 classifier speed.)

#### PLAN `621` (`63c62d0d0` before 621 vs `51559cc99` 621 linear leaves, default `Mean` leaf)

- **Workload:** `hoeffding_tree_regressor` with default `RegLeafPrediction::Mean` leaf (`k = 8`, `grace_period = 200.0`, exact `rheon-bench` `Lcg(7)` `Shape::Linear` data, `w = 1.0`), timing `reg_bench_1k` (exact `2k+1k` block, `200` replays), `reg_200k_unit` (`200k` rows, default `256 KiB` cap), and `reg_200k_uncapped` (`200k` rows, `64 MiB` cap). All 3 cases produce `SAME_BITS`.
- **Alignment (`nm`):** default `base 25/31` `hoeffding_tree_regressor` (`36/44` `rheon_core`), `head 26/31` (`54/68`) misaligned; aligned-64 `base 0/31` (`0/44`), `head 0/31` (`0/68`) misaligned.
- **Host load (`uptime`):**
  - Main `10×5` sweep: default `1.18, 1.40, 1.85 -> 1.25, 1.40, 1.84` (`22.3 s`); aligned-64 `1.25, 1.40, 1.84 -> 1.40, 1.43, 1.84` (`22.8 s`).
  - Tie-breaker `12×7` sweep (`reg_bench_1k`, `reg_200k_unit`): default `1.12, 1.35, 1.80 -> 1.22, 1.36, 1.79` (`21.2 s`); aligned-64 `1.22, 1.36, 1.79 -> 1.16, 1.34, 1.77` (`20.7 s`).

| Case (`PLAN 621`, default `Mean` leaf) | Default `base -> head` (ns/row) | Default `B/A` (range; ctl) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (range; ctl) | Output bits | CI ref & Verdict |
|---|---:|---|---:|---|---|---|
| `reg_bench_1k` (`10×5` main) | `195.78 -> 201.57` | `1.0255x` (`0.944–1.095`; ctl `0.9958x`; min `1.0243x`) | `196.53 -> 207.98` | `1.0608x` (`0.956–1.159`; ctl `1.0133x`; min `1.0335x`) | `SAME_BITS` | **SLOWER both (small)** |
| `reg_bench_1k` (`12×7` tie-breaker) | `196.37 -> 209.62` | **`1.0469x`** (`0.843–1.183`; ctl `1.0280x`; min `1.0306x`, ctl `1.0021x`) | `195.36 -> 202.12` | **`1.0412x`** (`1.017–1.284`; ctl `0.9999x`; min `1.0332x`, ctl `1.0044x`) | `SAME_BITS` | **SLOWER both (small)** (`+2.6%–4.1%`, min-basis `+3.1%–3.3%`, `+5–7 ns/row`; CI `+1.47%`) |
| `reg_200k_unit` (`10×5` main) | `179.34 -> 184.80` | **`1.0275x`** (`0.981–1.054`; ctl `0.9911x`; min `1.0355x`) | `180.53 -> 186.84` | **`1.0293x`** (`0.919–1.100`; ctl `1.0012x`; min `1.0316x`) | `SAME_BITS` | **SLOWER both (small)** (`+2.8%–2.9%`, `+5.5–6.3 ns/row`) |
| `reg_200k_unit` (`12×7` tie-breaker) | `178.60 -> 184.30` | **`1.0363x`** (`0.957–1.072`; ctl `1.0042x`; min `1.0322x`) | `181.30 -> 185.84` | **`1.0193x`** (`0.905–1.118`; ctl `0.9991x`; min `1.0270x`) | `SAME_BITS` | **SLOWER both (small)** (`+1.9%–3.6%`, `+4.5–5.7 ns/row`) |
| `reg_200k_uncapped` (`10×5`, `64 MiB` cap) | `301.30 -> 320.16` | `1.0550x` (`1.011–1.198`; ctl `1.0213x`; min `1.0294x`) | `302.86 -> 310.56` | **`1.0199x`** (`0.904–1.147`; ctl `1.0119x`; min `1.0200x`) | `SAME_BITS` | **SLOWER both (small)** (`+2.0%–2.9%` min-basis, `+6–8 ns/row`) |

- **Verdict (PLAN `621`):** **Small real both-layout slowdown of `+2.0%–3.6%` (`+5–7 ns/row`, min-basis `+2.0%–3.5%`, bit-identical outputs)** on the default `Mean` leaf across both the exact `rheon-bench` `2k+1k` block and `200k`-row streams — consistent with CI's `+1.47%` instruction count from `RegTree`'s new `leaf_models`/`leaf_quantiles` `Vec` headers (`+48 B`) and per-row empty-vector guards in `predict_leaf` and `learn`.

## Appendix: the 688 timing harness (`perf688.rs`)

```rust
//! PLAN 688 cost: per-row time of the cases the brief names. Not committed.
use polars::prelude::*;
use rheon_polars::{Bank, Spec};
use std::time::Instant;

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn frame(n: usize, k: usize, t0: f64, masked: bool) -> DataFrame {
    frame_by(n, k, t0, 1.0, masked)
}

fn frame_by(n: usize, k: usize, t0: f64, step: f64, masked: bool) -> DataFrame {
    let mut r = lcg(7 + k as u64);
    let mut cols: Vec<Column> = Vec::new();
    cols.push(Column::new("t".into(), (0..n).map(|i| t0 + step * i as f64).collect::<Vec<f64>>()));
    let mut y = vec![0.0; n];
    for j in 0..k {
        let x: Vec<f64> = (0..n).map(|_| r()).collect();
        for i in 0..n {
            y[i] += x[i] * (j as f64 + 1.0) / k as f64;
        }
        cols.push(Column::new(format!("x{j}").into(), x));
    }
    for v in y.iter_mut() {
        *v += 0.3 * r();
    }
    cols.push(Column::new("y".into(), y));
    let w: Vec<f64> = (0..n)
        .map(|i| if masked && i % 10 != 0 { 0.0 } else { 1.0 })
        .collect();
    cols.push(Column::new("w".into(), w));
    DataFrame::new(n, cols).unwrap()
}

fn spec(model: &str, k: usize, extra: &str) -> Spec {
    let feats: Vec<String> = (0..k).map(|j| format!("\"x{j}\"")).collect();
    let text = format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": [{}], "clock": "t",
            "half_life": 2000.0, "gap_cap": 1e9, "weight": "w"{extra}}}"#,
        feats.join(", ")
    );
    serde_json::from_str(&text).unwrap()
}

fn time_fit(s: &Spec, df: &DataFrame) -> f64 {
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    let t = Instant::now();
    let chunk = 10_000;
    let mut start = 0;
    while start < df.height() {
        std::hint::black_box(bank.fit_predict(&df.slice(start as i64, chunk)).unwrap());
        start += chunk;
    }
    t.elapsed().as_secs_f64() * 1e9 / df.height() as f64
}

fn time_predict(s: &Spec, fit: &DataFrame, q: &DataFrame) -> f64 {
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(fit).unwrap();
    let t = Instant::now();
    std::hint::black_box(bank.predict(q).unwrap());
    t.elapsed().as_secs_f64() * 1e9 / q.height() as f64
}

#[test]
#[ignore]
fn perf688() {
    let which = std::env::var("PERF_CASE").unwrap_or_default();
    let reps: usize = std::env::var("PERF_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let ew = r#"{"type": "ewridge", "window_size": 500.0}"#;
    let lasso = r#"{"type": "lasso", "penalties": [0.1, 0.01], "window_size": 500.0}"#;
    let mut out = Vec::new();
    for _ in 0..reps {
        let ns = match which.as_str() {
            "ew10" => time_fit(&spec(ew, 10, ""), &frame(100_000, 10, 0.0, false)),
            "ew100" => time_fit(&spec(ew, 100, ""), &frame(10_000, 100, 0.0, false)),
            "masked" => time_fit(&spec(ew, 10, ""), &frame(100_000, 10, 0.0, true)),
            "predict" => {
                let s = spec(
                    r#"{"type": "ewridge", "window_size": 500.0, "max_rows_between_solves": 1}"#,
                    10,
                    "",
                );
                time_predict(&s, &frame(5_000, 10, 0.0, false), &frame_by(100_000, 10, 4_999.5, 1e-3, false))
            }
            "lasso" => time_fit(&spec(lasso, 10, ""), &frame(50_000, 10, 0.0, false)),
            "plain" => time_fit(&spec(r#"{"type": "ewridge"}"#, 10, ""), &frame(100_000, 10, 0.0, false)),
            c => panic!("case {c}"),
        };
        out.push(ns);
    }
    out.sort_by(f64::total_cmp);
    println!("PERF {which} min {:.1} med {:.1} ns/row", out[0], out[out.len() / 2]);
}
```
