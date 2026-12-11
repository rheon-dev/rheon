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
