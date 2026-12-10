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
