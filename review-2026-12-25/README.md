<!-- kind: record -->
# Review of 2026-12-25: two-pass Carbon High -> Neon Extra-High audit of `main` at `0ab74ae5b` and recent branches

*Scope:* `origin/main` at `0ab74ae5b` (2026-12-23; 471 commits after `v2.2.0` `aa9b13d45` [annotated tag `e4c449e5c`], 30 commits after the `review-2026-12-23` baseline `bf979427b`, 5,897 commits total), audited whole across all Rust crates (`rheon-core`, `rheon-polars`, `rheon-bank`, `rheon-py`, `rheon-codec`, `rheon-load`, `rheon-cli`), `python/rheon`, `docs/records/PLAN.md`, and every recent pushed remote branch (`origin/mutants-sweep` `7523fac20`, `origin/docs/review-2026-12-23` `0a8c82fa3`, `origin/handoff-2026-12-22` `2e1497f99`, `origin/docs/review-2026-12-11` `96b680457`, `origin/delegate/2026-12-11` `6386673f6`, `origin/handoff/notes-2026-12-13` `57babd1f8`, `origin/handoff/workflow-slot-reuse` `6cc19c484`, `origin/handoff/fix-main-1213` `586f4c7c2`, `origin/hgilde-patch-1` `790aaa2c5`).

*Status:* As verified on 2026-12-25/26. No source code is changed on this branch. State schema stands at `SCHEMA_VERSION = 76` (`RELEASED_SCHEMA_VERSIONS = &[61, 62, 63, 64, 67, 72, 75]`), with `100` recorded Rule 5 exceptions (`#98`–`#100` added after `bf979427b`) and `501` recorded equivalent mutants.

*Where this sits:* Reviews stay out of `docs/records/` (enforced by `tests/test_plan_references.py`). This record lives in `review-2026-12-25/` on branch `docs/review-2026-12-25`, cut from `origin/main` (`0ab74ae5b`) and not meant for merging.

---

## Methodology & Two-Pass Value Summary

To separate real production defects from static misreadings, upstream-guarded edge paths, and stale claims, this audit ran a strict **two-pass, three-stage adversarial pipeline** with explicit ground-truth precedence:

> **Stage 2B Live Execution on `0ab74ae5b`** > **Stage 2A Neon Extra-High Adversarial AST & Math Audit** > **Stage 1 Carbon High Broad Discovery**.

1. **Pass 1 — Gemini Carbon (High) Broad Discovery (4 parallel domain shards):** Audited 100% of the workspace, the 30-commit delta `bf97942..0ab74ae5b`, the 123 standing `2026-12-23` findings, `origin/mutants-sweep` (`7523fac20`), and all recent pushed branches, filing **73 raw findings** (`C1-01`..`C1-15`, `C2-01`..`C2-30`, `C3-01`..`C3-18`, `C4-01`..`C4-10`).
2. **Pass 2A — Gemini Neon (Extra High) Adversarial Source & Math Audit (2 independent shards: N1 Models, N2 Cross-Cutting):** Line-by-line re-verification of all 73 Pass 1 findings (9 cross-boundary IDs dual-audited by both shards) plus deep adversarial hunting for bugs Pass 1 missed. Stage 2A **falsified 7 Pass 1 primary claims** (`C1-08`, `C1-02` load-crash, `C1-15`, `C2-16`, `C2-19`, `C2-26`, `C3-18`), refined/resized 20 verdicts, explicitly cleared 7 high-complexity non-bugs, and discovered **22 new defect candidates** (`N1-01`..`N1-12`, `N2-01`..`N2-10`).
3. **Pass 2B — Gemini Neon (Extra High) Independent Live Empirical Execution (Shard N3):** Built a clean offline `dev-wheel` of `rheon` at `0ab74ae5b` (release numerics, isolated scratch venv with `polars==2.1.0`, `numpy==2.5.2`, `scipy==1.18.1`, `scikit-learn==1.9.1`) and ran **51 deterministic live checks across 58 named finding IDs** via three standalone scripts (all `EXIT=0`, verbatim stdout in [VERIFICATION.md](VERIFICATION.md)).

### Quantified value of the two-pass adversarial pipeline

| Pipeline Outcome | Count | Exact IDs & Impact |
|---|---:|---|
| **Canonical deduplicated findings** | **85** | **64 from Pass 1 Carbon-High** (`40` [MODELS.md](MODELS.md) + `24` [CROSS-CUTTING.md](CROSS-CUTTING.md)) + **21 newly discovered by Pass 2 Neon-XHigh** (`11` [MODELS.md](MODELS.md) + `10` [CROSS-CUTTING.md](CROSS-CUTTING.md)) = **33 High, 36 Medium, 16 Low** (`49` live-`run`, including **`30 / 33` Highs**; `36` `read`). |
| **Primary claims falsified** (AST + live) | **8** | Stage 2A falsified 7 Pass 1 claims (`C1-08` `held_median` fast path, `C1-02` `ModelBank.load()` crash, `C1-15` spec defaults, `C2-16` misattributed `PLAN 904`/`910`, `C2-19` `hawkes` clamp, `C2-26` `spectral`, `C3-18` non-existent `SendPtr`); Stage 2B live-falsified Pass 2's own `N1-02` (`vector_ar` `NaN` gate bypass) and live-confirmed `C1-02` crash and `C3-10` `calendar_fourier` falsifications. |
| **Live-resized claims** (Stage 2B) | **8** | Exposed the upstream `WEIGHT_FLOOR = 1e-100` / `INPUT_BOUND = 1e100` guard (`model.rs:894`) missed by both static passes (`N1-04` [MOD-30](MODELS.md#mod-30), `C1-05` [MOD-09](MODELS.md#mod-09)), plus exact public-API thresholds and mechanisms for `C1-01` ([MOD-01](MODELS.md#mod-01)), `C2-07` ([MOD-40](MODELS.md#mod-40)), `C3-01` ([CC-12](CROSS-CUTTING.md#cc-12)), `C3-08` ([CC-27](CROSS-CUTTING.md#cc-27)), `N2-02` ([CC-11](CROSS-CUTTING.md#cc-11)), and `N2-05` ([CC-06](CROSS-CUTTING.md#cc-06)). |
| **Internal Rust defects blocked at public Python API** | **3** | Downgraded to Low defense-in-depth after live testing proved upstream guards or unexposed modules block public triggers: `N1-06` ([MOD-17](MODELS.md#mod-17) `Bandit`), `N1-10` ([MOD-04](MODELS.md#mod-04) `qp::solve_qp`), `N2-07` ([CC-22](CROSS-CUTTING.md#cc-22) `gbdt/lgb.rs`). |
| **Live settlement of Pass 1 vs Pass 2 disagreement** | **1** | Live execution settled `C4-03` ([MOD-22](MODELS.md#mod-22)) in favor of Pass 1 Shard 4: pure unit-weight constant `y === 0.3, w === 1.0` splits `HoeffdingTreeRegressor` (`splits_in_tree = 1`). |

---

## How to read this record

- **[README.md](README.md)** (this file): Methodology, summary tables, highest-impact defects, architectural root causes, and the complete 85-finding master index.
- **[MODELS.md](MODELS.md)**: 51 deduplicated model-family findings (`MOD-01`–`MOD-51`) across all 14 families, standing status of the 92 `2026-12-23` model findings, and falsified model claims.
- **[CROSS-CUTTING.md](CROSS-CUTTING.md)**: 34 deduplicated cross-cutting findings (`CC-01`–`CC-34`) across bank lifecycle, windows/clock, Polars/memory, statistical evaluation/toolkits, and CI/branches, plus the 30-commit `bf97942..0ab74ae5b` ledger, 123-finding `2026-12-23` reconciliation matrix, remote branch audit, and quantitative `origin/mutants-sweep` breakdown.
- **[VERIFICATION.md](VERIFICATION.md)**: Two-stage adjudication summary, complete 51-check live empirical ledger mapped to canonical `MOD-*`/`CC-*` IDs, and all three verification scripts with exact verbatim `0ab74ae5b` stdout.

---

## Summary Tables

Every cell below sums [MODELS.md](MODELS.md) (`MOD-01`–`MOD-51`) and [CROSS-CUTTING.md](CROSS-CUTTING.md) (`CC-01`–`CC-34`) identically with zero double-counting.

### Severity × Release Provenance (`Since`)

| Severity | `In 2.2.0` | `After 2.2.0` | `Design on main (bf97942..0ab74ae5b)` | Total | `MODELS.md` | `CROSS-CUTTING.md` |
|---|---:|---:|---:|---:|---:|---:|
| **High** | 22 | 10 | 1 | **33** | 23 | 10 |
| **Medium** | 30 | 4 | 2 | **36** | 19 | 17 |
| **Low** | 14 | 2 | 0 | **16** | 9 | 7 |
| **Total** | **66** | **16** | **3** | **85** | **51** | **34** |

### Severity × Origin Pass × Verification Mode

| Severity | Pass 1 Carbon-High (adjudicated) | Pass 2 Neon-XHigh (new) | Checked: `run (0ab74ae5b)` | Checked: `read (0ab74ae5b)` | Total |
|---|---:|---:|---:|---:|---:|
| **High** | 24 | 9 | 30 | 3 | **33** |
| **Medium** | 29 | 7 | 15 | 21 | **36** |
| **Low** | 11 | 5 | 4 | 12 | **16** |
| **Total** | **64** | **21** | **49** | **36** | **85** |

---

## What most affects whether outputs are right

### (a) Live bugs on `0ab74ae5b` that crash `ModelBank.load()` / `LazyFrame`, break Hard Rule 3, leak `refit_budget`, or serve silently wrong/locked predictions

**State persistence (`save_bytes -> load_bytes`) crashes on valid streams:**
- **`Kalman` discount smoother crashes `ModelBank.load_bytes()` on any smoother cut** ([MOD-07](MODELS.md#mod-07); Pass 2 `run`, `In 2.2.0`). Under default `q=None, smooth_se=False`, `Smoother::link`'s `None` arm moves non-empty `pend.p` into `Slot.kk`, failing `Smoother::is_valid` on reload (`ValueError: kalman: its saved smoother has the wrong shape` after a `1e20` feature-scale jump).
- **Windowed `lasso` under `label_clock` writes `inf/inf = NaN` and crashes `load_bytes()`** ([CC-11](CROSS-CUTTING.md#cc-11); Pass 2 `run`, `In 2.2.0`). `Snapshots::absorb_late` divides `half_life`-aged weight by `select_half_life`-aged `f[1]`, overflowing to `inf/inf = NaN` (`ValueError: lasso: it is damaged`); six sibling consumers silently drop finite late rows when `window_size > 1075 * half_life`.
- **`ewm_moments` under `label_clock` + clock `window_size` rejects its own saved states** ([CC-13](CROSS-CUTTING.md#cc-13); Pass 1 `run`, `In 2.2.0`, `STA-02`). Out-of-order ring rebuilds set unaligned `r.flip = r.first`, failing `has_shape` (`r.flip % block_rows() == 0`) on **`9 / 65`** valid snapshots.

**Hard Rule 3 chunk-invariance, budget-leak, and Polars query crashes:**
- **`max_total_bytes` breaks Hard Rule 3 chunk invariance under `group_close`** ([CC-02](CROSS-CUTTING.md#cc-02); Pass 2 `run`, `In 2.2.0`). `Bank::fit_predict_on_pool` and `WindowsRun::feed` pre-admit every distinct group key in a chunk before in-chunk closes run: 100 sequential single-row flagged groups (`peak live = 1`, `cap = 50,000 B`) **succeed at `chunk_size = 1`** and **crash at `chunk_size = 100`** (`63,800 B > max_total_bytes`).
- **`closes::admit` leaks `refit_budget` on every 1-row flagged span and leaves phantom zero-weight groups** ([CC-01](CROSS-CUTTING.md#cc-01); Pass 2 `run`, `In 2.2.0`). Flag closes sort at phase `0` before span opens (`1`) while fresh streams initialize `admitted = true`: after 6 single-row spans (`0` live groups), `refit_reserved` stays permanently leaked at **`448 KiB`**, forcing a subsequent live group into `refit_given_up = 1` (**`max|d_pred| = 0.4994`**), while a post-close `w = 0.0` row leaves a permanent phantom group holding `224 KiB`.
- **`LazyFrame.rheon` projection pushdown crashes `multinomial(offset=[...])` and `tobit(left_column, right_column)`** ([CC-18](CROSS-CUTTING.md#cc-18); Pass 1 `run`, `After 2.2.0`). Python `_spec_columns` omits list offsets and Tobit bound columns, passing build-time checks and crashing at `.collect()` with `ColumnNotFoundError`.

**Silently wrong, locked, or corrupted forecasts and inference:**
- **Nonlinear `Kalman` EKF/IEKF freezes permanently past `|eta| > 30`** ([MOD-08](MODELS.md#mod-08); Pass 2 `run`, `In 2.2.0`). Line search evaluates clamped flat deviance while gradients use unclamped derivatives, rejecting every step (`delta = 0.0`) and then applying boundary Fisher information `e^30` unconditionally: one contradicting `(x=16, y=0)` row collapses `P` by **`1.53e13x`** (`se: 0.0747 -> 1.91e-8`), freezing `pred = 1.0686e+13` (`9.085e-11` total slope movement across 20 consecutive `y = 0` rows).
- **`SignedEwQuantile` / `huber(huber_scale="mad")` collapses MAD scale by `2,977x`** ([MOD-05](MODELS.md#mod-05); Pass 1 `run`, `In 2.2.0`). Each sign half folds its $\pm 6$-octave window around its own median rather than the global median, folding minority-sign tails to `-6.4e-4`: live `huber_scale_y = 1.4941` (reversed `17.33`) against exact `4,447.81`.
- **`ewridge` dynamic-prior gate and `prior_from` handover serve `7.96x–20.18x` noise inflation** ([MOD-01](MODELS.md#mod-01), [CC-03](CROSS-CUTTING.md#cc-03); Pass 1 `run`, `In 2.2.0`). `ewridge` switches to the in-sample gate on static `prior_weight.is_some()` even when an unready parent sends `NaN` (`k=24` child serves `10/35` un-priored fits at `7.96x–20.18x` inflation vs `0/35` solo), while `write_ready_coefs` ignores parent `max_error_inflation` (handing unready noise to children, `14/35` vs `0/35` solo).
- **`Rls::gate_count` breaks feature-scale equivariance; `Lasso` cold-starts at lightest penalty with an in-sample gate** ([MOD-02](MODELS.md#mod-02), [MOD-03](MODELS.md#mod-03); Pass 1 `run`). Rescaling 50 `rls` features to `0.01` drops `gate_count -> 0.01`, serving 50-parameter fits from **`n = 2`** (`infl = 1.0024`, `8/10` served vs `0/10` at unit scale); `lasso` (`k = 20`) opens at `n = p + 1 = 21` with **`first5_RMSE = 3.92 SE`** (`max|pred| = 6.99`).
- **Trees, forests, and ensembles break weight invariance, invert overflowed variance, and split constants** ([MOD-18](MODELS.md#mod-18)–[MOD-23](MODELS.md#mod-23); all 6 `run`). `leaf_linear` (`HoeffdingTreeRegressor`/`AmRules`) degrades MAE by **`181.7x`** at `w = 1e-3` ([MOD-19](MODELS.md#mod-19)); `amf` degrades **`59.9x`** at `w = 1e-4` ([MOD-20](MODELS.md#mod-20)); `Sgt` inverts overflowed variance on `1e90` noise into `p_val = 0.0` and shifts unique predictions from `1` to `399` across weights ([MOD-23](MODELS.md#mod-23)); `HoeffdingTreeRegressor` splits constant unit-weight `y === 0.3` ([MOD-22](MODELS.md#mod-22)); `HalfSpaceTrees` drops 10-seed ROC-AUC from **`0.9897` to `0.8187`** (min `0.5183`) at default `262 KiB` ([MOD-18](MODELS.md#mod-18)); `ensemble`/`PoolCalibrator`/`breaks` drop `hold_row_age` under `label_clock` ([MOD-21](MODELS.md#mod-21)).
- **Time-series & state-space uncentered cancellation and ignored weights** ([MOD-34](MODELS.md#mod-34)–[MOD-37](MODELS.md#mod-37), [MOD-39](MODELS.md#mod-39); 4 of 5 `run`). `dynamic_factor` `Stats::mstep` centered/uncentered mismatch causes **`3.44x`** worse MSE than lag-1 ([MOD-34](MODELS.md#mod-34)), raw `E[Y^2] - E[Y]^2` locks out **`0/500`** at `+1e8` offset ([MOD-35](MODELS.md#mod-35)), and its Kalman step ignores row weights (`w = 1e-50` identical to `1.0`, [MOD-36](MODELS.md#mod-36)); `Sarima` estimated-mode regressor variance locks out **`0/300`** at `+1e9` offset ([MOD-37](MODELS.md#mod-37)); `hmm` switching regression (`PLAN 806`) carries unshifted AR/`RSS` cancellation and intercept ridge ([MOD-39](MODELS.md#mod-39)).
- **Out-of-order `label_clock` inference corruption, frozen `Isotonic` decay, flipped `breaks` CUSUM, `Knn` RBF `NaN`, `deco` jump, and `giacomini_white` 0% power:** `ClockHac` stamps settlement/trigger time instead of forecast origin, inflating Wald by **`1.580x`** (HAC SE `0.795x`, [MOD-46](MODELS.md#mod-46), [CC-14](CROSS-CUTTING.md#cc-14)); late stragglers trigger false `adwin`/`kswin`/`ddm` flags, flip `EwAutoCorr` **`-1 -> +1`**, and inflate `selection::fold` `R` by **`2.86x`** ([CC-12](CROSS-CUTTING.md#cc-12)); `Isotonic` clock-sum absorption freezes PAVA decay past `t = 1e17` (**`4.95` vs `10.00`**, [MOD-47](MODELS.md#mod-47)); `breaks/factor.rs` permanent `w_ref` latch flips `cusum` sign (**`-0.138 -> +0.182`**, [MOD-40](MODELS.md#mod-40)); `Knn(aggregation="rbf")` emits `0/0 = NaN` on legal decayed weights ([MOD-13](MODELS.md#mod-13)); `deco(level="bounded")` jumps `rho` `0.500 -> 0.295` on active-dimension changes ([MOD-27](MODELS.md#mod-27)); `giacomini_white` uncentered $\Omega$ caps summary Wald at $n/(L+1)$ (`p = 0.0507` on a `1000-sigma` gap) and gives **0% EW power** at $\alpha = 0.01/0.001$ forever ([CC-25](CROSS-CUTTING.md#cc-25)).

### (b) Flaws in newly committed `bf97942..0ab74ae5b` code & designs (`PLAN 885–910`) and omitted `2.3.0` blockers

- **Omitted release blockers `ROB-01` & `ROB-02` ([CC-31](CROSS-CUTTING.md#cc-31); High, `run`):** `PLAN 900–909` (`594cfd717`) scheduled 27 of `2026-12-23`'s 29 Highs and completely omitted post-`v2.2.0` regression **`ROB-01`** (live **`+16.3 SE`** at `hl=50`, **`+8.0 SE`** at `hl=100`) and released High **`ROB-02`** (live **`+27.5 SE`** on rows `80–159`).
- **Flawed committed `PLAN 904` design ([MOD-11](MODELS.md#mod-11); High, `run`):** `d151dff3b`'s quadratic KL Taylor gate `tr(V(diag p - pp')) / 2 <= max_se^2 / 8` understates true `E[KL]` by **`712x`** on noisy logits (`0.00145` vs `1.034`), applies the wrong softmax Fisher matrix to `ordinal` (`0.2133` vs exact probit `0.8035`), and contradicts `PLAN.md §11a`.
- **Flawed committed `PLAN 901` design ([MOD-02](MODELS.md#mod-02); High, `run`):** Replacing decayed Kish with an unaged permanent `n0 > 2e + 1` latch leaves fast-decay underdetermined `rls`, post-gap amnesia (`20` half-lives), mid-stream weight spikes, and late-activating sparse features permanently unguarded.
- **Flawed committed `PLAN 888`, `889`, and `907` designs ([MOD-01](MODELS.md#mod-01), [CC-03](CROSS-CUTTING.md#cc-03), [MOD-06](MODELS.md#mod-06), [MOD-29](MODELS.md#mod-29)):** `PLAN 888` (`1cb6792a4`) lacks state-only gating for off-row `bank/drain.rs:166`, leaves a `prior_weight -> 0+` cliff, and collides with `PLAN 894`; `PLAN 889` (`quantile` LS + marginal shift) introduces $O(1)$ heteroskedastic slope bias without fixing `ROB-01`/`ROB-02`; `PLAN 907`'s Gaussian QML kurtosis censors crash/heavy-tail regimes while its interleaved even/odd `gmm` split leaks AR(1) serial correlation.
- **Bugs in landed `PLAN 886` & incomplete `PLAN 885` ([CC-04](CROSS-CUTTING.md#cc-04), [MOD-10](MODELS.md#mod-10), [CC-34](CROSS-CUTTING.md#cc-34)):** `PLAN 886` (`850233cd5`/`b9131d127`) breaks multi-`half_life` `Stream::inflation_unjudged` (`!unjudged.is_empty()` inside `.all(...)`), disagrees with `groups(at=)` on cold-start `prior_from`, and treats all-`NaN` `pre_row` as `Some` (serving bounded un-priored noise at row 25); `PLAN 885` (`f3fbf1013`/`729bf4e21`) leaves `PLAN 895` `Glm` `se_eta` over-read, settlement-time `beta` scoring, `Conformal::cover` aged coverage bias, and 7 models' warm-up sums open.
- **Vindicated `PLAN 910` & inert `2202b42bd`:** `PLAN 910` (`de7a0fc90`, `held_median.rs` `MAD == 0` fallback) is verified exact (Pass 1 `C1-08` falsified). `2202b42bd` added `#[cfg(test)]` `MAD_REBUILDS` instrumentation with zero release impact while leaving `SignedEwQuantile`'s `2,977x` folding bug ([MOD-05](MODELS.md#mod-05)) unfixed.

### (c) Key insights from `origin/mutants-sweep` (`7523fac20`) & unmerged recent branches

- **Mutants ledger led directly to a live High bug ([MOD-22](MODELS.md#mod-22)):** Auditing the 71 untested `hoeffding_tree_regressor.rs::kish_t2` mutants in `sweep/never3.txt` uncovered the live unit-weight constant-target (`y === 0.3`) split bug (`splits_in_tree = 1`).
- **99.67% `rheon-polars` / 100% Python mutation blind spot & `Rls::merge_info` 1,440-mutant starvation ([CC-32](CROSS-CUTTING.md#cc-32)):** `sweep/run.py:34` tests only `rheon-core` (and CI adds only `span.rs`, `0.33%` of `rheon-polars`), leaving `159,954` lines of `rheon-polars` and `100%` of `rheon-bank`, `rheon-py`, `rheon-codec`, `rheon-cli`, and `python/rheon` at **0% mutation coverage**. Inside `rheon-core`, `Rls::merge_info`'s 6-tuple (`rls.rs:828:9`) generates **`1,440` stubs on one line** (`18.9%` of all `7,610` `never3.txt` mutants), saturating `mutants_ledger.py select --most 1440` while all 1,440 survive `rheon-core` unit tests; `second2.txt` also holds `3,613` Pass-1 unit-test survivors across older core modules.
- **Actionable findings from unmerged branches ([CC-17](CROSS-CUTTING.md#cc-17), [CC-33](CROSS-CUTTING.md#cc-33), [CROSS-CUTTING.md §7](CROSS-CUTTING.md#branches-audit)):** `origin/handoff-2026-12-22` (`2e1497f99`) surfaced the untracked `Bars::finish(limit)` `GroupKey`-order clock violation (live-reproduced: `A@105` emitted before `B@100`) and near-260 KB source caps (`lasso.rs` `259,716 B`, `cases/mod.rs` `259,108 B`); `origin/delegate/2026-12-11` (`6386673f6`) holds unrecorded x86-64 ABBA regressions (`holt` `+13%..+18%`, `gmm(tied)` `+17%`); `origin/handoff/fix-main-1213` (`586f4c7c2`) strands a valid `tests/test_isotonic.py` ULP fix beside Linux-breaking macOS `zz_htr_count.rs` (cherry-pick only `test_isotonic.py`). `origin/hgilde-patch-1` (`790aaa2c5`) is already merged (`401b10bd3`), `origin/handoff/workflow-slot-reuse` (`6cc19c484`, `PLAN 743`) is landed, and local `/home/hgilde/rheon` carries zero newer unpushed code.

### (d) Standing `2026-12-23` defects at `0ab74ae5b` (`0 / 123` fixed in runtime code)

Between `bf979427b` and `0ab74ae5b`, **`0 / 123`** findings from `origin/docs/review-2026-12-23` (`29` High, `63` Medium, `31` Low) were closed in runtime code (`43` explicitly named in `PLAN 900–909`, `78` generic `909` only, `2` High omitted). All 6 headline standing High defects re-executed in Stage 2B Script 3 reproduce at full SE magnitude (full 123-row matrix in [CROSS-CUTTING.md §6.3](CROSS-CUTTING.md#commit-delta-ledger); model table in [MODELS.md#standing-2026-12-23](MODELS.md#standing-2026-12-23)):

| Standing `2026-12-23` ID | `Since` | `PLAN` Status @ `0ab74ae5b` | Live `0ab74ae5b` Measurement (Script 3) |
|---|---|---|---|
| **`SLV-01`** (`rls` raw `delta = 1`) | `In 2.2.0` | `PLAN 906` stub | **`tail RMSE = 22.93 SE`**, `coef = [99.8324, 0.0551]` vs `[100.0, 10000.0]` |
| **`FLT-01`** (`holt` uneven Poisson clock) | `In 2.2.0` | `PLAN 908` stub | **`RMSE = 75.80 SE`**, **`max|err| = 777.01 SE`** (`N = 2000`) |
| **`GRA-01` / `GRA-02`** (`sgd` rare logistic / sign loss) | `In 2.2.0` | `PLAN 906` stub | Logistic `[-2.548, 0.216]` vs `[-4.6, 1.5]`; `quantile(0.5)` **`65.82 SE`** @ `scale = 1e-4` |
| **`SLV-02`** (`lasso` correlated `max_iter = 100`) | `In 2.2.0` | `PLAN 908` stub | **`max|d_beta| = 3.96 SE`** (`k = 20, rho = 0.90`) |
| **`ROB-01`** (`quantile(0.99)` steady OLS fallback) | **`After 2.2.0`** | **OMITTED ([CC-31](CROSS-CUTTING.md#cc-31))** | Steady breach **`3.30%` (`+16.3 SE`)** @ `hl = 50`; **`2.12%` (`+8.0 SE`)** @ `hl = 100` |
| **`ROB-02`** (`quantile(0.99)` rows 80–159 pre-refit) | `In 2.2.0` | **OMITTED ([CC-31](CROSS-CUTTING.md#cc-31))** | Rows `80–159` breach **`8.24%` (`+27.5 SE`)** vs `~3%` exact LP |

---

## Systemic Architectural Patterns

Rather than stacking model-by-model patches (which already raised Rule 5 exceptions to `100` and created several regressions), six unified architectural root causes account for over 75% of the 85 findings:

1. **Static configuration checked in place of active runtime readiness** ([MOD-01](MODELS.md#mod-01), [MOD-02](MODELS.md#mod-02), [MOD-11](MODELS.md#mod-11), [CC-03](CROSS-CUTTING.md#cc-03), [CC-04](CROSS-CUTTING.md#cc-04)): Gates test static config flags (`prior_weight.is_some()`), unaged historical counts (`PLAN 901`), or partial readiness (`min_weight` without `max_error_inflation`) rather than whether a finite prior entered the active fit and what its current predictive leverage is. Unifying readiness on actual active prior incorporation plus decayed/predictive leverage eliminates both premature noise leaks and post-gap amnesia.
2. **Raw `w * w` / `m * m` / `wn^5` and unscaled absolute weights vs exponent-rescaled relative primitives** ([MOD-09](MODELS.md#mod-09), [MOD-13](MODELS.md#mod-13), [MOD-19](MODELS.md#mod-19), [MOD-20](MODELS.md#mod-20), [MOD-23](MODELS.md#mod-23), [MOD-30](MODELS.md#mod-30), [MOD-33](MODELS.md#mod-33), [MOD-40](MODELS.md#mod-40), [MOD-41](MODELS.md#mod-41)): More than 15 accumulators still square raw `f64` weights/marks, latch permanent `w_ref`, or feed unnormalized weights into tree/forest/HMM priors — breaking scale invariance even inside `WEIGHT_FLOOR = 1e-100` once decay or aging applies. Consolidating onto `sqsum::Squares`, dynamic power-of-two re-anchoring, and `own_size`-normalized priors fixes the whole class at once.
3. **Uncentered second-moment cancellation, fixed-zero anchors, and summed `f64` clock subtraction** ([MOD-05](MODELS.md#mod-05), [MOD-35](MODELS.md#mod-35), [MOD-37](MODELS.md#mod-37), [MOD-39](MODELS.md#mod-39), [MOD-47](MODELS.md#mod-47), [CC-25](CROSS-CUTTING.md#cc-25), [CC-29](CROSS-CUTTING.md#cc-29)): `E[x^2] - E[x]^2`, uncentered `GwState` $\Omega$, fixed-zero quantile anchors (`SignedEwQuantile` sign halves, `ewm_profile`), and `decay.factor(origin - own())` on accumulated `f64` clocks all fail catastrophically on shifted levels or large timestamps. Welford/anchored centering and multiplicative forward-decay factors with exact `ldexp` halving resolve all seven.
4. **Fragmented out-of-order `label_clock` age & origin propagation across wrappers, detectors, snapshots, and rings** ([MOD-10](MODELS.md#mod-10), [MOD-21](MODELS.md#mod-21), [MOD-46](MODELS.md#mod-46), [MOD-48](MODELS.md#mod-48), [CC-11](CROSS-CUTTING.md#cc-11), [CC-12](CROSS-CUTTING.md#cc-12), [CC-13](CROSS-CUTTING.md#cc-13), [CC-14](CROSS-CUTTING.md#cc-14), [CC-16](CROSS-CUTTING.md#cc-16), [CC-34](CROSS-CUTTING.md#cc-34)): Ten separate findings trace back to stripping an out-of-order row down to a pre-aged scalar `weight` and monotone settlement `stamp`, then trying to recover snapshot weights (`weight / f`), lag weights, or row order downstream. Carrying one explicit `(w_own, origin_stamp, settle_stamp, age)` release envelope across `Stream`, `Snapshots`, `ClockHac`, `window_rows`, detectors, and ensemble wrappers collapses all ten defects into one contract.
5. **Pre-close / pre-filter eager admission and hand-duplicated Python metadata** ([CC-01](CROSS-CUTTING.md#cc-01), [CC-02](CROSS-CUTTING.md#cc-02), [CC-06](CROSS-CUTTING.md#cc-06), [CC-07](CROSS-CUTTING.md#cc-07), [CC-08](CROSS-CUTTING.md#cc-08), [CC-15](CROSS-CUTTING.md#cc-15), [CC-18](CROSS-CUTTING.md#cc-18), [CC-23](CROSS-CUTTING.md#cc-23)): Materializing groups or advancing watermarks before `group_close`, step-back skips, or zero-weight filtering breaks Hard Rule 3 chunk invariance and leaks state/budgets; hand-maintained Python mirrors (`_spec_columns`, `_formula.operators`, `_times.py`) drift behind Rust `Spec` and AST definitions.
6. **Verification coverage skew & write/restore invariant drift** ([MOD-07](MODELS.md#mod-07), [MOD-12](MODELS.md#mod-12), [MOD-49](MODELS.md#mod-49), [CC-11](CROSS-CUTTING.md#cc-11), [CC-13](CROSS-CUTTING.md#cc-13), [CC-32](CROSS-CUTTING.md#cc-32)): Zero mutation testing on `99.67%` of `rheon-polars` and `100%` of Python/bank/py/cli — plus `Rls::merge_info`'s 1,440-mutant starvation inside `rheon-core` — let multiple `save_bytes -> load_bytes` crashes and bank-orchestration bugs ship untested.

---

## Complete 85-Finding Master Index (`MOD-01`–`MOD-51`, `CC-01`–`CC-34`)

| ID | Severity | `Since` | Origin Pass / IDs | Checked | Summary |
|---|---|---|---|---|---|
| [MOD-01](MODELS.md#mod-01) | **High** | `In 2.2.0` | Pass 1 (`C1-01`, `C4-05`) | `run` | `ewridge` dynamic-prior gate keys off static `prior_weight.is_some()`, breaking unready `prior_from` & `PLAN 888` |
| [MOD-02](MODELS.md#mod-02) | **High** | `After 2.2.0` | Pass 1 (`C1-04`, `C2-14`, `C4-05`) | `run` | `Rls::gate_count` breaks feature-scale equivariance & `PLAN 901` unaged-Kish latch fails gaps/spikes/fast decay |
| [MOD-03](MODELS.md#mod-03) | **High** | `In 2.2.0` | Pass 1 (`C1-06`) | `run` | `Lasso` noise gate uses in-sample `sqrt(1 + df / n_kish)` and cold-starts at lightest penalty (`3.92 SE` at `n = p + 1`) |
| [MOD-04](MODELS.md#mod-04) | **Low** | `In 2.2.0` | Pass 2 (`N1-10`) | `run` | `qp::solve_qp` false `Converged` at degenerate vertices & unscaled `g_i / a_i` dual check (`BLOCKED_AT_PUBLIC_API`) |
| [MOD-05](MODELS.md#mod-05) | **High** | `In 2.2.0` | Pass 1 (`C2-06`) | `run` | `SignedEwQuantile` per-sign-half 6-octave folding collapses `centered_mad_scale` by `2,977x` (`huber_scale="mad"`) |
| [MOD-06](MODELS.md#mod-06) | **Medium** | `Design on main (bf97942..0ab74ae5b)` | Pass 1 (`C1-10`) | `read` | Committed `PLAN 889` `quantile` LS + marginal-residual warm-up causes `O(1)` heteroskedastic slope bias |
| [MOD-07](MODELS.md#mod-07) | **High** | `In 2.2.0` | Pass 2 (`N1-01`) | `run` | `Kalman` discount smoother (`q=None, smooth_se=False`) writes non-empty `Slot.kk` on cut, crashing `load_bytes()` |
| [MOD-08](MODELS.md#mod-08) | **High** | `In 2.2.0` | Pass 2 (`N1-08`) | `run` | `Kalman` nonlinear `iterated_step` traps `beta` past `|eta| > 30` and collapses `P` by `1.53e13x` in one row |
| [MOD-09](MODELS.md#mod-09) | **Medium** | `In 2.2.0` | Pass 1 (`C1-05`) | `run` | Raw `weight * weight` underflow in `tobit`/`multinomial`/`ordinal`/`sandwich` locks out legal aged weights |
| [MOD-10](MODELS.md#mod-10) | **Medium** | `In 2.2.0` | Pass 1 (`C1-09`) | `read` | `Glm` `label_clock` residual `PLAN 895` `se_eta` over-read & settlement-time `beta` scoring of dispersion/risk |
| [MOD-11](MODELS.md#mod-11) | **High** | `Design on main (bf97942..0ab74ae5b)` | Pass 1 (`C1-03`, `C4-02`) | `run` | Committed `PLAN 904` `multinomial`/`ordinal` KL gate fails by `712x` on noisy logits, breaks `ordinal`, contradicts `§11a` |
| [MOD-12](MODELS.md#mod-12) | **Medium** | `After 2.2.0` | Pass 1 (`C4-06`) | `read` | `Multinomial::renormalize` partial reset leaves stale state; `multinomial`/`ordinal`/`glm` `restore()` omits `.is_finite()` |
| [MOD-13](MODELS.md#mod-13) | **High** | `After 2.2.0` | Pass 1 (`C1-07`) | `run` | `KnnRegressor(aggregation="rbf")` divides `0.0 / 0.0 = NaN` on decayed legal weights & overflows `d * d` |
| [MOD-14](MODELS.md#mod-14) | **Medium** | `In 2.2.0` | Pass 2 (`N1-11`) | `run` | `Ftrl` (`loss="squared"`, decayed) skips `pending` decay on post-gap `y_spread == 0` return, resurrecting stale slopes |
| [MOD-15](MODELS.md#mod-15) | **Medium** | `In 2.2.0` | Pass 1 (`C1-11`) | `read` | `Sgd`/`Fm` divide all-row `w_sum` by per-target `unit_w` in `InvScaling` & mutate state on overflow; `Fm` unstandardized |
| [MOD-16](MODELS.md#mod-16) | **Low** | `In 2.2.0` | Pass 1 (`C1-14`) | `read` | `Krls` frozen warmup scaler locks out ALD under unmonitored drift; non-clocked `Calibration` `LagRing` settlement order |
| [MOD-17](MODELS.md#mod-17) | **Low** | `After 2.2.0` | Pass 2 (`N1-06`) | `run` | `Bandit` (`scale_free`) unchecked `weight / age` `+inf` wipeout & `restore()` crash (`BLOCKED_AT_PUBLIC_API`) |
| [MOD-18](MODELS.md#mod-18) | **High** | `In 2.2.0` | Pass 1 (`C2-01`) | `run` | `HalfSpaceTrees` `warm_buf` starvation near `max_state_bytes` degrades/inverts ROC-AUC (`0.9897 -> 0.8187`, `ENS-08`) |
| [MOD-19](MODELS.md#mod-19) | **High** | `In 2.2.0` | Pass 1 (`C2-10`) | `run` | `leaf_linear` (`HoeffdingTreeRegressor`/`AmRules` default `Adaptive` leaves) breaks weight invariance (`181.7x` MAE) |
| [MOD-20](MODELS.md#mod-20) | **High** | `In 2.2.0` | Pass 1 (`C2-11`) | `run` | `amf` weight-scale non-invariance (`59.9x` MAE at `w=1e-4`), drift inertia & pointer-chased layout (`FRS-06`, `AMF-01`) |
| [MOD-21](MODELS.md#mod-21) | **High** | `After 2.2.0` | Pass 1 (`C2-12`) | `run` | Missing `hold_row_age` (`PLAN 880` gap) under `label_clock` in `ensemble`/`PoolCalibrator`/`breaks` + unrefused `bocpd` |
| [MOD-22](MODELS.md#mod-22) | **High** | `After 2.2.0` | Pass 1 (`C4-03`) | `run` | `HoeffdingTreeRegressor` `kish_t2` + `TargetVar::add` yields `t^2 = +inf` and splits constant unit-weight `y === 0.3` |
| [MOD-23](MODELS.md#mod-23) | **High** | `In 2.2.0` | Pass 2 (`N1-09`) | `run` | `Sgt` inverts overflowed variance into `p_val = 0.0` (`1e90` splits) & breaks weight invariance (`1 -> 399` unique preds) |
| [MOD-24](MODELS.md#mod-24) | **Medium** | `In 2.2.0` | Pass 1 (`C2-24`) | `read` | Unweighted `Adwin` updates in `AmRules`/`Hat`/`Arf`/`ensemble` create `O(1)` drift-pruning discontinuity as `w -> 0+` |
| [MOD-25](MODELS.md#mod-25) | **Low** | `In 2.2.0` | Pass 1 (`C2-27`) | `read` | `Sgt` silently drops positive subnormal weights `< f64::MIN_POSITIVE` |
| [MOD-26](MODELS.md#mod-26) | **Low** | `After 2.2.0` | Pass 1 (`C2-30`) | `read` | `_spec_ensemble.py` stale `1..256` `n_models` docstrings & `_spec.py` missing integer floor bounds (`PY-13`) |
| [MOD-27](MODELS.md#mod-27) | **High** | `In 2.2.0` | Pass 1 (`C2-08`) | `read` | `deco(level="bounded")` pools raw `u_t = g_{n_t}(r_t)` across active-dimension changes, jumping `rho` (`0.500 -> 0.295`) |
| [MOD-28](MODELS.md#mod-28) | **Medium** | `After 2.2.0` | Pass 2 (`N1-12`) | `run` | `Garch` decayed `learn_as::<true>` evaluates unused `z^4`, silently dropping finite `dist="t"`/`"skewt"` shocks (`r=1e80`) |
| [MOD-29](MODELS.md#mod-29) | **Medium** | `Design on main (bf97942..0ab74ae5b)` | Pass 1 (`C2-15`, `C1-10`) | `read` | Committed `PLAN 907` flaws: Gaussian QML sample kurtosis censors crashes/heavy tails; `gmm` interleaved split leaks AR(1) |
| [MOD-30](MODELS.md#mod-30) | **Medium** | `In 2.2.0` | Pass 2 (`N1-04`) | `run` | `hawkes` marks (`m=1e-165`) bypass `WEIGHT_FLOOR` and lock out `0/200`, plus 4 raw-`w*w` siblings (`bocpd`/`sarima`/`garch`/`cal`) |
| [MOD-31](MODELS.md#mod-31) | **Medium** | `After 2.2.0` | Pass 1 (`C2-09`) | `read` | `rcov(spot_bandwidth)` split-step lag-1 `lambda_2` breaks zero-weight invariance (Hard Rule 9) & treats `w > 0` as `1.0` |
| [MOD-32](MODELS.md#mod-32) | **Medium** | `In 2.2.0` | Pass 1 (`C2-18`) | `read` | `realized` omits `NW/TW` factor on `tv`/`tq` (`-2/S` bias), mixes scaling in `bns`, understates decayed variance up to `2x` |
| [MOD-33](MODELS.md#mod-33) | **Medium** | `In 2.2.0` | Pass 1 (`C2-13`) | `read` | Systemic raw `w * w` underflow across 9 models (`streampca`, `dcc`, `gmm`, `dependence`, `realized`, `pv`, `tdigest`, `ddsketch`, `pool_cal`) |
| [MOD-34](MODELS.md#mod-34) | **High** | `After 2.2.0` | Pass 1 (`C2-02`) | `run` | `dynamic_factor` `Stats::mstep` centered/uncentered mismatch attenuates loadings (`3.44x` worse MSE, `ARM-01`) + Heywood hijack |
| [MOD-35](MODELS.md#mod-35) | **High** | `After 2.2.0` | Pass 1 (`C2-03`) | `run` | `dynamic_factor` raw `E[Y^2] - E[Y]^2` cancellation permanently withholds `start` (`0/500` at `1e8` offset) or drops series |
| [MOD-36](MODELS.md#mod-36) | **High** | `After 2.2.0` | Pass 1 (`C2-04`) | `run` | `dynamic_factor` Kalman update ignores row `weight` (`w=1e-50` identical to `1.0`) + ~15 `Vec` heap allocs/row |
| [MOD-37](MODELS.md#mod-37) | **High** | `In 2.2.0` | Pass 2 (`N1-05`) | `run` | `Sarima` estimated-mode regressor uncentered `E[x^2] - E[x]^2` causes `1e9x` `se` blowup & `0/300` lockout |
| [MOD-38](MODELS.md#mod-38) | **Medium** | `In 2.2.0` | Pass 1 (`C2-17`) | `read` | `ar(spacing)`/`sarima` sub-slot ticks reset `self.pos` while pushing a full slot + direct `w=0` `NaN` hole injection |
| [MOD-39](MODELS.md#mod-39) | **High** | `After 2.2.0` | Pass 1 (`C2-05`) | `read` | `hmm` switching regression (`PLAN 806`): unshifted AR/`RSS` cancellation, intercept ridge, unscaled priors, `w -> 0+` jump |
| [MOD-40](MODELS.md#mod-40) | **High** | `In 2.2.0` | Pass 1 (`C2-07`) | `run` | `breaks/factor.rs` permanent first-row `w_ref` latch overflows `wn^5`, freezing HAC factor & flipping `cusum` sign |
| [MOD-41](MODELS.md#mod-41) | **Medium** | `In 2.2.0` | Pass 1 (`C2-22`) | `read` | `hmm` adds unscaled `transition_prior` directly to raw weighted transition counts, breaking weight invariance (`CHG-04`) |
| [MOD-42](MODELS.md#mod-42) | **Medium** | `In 2.2.0` | Pass 1 (`C2-23`) | `read` | `drift::PageHinkley` updates `mean` unweighted while scaling cumulative sum by `d_clock`, firing false post-gap alarms |
| [MOD-43](MODELS.md#mod-43) | **Medium** | `In 2.2.0` | Pass 1 (`C2-25`) | `read` | `breaks::TwinFit::wald` executes `~(32/3) k^3` dense Cholesky inversions and matmuls on every row (`SPD-03`) |
| [MOD-44](MODELS.md#mod-44) | **Low** | `In 2.2.0` | Pass 1 (`C2-20`) | `read` | `bocpd` `map_run_length` truncation pile-up at `max_run_length` and bounded `log_evidence` drift |
| [MOD-45](MODELS.md#mod-45) | **Low** | `In 2.2.0` | Pass 1 (`C2-21`) | `read` | `corrchange(kind="window", n_perm > 0)` omits row weights from `self.ring`, ignoring weights in `permutation_crit` |
| [MOD-46](MODELS.md#mod-46) | **High** | `In 2.2.0` | Pass 2 (`N1-03`) | `run` | `label_clock` `ClockHac`/`ClockKernel`/`ClockBuckets` stamp settlement/trigger time, inflating Wald by `1.580x` |
| [MOD-47](MODELS.md#mod-47) | **High** | `In 2.2.0` | Pass 2 (`N1-07`) | `run` | `Isotonic` derives forward decay from summed `f64` clock `origin - own()`, freezing PAVA decay past `t = 1e17` |
| [MOD-48](MODELS.md#mod-48) | **Medium** | `In 2.2.0` | Pass 1 (`C1-12`) | `read` | Row-counted `window_rows` in `Knn`, `Isotonic`, `Expectile` ignore `label_clock` stamps, appending stale rows as newest |
| [MOD-49](MODELS.md#mod-49) | **Medium** | `In 2.2.0` | Pass 1 (`C1-13`) | `read` | `KnnCfg`/`IsotonicCfg::fixed_bytes` use `std::mem::size_of` in `restore()`; `Isotonic::from_merged` omits `fixed_bytes()` |
| [MOD-50](MODELS.md#mod-50) | **Low** | `In 2.2.0` | Pass 1 (`C2-28`) | `read` | `psquared` repeated linear fallback bias on tied point masses and unweighted marker updates |
| [MOD-51](MODELS.md#mod-51) | **Low** | `In 2.2.0` | Pass 1 (`C2-29`) | `read` | `ddsketch_model` per-row multiplicative `s.decay(f)` causes subnormal bucket eviction under long short-`half_life` streams |
| [CC-01](CROSS-CUTTING.md#cc-01) | **High** | `In 2.2.0` | Pass 2 (`N2-01`) | `run` | `closes::admit` phase-order & fresh-init bug leaks `refit_budget` and phantom zero-weight streams |
| [CC-02](CROSS-CUTTING.md#cc-02) | **High** | `In 2.2.0` | Pass 2 (`N2-03`) | `run` | Hard Rule 3 chunk-invariance violation: `max_total_bytes` pre-admits all chunk keys before `group_close` |
| [CC-03](CROSS-CUTTING.md#cc-03) | **High** | `In 2.2.0` | Pass 1 (`C3-04` b, c) | `run` | `prior_from` hands over unready parent coefficients ignoring `max_error_inflation` (`PLAN 888`) + in-place `v76` schema churn |
| [CC-04](CROSS-CUTTING.md#cc-04) | **Medium** | `After 2.2.0` | Pass 1 (`C4-04`) | `run` | `PLAN 886` `Stream::inflation_unjudged` sibling-grid lockout, cold-start `groups(at=)` mismatch & all-`NaN` `pre_row` |
| [CC-05](CROSS-CUTTING.md#cc-05) | **Medium** | `In 2.2.0` | Pass 1 (`C3-06`) | `run` | `ModelBank.drain_to` silently drops cross-group `prior_from` parent coefficients (`sector -> ticker`) |
| [CC-06](CROSS-CUTTING.md#cc-06) | **Medium** | `In 2.2.0` | Pass 2 (`N2-05`) | `run` | `ModelBank.skip_learned` double-learns boundary-timestamp rows when another spec's new group has `weight == 0.0` |
| [CC-07](CROSS-CUTTING.md#cc-07) | **Medium** | `In 2.2.0` | Pass 1 (`C3-11`) | `read` | `ModelBank.load(..., max_total_bytes=...)` bypasses post-load cap check & defers intra-chunk growth checks (`LIM-03`) |
| [CC-08](CROSS-CUTTING.md#cc-08) | **Medium** | `In 2.2.0` | Pass 1 (`C3-12`) | `read` | `WindowsRun::feed_inner` leading zero-weight chunk bypasses `SameStamp` resume validation (sliced & unsliced) + `STA-05` |
| [CC-09](CROSS-CUTTING.md#cc-09) | **Medium** | `In 2.2.0` | Pass 1 (`C3-09`) | `read` | `ModelBank.explain()` & `check_lookahead()` misclassify `rp.target`/`bracket_target`, polluter `_mirror_target` & tied-clock blind spot |
| [CC-10](CROSS-CUTTING.md#cc-10) | **Low** | `In 2.2.0` | Pass 1 (`C3-17`) | `read` | `PyModelBank::readiness` misattributes clock errors to `"last_row"`; `session_hash` uses unconfirmed 64-bit FNV-1a |
| [CC-11](CROSS-CUTTING.md#cc-11) | **High** | `In 2.2.0` | Pass 2 (`N2-02`) | `run` | Systemic `Snapshots::absorb_late` `weight / f`: `lasso` `inf/inf=NaN` save/load crash & silent drops across 6 consumers |
| [CC-12](CROSS-CUTTING.md#cc-12) | **High** | `In 2.2.0` | Pass 1 (`C3-01`) | `run` | Late `label_clock` residuals trigger false `adwin`/`kswin`/`ddm` flags, flip `EwAutoCorr` (`-1 -> +1`), and inflate `selection::fold` `R` by `2.86x` |
| [CC-13](CROSS-CUTTING.md#cc-13) | **High** | `In 2.2.0` | Pass 1 (`C3-04` a) | `run` | `ewm_moments` under `label_clock` + clock `window_size` writes `"damaged"` state files rejected by `load_bytes()` (`STA-02`) |
| [CC-14](CROSS-CUTTING.md#cc-14) | **Medium** | `In 2.2.0` | Pass 1 (`C1-02`) | `run` | `ClockHac`/`ClockKernel`/`ClockBuckets` settlement-time lag distortion & direct-API one-sided `dt_ratio` monotonicity trap |
| [CC-15](CROSS-CUTTING.md#cc-15) | **Medium** | `In 2.2.0` | Pass 2 (`N2-04`) | `run` | `Merge::push` leaks skipped stale groups into state & `max_total_bytes`; `Merge::pull` mutates `high_water` before step-back refusal |
| [CC-16](CROSS-CUTTING.md#cc-16) | **Medium** | `In 2.2.0` | Pass 2 (`N2-06`) | `run` | `ConformalPRing::push` with `Rows(max_n)` + `label_clock` evicts newer rows to insert older out-of-window stragglers |
| [CC-17](CROSS-CUTTING.md#cc-17) | **Medium** | `In 2.2.0` | Pass 1 (`C4-07`) | `run` | `Bars::finish(limit)` flushes open bars in `GroupKey` order instead of chronological `(time_last, key)` |
| [CC-18](CROSS-CUTTING.md#cc-18) | **High** | `After 2.2.0` | Pass 1 (`C3-03`) | `run` | `LazyFrame.rheon` projection pushdown (`_spec_columns`) strips `multinomial(offset=[...])` & `tobit(left_column, right_column)` |
| [CC-19](CROSS-CUTTING.md#cc-19) | **Medium** | `In 2.2.0` | Pass 2 (`N2-08`) | `run` | `rp.eval.metrics(..., quantiles=...)` & `interval_metrics` silently `.collect()` entire `LazyFrame`s, breaking O(1)-RAM streaming |
| [CC-20](CROSS-CUTTING.md#cc-20) | **Medium** | `In 2.2.0` | Pass 1 (`C3-10`) | `run` | `rheon-bank/src/ops.rs` `wrapping_mul` phase corruption / `i64` overflow & Python `rp.ops.fourier` post-2262 overflow |
| [CC-21](CROSS-CUTTING.md#cc-21) | **Medium** | `In 2.2.0` | Pass 1 (`C3-15`) | `read` | Python GIL held across `O(state)` serialization and `O(chunk * lags * q²)` native loops in `rheon-py` |
| [CC-22](CROSS-CUTTING.md#cc-22) | **Low** | `In 2.2.0` | Pass 2 (`N2-07`) | `read` | LightGBM native Rust GBDT adapter (`lgb.rs`) defense-in-depth: `arrow_route` OOB panic & `rows_route` missing `init_score_len` guard |
| [CC-23](CROSS-CUTTING.md#cc-23) | **Low** | `In 2.2.0` | Pass 2 (`N2-09`) | `run` | Formula AST walker divergence: Python `operators()`/`looks_ahead()` omits `"since"`; Rust `OpNode::trees()`/`Node::collect` omit `since`/`event` |
| [CC-24](CROSS-CUTTING.md#cc-24) | **Low** | `In 2.2.0` | Pass 2 (`N2-10`) | `run` | `ewm_profile` re-parses `chrono_tz::Tz` on every row (`1.25x–1.44x` overhead) + post-2.2.0 `budgets.toml` raises & coverage gaps |
| [CC-25](CROSS-CUTTING.md#cc-25) | **High** | `In 2.2.0` | Pass 1 (`C3-02`) | `run` | `rp.eval.giacomini_white` / `GwState::stat_with` uncentered $\Omega$ caps summary Wald at $n/(L+1)$ and causes 0% EW power at $\alpha=0.01/0.001$ (`INF-01`) |
| [CC-26](CROSS-CUTTING.md#cc-26) | **Medium** | `In 2.2.0` | Pass 1 (`C3-07`) | `run` | `rheon.gram.coef_stats` unguarded `np.linalg.inv` + `np.clip` reports `se == 0.0` on 40%–50% of collinear Grams |
| [CC-27](CROSS-CUTTING.md#cc-27) | **Medium** | `In 2.2.0` | Pass 1 (`C3-08`) | `run` | `rp.eval.diebold_mariano(..., harvey_correction=True)` applies rectangular HLN factor to Bartlett NW variance (`12.9%` distortion at `n=45, L=10`) |
| [CC-28](CROSS-CUTTING.md#cc-28) | **Medium** | `In 2.2.0` | Pass 1 (`C3-13`) | `read` | `rheon.corr.shrink` materializes `24 * T * k²` tensors (100+ GB RAM) instead of `O(T k + k²)` BLAS and fails to reject non-finite `r` |
| [CC-29](CROSS-CUTTING.md#cc-29) | **Medium** | `In 2.2.0` | Pass 1 (`C3-14`) | `read` | Standing `API-03` (`ewm_profile(stat="quantile")` & Rust `ewm_quantile` hardcode `Fixed(0.0)`) & `API-01` (`ClassMetrics::pr_auc` `+0.003..+0.005` bias) |
| [CC-30](CROSS-CUTTING.md#cc-30) | **Low** | `In 2.2.0` | Pass 1 (`C3-16`) | `read` | Latent unweighted `_log_loss_sum()` / `/ n` in `eval.py`; missing `bool`/non-integer `lags` guard in `rheon.corr.epps_invert` |
| [CC-31](CROSS-CUTTING.md#cc-31) | **High** | `After 2.2.0` | Pass 1 (`C4-01`) | `run` | `PLAN 900–909` (`594cfd717`) omits post-`v2.2.0` High regression `ROB-01` and released High `ROB-02` from `2.3.0` blockers |
| [CC-32](CROSS-CUTTING.md#cc-32) | **High** | `In 2.2.0` | Pass 1 (`C3-05`, `C4-08`) | `read` | Mutation blind spot (99.67% `rheon-polars`, 100% Python/bank/py/codec/cli untested) & `Rls::merge_info` 1,440-mutant 6-tuple starving `--most 1440` |
| [CC-33](CROSS-CUTTING.md#cc-33) | **Low** | `In 2.2.0` | Pass 1 (`C4-09`) | `read` | Unrecorded x86-64 ABBA regressions (`holt` `+13%..+18%`, `gmm` tied `+17%`) & stranded `test_isotonic.py` ULP fix beside Linux-breaking `zz_htr_count.rs` |
| [CC-34](CROSS-CUTTING.md#cc-34) | **Low** | `In 2.2.0` | Pass 1 (`C4-10`) | `read` | Incomplete cross-model `label_clock` late-row contract after `PLAN 885`: `Conformal::cover`, `selection::fold`, and 7 models' warm-up sums (`PLAN 889, 890, 895–898`) |

---

## Scope & What Was Not Checked

- **Only `0ab74ae5b` was built and executed live.** Release provenance (`In 2.2.0` vs `After 2.2.0`) was verified by inspecting `git show v2.2.0:<path>` (`aa9b13d45`, annotated tag `e4c449e5c`) rather than building a second `v2.2.0` wheel; pre-`2.2.0` states (`v61`–`v72`) were not loaded live.
- **Rust unit/integration test suites (`cargo test`) and Callgrind instruction benchmarks were not executed.** Only the isolated Python verification scripts (`VERIFICATION.md`) and repository hygiene/plan-reference tests (`tests/test_repo_hygiene.py`, `tests/test_plan_references.py`, `tests/test_no_plan_references.py`) were run.
- **`rheon-cli`, direct Rust `rheon-bank` FFI consumers, native C-ABI GBDT adapters (`lgb`/`xgb`), and multi-threaded scaling** were audited by reading source code (`read`), not executed live (`CC-21`, `CC-22` reflect read-only / public-API-blocked status).
- **Timings** in [CC-24](CROSS-CUTTING.md#cc-24) (`ewm_profile` `1.25x–1.44x` timezone overhead) are wall-clock medians over 1M rows from the `dev-wheel` build; relative ratios within one script are reliable, while absolute nanoseconds are indicative.
- **36 of the 85 findings (`3` High, `21` Medium, `12` Low) are `read`-verified only** (dual-audited across Pass 1 and Pass 2A); the other **49 findings (`30 / 33` Highs)** were executed live on `0ab74ae5b` (`VERIFICATION.md`).
