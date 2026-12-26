<!-- kind: record -->
# Review of 2026-12-25: across the models (`CROSS-CUTTING.md`)

**Target revision:** `origin/main` at `0ab74ae5b` (2026-12-23; 471 commits after `v2.2.0` `aa9b13d45` [annotated tag `e4c449e5c`], 30 commits after the `2026-12-23` review baseline `bf979427b`), plus `origin/mutants-sweep` (`7523fac20`) and all recent pushed remote branches.

**Companion records:** The executive summary and cross-file index are in [README.md](README.md); model-family defects (`C1-01`, `C1-03`–`C1-07`, `C1-09`–`C1-14`, `C2-01`–`C2-30`, `C4-02`, `C4-03`, `C4-05`, `C4-06`, `N1-01`–`N1-12`) are in [MODELS.md](MODELS.md); the two-stage audit methodology, 51-check empirical ledger, and full verification scripts with exact `0ab74ae5b` stdout are in [VERIFICATION.md](VERIFICATION.md).

**Ground-truth precedence:** Every finding below reflects the highest-priority evidence tier: **Stage 2B live execution on `0ab74ae5b`** (`VERIFICATION.md`) > **Stage 2A Neon Extra-High adversarial source & math audit** (`N2-*`, refined `C3-*`/`C4-*`/`C1-02`) > **Stage 1 Carbon High discovery pass**. Claims refuted during Pass 2 or live execution are stripped from the canonical `CC-*` count and documented in [Cross-cutting claims falsified during Pass 2 (Neon Extra-High) and live execution](#falsified-cross-cutting).

---

## Summary of Canonical Cross-Cutting Findings (`CC-01`–`CC-34`)

Total canonical cross-cutting findings: **34** (**10 High**, **17 Medium**, **7 Low**).

### Breakdown by Severity, Release Provenance (`Since`), Origin Pass, and Verification Mode

| Severity | Total | In 2.2.0 | After 2.2.0 | Pass 1 (Carbon High, adjudicated) | Pass 2 (Neon Extra-High new) | Checked: `run` | Checked: `read` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **High** | **10** | 8 | 2 | 7 | 3 | 9 | 1 |
| **Medium** | **17** | 16 | 1 | 13 | 4 | 11 | 6 |
| **Low** | **7** | 7 | 0 | 4 | 3 | 2 | 5 |
| **Total** | **34** | **31** | **3** | **24** | **10** | **22** | **12** |

### Breakdown by Cross-Cutting Area

| Area | ID Range | Total | High | Medium | Low |
|---|---|---:|---:|---:|---:|
| [1. `ModelBank` orchestration, group lifecycle, `prior_from`, `skip_learned` & chunk invariance](#area-1) | `CC-01`–`CC-10` | 10 | 3 | 6 | 1 |
| [2. Windows, snapshots, `embargo` / `label_clock`, `ClockHac`, `Merge` & `Bars`](#area-2) | `CC-11`–`CC-17` | 7 | 3 | 4 | 0 |
| [3. Polars expressions, projection pushdown, formula AST, GBDT & streaming memory](#area-3) | `CC-18`–`CC-24` | 7 | 1 | 3 | 3 |
| [4. Statistical evaluation & Python linear-algebra toolkits](#area-4) | `CC-25`–`CC-30` | 6 | 1 | 4 | 1 |
| [5. Recent `origin/main` deltas, `PLAN 900–909`, `mutants-sweep` & pushed branches](#area-5) | `CC-31`–`CC-34` | 4 | 2 | 0 | 2 |
| **Total** | **`CC-01`–`CC-34`** | **34** | **10** | **17** | **7** |

### Master Table of Cross-Cutting Findings (`CC-01`–`CC-34`)

| ID | Title | Area | Severity | Since | Origin Pass / ID | Checked |
|---|---|---|---|---|---|---|
| [CC-01](#cc-01) | `closes::admit` phase-order & fresh-init bug leaks `refit_budget` and phantom zero-weight streams | 1. Bank & Lifecycle | **High** | In 2.2.0 | Pass 2 / `N2-01` | `run` |
| [CC-02](#cc-02) | Hard Rule 3 chunk-invariance violation: `max_total_bytes` pre-admits all chunk keys before `group_close` | 1. Bank & Lifecycle | **High** | In 2.2.0 | Pass 2 / `N2-03` | `run` |
| [CC-03](#cc-03) | `prior_from` hands over unready parent coefficients ignoring `max_error_inflation` (`PLAN 888`) + in-place `v76` schema churn | 1. Bank & Lifecycle | **High** | In 2.2.0 | Pass 1 / `C3-04` (b, c) | `run` |
| [CC-04](#cc-04) | `PLAN 886` `Stream::inflation_unjudged` sibling-grid lockout, cold-start `groups(at=)` mismatch & all-`NaN` `pre_row` | 1. Bank & Lifecycle | **Medium** | After 2.2.0 | Pass 1 / `C4-04` | `run` |
| [CC-05](#cc-05) | `ModelBank.drain_to` silently drops cross-group `prior_from` parent coefficients (`sector -> ticker`) | 1. Bank & Lifecycle | **Medium** | In 2.2.0 | Pass 1 / `C3-06` | `run` |
| [CC-06](#cc-06) | `ModelBank.skip_learned` double-learns boundary-timestamp rows when another spec's new group has `weight == 0.0` | 1. Bank & Lifecycle | **Medium** | In 2.2.0 | Pass 2 / `N2-05` (resized) | `run` |
| [CC-07](#cc-07) | `ModelBank.load(..., max_total_bytes=...)` bypasses post-load cap check & defers intra-chunk growth checks (`LIM-03`) | 1. Bank & Lifecycle | **Medium** | In 2.2.0 | Pass 1 / `C3-11` | `read` |
| [CC-08](#cc-08) | `WindowsRun::feed_inner` leading zero-weight chunk bypasses `SameStamp` resume validation (sliced & unsliced) + `STA-05` | 1. Bank & Lifecycle | **Medium** | In 2.2.0 | Pass 1 / `C3-12` (expanded) | `read` |
| [CC-09](#cc-09) | `ModelBank.explain()` & `check_lookahead()` misclassify `rp.target`/`bracket_target`, polluter `_mirror_target` & tied-clock blind spot | 1. Bank & Lifecycle | **Medium** | In 2.2.0 | Pass 1 / `C3-09` | `read` |
| [CC-10](#cc-10) | `PyModelBank::readiness` misattributes clock errors to `"last_row"`; `session_hash` uses unconfirmed 64-bit FNV-1a | 1. Bank & Lifecycle | **Low** | In 2.2.0 | Pass 1 / `C3-17` | `read` |
| [CC-11](#cc-11) | Systemic `Snapshots::absorb_late` `weight / f`: `lasso` `inf/inf=NaN` save/load crash & silent drops across 6 consumers | 2. Windows & Clock | **High** | In 2.2.0 | Pass 2 / `N2-02` (resized) | `run` |
| [CC-12](#cc-12) | Late `label_clock` residuals trigger false `adwin`/`kswin`/`ddm` flags, flip `EwAutoCorr` (`-1 -> +1`), and inflate `selection::fold` `R` by `2.86x` | 2. Windows & Clock | **High** | In 2.2.0 | Pass 1 / `C3-01` (resized) | `run` |
| [CC-13](#cc-13) | `ewm_moments` under `label_clock` + clock `window_size` writes `"damaged"` state files rejected by `load_bytes()` (`STA-02`) | 2. Windows & Clock | **High** | In 2.2.0 | Pass 1 / `C3-04` (a) | `run` |
| [CC-14](#cc-14) | `ClockHac`/`ClockKernel`/`ClockBuckets` settlement-time lag distortion & direct-API one-sided `dt_ratio` monotonicity trap | 2. Windows & Clock | **Medium** | In 2.2.0 | Pass 1 / `C1-02` (refined) | `run` |
| [CC-15](#cc-15) | `Merge::push` leaks skipped stale groups into state & `max_total_bytes`; `Merge::pull` mutates `high_water` before step-back refusal | 2. Windows & Clock | **Medium** | In 2.2.0 | Pass 2 / `N2-04` | `run` |
| [CC-16](#cc-16) | `ConformalPRing::push` with `Rows(max_n)` + `label_clock` evicts newer rows to insert older out-of-window stragglers | 2. Windows & Clock | **Medium** | In 2.2.0 | Pass 2 / `N2-06` | `run` |
| [CC-17](#cc-17) | `Bars::finish(limit)` flushes open bars in `GroupKey` order instead of chronological `(time_last, key)` | 2. Windows & Clock | **Medium** | In 2.2.0 | Pass 1 / `C4-07` | `run` |
| [CC-18](#cc-18) | `LazyFrame.rheon` projection pushdown (`_spec_columns`) strips `multinomial(offset=[...])` & `tobit(left_column, right_column)` | 3. Polars & Memory | **High** | After 2.2.0 | Pass 1 / `C3-03` | `run` |
| [CC-19](#cc-19) | `rp.eval.metrics(..., quantiles=...)` & `interval_metrics` silently `.collect()` entire `LazyFrame`s, breaking O(1)-RAM streaming | 3. Polars & Memory | **Medium** | In 2.2.0 | Pass 2 / `N2-08` | `run` |
| [CC-20](#cc-20) | `rheon-bank/src/ops.rs` `wrapping_mul` phase corruption / `i64` overflow & Python `rp.ops.fourier` post-2262 overflow | 3. Polars & Memory | **Medium** | In 2.2.0 | Pass 1 / `C3-10` (refined) | `run` |
| [CC-21](#cc-21) | Python GIL held across `O(state)` serialization and `O(chunk * lags * q²)` native loops in `rheon-py` | 3. Polars & Memory | **Medium** | In 2.2.0 | Pass 1 / `C3-15` | `read` |
| [CC-22](#cc-22) | LightGBM native Rust GBDT adapter (`lgb.rs`) defense-in-depth: `arrow_route` OOB panic & `rows_route` missing `init_score_len` guard | 3. Polars & Memory | **Low** | In 2.2.0 | Pass 2 / `N2-07` (resized) | `read` |
| [CC-23](#cc-23) | Formula AST walker divergence: Python `operators()`/`looks_ahead()` omits `"since"`; Rust `OpNode::trees()`/`Node::collect` omit `since`/`event` | 3. Polars & Memory | **Low** | In 2.2.0 | Pass 2 / `N2-09` | `run` |
| [CC-24](#cc-24) | `ewm_profile` re-parses `chrono_tz::Tz` on every row (`1.25x–1.44x` overhead) + post-2.2.0 `budgets.toml` raises & coverage gaps | 3. Polars & Memory | **Low** | In 2.2.0 | Pass 2 / `N2-10` | `run` |
| [CC-25](#cc-25) | `rp.eval.giacomini_white` / `GwState::stat_with` uncentered $\Omega$ caps summary Wald at $n/(L+1)$ and causes 0% EW power at $\alpha=0.01/0.001$ (`INF-01`) | 4. Eval & Toolkits | **High** | In 2.2.0 | Pass 1 / `C3-02` (refined) | `run` |
| [CC-26](#cc-26) | `rheon.gram.coef_stats` unguarded `np.linalg.inv` + `np.clip` reports `se == 0.0` on 40%–50% of collinear Grams | 4. Eval & Toolkits | **Medium** | In 2.2.0 | Pass 1 / `C3-07` | `run` |
| [CC-27](#cc-27) | `rp.eval.diebold_mariano(..., harvey_correction=True)` applies rectangular HLN factor to Bartlett NW variance (`12.9%` distortion at `n=45, L=10`) | 4. Eval & Toolkits | **Medium** | In 2.2.0 | Pass 1 / `C3-08` (resized) | `run` |
| [CC-28](#cc-28) | `rheon.corr.shrink` materializes `24 * T * k²` tensors (100+ GB RAM) instead of `O(T k + k²)` BLAS and fails to reject non-finite `r` | 4. Eval & Toolkits | **Medium** | In 2.2.0 | Pass 1 / `C3-13` | `read` |
| [CC-29](#cc-29) | Standing `API-03` (`ewm_profile(stat="quantile")` & Rust `ewm_quantile` hardcode `Fixed(0.0)`) & `API-01` (`ClassMetrics::pr_auc` `+0.003..+0.005` bias) | 4. Eval & Toolkits | **Medium** | In 2.2.0 | Pass 1 / `C3-14` | `read` |
| [CC-30](#cc-30) | Latent unweighted `_log_loss_sum()` / `/ n` in `eval.py`; missing `bool`/non-integer `lags` guard in `rheon.corr.epps_invert` | 4. Eval & Toolkits | **Low** | In 2.2.0 | Pass 1 / `C3-16` | `read` |
| [CC-31](#cc-31) | `PLAN 900–909` (`594cfd717`) omits post-`v2.2.0` High regression `ROB-01` and released High `ROB-02` from `2.3.0` blockers | 5. Deltas & CI | **High** | After 2.2.0 | Pass 1 / `C4-01` | `run` |
| [CC-32](#cc-32) | Mutation blind spot (99.67% `rheon-polars`, 100% Python/bank/py/codec/cli untested) & `Rls::merge_info` 1,440-mutant 6-tuple starving `--most 1440` | 5. Deltas & CI | **High** | In 2.2.0 | Pass 1 / `C3-05` + `C4-08` | `read` |
| [CC-33](#cc-33) | Unrecorded x86-64 ABBA regressions (`holt` `+13%..+18%`, `gmm` tied `+17%`) & stranded `test_isotonic.py` ULP fix beside Linux-breaking `zz_htr_count.rs` | 5. Deltas & CI | **Low** | In 2.2.0 | Pass 1 / `C4-09` | `read` |
| [CC-34](#cc-34) | Incomplete cross-model `label_clock` late-row contract after `PLAN 885`: `Conformal::cover`, `selection::fold`, and 7 models' warm-up sums (`PLAN 889, 890, 895–898`) | 5. Deltas & CI | **Low** | In 2.2.0 | Pass 1 / `C4-10` | `read` |

---

<a id="area-1"></a>
## Area 1: `ModelBank` Orchestration, Group Lifecycle, `prior_from` Handover, `skip_learned`, and Hard Rule 3 Chunk Invariance

<a id="cc-01"></a>
### CC-01: `closes::admit` phase-order & fresh-init bug leaks `refit_budget` and phantom zero-weight streams

- **Kind:** Runtime / refit-budget accounting & group lifecycle defect (`rheon-polars`)
- **Severity:** **High** | **Since:** In 2.2.0 (`PLAN 707/709`) | **Origin:** Pass 2 Neon Extra-High (`N2-01`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/bank/closes.rs:344-418, 471-575`; `crates/rheon-polars/src/bank/fit.rs:380-452`.
- **What happens:** When any refit-budgeted model (`huber`, `quantile`, `glm`, `tobit`, `expectile`, `sgd(loss="huber")`) runs with `group_close=["flag"]` (or `["idle", "flag"]`):
  1. **Permanent `refit_reserved` leak on every 1-row flagged span:** `bank/closes.rs:495-510` emits close events for both `"idle"` and `"flag"` at event phase `0` and span opens at phase `1`. While `"idle"` closes occur *before* row `b.at` (phase `0 < 1`), `"flag"` closes occur *after* row `b.at` (`L359-364`: `pos = partition_point(|&i| i <= r)`, `at = r`) and therefore belong at phase `2`. Worse, `bank/closes.rs:530-536` initializes `admitted[g][0]` from `streams.get_index(places[g]).is_some_and(|(_, s)| !s.refit_over_budget())` — which is already `true` for every freshly inserted stream (`bank/fit.rs:380-452`). Consequently, on any 1-row flagged span at row `r = idx[0]`, the close event `(r, 0)` runs *before* the open event `(r, 1)`: when `reserved == 0`, `(r, 0)` clamps `(0 - need).max(0) = 0`, and `(r, 1)` then adds `+need` with no subsequent close, permanently leaking `+need` (default 224–256 KiB) per 1-row flagged span even though the group is evicted from `self.states`.
  2. **Budget theft when saturated:** When `reserved == budget` from other live groups, `(r, 0)` sees `admitted[g][0] == true`, subtracts `-need` from the live groups' reservation, and `(r, 1)` immediately admits the new group past the full budget.
  3. **Phantom live zero-weight stream:** A zero-weight row (`weight == 0.0`) following a `"flag"` close in the same chunk leaves `local[g] == Local::Closed` (`L305`), sets `ends_closed[g] = false` (`L402`), sets `last[g] = None` (`L407`), and opens a phantom stream that reserves `+need` and remains in `self.states` permanently (never evicted by `"idle"` because `last[g] == None`).
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-01]`):**
  - Spec: `quantile("q", quantile=0.95, group="g", group_close=["flag"], group_close_on="done", quantile_refit_rows=500, refit_budget=0.5)`.
  - **(A) Leak & downstream distortion:** After 6 single-row flagged spans on `"A"`, `bank.groups().height == 0` (0 live groups) while JSON state reports `refit_reserved = [[0, 448000.0]]`. Feeding a fresh 600-row `"live"` group immediately trips `refit_given_up = 1` (vs clean bank `0`), shifting predictions by **`max|d_pred| = 0.4994`**.
  - **(B) Phantom group:** Feeding `[("P", w=1.0, done=True), ("P", w=0.0, done=False)]` leaves phantom live group `[{'spec': 'q', 'group': 'P', 'rows_fed': 1, 'clock_last': None}]` holding `refit_reserved = [[0, 224000.0]]`.
- **A better answer:** Tag `CloseBound` with `after_row: bool` (`false` for `"idle"`, `true` for `"flag"`) and order event phases as `0 = idle close`, `1 = span open`, `2 = flag close`; initialize `admitted[g][0] = !fresh[g] && ...`; and suppress reopening/reservation when every row after `b.pos` has `weight == 0.0`.

<a id="cc-02"></a>
### CC-02: Hard Rule 3 chunk-invariance violation: `max_total_bytes` pre-admits all chunk keys before `group_close`

- **Kind:** Hard Rule 3 (chunk invariance) & bounded-memory violation (`rheon-polars`)
- **Severity:** **High** | **Since:** In 2.2.0 (`PLAN 707/709/718`) | **Origin:** Pass 2 Neon Extra-High (`N2-03`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/bank/fit.rs:380-465` (`Bank::fit_predict_on_pool`), `crates/rheon-polars/src/windows_frame.rs:2415-2433` (`WindowsRun::feed`).
- **What happens:** Under `group_close` (`"monotone"`, `["idle"]`, `["flag"]` in `ModelBank`, and `["idle"]`, `["flag"]` in `with_windows`), a stream of ephemeral groups whose peak concurrent live group count is `1` succeeds at small `chunk_size` and crashes with `max_total_bytes` exceeded at larger `chunk_size`.
  - `Bank::fit_predict_on_pool` (`bank/fit.rs:380-452`) inserts a `Stream` into `self.states[si]` for **every distinct group key appearing anywhere in the chunk** before `total_refusal(fresh.len())` runs at `L455` and before `closes::plan` (`L480`) or monotone close (`L1125`) removes closed groups.
  - `WindowsRun::feed` (`windows_frame.rs:2415-2433`) similarly sums `self.group_bytes(len)` for all distinct new keys across the entire chunk and calls `self.total.admit(...)` before any in-chunk `"idle"` or `"flag"` close runs inside the row loop (`L2540-2650`).
  - Thus a chunk holding $M$ sequential non-overlapping closed groups demands $O(M)$ `max_total_bytes` instead of $O(\text{peak concurrent live groups}) = O(1)$.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-03]`):**
  - 100 single-row flagged `ewridge` groups (`state_bytes = 638 B`, `max_total_bytes = 50,000 B`, peak live = `1`): `chunk_size = 1` **succeeds cleanly across all 100 groups**; `chunk_size = 100` **crashes** with `ValueError: bank: its groups' states would hold 63800 bytes in all with the 100 new groups this chunk opens, above max_total_bytes`.
- **A better answer:** Compute the peak concurrent live byte watermark along the chunk's row-order open/close schedule (already scanned by `closes::plan`, trivially `1` for `"monotone"`) and admit against that peak watermark, processing closed-in-chunk waves so closed ephemeral groups are not materialized simultaneously in `self.states` when $M \cdot \text{fixed} > \text{cap}$.

<a id="cc-03"></a>
### CC-03: `prior_from` hands over unready parent coefficients ignoring `max_error_inflation` (`PLAN 888`) + in-place `v76` schema churn

- **Kind:** Cross-spec handover readiness defect & schema-version governance (`rheon-polars`, `rheon-core`)
- **Severity:** **High** | **Since:** In 2.2.0 (`write_ready_coefs` in `aa9b13d45`; `v76` in-place churn & `PLAN 888` design note After 2.2.0) | **Origin:** Pass 1 Carbon High (`C3-04` b, c; refined by Pass 2 N2 & N3) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/stream/prior.rs:146-225` (`write_ready_coefs`), `crates/rheon-polars/src/bank/drain.rs:166`, `crates/rheon-core/src/lib.rs:1513, 1680-1710`, `docs/records/PLAN.md:937` (`PLAN 888`).
- **What happens:**
  1. **Unready parent handover (`stream/prior.rs:146-225`):** `write_ready_coefs` checks only `min_settled` and `min_weight` (`L154-196`) and **never checks the parent's `max_error_inflation` noise gate**. While the parent itself withholds 100% of its predictions as `above_max_error_inflation`, it still exports its noisy unready coefficients as `ParentCapture` priors to child specs, pulling children toward saturated noise and causing children to open prematurely. (Commit `1cb6792a4` added `PLAN 888` only as a design note in `docs/records/PLAN.md`, not in code — and as noted in [MOD-01](MODELS.md#mod-01), `PLAN 888`'s design still needs state-only gating for off-row callers like `bank/drain.rs:166` where no feature vector `x` exists, and interacts destructively with `PLAN 894` at short `half_life`.)
  2. **In-place mutation of unreleased `SCHEMA_VERSION = 76` & Rule 5 exception accumulation:** Although keeping a single unreleased working schema (`76`) above `RELEASED_SCHEMA_VERSIONS = &[61, 62, 63, 64, 67, 72, 75]` is intentional per `PLAN 791`, at least six post-2.2.0 state-layout changes (`PLAN 800, 801, 825, 826, 885, 886`) mutated `v76` structs in place while accumulating Rule 5 exceptions `#81`–`#100` (three more in 48 hours after `bf97942`), meaning dev-commit `v76` files are not version-rejected across intermediate commits.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-04]` b):**
  - 35 pure-noise rows, `k = 20` features, `ridge = 0.1`, `min_weight = 1.0`, parent `max_error_inflation = 1.2`, child `prior_from = "p", prior_weight = 10.0`:
    - Parent `"p"` served **`0 / 35`** rows (100% withheld as noisy).
    - Identical solo child `"s"` served **`0 / 35`** rows.
    - Child `"c"` with unready parent `"p"` served **`14 / 35`** rows shrunk toward `"p"`'s withheld 20-feature noise vector.
- **A better answer:** Gate `write_ready_coefs` per target on the parent's full state-level readiness predicate (including `max_error_inflation` / `not_identified`, synchronized with `PLAN 894` so short-`half_life` parents do not permanently starve children), and enforce via CI that any diff touching persisted `v76` layouts updates a schema-compat test or bumps the working schema before release.

<a id="cc-04"></a>
### CC-04: `PLAN 886` `Stream::inflation_unjudged` sibling-grid lockout, cold-start `groups(at=)` mismatch & all-`NaN` `pre_row`

- **Kind:** Implementation edge bugs in post-`bf97942` `PLAN 886` (`850233cd5`, `b9131d127`)
- **Severity:** **Medium** | **Since:** After 2.2.0 (`850233cd5`, 2026-12-23) | **Origin:** Pass 1 Carbon High (`C4-04`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/stream/ready_at.rs:73-108`, `crates/rheon-polars/src/stream.rs:4037, 4122-4129`, `crates/rheon-polars/src/stream/prior.rs:130-137, 173-179`.
- **What happens:**
  1. **Multi-`half_life` sibling-grid false-not-ready (`ready_at.rs:98-108`):** `Stream::inflation_unjudged` executes `self.models.iter().all(|(_, m)| { let unjudged = m.unjudged_slots(); !unjudged.is_empty() && ... })`. On a loaded `v72`/`v75` bounded `ewridge` with `half_life = [4.0, 20.0]`, as soon as one sibling solves and clears its `unjudged` list (`unjudged = []`, `infl < limit`) while the other sibling still holds its unjudged slot, `!unjudged.is_empty()` turns `false` on the solved sibling and `ready_at` reports `ready = false` even though `fit_predict`/`predict` serve every slot.
  2. **Cold-start `prior_from` `groups(at=)` disagreement (`ready_at.rs:73-85`):** `ready_at` probes `self.predict_chunk(..., None, ...)` with no parent prior. For a cold-start child (`w_j == 0, min_weight == 0`) with a ready parent, `fit_predict` and `predict` serve row 0 from the parent's prior (`infl = 1.0`), yet `bank.groups(at=...)` reports `ready = False`.
  3. **All-`NaN` `pre_row` treated as `Some` (`stream.rs:4125`):** `ParentCapture::extend_run` initializes `pre` with `f64::NAN`, which `write_ready_coefs` leaves as `f64::NAN` whenever the parent is unready. `pv.pre_at(ri)` still returns `Some(&[NaN, ...])`, so `if has_infl && pre_row.is_some()` evaluates `true` and forces `sc.infl[s] = 1.0`, allowing a bounded child with an unready parent to serve unpriored noise.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C4-04]`):**
  - Cold-start group `'B'` (`w = 0.0`, ready parent `'p'`): `fit_predict` served **`pred_y = 0.1383` (`withheld_reason = None`)**, yet `bank.groups(at=41.0)` reported **`ready = False`**.
  - Bounded child (`coef_min = 0.0`, `k = 24`) with unready parent (`min_weight = 100.0`, all-`NaN` `pre_row`): row 25 served **`pred_y = -0.1187` (`withheld_reason = None`)**.
  - Source verified at `ready_at.rs:104`: `!unjudged.is_empty()` sits inside `self.models.iter().all(...)`.
- **A better answer:** Move the non-empty check outside `.all(...)` (`self.models.iter().any(|(_, m)| !m.unjudged_slots().is_empty())` paired with per-model `(0..infl.len()).all(|s| infl[s] < limit || unjudged.contains(&s))`); pass live parent pre-priors into `Stream::ready_at`; and check per-target finiteness (`pre_row.is_some_and(|p| p.iter().any(|v| v.is_finite()))`) at `stream.rs:4125`.

<a id="cc-05"></a>
### CC-05: `ModelBank.drain_to` silently drops cross-group `prior_from` parent coefficients (`sector -> ticker`)

- **Kind:** Cross-group `prior_from` state divergence (`rheon-polars`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-06`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/bank/drain.rs:137-146, 189-212` (`read_parent_post`); `crates/rheon-polars/src/bank/prior.rs:1-95`.
- **What happens:** `ModelBank` supports hierarchical cross-group `prior_from` DAGs (e.g., `sector (group="sector") -> ticker (group="ticker")`). During `fit_predict`, `ParentCapture` aligns each child row with its parent group's coefficients. During `drain_to(clock)`, however, `read_parent_post` handles only `parent_spec.group.is_none()` or `parent_spec.group == child_spec.group`; for any cross-group edge (`Some("sector") -> Some("ticker")`), the `else` arm silently returns `None`, draining embargoed/delayed child rows **without** their parent prior.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-06]`):**
  - 20-row `sector -> ticker` bank (`embargo = 5.0, prior_weight = 20.0`): `b1.drain_to(25.0)` yields `coef = [2.1517, -0.7695]` vs `b2.fit_predict` releasing the exact same rows at `t = 25.0` yielding `[2.1751, -0.7738]` (**`max_diff = 0.02331`**).
- **A better answer:** Persist each held row's parent `GroupKey` (or the latest `child_group -> parent_group` edge map in `Bank`) so `drain_to` resolves cross-group parent priors identically to `fit_predict`, or refuse `drain_to` explicitly when an unresolved cross-group mapping exists.

<a id="cc-06"></a>
### CC-06: `ModelBank.skip_learned` double-learns boundary-timestamp rows when another spec's new group has `weight == 0.0`

- **Kind:** Resume watermark / duplicate-learning defect (`rheon-polars`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 2 Neon Extra-High (`N2-05`, resized by Stage 2B live check) | **Checked:** `run` (`RESIZED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/bank/learned.rs:47-70, 155-168, 240-273`.
- **What happens:** In a multi-spec bank sharing `clock="t"` (e.g., ungrouped `"mkt"` plus grouped `"sym"` with `weight="w2"`), if boundary row `(t=3.0, g="NEW", w2=0.0)` arrives, `"mkt"` learns `t=3.0` (`last_clock = 3.0`) while `"sym"` inserts `"NEW"` with `last_clock() == None` (zero weight advances no clock). `Bank::learned` (`L59-68`) omits groups with `last_clock() == None` from `lasts[1]`. When `bank.skip_learned(df)` runs on an overlapping resume frame containing `(t=3.0, g="NEW", w2=0.0)`, `"mkt"` votes `Verdict::Tied` while `"sym"` votes `Verdict::New`, setting `keep = !before && new = true` (`L267`) — keeping the already-learned row and **double-learning `t=3.0` in `"mkt"`**.
  - *Resizing note (Stage 2B):* Pass 2 N2's secondary sub-claim (that `group_close=["flag"]` without `"idle"` also double-learns via `skip_learned`) is **already blocked** cleanly at the public API (`ModelBank.skip_learned` raises `ValueError: spec "sym" sets group_close=["flag"] without "idle"`).
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-05]`):**
  - **(a) Zero-weight new group:** `b.fit_predict(df)` followed by `b.skip_learned(df)` kept **`1` already-learned row** (`{'t': 3.0, 'g': 'NEW', 'x': 3.0, 'y': 6.0, 'w2': 0.0}`).
  - **(b) Flag-only close without `idle`:** Cleanly refused with `ValueError`.
- **A better answer:** In `bank/learned.rs`, evaluate `spec.weight` on boundary rows and classify `weight == 0.0` rows as `Verdict::TiedAtZero` (never `Verdict::New`) whenever any spec in the bank has already learned up to that timestamp.

<a id="cc-07"></a>
### CC-07: `ModelBank.load(..., max_total_bytes=...)` bypasses post-load cap check & defers intra-chunk growth checks (`LIM-03`)

- **Kind:** Bounded-memory contract violation (`rheon-polars`; standing `LIM-03` with exact load-path root cause)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-11`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `crates/rheon-polars/src/bank.rs:3608, 4127-4138` (`load_bytes_with_total_in`); `crates/rheon-polars/src/bank/total.rs:280-285, 360-417`; `python/rheon/polars/_bank.py:4325-4345`.
- **What happens:**
  1. `ModelBank.load(..., max_total_bytes=cap)` documents immediate refusal when a saved state exceeds `cap`, matching `Bars::load_bytes` and `Merge::with_max_total_bytes`. Yet `load_bytes_with_total_in` (`bank.rs:4135`) calls only `bank.set_max_total_bytes(max_total_bytes)?`, which checks only `cap > 0` and per-spec `max_state_bytes <= cap` — it **never compares `bank.total_bytes() > cap`**. A 500 MiB saved multi-group bank loads silently under `max_total_bytes=1024` and serves unlimited `predict()` calls (only `fit_predict` invokes `total_refusal`).
  2. During `fit_predict`, `total_refusal` checks `current + added` once pre-chunk using `empty_group_bytes`, allowing intra-chunk data-sized growth to overshoot `max_total_bytes` by arbitrary multiples (e.g. `6.2x` in a single 60,000-row chunk) until the next chunk.
- **Evidence:** Direct source audit at `bank.rs:4135` and `bank/total.rs:280-285, 365-417` confirmed in both Pass 1 Shard 3 and Pass 2 Shard N2.
- **A better answer:** Validate serialized group footprint before deserializing streams and enforce `bank.total_bytes() <= cap` immediately after `recount_total()` in `load_bytes_with_total_in`; share a remaining byte budget across `StateCap` counters during `process` so intra-chunk growth cannot overshoot `max_total_bytes`.

<a id="cc-08"></a>
### CC-08: `WindowsRun::feed_inner` leading zero-weight chunk bypasses `SameStamp` resume validation (sliced & unsliced) + `STA-05`

- **Kind:** Chunk-invariance & resume-guard bypass (`rheon-polars`; expanded by Pass 2 N2, subsuming standing `STA-05`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-12`, expanded by Pass 2 N2) | **Checked:** `read`
- **Where:** `crates/rheon-polars/src/windows_frame.rs:2236-2247, 2316-2353, 3782-3791`.
- **What happens:**
  1. **Sliced resume path (`resume_skip > 0`, `L2237-2247`):** When the first resumed chunk after `load_state` contains only `weight == 0.0` rows (`first_pos` is `None`), `feed_inner` unconditionally executes `self.resume_skip = 0; self.started = true;`, skipping `Peek::SameStamp` and prefix validation on chunk 2 (`chunk_size = 2` accepts a tied-stamp frame that `chunk_size = 10` refuses with `ValueError`).
  2. **Unsliced resume path (`resume_skip == 0`, `L2334-2353`, Pass 2 N2 expansion):** The exact same bug hits unsliced resumes: a leading zero-weight chunk bypasses `Peek::SameStamp` validation against the settled state and sets `self.started = true`, allowing chunk 2 to append rows at the already-settled timestamp without refusal.
  3. **Stale `resume_first` on 0-row resumed save (`STA-05`, `L3782-3791`):** Saving an unstarted resumed run with `skip_on_resume == 0` retains stale `self.resume_first` instead of `None`, yielding non-canonical state bytes.
- **Evidence:** Confirmed and expanded via line-by-line audit of `windows_frame.rs:2236-2353, 3782-3791` in Pass 2 Shard N2.
- **A better answer:** Keep `self.started = false` (and preserve `resume_skip` / `resume_checked`) across all-zero-weight leading chunks until the first positive-weight row is validated; write `resume_first: (skip_on_resume > 0).then_some(...)` in `save_bytes_in`.

<a id="cc-09"></a>
### CC-09: `ModelBank.explain()` & `check_lookahead()` misclassify `rp.target`/`bracket_target`, polluter `_mirror_target` & tied-clock blind spot

- **Kind:** Diagnostics & lookahead-verification false negatives (`python/rheon`)
- **Severity:** **Medium** | **Since:** In 2.2.0 (`aa9b13d45:python/rheon/_times.py:95-240`) | **Origin:** Pass 1 Carbon High (`C3-09`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `python/rheon/_times.py:92-104, 221-235, 275-285, 344-360`; `python/rheon/_spec.py:1215-1230, 1716-1745`.
- **What happens:**
  1. `_known`, `_has_formula`, and `_target_columns` treat every non-`str` entry in `spec["targets"]` as a forward-looking formula target, misclassifying `rp.target("y", name="y_hat")` and `rp.bracket_target(...)` dicts (which lack `"formula"`): `explain()` prints `"once its forward window has closed and t + None has passed (formula target and embargo)"`, and `check_lookahead()` excludes the spec and returns an empty 0-row DataFrame (`["ok"].all() == True` vacuously).
  2. `_target_columns` blindly pools `_mirror_target` columns (`spec["targets"] = [features[0]]`) from unsupervised specs (`audit`, `ew_cov`, `ewm_moments`, `corrchange`, `kmeans`, `pca`, `bocpd`), perturbing shared features during `check_lookahead()`, setting `reads_as_feature = True` on co-located supervised specs, and silently disabling their same-row pre-target leak check.
  3. On clocked specs (`L358`), `later = first_clock >= known` checks only timestamp inequality without checking row index `first > r` at tied timestamps.
- **Evidence:** Confirmed verbatim at `python/rheon/_times.py:92-104, 222-235, 344-360` in Pass 2 Shard N2 (and verified present in `v2.2.0`).
- **A better answer:** Test `isinstance(t, dict) and "formula" in t` for formula targets; extract target columns via `target_columns(t)` only when `has_target(spec)` is true; perturb per-spec targets rather than pooling mirror columns; and enforce `first > r` at tied clocks.

<a id="cc-10"></a>
### CC-10: `PyModelBank::readiness` misattributes clock errors to `"last_row"`; `session_hash` uses unconfirmed 64-bit FNV-1a

- **Kind:** Error attribution & hash-collision hygiene (`rheon-py`, `rheon-polars`)
- **Severity:** **Low** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-17`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `crates/rheon-py/src/lib.rs:1174-1182` (`PyModelBank::readiness`); `crates/rheon-polars/src/bank.rs:265-305` (`fnv1a`, `session_hash`).
- **What happens:** `PyModelBank::readiness` passes hardcoded `"last_row"` to `read_clock(...)`, misattributing clock-decoding errors raised by `groups(at=...)` / `readiness`. Separately, `session_hash` compares unconfirmed 64-bit FNV-1a hashes (`ClockState.prev_session`) without storing prior session text (unlike `bank/groups.rs:148-183`, which confirms group keys by exact string equality), leaving session boundaries exposed to non-cryptographic FNV-1a collisions (`P5-13`).
- **Evidence:** Confirmed verbatim at `rheon-py/src/lib.rs:1182` and `rheon-polars/src/bank.rs:265-305` in Pass 2 Shard N2.
- **A better answer:** Pass `"readiness"` (or caller name) to `read_clock` at `rheon-py/src/lib.rs:1174`, and store/confirm raw session keys alongside `prev_session` at the next `StreamState` schema bump.

---

<a id="area-2"></a>
## Area 2: Windows, Snapshots, `embargo` / `label_clock` Delayed Settlement, `ClockHac`, `Merge` & `Bars`

<a id="cc-11"></a>
### CC-11: Systemic `Snapshots::absorb_late` `weight / f`: `lasso` `inf/inf=NaN` save/load crash & silent drops across 6 consumers

- **Kind:** Windowed `label_clock` late-absorption numerical & persistence corruption (`rheon-core`, `rheon-polars`)
- **Severity:** **High** | **Since:** In 2.2.0 (`PLAN 670`) | **Origin:** Pass 2 Neon Extra-High (`N2-02`, resized by Stage 2B live run) | **Checked:** `run` (`RESIZED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-core/src/window.rs:1566-1610, 1747-1765`, `lasso.rs:557-585, 692-706, 2083`, `ewclass.rs:1994-2011`, `ewridge.rs:1120-1135, 4095-4098`, `marginal.rs:522-540, 2327-2333`, `gaps.rs:2183-2198`, `crates/rheon-polars/src/resid_window.rs:46-60, 256-260`.
- **What happens:** When a hard-windowed model (`window_size` set) absorbs a late `label_clock` row, `Snapshots::absorb_late` passes `f[i] = now.since(snap_t)` and consumers divide the pre-aged row weight by `f[i]` to map back into snapshot time:
  1. **`lasso` wrong-lane exponential blowup & `inf/inf = NaN` crash (`lasso.rs:703, 572-581`):** `weight` is pre-aged by the fit's `half_life` ($\lambda_0^{T - t_r}$), yet `lasso.rs:703` passes `w_sel = weight / f[1]` $= w_{\text{own}} \lambda_0^{T - t_r} / \lambda_1^{T - t_s}$ into `LassoMoments::absorb`. Whenever `select_half_life < half_life`, `w_sel` explodes exponentially in $T - t_s$; once $T - t_s \ge 1075 \cdot \text{select\_half\_life}$, `f[1]` underflows to `0.0` while `weight > 0.0`, producing `w_sel = +inf`, `sel_w = +inf`, and `b = w_sel / sel_w = inf / inf = NaN`, permanently poisoning `sel_err = NaN` / `sel_w = +inf` and crashing `ModelBank.load_bytes()`.
  2. **Silent late-row drops across all 6 consumers (`ewridge`, `marginal`, `resid_window`, `window::Moments`, `gaps`, `ewclass`):** Whenever `window_size > 1075 * half_life` and $T - t_s \ge 1075 \cdot \text{half\_life}$, both `weight` and `f[0]` underflow to `0.0`, even when the true snapshot-frame weight $w_{\text{own}} \lambda^{t_s - t_r} \in (0, 1]$ is completely finite (e.g., $t_s - t_r = 1$ half-life $\Rightarrow 0.5$).
  - *Resizing note (Stage 2B):* Pass 2 N2's `ew_class` `0/0 = NaN` state-poisoning sub-claim (`ewclass.rs:1996`) is **blocked via `ModelBank`** because `weight == 0.0` exits early at `label = None` before reaching `weight / f[0]`, silently dropping the late row instead of writing `NaN` (remains a direct `rheon-core` footgun if `absorb_late` is called with `weight == 0.0`).
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-02]`):**
  - `lasso(half_life=1000.0, select_half_life=1.0, window_size=2000.0, snapshot_every=1.0)` with row 50 settling at `lt = 1600.0`: `ModelBank.load_bytes(bank.save_bytes())` **CRASHED** with `ValueError: state file: spec "ls": lasso: it is damaged, since its saved weights hold a value no stream writes`.
  - `ew_class(half_life=1.0, window_size=2000.0)` with row 20 settling at `lt = 1200.0`: `save_bytes -> load_bytes` succeeded (late row silently dropped rather than `NaN`-poisoned).
- **A better answer:** Pass unaged `w_own` and the row's elapsed `Product` into `Snapshots::absorb_late` so each snapshot computes its exact forward decay $w_{\text{own}} \cdot \lambda_i^{t_s - t_r}$ per decay lane via `Product::since` without dividing by `f[i]`, and guard every `absorb()` entry with `if !(w > 0.0 && w.is_finite()) { return; }`.

<a id="cc-12"></a>
### CC-12: Late `label_clock` residuals trigger false `adwin`/`kswin`/`ddm` flags, flip `EwAutoCorr` (`-1 -> +1`), and inflate `selection::fold` `R` by `2.86x`

- **Kind:** Delayed-settlement post-residual orchestration defects (`rheon-polars`, `rheon-core`)
- **Severity:** **High** | **Since:** In 2.2.0 (`PLAN 898` covers only part of `selection::fold`) | **Origin:** Pass 1 Carbon High (`C3-01`, refined by Pass 2 N2 & resized by Stage 2B live run) | **Checked:** `run` (`RESIZED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/stream/label_delay.rs:1100-1122`, `stream.rs:3894-3899, 4862-4867, 5027-5083`, `stream/selection.rs:40-56`, `crates/rheon-core/src/drift/detector.rs:85-115`, `drift.rs:139`, `stats.rs:934-975`.
- **What happens:** On an out-of-order late `label_clock` release (`ahead = t_pred - t_newest < 0`), `release_labels_at` sets `d_clock = 0.0` (`lam = 1.0`) and `age = -ahead > 0`, aging the model weight to `w = w_own * decay(age)`. Three post-residual consumers mishandle `age > 0, d_clock == 0.0`:
  1. **False `drift_action="flag"` alarms in `Adwin`, `Kswin`, `Ddm`, `Eddm` (`drift/detector.rs:85-115`) & `PageHinkley` mean bias (`drift.rs:139`):** All four detectors ignore `d_clock`, `lam`, and `w`, ingesting ancient stragglers (`age ~ 55 half-lives`, `w ~ 2^{-55}`) as full-weight `1.0` current-regime residuals and firing false drift flags; `PageHinkley` updates `self.mean` at unit weight `1.0` regardless of `w`.
  2. **`EwAutoCorr` lag-1 sign flip (`stats.rs:934-975`, `stream.rs:5074-5080`):** Scales the straggler's update by tiny aged `w` **but overwrites `self.buf` with the ancient residual**, so the next fresh row pairs `(r_now, r_ancient)` at full weight `1.0`, flipping autocorrelation from `-1.0` to `+1.0`.
  3. **`selection::fold` effective-count inflation (`selection.rs:40-56`):** Because `lam == 1.0` when `d_clock == 0.0`, `*s = Score(next, w_new, lam * s.2 + 1.0)` adds a full **`+1.0`** to `R = s.2` on every ancient straggler (on top of aging `w` by `inst.decay` instead of `selection_decay`, `PLAN 898`), artificially sharpening `emit_averaged` posterior weights.
  - *Resizing notes (Pass 2 N2 & Stage 2B):* Pass 1's headline `"false drift_action='reset' model wipe"` is **blocked at the public API** (`spec/label_clock.rs:190` explicitly refuses `label_clock` beside `drift_action="reset"` with `ValueError`), and Pass 1's `cusum` repro does **not** fire (`drift/cusum.rs:176-178` exits on `d == 0.0`). Severity stays **High** because `adwin`/`kswin`/`ddm` false flags, `EwAutoCorr` sign flip, and `selection::fold` `2.86x` `R` inflation all reproduce on public `ModelBank` streams.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-01]`):**
  - `drift_action="reset"` + `label_clock`: refused (`ValueError: label_clock does not work beside drift_action="reset"`).
  - `drift_action="flag"` with 35 stragglers (`age ~ 55 hl`): `cusum = 0`, **`adwin = 1`**, **`kswin = 1`**, **`ddm = 1`**.
  - `EwAutoCorr` (`true = -1.0`) at `t = 74..78` around single straggler `i = 15`: **`[-1.0, -0.988, 1.0, 1.0, 0.808]`**.
  - `selection::fold` after 50 stragglers (`selection_half_life = 5.0`): `w = 7.725` (steady) vs **`R = s.2 = 22.084` (`2.86x` inflated)**.
- **A better answer:** Pass `(w_own, d_clock, age)` explicitly to all post-release consumers; in `selection::fold`, age both `w_sel` and `s.2` by `memory.factor(age)`; and skip out-of-order late rows (`age > 0`) in strictly sequential lag-1 / change-point detectors (`EwAutoCorr`, `Adwin`, `Kswin`, `Ddm`, `Eddm`, `PageHinkley`).

<a id="cc-13"></a>
### CC-13: `ewm_moments` under `label_clock` + clock `window_size` writes `"damaged"` state files rejected by `load_bytes()` (`STA-02`)

- **Kind:** State-persistence round-trip corruption (`rheon-core`; standing `STA-02`, elevated to High alongside `N1-01`/`CC-11` as a silent save/load failure)
- **Severity:** **High** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-04` a, line citations corrected by Pass 2 N2) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-core/src/ewm_moments.rs:1303` (`has_shape` check `r.flip % self.cfg.block_rows() == 0`), `crates/rheon-core/src/ewm_moments.rs:1532` (ring rebuild setting `r.flip = r.first`).
- **What happens:** When `EwmMoments` runs with `label_clock` and a clock `window_size`, an out-of-order late arrival triggers a ring rebuild at `ewm_moments.rs:1532` that assigns `r.flip = r.first`, where `r.first` is arbitrary and not aligned to `self.cfg.block_rows()`. Upon `ModelBank.load_bytes()`, `has_shape()` (`ewm_moments.rs:1303`) rejects any state with `r.flip % self.cfg.block_rows() != 0`, refusing valid states written by the same binary with `"state file: it is damaged"`.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-04]` a):**
  - `ewm_moments("m", terms={"m2": {"x": 2}}, clock="t", label_clock="lt", gap_cap=10.0, half_life=20.0, window_size=30.0)` over `n = 35..99` rows with `lt = t + 5.0` every 7th row: **`9 / 65`** valid `save_bytes()` snapshots crashed `ModelBank.load_bytes()` with `ValueError: state file: it is damaged`.
- **A better answer:** Align `has_shape()` at `ewm_moments.rs:1303` to the true ring invariant (`r.first <= r.flip && r.flip <= r.first + r.ring.len()`, or round `r.flip` to the next `block_rows()` boundary on rebuild) and add a randomized `label_clock + window_size` save/load round-trip property test.

<a id="cc-14"></a>
### CC-14: `ClockHac`/`ClockKernel`/`ClockBuckets` settlement-time lag distortion & direct-API one-sided `dt_ratio` monotonicity trap

- **Kind:** Delayed-settlement econometric variance distortion & direct `rheon-core` API invariant mismatch
- **Severity:** **Medium** *(companion bank-level econometric distortion tracked as High [MOD-46](MODELS.md#mod-46))* | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C1-02`, primary crash claim falsified & core refined by Pass 2 N1/N2/N3) | **Checked:** `run` (`N1-03` `REPRODUCED`, `C1-02` crash `FALSIFIED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/stream/label_delay.rs:1170-1255`, `crates/rheon-polars/src/stream.rs:5275`, `crates/rheon-core/src/calibration/clock_hac.rs:57-72, 170-185, 330, 448, 713`, `crates/rheon-core/src/clock_kernel.rs:256, 377, 436, 570`.
- **What happens:**
  1. **Settlement-time lag distortion (cross-ref [MOD-46](MODELS.md#mod-46)):** Because `label_delay.rs:1205-1250` feeds monotone settlement time (`adv.stamp` / `adv.elapsed_stamp`) — or releasing-row trigger time (`read_at` / `read_elapsed`) under `window_size` — into `ClockHac`, `ClockCoverageHac`, `ClockKernel`, and `ClockBuckets`, Bartlett overlap weights reflect $|T_i - T_j|$ (settlement separation) instead of forecast-origin / interval overlap $[t_i, T_i] \cap [t_j, T_j]$. Simultaneous forecasts settling 49 units apart lose all HAC overlap weight, while unrelated forecasts settling on the same tick receive full lag-0 weight.
  2. **Direct `rheon-core` one-sided `dt_ratio` footgun (`clock_hac.rs:60-72`):** `dt_ratio` computes `(now - prev).max(0.0)`, silently clamping negative lags to `0.0` (`kw = 1.0`) when direct Rust callers pass out-of-order feature-time stamps, while `ClockHac::check()` / `ClockKernel::check()` enforce monotonicity on restore — allowing direct `rheon-core` callers to construct unloadable states.
  - *Falsified sub-claim:* Pass 1's claim that this crashes `ModelBank.load()` via public Python `ModelBank` is **FALSIFIED** (see [Falsified Claims](#falsified-cross-cutting)).
- **Evidence (`0ab74ae5b` live run, Script 1 `[N1-03]` & Script 3 `[FALSIFIED C1-02]`):**
  - Identical paired shocks at the same origin `t`: `same_settle(+1, +1)` yields `calibration_wald_y = 254.51` vs `diff_settle(+1, +50)` yielding **`402.23`** (**`1.580x` Wald inflation**, implied HAC SE shrunk to **`0.795x`** of true) at matching slopes (`1.0125` vs `1.0127`).
  - Public `ModelBank.save_bytes() -> load_bytes()` on Pass 1's out-of-order repro succeeded cleanly (`rows_fed = 41`).
- **A better answer:** Index clock-based HAC rings by forecast origin `(origin_i, settle_i)` with symmetric `|dt|` / interval-overlap Bartlett weights and evict entries only past `oldest_open_origin - bandwidth`; reject or insert-sort non-monotone stamps in `ClockHac::push` / `ClockKernel::push` rather than clamping `(now - prev).max(0.0)`.

<a id="cc-15"></a>
### CC-15: `Merge::push` leaks skipped stale groups into state & `max_total_bytes`; `Merge::pull` mutates `high_water` before step-back refusal

- **Kind:** Streaming operator state-leak & transactional refusal defect (`rheon-polars/merge.rs`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 2 Neon Extra-High (`N2-04`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/merge.rs:1049-1120, 1237-1384` (specifically `L1070-1074`, `L1340-1360`).
- **What happens:**
  1. **`Merge::push` (`L1070-1074`):** Under `on_step_back="skip"`, `self.gids(&df)?` interns group keys into `self.groups` and charges `max_total_bytes` **before** filtering stepped-back stale rows. Dropped stale rows carrying unseen group keys leak permanently into persisted merge state and falsely exhaust `max_total_bytes`.
  2. **`Merge::pull` (`L1340-1360`):** Updates `self.high_water` / `self.close_pending` and executes `self.closing.before_row(...)` (`L1349`, closing idle groups) **before** checking `key < l` (`L1353`). A skipped stale row mutates `high_water` and evicts live groups, and an `on_step_back="error"` refusal leaves mutated state instead of rolling back atomically.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-04]`):**
  - `s1` with skipped stale row `(t=5.0, g="STALE_NEW")`: output kept only `['A', 'A']`, yet **`b"STALE_NEW"` leaked into `merge.state` (`STALE_NEW_in_saved_state = True`)**.
  - 200 skipped stale groups under `max_total_bytes = 2000` **refused the valid stream** at group 20 (`"STALE_18"`).
- **A better answer:** Filter stepped-back timestamps in `Merge::push` before interning unseen keys into `self.groups` / `self.total`, and run the `key < l` step-back check in `Merge::pull` before mutating `high_water`, `close_pending`, or closing idle groups.

<a id="cc-16"></a>
### CC-16: `ConformalPRing::push` with `Rows(max_n)` + `label_clock` evicts newer rows to insert older out-of-window stragglers

- **Kind:** Rolling conformal window eviction defect (`rheon-core`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 2 Neon Extra-High (`N2-06`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-core/src/conformal_variants.rs:894-905, 965-1060`; `crates/rheon-polars/src/stream.rs:5219`.
- **What happens:** With `ConformalPWindow::Rows(max_n)` and `label_clock`, `expired(now, stamp)` (`L894-905`) always returns `false` for row-count windows. When the ring is full (`len == max_n`) and an ancient straggler settles with `stamp < entries.front().stamp`, `L1016` calls `self.entries.pop_front()` — evicting the oldest *in-window* (newer) entry — and `L1029` calls `self.insert_late(entry)` to insert the *older* out-of-window straggler at index 0.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-06]`):**
  - `conformal_p_window_rows = 5, half_life = 1.5`; row `t = 15` settles late at `lt = 75`: serialized ring stamps are **`ref = [70.0, 71.0, 72.0, 73.0, 74.0]`** vs **`ooo = [15.0, 71.0, 72.0, 73.0, 74.0]`** (`t = 70` evicted for `t = 15`), shifting `conformal_p_y` at `t = 75` from **`0.496032` to `0.475492`** at identical model predictions (`pred_y diff = 0.00e+00`).
- **A better answer:** In `ConformalPRing::push`, when `matches!(self.window, ConformalPWindow::Rows(max_n))` and `self.entries.len() >= max_n`, drop any late arrival with `entry.stamp < self.entries.front().stamp` immediately instead of popping a newer entry.

<a id="cc-17"></a>
### CC-17: `Bars::finish(limit)` flushes open bars in `GroupKey` order instead of chronological `(time_last, key)`

- **Kind:** Streaming clock-order violation (`rheon-polars/bars.rs`; untracked in `PLAN.md`)
- **Severity:** **Medium** | **Since:** In 2.2.0 (`aa9b13d45:crates/rheon-polars/src/bars.rs:1312`) | **Origin:** Pass 1 Carbon High (`C4-07`, surfaced from `origin/handoff-2026-12-22`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/bars.rs:1312-1342`.
- **What happens:** `Bars::finish(&mut self, limit: Option<usize>)` sorts open groups strictly by `GroupKey` (`keys.sort_by(|a, b| key_cmp(a, b, integer))`) before truncating to `limit` and emitting bars. Whenever group `"A"` has a later `time_last` than group `"B"`, `finish()` emits `time_close` out of chronological order (and `finish(Some(1))` flushes the later bar before the earlier bar), breaking downstream `with_windows` (`cross_*`), `refresh_time`, and `ModelBank` `on_step_back="error"` consumers. Noted only in `.claude/coord` / `HANDOFF.md` with no `PLAN.md` task.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C4-07]`):**
  - Input `(B @ t=100, A @ t=105)` with `rp.stream.bars(..., final=True, partial="keep")` emitted **`[{'g': 'A', 'time_open': 105.0, 'time_close': 105.0}, {'g': 'B', 'time_open': 100.0, 'time_close': 100.0}]`** (decreasing `time_close`).
- **A better answer:** Filter to open bars (`g.rows > 0`), sort by `(g.time_last, key_cmp)` before applying `limit`, and add a `PLAN.md` task + clock-order regression test.

---

<a id="area-3"></a>
## Area 3: Polars Expressions, Projection Pushdown, Formula AST, GBDT & Streaming Memory

<a id="cc-18"></a>
### CC-18: `LazyFrame.rheon` projection pushdown (`_spec_columns`) strips `multinomial(offset=[...])` & `tobit(left_column, right_column)`

- **Kind:** Polars `LazyFrame` query crash (`python/rheon/polars`)
- **Severity:** **High** | **Since:** After 2.2.0 (`spec/tobit.rs` and `spec/multinomial.rs` added post-`v2.2.0`) | **Origin:** Pass 1 Carbon High (`C3-03`, confirmed by Pass 2 N2 & N3) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `python/rheon/polars/_frame.py:283-312, 354-358, 1012, 1036-1038`; `crates/rheon-polars/src/spec/row_columns.rs:14-39`.
- **What happens:** `_spec_columns` extracts extra model columns via `if isinstance(model.get(key), str): cols.add(...)` only for `("offset", "exposure")`. It misses:
  1. `multinomial(offset=[...])`, where `model["offset"]` is a `list[str]`, and
  2. `tobit(left_column=..., right_column=...)`, which are never checked at all.
  Build-time schema validation runs on the unprojected schema (`_frame.py:1012`), so query construction succeeds; then Polars projection pushdown (`.select("mn")` / `.rheon.unnest(...)`) drops those columns before the first batch, crashing at `.collect()`.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-03]`):**
  - `tobit(left_column="lo")`: CRASHED `ColumnNotFoundError: spec "tb": feature column "lo" is not in the input, whose columns are ["x", "y"]`.
  - `multinomial(offset=["off_a", "off_b"])`: CRASHED `ColumnNotFoundError: spec "mn": feature column "off_a" is not in the input, whose columns are ["x", "cls"]`.
- **A better answer:** Delete Python's hand-maintained `_spec_columns` duplicate and expose `Bank::needed_columns(&self) -> Vec<String>` directly from Rust (`rheon-polars -> rheon-py`), derived from the exact `Spec` accessors read by `extract()`.

<a id="cc-19"></a>
### CC-19: `rp.eval.metrics(..., quantiles=...)` & `interval_metrics` silently `.collect()` entire `LazyFrame`s, breaking O(1)-RAM streaming

- **Kind:** Bounded-memory streaming contract violation (`python/rheon/polars`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 2 Neon Extra-High (`N2-08`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `python/rheon/polars/_eval_intervals.py:260, 725`.
- **What happens:** Unlike `rp.eval.metrics()` (plain) and `rp.eval.classification_metrics()`, which stream `LazyFrame`s in bounded RAM via `collect_batches`, passing `quantiles=[...]` to `rp.eval.metrics()` or calling `rp.eval.interval_metrics()` silently calls eager `df.select(...).collect()` on the entire input (and `grouped.explode(...)` on weighted multi-group inputs), causing $O(N)$ RAM materialization and OOMs on multi-million-row streaming pipelines.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-08]`):**
  - Monkey-patching `pl.LazyFrame.collect` spy counts on a lazy `ModelBank` output: `metrics(plain) = 0`, **`metrics(quantiles=[0.5]) = 1`**, **`interval_metrics = 1`**.
- **A better answer:** Stream pinball loss, Winkler score, coverage, and calibration counts via `collect_batches` (all are exact additive sufficient statistics per group and quantile level in $O(1)$ RAM).

<a id="cc-20"></a>
### CC-20: `rheon-bank/src/ops.rs` `wrapping_mul` phase corruption / `i64` overflow & Python `rp.ops.fourier` post-2262 overflow

- **Kind:** Temporal arithmetic overflow & silent feature corruption (`rheon-bank`, `python/rheon/polars`)
- **Severity:** **Medium** | **Since:** In 2.2.0 (`aa9b13d45:crates/rheon-bank/src/ops.rs:332, 365`, `_fourier.py:92-94, 290`) | **Origin:** Pass 1 Carbon High (`C3-10`, refined by Pass 2 N2 & N3) | **Checked:** `run` (`fourier` `REPRODUCED`; `calendar_fourier` `FALSIFIED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-bank/src/ops.rs:351-360, 380-412`; `python/rheon/polars/_fourier.py:92-94, 293`.
- **What happens:**
  1. **Rust `rheon-bank/src/ops.rs:351-360`:** Converts `Date32`, `Date64`, and non-nanosecond `Timestamp` values to `i64` nanoseconds via `v.wrapping_mul(to_ns)`. Outside `[1677-09-21, 2262-04-11]`, wrapping modulo $2^{64}$ (which is not divisible by `8.64e13` ns/day) silently emits corrupt sine/cosine phases.
  2. **Rust `calendar_span` (`ops.rs:380-412`):** Unchecked `t - from` and `s + len` overflow near `i64::MIN`/`i64::MAX`, and `Date32` beyond `NaiveDate::MAX` silently falls back to `NaiveDate::MIN`.
  3. **Python `rp.ops.fourier` (`_fourier.py:92-94, 293`):** Passes `keep_unit=False`, casting `Date` / `Datetime("ms"|"us")` to `datetime[ns]` and throwing `InvalidOperationError` on valid post-2262 dates.
  - *Refinement (Pass 2 N2 & Stage 2B):* Pass 1's sub-claim that Python `rp.ops.calendar_fourier` fails on `2300-06-15` is **FALSIFIED** (`_fourier.py:409` passes `keep_unit=True` and succeeds cleanly; see [Falsified Claims](#falsified-cross-cutting)).
- **Evidence (`0ab74ae5b` live run, Script 3 `[FALSIFIED C3-10]`):**
  - `rp.ops.fourier("d", period="365d", harmonics=1)` on `date(2300, 6, 15)`: **OVERFLOWED** (`InvalidOperationError: conversion from datetime[ms] to datetime[ns] failed`).
  - `rp.ops.calendar_fourier("d", every="1y", harmonics=1)` on `date(2300, 6, 15)`: **SUCCEEDED** (`sin = 0.2967`, `cos = -0.9550`).
- **A better answer:** Compute `(t - origin).rem_euclid(period)` in `i128` nanoseconds in `rheon-bank/src/ops.rs` with checked `NaiveDate` bounds, and keep native column time units in Python `rp.ops.fourier` instead of forcing `.dt.cast_time_unit("ns")`.

<a id="cc-21"></a>
### CC-21: Python GIL held across `O(state)` serialization and `O(chunk * lags * q²)` native loops in `rheon-py`

- **Kind:** Python concurrency / GIL contention (`rheon-py`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-15`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `crates/rheon-py/src/lib.rs:766-782` (`PyModelBank::__reduce__`), `2557-2642` (`PyBars::{save_bytes, finish}`), `crates/rheon-py/src/class_metrics.rs:97-99` (`PyClassMetrics::update_batch`), `crates/rheon-py/src/gw_metrics.rs:93, 179-181` (`PyGwRunner::{step_per_row, step_summary}`).
- **What happens:** Unlike `PyModelBank::{save, save_bytes, fit_predict, predict}` and `PyBars::{save, feed}`, which detach the Python GIL via `py.detach(|| ...)`, five sibling entry points hold the GIL across unbounded `O(state)` serialization (`pickle.dumps` / `copy.deepcopy` on large banks, `PyBars::save_bytes`/`finish`) and `O(chunk * lags * q²)` native batch loops (`PyClassMetrics::update_batch`, `PyGwRunner::{step_per_row, step_summary}`), freezing concurrent Python/asyncio threads for the full native call duration.
- **Evidence:** Confirmed verbatim across all five call sites in Pass 2 Shard N2.
- **A better answer:** Extract Polars `Series` / read locks before entering `py.detach(|| ...)` in all five entry points, matching the rest of `rheon-py`.

<a id="cc-22"></a>
### CC-22: LightGBM native Rust GBDT adapter (`lgb.rs`) defense-in-depth: `arrow_route` OOB panic & `rows_route` missing `init_score_len` guard

- **Kind:** Rust-internal FFI defense-in-depth (`rheon-polars/gbdt`, not exposed in public Python wheel)
- **Severity:** **Low** *(downgraded from Medium per Stage 2B `BLOCKED_AT_PUBLIC_API` reachability)* | **Since:** In 2.2.0 | **Origin:** Pass 2 Neon Extra-High (`N2-07`, resized by Stage 2B) | **Checked:** `read` *(public Python API absence verified live in Script 1)*
- **Where:** `crates/rheon-polars/src/gbdt/lgb.rs:223-233, 319-333, 474-510, 638-649`.
- **What happens:**
  1. `arrow_route` (`L638-643`) calls `meta.push(&seg, layout, row)?` **before** checking `row + seg.n as u64 > n as u64` (unlike `rows_route` at `L474`). If a non-deterministic `Frames` source yields `> n` rows while `layout.margin.is_some()`, `class_major` panics out-of-bounds instead of returning `wrong_rows(...)`.
  2. `rows_route` (`L495-510`) omits the `init_score_len(n, classes)` 32-bit overflow guard (`IMP-13`, `L319-333`) before `LGBM_DatasetInitStreaming` (`L502`), leaving `rows * classes > i32::MAX` unguarded when `rows <= i32::MAX`.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-07]`):** `hasattr(rp, "gbdt") == False` (native GBDT module is not exposed in the public Python wheel); all three source conditions verified true in `lgb.rs` (`rows_route_has_wrong_rows=True`, `arrow_route_missing_pre_push_guard=True`, `rows_route_missing_init_score_len=True`).
- **A better answer:** Add the `row + seg.n as u64 > n as u64` check before `meta.push` in `arrow_route` and invoke `init_score_len(n as usize, classes as usize)?` before `init_streaming` in `rows_route`.

<a id="cc-23"></a>
### CC-23: Formula AST walker divergence: Python `operators()`/`looks_ahead()` omits `"since"`; Rust `OpNode::trees()`/`Node::collect` omit `since`/`event`

- **Kind:** AST traversal inconsistency (`python/rheon/polars`, `rheon-polars`)
- **Severity:** **Low** | **Since:** In 2.2.0 | **Origin:** Pass 2 Neon Extra-High (`N2-09`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `python/rheon/polars/_formula.py:625-685` (`operators` vs `columns`); `crates/rheon-polars/src/formula.rs:300-308, 1711-1782`.
- **What happens:** Python `_formula.operators(tree)` (`L635`) traverses `("weight", "where", "event")` — omitting `"since"`, even though `_formula.columns(tree)` (`L675`) traverses `("weight", "where", "since", "event")`. Consequently, any formula AST with a nested forward operator inside `params["since"]` is missed by `operators()` and `looks_ahead()`. In Rust, `OpNode::trees()` (`formula.rs:300-308`) omits both `since` and `event`, causing `Node::collect` (`L1711-1725`) to omit `op.since`.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-09]`):** On `["rolling_max", ["col", "x"], {"window_size": 10.0, "since": ["rewm_mean", ["col", "y"], {"half_life": 5.0, "window_size": 5.0}]}]`: `columns(tree) = ['x', 'y']`, `operators(tree) = ['rolling_max']`, **`looks_ahead(tree) = False`** (expected `True`).
- **A better answer:** Include `"since"` in `_formula.py:635` and include `since` and `event` in `OpNode::trees()` as the single authoritative child-tree iterator in `formula.rs`.

<a id="cc-24"></a>
### CC-24: `ewm_profile` re-parses `chrono_tz::Tz` on every row (`1.25x–1.44x` overhead) + post-2.2.0 `budgets.toml` raises & coverage gaps

- **Kind:** Per-row performance waste & benchmark coverage gap (`rheon-polars`, `budgets.toml`)
- **Severity:** **Low** | **Since:** In 2.2.0 (`profile.rs:772`; `budgets.toml` raises After 2.2.0) | **Origin:** Pass 2 Neon Extra-High (`N2-10`) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-polars/src/windows/profile.rs:637-642, 772`; `budgets.toml`.
- **What happens:**
  1. On every row of a zoned `Datetime` column (including `"UTC"`!), `ewm_profile` calls `def.zone.as_deref().map(zone_of)` (`profile.rs:772`), re-parsing the IANA timezone string via `chrono_tz::Tz::from_str` on every row instead of caching `Option<chrono_tz::Tz>` once on `ProfileDef`.
  2. Between `v2.2.0` and `0ab74ae5b`, five core instruction budgets were raised (`multinomial` `+28.5%`, `quantile_refit` `+15.0%`, `ordinal` `+12.0%`, `quantile` `+8.4%`, `huber_k20` `+1.5%`), while `budgets.toml` has **zero** benchmarks covering `ewm_profile`, `with_windows` increments, out-of-order `label_clock` draining, `prior_from` dispatch, or `group_close` refit admission.
- **Evidence (`0ab74ae5b` live run, Script 1 `[N2-10]`):**
  - 1,000,000 rows median (`ewm_profile`, 24 bins): `naive_ns = 0.2267 s`, **`UTC_ns = 0.3273 s (1.44x)`**, **`America/New_York_ns = 0.2838 s (1.25x, +57 ns/row)`**; `budgets.toml` covers `ewm_profile = False`.
- **A better answer:** Cache `#[serde(skip)] parsed_zone: Option<chrono_tz::Tz>` on `ProfileDef` at construction/load time, and add Callgrind budget cases for `with_windows_profile_zoned`, `with_windows_increments_grouped`, `bank_label_clock_ooo`, and `bank_group_close_flag`.

---

<a id="area-4"></a>
## Area 4: Statistical Evaluation & Python Linear-Algebra Toolkits

<a id="cc-25"></a>
### CC-25: `rp.eval.giacomini_white` / `GwState::stat_with` uncentered $\Omega$ caps summary Wald at $n/(L+1)$ and causes 0% EW power at $\alpha=0.01/0.001$ (`INF-01`)

- **Kind:** Statistical test power collapse (`rheon-core`, `python/rheon/polars`; extends standing `INF-01` to infinite EW streams)
- **Severity:** **High** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-02`, refined by Pass 2 N2 & verified by N3) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `crates/rheon-core/src/gw_metrics.rs:274-308, 348-465`; `python/rheon/polars/_eval_compare.py:1388-1404, 1523`.
- **What happens:** `GwState` accumulates the uncentered Newey–West outer-product matrix $\Omega_{\text{unc}}$ of $Z_t = d_t h_t$ without subtracting the sample mean $\bar{Z} = S / W$. Under any non-zero alternative $\mathbb{E}[Z_t] = \mu \neq 0$, the rank-1 bias term $(1 + 2\sum_{\ell=1}^L w_\ell \lambda^\ell)\mu\mu^\top$ lies collinearly along $S$, imposing a hard upper ceiling on the Wald statistic $W = S^\top \Omega_{\text{unc}}^{-1} S$ regardless of signal-to-noise ratio:
  1. **Summary mode (`half_life = None`):** $W_n \le n / (L + 1)$. At `n = 250`, `horizon = 20` (default `lags = 40`), $W_n \le 6.10$, failing even at 5% on a $1000\sigma$ loss differential.
  2. **EW streaming mode (`half_life` set, Pass 2 N2 exact boundary):** `gw_metrics.rs:358-364` gates on `min_df = (q + 1).max(4)` applied to `n_var = q_sum^2 / q4_sum` ($\approx n_{\text{kish}}/2$), so Pass 1's `q=2, hl=20, L=10` is refused upfront (`_check_ew_gate_reachable` demands `hl >= 30.5`) and steady-state EW always clears $\alpha = 0.05$. **However, at $\alpha = 0.01$ and $\alpha = 0.001$, valid emitted `half_life` settings just above the refusal floor permanently saturate below $\chi^2_{0.99}(q)$ even as $T \to \infty$ (0% power forever)!**
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-02]`):**
  - Pass 1 `(q=2, hl=20, L=10)`: refused (`ValueError: half_life=20 can never be read`).
  - N2 `(q=2, hl=31, L=10)` on $1000\sigma$ signal: `nn = 1885`, **`max_gw = steady = 8.8059 < chi2_99(2) = 9.2103`** (**0% power at 1%**).
  - N2 `(q=5, hl=46, L=10)`: `nn = 1800`, **`steady = 13.6611 < chi2_99(5) = 15.0863`** (**0% power at 1%**).
  - Summary `(n=250, q=2, L=40)`: **`gw = 5.9639, p_value = 0.05069`** (fails even 5% on a $1000\sigma$ signal).
- **A better answer:** Maintain the extra $O(L q)$ running lag-weight vectors ($\sum w_t w_{t-\ell} Z_t$, $\sum w_t w_{t-\ell} Z_{t-\ell}$, and scalar $\sum w_t w_{t-\ell}$) so `stat_with` evaluates the algebraically centered $\tilde{\Omega}$ in $O(L q^2)$ single-pass state, paired with fixed-$b$ reference critical values when `lags > 0`.

<a id="cc-26"></a>
### CC-26: `rheon.gram.coef_stats` unguarded `np.linalg.inv` + `np.clip` reports `se == 0.0` on 40%–50% of collinear Grams

- **Kind:** Statistical standard-error falsification (`python/rheon/gram.py`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-07`, confirmed by Pass 2 N2 & N3) | **Checked:** `run` (`REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `python/rheon/gram.py:3331-3359` (`coef_stats`); contrast with `_solve_singular_zero_ridge` (`gram.py:1770-1820`).
- **What happens:** On an exact collinear design (e.g., $x_2 = x_0 + x_1$ evaluated with a ridge fit `rp.gram.solve(g, ridge=0.1)`), IEEE-754 rounding perturbs the zero eigenvalue of centered co-moment matrix $C$ to $\pm 10^{-16}\lambda_{\max}$, so `np.linalg.inv(a_kept)` rarely raises `LinAlgError`. Whenever the rounding perturbation is negative (~40%–50% of streams), `np.diag(inv)` is $\sim -10^{+16}$ and `np.clip(np.diag(inv), 0.0, None)` silently clamps it to **`0.0`**, reporting **`se == 0.0`** (infinite precision) on unidentified collinear slopes, while `dof = n - (len(kept) + absorbed)` also deducts degrees of freedom for zero-eigenvalue columns.
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-07]`):**
  - Across 50 seeded 3-feature collinear Grams (`x2 = x0 + x1`, `ridge = 0.1`): **`20 / 50 (40%)`** reported **`se == 0.0`** (sample: `se = [1801.48, 0.0, 0.0, 0.0]`).
- **A better answer:** Factorize `a_kept` in equilibrated coordinates via `np.linalg.eigh` using the same rank tolerance `tol = d_max * max(k, sqrt(n_eff)) * eps` as `_solve_singular_zero_ridge`, emit `se = nan` / `t = nan` on coordinates loading on null eigenvectors (`d <= tol`), and use `rank = sum(d > tol)` in `dof`.

<a id="cc-27"></a>
### CC-27: `rp.eval.diebold_mariano(..., harvey_correction=True)` applies rectangular HLN factor to Bartlett NW variance (`12.9%` distortion at `n=45, L=10`)

- **Kind:** Finite-sample statistical test mismatch (`python/rheon/polars`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-08`, resized by Pass 2 N2 & Stage 2B) | **Checked:** `run` (`RESIZED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `python/rheon/polars/_eval_compare.py:895-915, 965-977`; `python/rheon/polars/eval.py:3959, 3986-3994, 4748-4763`.
- **What happens:** `_eval_compare.py` multiplies the Bartlett-weighted Newey–West `dm` statistic by Harvey–Leybourne–Newbold's (1997) factor $c_{\text{HLN}}(n, L+1) = \sqrt{(n + 1 - 2h + h(h-1)/n)/n}$ derived for unweighted *rectangular* truncated variance $S_{\text{rect}}$, rather than the Bartlett white-noise expectation factor $\sqrt{1 - (L+1)/n + L(L+2)/(3n^2)}$. In addition, at HLN's nominal `lags = h - 1` (e.g. $h = 2, L = 1$), Bartlett weights lag-1 covariance by `0.5` instead of `1.0`.
  - *Resizing note (Pass 2 N2 & Stage 2B):* Pass 1 missed `_few_rows(lags) = 4 * (lags + 1)` (`eval.py:3959, 3994`), which already nulls Pass 1's `n = 30, L = 10` / `L = 15` examples and prevents the claimed spurious-null regime for `lags >= n / 2`. At the smallest valid emitted size `n = 4(L+1) + 1`, the actual over-shrinkage distortion is **`12.9%`** (not `35.5%`).
- **Evidence (`0ab74ae5b` live run, Script 2 `[C3-08]`):**
  - `n = 30, L = 10`: `dm(no_hln) = None, dm(hln) = None` (nulled by `_few_rows = 44`).
  - `n = 45, L = 10`: `dm(no_hln) = 0.003184`, `dm(hln) = 0.002441`, applied ratio **`0.7666`** vs exact Bartlett factor **`0.8805`** (**`12.9%` downward distortion**).
- **A better answer:** Pair `harvey_correction=True` on Bartlett NW variance with the exact Bartlett finite-sample factor $\sqrt{1 - (L+1)/n + L(L+2)/(3n^2)}$ (keeping `reference="fixed-b"` as the recommended default), or use HLN's unweighted rectangular $\text{MA}(h-1)$ variance when explicit HLN (1997) correction is requested.

<a id="cc-28"></a>
### CC-28: `rheon.corr.shrink` materializes `24 * T * k²` tensors (100+ GB RAM) instead of `O(T k + k²)` BLAS and fails to reject non-finite `r`

- **Kind:** Memory scalability defect & missing input validation (`python/rheon/corr.py`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-13`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `python/rheon/corr.py:590-665` (`shrink`).
- **What happens:**
  1. For Ledoit–Wolf optimal shrinkage (`alpha = None, x = X` of shape `(T, k)`), `corr.py:630-641` materializes three `(T, k, k)` float64 arrays (`24 * T * k^2` bytes — **108 GB RAM** for `T = 50,000, k = 300`, `600 GB` for `T = 100,000, k = 500`), whereas the exact algebraic expansion uses two BLAS `DGEMM` calls in `O(T k + k^2)` memory (`120 MB`, 900x less RAM):
     $$\pi_{ij} = \frac{((d^{\circ 2})^\top d^{\circ 2})_{ij}}{T} - s_{ij}^2, \qquad \theta_{ii,ij} = \frac{((d^{\circ 3})^\top d)_{ij}}{T} - s_{ii} s_{ij}.$$
  2. Unlike `nearest()` (`corr.py:329`), `shrink()` never checks `np.isfinite(s).all()`, silently returning `NaN`-poisoned matrices (even at `alpha = 1.0`, since `0.0 * nan == nan`).
- **Evidence:** Confirmed verbatim at `python/rheon/corr.py:610-665` in Pass 2 Shard N2 (algebraic equivalence verified to `<= 8.5e-14` on `(200, 15)` panels).
- **A better answer:** Validate `np.all(np.isfinite(s))` upfront and replace the `(T, k, k)` broadcast with `d2 = d * d; pi_ij = np.maximum((d2.T @ d2) / t - sam * sam, 0.0)` and `theta = ((d2 * d).T @ d) / t - np.diag(sam)[:, None] * sam`.

<a id="cc-29"></a>
### CC-29: Standing `API-03` (`ewm_profile(stat="quantile")` & Rust `ewm_quantile` hardcode `Fixed(0.0)`) & `API-01` (`ClassMetrics::pr_auc` `+0.003..+0.005` bias)

- **Kind:** Standing statistical accuracy & Rust/Python parity defects (`rheon-polars`, `rheon-core`)
- **Severity:** **Medium** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-14`, confirmed by Pass 2 N2; standing `API-03`/`SKT-02` & `API-01`) | **Checked:** `read`
- **Where:** `crates/rheon-polars/src/windows/profile.rs:557, 579, 593, 611, 745, 1185, 1192`; `crates/rheon-polars/src/formula.rs:313, 1007, 1311, 2058, 2523`; `crates/rheon-core/src/class_metrics.rs:144-160, 483-545`.
- **What happens:**
  1. **`API-03`:** Every `QSide` sketch inside `ewm_profile(stat="quantile")` hardcodes `QuantileCenter::default()` (`Fixed(0.0)`), with no `center` parameter exposed in `ProfileDef` or `rp.ops.ewm_profile`. On series far from zero (e.g., prices near `50,000` with diurnal spread `50`), `0.78%` log-bucket width around `0.0` is `±390` (~8 spreads), erasing the seasonal profile; Rust/TOML `ewm_quantile` formulas lacking `"center": "first"` likewise default to `Fixed(0.0)` while Python defaults to `"first"`.
  2. **`API-01`:** `ClassMetrics::pr_auc` evaluates right-continuous step-function Average Precision on discrete t-digest centroid point masses (`compression = 200.0`), biasing `pr_auc` upward by `+0.003` to `+0.005` regardless of `n`, while the `256 KiB` default cap refuses `compression >= 2000`.
- **Evidence:** Confirmed still unfixed at all cited lines on `0ab74ae5b` in Pass 2 Shard N2.
- **A better answer:** Default `ewm_profile(stat="quantile")` and Rust `ewm_quantile` to `QuantileCenter::First` (versioning `WindowsState` cleanly so legacy states retain `Fixed(0.0)`); integrate piecewise-linear precision-recall across adjacent t-digest cumulative knots in `ClassMetrics::pr_auc`.

<a id="cc-30"></a>
### CC-30: Latent unweighted `_log_loss_sum()` / `/ n` in `eval.py`; missing `bool`/non-integer `lags` guard in `rheon.corr.epps_invert`

- **Kind:** Internal latent weighting bug & input validation omission (`python/rheon`)
- **Severity:** **Low** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-16`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `python/rheon/polars/eval.py:3405, 3455-3580, 3769, 3853`; `python/rheon/corr.py:1656-1697`.
- **What happens:** In `eval.py`, `_log_loss_sum()` takes no `weighted` flag and `_scores` divides `pl.col(_LOG_LOSS) / pl.col("n")` instead of `pl.col("w")` (latent today only because public `rp.eval.metrics()` does not yet expose `weight=`). In `rheon.corr.epps_invert(..., lags=...)`, missing `isinstance(lags, bool) or not isinstance(lags, numbers.Integral)` checks allow `lags=True` to execute silently as `1` and leak raw `TypeError` on `float` lags.
- **Evidence:** Confirmed verbatim at `eval.py:3405, 3538, 3853` and `corr.py:1697` in Pass 2 Shard N2.
- **A better answer:** Thread `weighted` into `_log_loss_sum(weighted)` and divide by `pl.col("w")` in `_scores`; guard `lags` in `epps_invert` with `WrongTypeError` matching `nearest`/`absorption`/`spectral`.

---

<a id="area-5"></a>
## Area 5: Recent `origin/main` Commits (`bf97942..0ab74ae5b`), `PLAN 900–909` Omissions, `origin/mutants-sweep`, and Unmerged Pushed Branches

<a id="cc-31"></a>
### CC-31: `PLAN 900–909` (`594cfd717`) omits post-`v2.2.0` High regression `ROB-01` and released High `ROB-02` from `2.3.0` blockers

- **Kind:** Release-gating triage omission (`docs/records/PLAN.md`)
- **Severity:** **High** | **Since:** After 2.2.0 (`594cfd717`, 2026-12-23) | **Origin:** Pass 1 Carbon High (`C4-01`, confirmed by Pass 2 N1/N2 & live SE verification in N3) | **Checked:** `run` (`ROB-01`/`ROB-02` `REPRODUCED` in [VERIFICATION.md](VERIFICATION.md))
- **Where:** `docs/records/PLAN.md:938, 947-956`; `crates/rheon-core/src/robust.rs:2407-2413, 4473-4489`; `crates/rheon-core/src/huber_refit.rs:146-160`.
- **What happens:** `review-2026-12-23` filed **29 High findings** (**8 `After 2.2.0`**, **21 `In 2.2.0`**). Commit `594cfd717` (`PLAN 900–909`) scheduled 7 of the 8 post-`v2.2.0` Highs (`PLAN 900–905`, `blocks 2.3.0`), 20 of the 21 `In 2.2.0` Highs (`PLAN 906–908`), and scoped `PLAN 909` strictly to Medium and Low findings — completely omitting **`ROB-01`** (`High`, `After 2.2.0` steady-state regression from `PLAN 821`) and **`ROB-02`** (`High`, `In 2.2.0` warm-up-to-500 breach spike). Pre-existing `PLAN 889` (`444fe3221`) is not marked `blocks 2.3.0` and touches neither defect (it only adds an empirical residual-quantile shift during initial `!warm_done` least-squares rows `< 2*k_total`, leaving steady-state `warm_done && aged_rows < k` raw OLS fallback pulls in `ROB-01` and rows `2k..500` in `ROB-02` completely unfixed).
- **Evidence (`0ab74ae5b` live run, Script 3 `[ROB-01 / ROB-02]` + `PLAN.md` audit):**
  - `ROB-01` (`tau = 0.99`, steady-state rows `1000..6000`): `hl = 50` breach **`3.30%`** vs `1.00%` (**`+16.3 SE`**); `hl = 100` breach **`2.12%`** (**`+8.0 SE`**).
  - `ROB-02` (`tau = 0.99`, 100 groups): rows `80..159` breach **`8.24%`** (**`+27.5 SE`** vs `~3%` exact LP), dropping to `1.11%` only after row 500.
- **A better answer:** Add an explicit `blocks 2.3.0` task for `ROB-01` (replace raw OLS fallback rows in `robust.rs:2407-2413` when `warm_done && aged_rows < k` with the bounded majorizer pseudo-row plus a density-aware bandwidth floor under finite `half_life`), and expand `PLAN 889` / `908` to run adaptive doubling refits on `quantile` before row 500 for `ROB-02`.

<a id="cc-32"></a>
### CC-32: Mutation blind spot (99.67% `rheon-polars`, 100% Python/bank/py/codec/cli untested) & `Rls::merge_info` 1,440-mutant 6-tuple starving `--most 1440`

- **Kind:** Verification architecture gap & CI ledger starvation (`.github/workflows/mutants.yml`, `scripts/mutants_ledger.py`, `rheon-core`)
- **Severity:** **High** | **Since:** In 2.2.0 | **Origin:** Pass 1 Carbon High (`C3-05` + `C4-08`, confirmed by Pass 2 N2 against `origin/mutants-sweep` `7523fac20`) | **Checked:** `read`
- **Where:** `.github/workflows/mutants.yml`, `scripts/mutants_ledger.py:173-239`, `docs/TESTING.md:1857-1865`, `crates/rheon-core/src/rls.rs:828-835`, `origin/mutants-sweep:sweep/{run.py, never1.txt, never3.txt, second2.txt}`.
- **What happens:**
  1. **Zero mutation coverage outside `rheon-core` + `span.rs`:** `sweep/run.py:34` hardcodes `cargo test -p rheon-core`, and CI covers only `rheon-core` plus `rheon-polars/src/span.rs` (527 lines = **0.33%** of `rheon-polars`'s 160,481 lines). The remaining **159,954 lines (99.67%)** of `rheon-polars` and **100%** of `rheon-bank` (~2,900 lines), `rheon-py` (4,571 lines), `rheon-cli` (800 lines), `rheon-codec` (317 lines), and `python/rheon` (62,305 lines) have **0% mutation coverage** — explaining how `CC-01`–`CC-10`, `CC-12`, `CC-15`, `CC-17`, `CC-18`, `CC-20`, and `CC-26`–`CC-28` escaped into `main`.
  2. **1,440-mutant single-line tuple explosion (`rls.rs:828:9`):** `Rls::merge_info` returns a 6-tuple `Result<(&[f64], &[Vec<f64>], f64, &[f64], f64, bool), String>`, generating $4 \times 5 \times 3 \times 4 \times 3 \times 2 = \mathbf{1,440}$ function-body stub mutants on a single line (`18.9%` of all `7,610` mutants in `never3.txt`, `92.6%` of `rls.rs`'s `1,555` mutants), consuming 100% of `mutants_ledger.py select --most 1440`'s per-push budget while all 1,440 survive `rheon-core` unit tests because shard-merging is only tested from `rheon-polars`.
  3. **Whole-file advancement starvation & documentation overclaim:** `mutants_ledger.py:173-239` advances a file only when 100% of its changed-line mutants pass with 0 survivors and 0 timeouts, starving high-churn files (`glm.rs` `1,117`, `kalman.rs` `888`, `sarima/est.rs` `887`, `multinomial/fit.rs` `665`, `hoeffding_tree_regressor.rs` `393` — where `kish_t2`'s 71 untested mutants hid the High `C4-03` constant-target split bug!) while `docs/TESTING.md:1857` overstates coverage (*"held to no unlisted survivor since 2026-09-24"*). Additionally, `second2.txt` exposes `3,613` Pass-1 unit-test survivors across older core modules (`ewm_moments.rs`, `clock_hac.rs`, `corrchange.rs`, `dependence.rs`, `ewcov.rs`, `ewclass.rs`, `arf/*`, `dcc/*`), and `never1.txt` holds `5,520+` Shard-3 `rheon-core` infrastructure mutants (`gramfit` `1,896`, `ewm_moments` `1,180`, `clock_hac` `536`, `window.rs` `317`, `clock_kernel.rs` `303`, `gw_metrics.rs` `259`).
- **Evidence:** Full quantitative audit of `origin/mutants-sweep` (`7523fac20`) in [Section 8](#mutants-sweep-breakdown) below.
- **A better answer:** Replace `Rls::merge_info`'s 6-tuple with a named `pub(crate) struct RlsMergeInfo<'a>` (collapsing 1,440 stubs to 0/1) plus a unit test in `rheon-core`; track per-hunk progress in `mutants_ledger.py`; extend mutation sweeps to critical `rheon-polars` (`stream/**`, `bank/{closes,drain,fit,learned,prior,total}.rs`, `windows_frame.rs`) and `rheon-bank` (`ops.rs`) modules; and qualify `docs/TESTING.md:1857`.

<a id="cc-33"></a>
### CC-33: Unrecorded x86-64 ABBA regressions (`holt` `+13%..+18%`, `gmm` tied `+17%`) & stranded `test_isotonic.py` ULP fix beside Linux-breaking `zz_htr_count.rs`

- **Kind:** Unmerged cross-CPU performance diagnostics & test-portability stranding (unmerged remote branches)
- **Severity:** **Low** | **Since:** In 2.2.0 (`42a573447`, `6fee6f2f2`, `586f4c7c2`, `6386673f6` pre-date `v2.2.0`) | **Origin:** Pass 1 Carbon High (`C4-09`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `origin/delegate/2026-12-11` (`6386673f6`, `docs/records/DELEGATION-2026-12-11.md §6.7.3`); `origin/handoff/fix-main-1213` (`586f4c7c2`, `tests/test_isotonic.py` & `crates/rheon-bench/examples/zz_htr_count.rs`).
- **What happens:**
  1. `origin/delegate/2026-12-11` (`6386673f6`) recorded two genuine x86-64 ABBA regressions (2-layout pinned EPYC runs, 0 misaligned symbols) that arm64 missed and that were never recorded on `main`: `holt` horizon-loop split (`+12.9%..+13.6%` without horizons, `+17.9%..+18.2%` with 3 horizons; corroborating `DEC-09`'s `+34%` Linux instruction budget over `2.0.0`) and `gmm(covariance_type="tied")` at `k=5, K=4` (`+16.7%..+16.9%`, `+340–352 ns/row`).
  2. `origin/handoff/fix-main-1213` (`586f4c7c2`) strands a valid `0.5 * math.ulp(float(exact))` non-AVX2 `tanh` flake fix in `tests/test_isotonic.py` inside the same WIP commit as a Linux-breaking macOS-only `unsafe` `proc_pid_rusage` scratch file `crates/rheon-bench/examples/zz_htr_count.rs` (`29` lines, marked `"drop before merge"`).
- **Evidence:** Verified directly via `git show` on `6386673f6` and `586f4c7c2` in Pass 1 Shard 4 and Pass 2 Shard N2.
- **A better answer:** Cherry-pick only `tests/test_isotonic.py` from `586f4c7c2` (dropping `zz_htr_count.rs`) and record the x86-64 `holt` and small-`k` `gmm(tied)` regressions in `PLAN.md` performance follow-ups.

<a id="cc-34"></a>
### CC-34: Incomplete cross-model `label_clock` late-row contract after `PLAN 885`: `Conformal::cover`, `selection::fold`, and 7 models' warm-up sums (`PLAN 889, 890, 895–898`)

- **Kind:** Fragmented cross-model `label_clock` late-row invariant (`rheon-core`, `rheon-polars`)
- **Severity:** **Low** | **Since:** In 2.2.0 *(partial `PLAN 885` fix landed After 2.2.0 in `f3fbf1013`/`729bf4e21`)* | **Origin:** Pass 1 Carbon High (`C4-10`, confirmed by Pass 2 N2) | **Checked:** `read`
- **Where:** `crates/rheon-core/src/conformal.rs:581`, `crates/rheon-polars/src/stream/selection.rs:40-56`, `docs/records/PLAN.md:938-946` (`PLAN 889, 890, 895, 896, 897, 898`).
- **What happens:** `PLAN 885` (`f3fbf1013`, `729bf4e21`, Rule 5 `#99`–`#100`) repaired out-of-order `label_clock` step weights in `Conformal` and gate sums in `Glm`, leaving three sibling inconsistencies open at `0ab74ae5b`:
  1. `selection::fold` ages late rows by the fit's `half_life` rather than `selection_half_life` (`PLAN 898`, visible in `tests/test_glm_se_gate.py:1112` skipping `h == 8`, and compounded by `CC-12`'s `+1.0` `R` inflation).
  2. `Conformal::cover` (`conformal.rs:581`) still weights realized `coverage_*` by `own * λ^a` rather than `own`, over-reporting empirical coverage when large misses settle late (`PLAN 896`).
  3. Warm-up / frozen-scale sums in `quantile`, `pa`, `sgd`, `ftrl`, `drift.rs` (`PageHinkley`), `krls` (`w_unit`), and `kmeans` (`w_long`, `start_w`) still count late rows at `1` instead of `λ^a` (`PLAN 889`, `PLAN 890`).
- **Evidence:** Confirmed against `0ab74ae5b` source and `PLAN.md:938-946` in Pass 1 Shard 4 and Pass 2 Shard N2.
- **A better answer:** Consolidate `PLAN 889`, `890`, `896`, `898` together with `CC-11` and `CC-12` into one unified `label_clock` late-row contract sweep rather than trickle-patching Rule 5 exceptions `#101+` one accumulator at a time.

---

<a id="commit-delta-ledger"></a>
## 6. Complete 30-Commit Delta Ledger (`bf97942..0ab74ae5b`) & `2026-12-23` -> `2026-12-25` Reconciliation Matrix

Between `origin/docs/review-2026-12-23`'s baseline (`bf979427b`, 2026-12-23) and `origin/main` (`0ab74ae5b`, 2026-12-23), **30 commits** landed (`13,421` diff lines across `52` tracked files; `SCHEMA_VERSION = 76`, `RELEASED_SCHEMA_VERSIONS = &[61, 62, 63, 64, 67, 72, 75]`, Rule 5 exceptions `#98`–`#100`, equivalent mutants `501`, tolerated mutants `116` in `111` entries).

### 6.1 Chronological 30-Commit Delta Ledger (`bf97942..0ab74ae5b`)

| # | Commit | Author / Co-Author | Task / Scope | Non-Blob Diff Summary & Audit Verdict |
|---:|---|---|---|---|
| 01 | `850233cd5` | Opus 5.6 | `PLAN 886` (Rule 5 `#98`) | Removed `if m.cfg().constraint.is_some() { return false; }` in `any_model.rs:264` so bounded `ewridge` under `prior_from` reads unbounded prior noise gate; added `EwRidge::unjudged_slots()`, `name_unread_fits()`, `ready_at.rs` check, `v75`/current `bank_bounded_prior` fixtures. **Introduces `CC-04` edge bugs.** |
| 02 | `97206bfc5` | Sonnet 5.6 | `PLAN 546` (12 mutants) | Added Rust unit tests in `glm/mutant_tests.rs`, `held_median_tests.rs`, `multinomial/review_tests.rs`, `quantile_refit_tests.rs`. Test-only; sound. |
| 03 | `35fe48c66` | Sonnet 5.6 | `PLAN 546` (4 mutants) | Added `tobit/refit_tests.rs`; refined `multinomial/review_tests.rs`; recorded `500`th equivalent & `116`th tolerated mutant (`multinomial.rs::step_row_into`). Sound. |
| 04 | `6ece0413e` | Opus 5.6 | `PLAN 886`, `893`, `894` | Updated `CHANGELOG.md` & `STATE-CONTINUATION.md`; added `bounded_prior.rs` tests; filed `PLAN 893` (equality `edf`) & `PLAN 894` (short-`half_life` gate). Sound. |
| 05 | `0428e4b20` | Opus 5.6 | Merge `bf97942` | Clean merge of `main` (`bf979427b`) into `PLAN 886` branch. |
| 06 | `efdff00d6` | Opus 5.6 | `PLAN 886`, `893` | Line-wrapped `#98` in `STATE-CONTINUATION.md`; added `eq.py` measurement to `PLAN 893` (`half_life=8, k=12`: 0 served). |
| 07 | `4772369fc` | Opus 5.6 | `PLAN 886` | Added `calibration` to served-row diagnostics moving under `PLAN 886` in `CHANGELOG.md` & `STATE-CONTINUATION.md`. |
| 08 | `f3fbf1013` | Opus 5.6 | `PLAN 885` (Conformal) | Added transient `#[serde(skip)] late: HeldRow` to `Conformal` & `SignedConformal`, `update_against_late`, `count_late_row`, `own / w_mean` step, and `if w > 0.0` `0/0` guard in `cover()`; `501`st equivalent mutant. Arithmetic sound; `coverage_*` still uses aged weight (`CC-34`). |
| 09 | `b9131d127` | Opus 5.6 | `PLAN 886` (`v72`) | Added `v72/bank_bounded_prior.rs` from `v2.1.0` & `EwRidge::below_in_sample_floor()` so `ready_at.rs` respects `v2.1.0`'s `min_weight = k_total` floor on unjudged `v72` slots. |
| 10 | `f9e45950a` | Opus 5.6 | `PLAN 885` (Rule 5 `#99`) | Regenerated `bank_conformal_auto` & `bank_label_clock` current fixtures; added `conformal_own_step.rs` continuation bounds (`2.5e-4`/`1e-4` on `v72`/`v75`); recorded `#99`; filed `PLAN 895` & `896`. |
| 11 | `5cf25d35a` | Opus 5.6 | `PLAN 885` (docs) | Split one >35-word sentence in `docs/DIAGNOSTICS.md:773`. |
| 12 | `6b14abf28` | Opus 5.6 | `PLAN 592` | Switched `scripts/mutants_ledger.py::git()` to raw `bytes` so Windows CRLF does not corrupt `git mktree` filenames; added unit test. Sound. |
| 13 | `6c9ec8ef9` | Opus 5.6 | Merge `6b14abf28` | Clean merge of Windows `mutants_ledger.py` fix. |
| 14 | `5bfcaf4eb` | Opus 5.6 | `CLAUDE.md` Rule 5 count | Bumped `CLAUDE.md:211` Rule 5 count `Ninety-seven` -> `Ninety-eight`. |
| 15 | `3d3a31ca5` | Opus 5.6 | Merge `PLAN 885` conformal | Merged `5cf25d35a` into `5bfcaf4eb`. |
| 16 | `607acccd5` | Sonnet 5.6 | Merge `5bfcaf4eb` | Synced `mutants-tests-2026-12-23` worker branch. |
| 17 | `729bf4e21` | Opus 5.6 | `PLAN 885` (`glm` half, `#100`) | Added `own_size::terms(weight, late)` with `#[cold]` `terms_late`; updated `Glm::step_row_into` (`glm.rs:4804-4850`) for `w_target_d2`, `w_target_sq`, `tweedie_pos`; drafted `#100`; filed `PLAN 897`. Math & fast path sound. |
| 18 | `9cce4b573` | Sonnet 5.6 | `PLAN 546` (cost tests) | Added `#[cfg(test)]` `FACTORS_HELD`/`FACTORS` counters + `glm/cost_tests.rs` & `tobit/cost_tests.rs`. Zero release impact. |
| 19 | `2202b42bd` | Sonnet 5.6 | `PLAN 546` (cost tests) | Added `#[cfg(test)]` `GATE_COUNTS` (`rls.rs`) & `MAD_REBUILDS` (`stats/signed.rs`) cost tests. Zero release impact. |
| 20 | `90d83afa9` | Sonnet 5.6 | `PLAN 546` (cost tests) | Added `#[cfg(test)]` `EXACT_PASSES_TAKEN` & `CG_PRODUCTS` in `multinomial/fit.rs` + `multinomial/cost_tests.rs`. Zero release impact. |
| 21 | `89cb8eec0` | Sonnet 5.6 | `PLAN 546` (cost tests) | Added `expectile/cost_tests.rs` & `tobit/cost_tests.rs`; widened `due` to `pub(super)` in `tobit/refit.rs:190`. Zero release behavioral change. |
| 22 | `06f1f508b` | Opus 5.6 | Merge `PLAN 885` `glm` | Clean merge of `729bf4e21` into `3d3a31ca5`. |
| 23 | `8c4d36949` | Opus 5.6 | `PLAN 885` (`#100` grant, `898`) | Recorded owner grant of Rule 5 `#100`; bumped `CLAUDE.md:211` to `One hundred exceptions`; filed `PLAN 898` (`selection::fold` aging). |
| 24 | `d0bedea5b` | Sonnet 5.6 | `PLAN 546` (comments) | Wrapped doc comments in `glm/cost_tests.rs` and `tobit/cost_tests.rs`. |
| 25 | `594cfd717` | Opus 5.6 | `PLAN 900 to 909` | Filed `PLAN 900–909` ingesting `review-2026-12-23`. **Omitted High `ROB-01` (post-`v2.2.0` regression) & `ROB-02` (`CC-31`).** |
| 26 | `1cb6792a4` | Opus 5.6 | `PLAN 888` design | Committed `PLAN 888` design (`write_ready_coefs` waits for parent `max_error_inflation`). **Off-row `bank/drain.rs:166` lacks feature row `x`; interacts with `PLAN 894` ([CC-03](#cc-03) / [MOD-01](MODELS.md#mod-01)).** |
| 27 | `d151dff3b` | Opus 5.6 | `PLAN 901, 904, 907` designs | Committed designs for `901` (unaged latched gate on `kalman`/`rls`), `904` (`tr(V(diag p - pp'))/2 <= max_se^2/8`), `907` (penalised robust LR + output excess loss). **`904` contradicts `§11a` & fails (`712x` off in live run); `901` breaks post-gap gating — see [MOD-02](MODELS.md#mod-02), [MOD-11](MODELS.md#mod-11), [MOD-29](MODELS.md#mod-29).** |
| 28 | `75ca04c69` | Opus 5.6 | Merge `PLAN 546` tests | Merged `d0bedea5b` into `d151dff3b` (merge conflict briefly reverted `docs/TESTING.md` count to `500`). |
| 29 | `de7a0fc90` | Opus 5.6 | `PLAN 910` | Filed `PLAN 910` (`held_median.rs:509`: `w_lt(0.0)` returns `w_eq(m) >= half` at `MAD == 0`, triggering $O(n \log n)$ fallback `75 µs` vs `0.21 µs`). **Diagnosis verified exact** (refuting Pass 1 `C1-08`). |
| 30 | `0ab74ae5b` | Opus 5.6 | `docs/TESTING.md` | Restored `docs/TESTING.md:1861` equivalent-mutant count to `501` (matching `scripts/mutants_equivalent.toml`). |

**Rule 5 exceptions `#98`–`#100` audit:** All three preserve untouched `v61..v75` frozen fixture bytes (`#98` adds `v72`/`v75` `bank_bounded_prior` fixtures; `#99` bounds `v72`/`v75` conformal continuation within `2.5e-4`/`1e-4`; `#100` affects out-of-order decayed `glm` `label_clock` only). `PLAN 910` (`de7a0fc90`) is verified exact against `held_median.rs:487-516` (the treap fast path works for all `MAD > 0` and falls back only at `MAD == 0` where `w_lt(0.0) = W(e == m) >= half`).

### 6.2 `2026-12-23` -> `2026-12-25` (`0ab74ae5b`) Reconciliation Summary

- **Runtime fixes landed in `bf97942..0ab74ae5b`:** **`0 / 123` findings fixed in code.** (All 6 headline standing High defects re-tested live in Script 3 — `SLV-01` `22.93 SE`, `FLT-01` `75.80 SE`, `GRA-01`/`GRA-02` `65.82 SE`, `SLV-02` `3.96 SE`, `ROB-01` `+16.3 SE`, `ROB-02` `+27.5 SE` — reproduce at full magnitude.)
- **Explicitly named/scheduled in `PLAN 900–909`:** `43 / 123` (`27 / 29` High, `14 / 63` Medium, `2 / 31` Low).
- **Unscheduled or generic `909` umbrella only:** `80 / 123`, including **2 High (`ROB-01`, `ROB-02`)** completely omitted (`CC-31`).

| Severity | Total (`2026-12-23`) | Fixed in Code (`bf97942..0ab74ae5b`) | Explicitly Named in `PLAN 900–909` | Committed Design in `PLAN.md` | Unscheduled / Generic `909` Only |
|---|---:|---:|---:|---:|---:|
| **High** | 29 (`8` post-2.2.0, `21` in 2.2.0) | **0** | **27** (`900–908`) | **12** (`900`: 1; `901`: 1 [flawed]; `904`: 1 [flawed]; `907`: 9) | **2 (`ROB-01` post-2.2.0!, `ROB-02`)** |
| **Medium** | 63 (`2` post-2.2.0, `45` in 2.2.0, `16` undated) | **0** | **14** (`903`: 1, `906`: 8, `907`: 3, `909`: 2) | **3** (`GAR-06`, `ARM-06`, `MOM-04` under `907`) | **49** (generic `909` count only) |
| **Low** | 31 (`5` post-2.2.0, `4` in 2.2.0, `22` undated) | **0** | **2** (`CLS-04` in `904`, `GAR-08` in `907`) | **2** (`CLS-04` doc fix, `GAR-08` under `907`) | **29** (generic `909` count only) |
| **All** | **123** | **0** | **43** | **17** | **80** |

### 6.3 Complete 123-Finding `2026-12-23` -> `2026-12-25` Reconciliation Matrix

| # | ID | `2026-12-23` File | Sev | In 2.2.0 | Fixed @ `0ab74ae5b`? | Explicit `PLAN` Task | `2026-12-25` Status & Notes |
|---:|---|---|---|---|---|---|---|
| 1 | `SLV-01` | `MODELS.md` | High | `yes` | No | `PLAN 906` | Stands (**live run `22.93 SE`**); umbrella stub only |
| 2 | `SLV-02` | `MODELS.md` | High | `yes` | No | `PLAN 908` | Stands (**live run `3.96 SE`**); umbrella stub only |
| 3 | `SLV-03` | `MODELS.md` | Medium | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 4 | `SLV-04` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 5 | `SLV-06` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 6 | `SLV-08` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 7 | `SLV-07` | `MODELS.md` | Low | `yes` | No | Generic `909` | Stands; unscheduled |
| 8 | `ROB-01` | `MODELS.md` | High | `no` | No | **OMITTED (`CC-31`)** | Stands (**live run `+16.3 SE` / `+8.0 SE`**); omitted from `900–909`, untouched by `889` |
| 9 | `ROB-02` | `MODELS.md` | High | `yes` | No | **OMITTED (`CC-31`)** | Stands (**live run `+27.5 SE`**); omitted from `900–909`, `889` covers `< 2k` warm-up only |
| 10 | `ROB-03` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 11 | `ROB-04` | `MODELS.md` | Low | `no` | No | Generic `909` | Stands; unscheduled |
| 12 | `ROB-05` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 13 | `FLT-01` | `MODELS.md` | High | `yes` | No | `PLAN 908` | Stands (**live run `75.80 SE`, max `777.01 SE`**); umbrella stub only |
| 14 | `FLT-02` | `MODELS.md` | High | `no` | No | `PLAN 901` | Stands; `PLAN 901` unaged-latch design flawed (see [MOD-02](MODELS.md#mod-02)) |
| 15 | `FLT-03` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; root cause corroborated in `discount_factors_with_f` (`tr(P) > cap/f²`) |
| 16 | `FLT-04` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 17 | `FLT-05` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 18 | `GLX-01` | `MODELS.md` | High | `no` | No | `PLAN 900` | Stands; 1-line direction only (`hysteresis without refit`) |
| 19 | `GLX-02` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 20 | `GLX-03` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 21 | `GLX-05` | `MODELS.md` | Low | `no` | No | Generic `909` | Stands; unscheduled |
| 22 | `GLX-06` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 23 | `GLX-07` | `MODELS.md` | Low | `no` | No | Generic `909` | Stands; unscheduled |
| 24 | `CLS-01` | `MODELS.md` | High | `no` | No | `PLAN 904` | Stands; `PLAN 904` contradicts `§11a` & fails (`712x` off in live run; see [MOD-11](MODELS.md#mod-11)) |
| 25 | `CLS-02` | `MODELS.md` | High | `yes` | No | `PLAN 908` | Stands; umbrella stub only |
| 26 | `CLS-03` | `MODELS.md` | Medium | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 27 | `CLS-04` | `MODELS.md` | Low | `no` | No | `PLAN 904` | Stands; sidecar on flawed `PLAN 904` |
| 28 | `GRA-01` | `MODELS.md` | High | `yes` | No | `PLAN 906` | Stands (**live run `slope=0.216` vs `1.500`**); umbrella stub only |
| 29 | `GRA-02` | `MODELS.md` | High | `yes` | No | `PLAN 906` | Stands (**live run `65.82 SE` @ `1e-4`**); umbrella stub only |
| 30 | `GRA-04` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` principle committed |
| 31 | `GRA-05` | `MODELS.md` | High | `no` | No | `PLAN 902` | Stands; stub only |
| 32 | `GRA-03` | `MODELS.md` | Medium | `-` | No | `PLAN 906` | Stands; umbrella stub only |
| 33 | `GRA-06` | `MODELS.md` | Medium | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 34 | `GRA-07` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands (opt-in `scale_drift_factor` exists; default frozen) |
| 35 | `GRA-08` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 36 | `FRS-01` | `MODELS.md` | High | `no` | No | `PLAN 903` | Stands; expanded by `N1-09` (`sgt` variance inversion & scale break) |
| 37 | `FRS-02` | `MODELS.md` | High | `no` | No | `PLAN 903` | Stands; expanded by `N1-09` |
| 38 | `FRS-03` | `MODELS.md` | Medium | `no` | No | `PLAN 903` | Stands; stub only |
| 39 | `FRS-04` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 40 | `FRS-05` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands (**live run `181.7x` MAE worse at `w=1e-3`**; elevated to High as [MOD-19](MODELS.md#mod-19)) |
| 41 | `FRS-06` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands (**live run `59.9x` MAE worse at `w=1e-4`**; elevated to High as [MOD-20](MODELS.md#mod-20)) |
| 42 | `FRS-08` | `MODELS.md` | Medium | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 43 | `FRS-07` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 44 | `GAR-01` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands (also related to `PLAN 734`) |
| 45 | `GAR-02` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` principle committed |
| 46 | `GAR-03` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` principle committed |
| 47 | `GAR-04` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` principle committed |
| 48 | `GAR-05` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` principle committed |
| 49 | `GAR-06` | `MODELS.md` | Medium | `yes` | No | `PLAN 907` | Stands; `PLAN 907` QML kurtosis caveats noted in [MOD-29](MODELS.md#mod-29) |
| 50 | `GAR-07` | `MODELS.md` | Low | `yes` | No | Generic `909` | Stands; unscheduled |
| 51 | `GAR-08` | `MODELS.md` | Low | `no` | No | `PLAN 907` | Stands; sidecar on `907` |
| 52 | `HFQ-01` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 53 | `HFQ-02` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 54 | `HFQ-03` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 55 | `HFQ-04` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 56 | `HFQ-05` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 57 | `HFQ-06` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 58 | `MOM-01` | `MODELS.md` | High | `yes` | No | `PLAN 908` | Stands; umbrella stub only |
| 59 | `MOM-02` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 60 | `MOM-03` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 61 | `MOM-04` | `MODELS.md` | Medium | `-` | No | `PLAN 907` | Stands; `PLAN 907` principle |
| 62 | `MOM-05` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 63 | `MOM-06` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 64 | `MOM-07` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 65 | `MOM-08` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 66 | `ARM-01` | `MODELS.md` | High | `no` | No | `PLAN 905` | Stands (**live run `3.44x` worse MSE than lag-1**; root cause in `em.rs`) |
| 67 | `ARM-02` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; corroborated in `sarima/est.rs::Run::gate` |
| 68 | `ARM-03` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` principle |
| 69 | `ARM-04` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 70 | `ARM-05` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 71 | `ARM-06` | `MODELS.md` | Medium | `no` | No | `PLAN 907` | Stands; corroborated in `sarima/est.rs::Run::gate` |
| 72 | `ARM-07` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 73 | `CHG-01` | `MODELS.md` | High | `yes` | No | `PLAN 908` | Stands (also `PLAN 752`) |
| 74 | `CHG-02` | `MODELS.md` | High | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 75 | `CHG-03` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 76 | `CHG-04` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands (`hmm.rs:163, 352` unscaled `transition_prior`) |
| 77 | `CHG-05` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 78 | `CHG-06` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 79 | `CHG-07` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 80 | `INF-01` | `MODELS.md` | High | `yes` | No | `PLAN 908` | Stands & **expanded to EW 0%-power trap (`CC-25`, live run verified)** |
| 81 | `INF-02` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 82 | `INF-03` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands (`PLAN 885` changed late-row step only, not in-order tail convergence) |
| 83 | `INF-04` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 84 | `INF-05` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 85 | `SKT-01` | `MODELS.md` | High | `yes` | No | `PLAN 907` | Stands; `PLAN 907` even/odd split leaks lag-1 correlation (see [MOD-29](MODELS.md#mod-29)) |
| 86 | `SKT-02` | `MODELS.md` | High | `yes` | No | `PLAN 906` | Stands (`CC-29` / `API-03`) |
| 87 | `SKT-03` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 88 | `SKT-04` | `MODELS.md` | Medium | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 89 | `SKT-05` | `MODELS.md` | Medium | `yes` | No | Generic `909` | Stands (`CC-29` / `API-03`) |
| 90 | `SKT-07` | `MODELS.md` | Medium | `-` | No | Generic `909` | Stands (related to `PLAN 752`) |
| 91 | `SKT-06` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 92 | `SKT-08` | `MODELS.md` | Low | `-` | No | Generic `909` | Stands (part of systemic raw `w * w` family in [MOD-33](MODELS.md#mod-33)) |
| 93 | `DEC-02` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands (only `quantile` warm-up partly overlapped by `PLAN 889`) |
| 94 | `DEC-03` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands (related to `PLAN 894`) |
| 95 | `DEC-07` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 96 | `DEC-09` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands (corroborated by `CC-24` & `CC-33`) |
| 97 | `DFL-08` | `CROSS-CUTTING.md` | Low | `yes` | No | Generic `909` | Stands; unscheduled |
| 98 | `OUT-12` | `CROSS-CUTTING.md` | Low | `yes` | No | Generic `909` | Stands; unscheduled |
| 99 | `TST-01` | `CROSS-CUTTING.md` | Medium | `yes` | No | `PLAN 906` | Stands; umbrella stub only |
| 100 | `TST-02` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 101 | `TST-03` | `CROSS-CUTTING.md` | Medium | `-` | No | Generic `909` | Stands; unscheduled |
| 102 | `ARC-05` | `CROSS-CUTTING.md` | Medium | `-` | No | `PLAN 906` | Stands; umbrella stub only |
| 103 | `ARC-07` | `CROSS-CUTTING.md` | Medium | `yes` | No | `PLAN 909` | Stands (named first in `PLAN 909` triage placeholder) |
| 104 | `RUL-02` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 105 | `RUL-03` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 106 | `STA-02` | `CROSS-CUTTING.md` | Medium | `yes` | No | `PLAN 909` | Stands (**live run `9/65` damaged loads**, elevated to High **`CC-13`**) |
| 107 | `STA-03` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 108 | `STA-06` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 109 | `STA-05` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands (**expanded into `CC-08`**) |
| 110 | `STA-07` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 111 | `API-01` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands (**tracked in `CC-29`**) |
| 112 | `API-02` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 113 | `SPD-01` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 114 | `SPD-02` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands (related to `PLAN 738`) |
| 115 | `SPD-03` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands (`breaks::TwinFit::wald` `~10.7 k³` flops/row) |
| 116 | `SPD-04` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 117 | `SPD-07` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands (related to `PLAN 759`; compounded by `CC-01`) |
| 118 | `SPD-08` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |
| 119 | `SPD-10` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands (corroborated by `CC-24`) |
| 120 | `HOT-01` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 121 | `HOT-02` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 122 | `HOT-03` | `CROSS-CUTTING.md` | Medium | `yes` | No | Generic `909` | Stands; unscheduled |
| 123 | `HOT-05` | `CROSS-CUTTING.md` | Low | `-` | No | Generic `909` | Stands; unscheduled |

---

<a id="branches-audit"></a>
## 7. Recent Pushed Branches & Local Checkout Audit

| Branch / Checkout | Tip SHA (Date) | Ahead of `origin/main` | Merge Base | Status & Actionable Delta vs `origin/main` (`0ab74ae5b`) |
|---|---|---:|---|---|
| `origin/mutants-sweep` | `7523fac20` (2026-12-25) | `9` | `0ab74ae5b` | Scratch CI sweep branch (`not for merging`; rewrites `mutants.yml` + adds `103k` lines of txt lists). Yielded High `C4-03`, Medium `C4-06`, and High `CC-32` (`never3.txt` `7,610` & `second2.txt` `3,613`). Do **not** merge. |
| `origin/docs/review-2026-12-23` | `0a8c82fa3` (2026-12-23) | `1` | `bf979427b` | Whole-project review record (`10,926` lines; not for merging). Reconciled in [Section 6](#commit-delta-ledger): `0/123` fixed in code at `0ab74ae5b`, `2` High omitted (`CC-31`). |
| `origin/handoff-2026-12-22` | `2e1497f99` (2026-12-22) | `1` | `750ed1d77` | `HANDOFF.md` (`127` lines). All 5 Wave-5 items landed (`PLAN 864`, `802`, `789`, `825`/`826`/`887`, `794(2)`). **Still open:** `PLAN 840` (`dynamic_factor` AR(1) errors), **untracked `Bars::finish()` order bug (`CC-17`)**, parked owner decisions (`D4`, `D6`, `D7`, `D11`, `D15`, `D16`, `U1–U4`), and near-260 KB file caps (`lasso.rs` `259,716 B`, `cases/mod.rs` `259,108 B`, `ewridge/tests.rs` `257,182 B`, `stream.rs` `256,829 B`, `bocpd.rs` `256,722 B`). |
| `origin/docs/review-2026-12-11` | `96b680457` (2026-12-14) | `5` | `ecf36f0a4` | Archive branch (`docs/records/REVIEW-2026-12-11*.md`, `8` files, `25,958` lines; intentionally off `main` per `test_plan_references.py:138`). Re-verified by `review-2026-12-23` (`61` fixed, `14` partial, `29` stand, `4` worse, `5` N/A). |
| `origin/delegate/2026-12-11` | `6386673f6` (2026-12-14) | `26` | `585e183e4` | Docs/records coordination branch (zero Rust/Python code diffs; sibling `origin/delegate/breaks-factor` `e996bdae7` is merged). `§6.7.3` contains unrecorded x86-64 ABBA regressions on `holt` (`+13%..+18%`) and `gmm(tied)` (`+17%`, `CC-33`), plus `§6.7.5` `breaks-factor` ABBA timings. |
| `origin/handoff/notes-2026-12-13` | `57babd1f8` (2026-12-13) | `3` (orphan) | `none` | Orphan `.claude/coord/*` archive (`1,916` files, `472,951` lines; `"Not for merging"`). All indexed tracks subsequently merged or superseded. |
| `origin/handoff/workflow-slot-reuse` | `6cc19c484` (2026-12-13) | `1` | `4184e8599` | Single unmerged `PLAN.md` commit adding `PLAN 743` (neighbour-only RBF). **Superseded & landed:** `PLAN 743` & `810` are `[x]` in `PLAN-INDEX.md:693,740`; remaining fixed-bandwidth half is open `PLAN 830`. |
| `origin/handoff/fix-main-1213` | `586f4c7c2` (2026-12-12) | `1` | `6f4b9bb49` | Unmerged WIP commit containing (1) valid `0.5 * math.ulp` non-AVX2 `tanh` slack fix in `tests/test_isotonic.py` (`CC-33`) and (2) Linux-breaking scratch macOS `unsafe` `crates/rheon-bench/examples/zz_htr_count.rs` (`29` lines, `"drop before merge"`). Cherry-pick only `tests/test_isotonic.py`. |
| `origin/hgilde-patch-1` | `790aaa2c5` (2026-12-17) | `0` (**MERGED**) | `790aaa2c5` | **Already merged** into `origin/main` via `401b10bd3`. Stale remote ref left for owner deletion (`HANDOFF.md` D7). |
| `origin/docs/review-2026-12-05`, `origin/vm-tools/perf-586`, `origin/handoff/perf-586` | `01ffd3215`, `07e2a47a5`, `fe87c332b` (Dec 4–5) | `1`, `6`, `3` | `143eb1f23` | Historical `v2.1.0`-era review & `PLAN 586` benchmark harness branches; superseded by `review-2026-12-11` and `review-2026-12-23`. |
| Local `/home/hgilde/rheon` (`main`) | `25b77206d` (2026-11-24) | `1` ahead, `2,487` behind | `13f5ffe4b` | Historical Nov 24 doc commit (`REVIEW-2026-11-24.md`), empty `git stash`. **Confirmed: zero newer uncommitted or unpushed code sits locally.** |

---

<a id="mutants-sweep-breakdown"></a>
## 8. `origin/mutants-sweep` (`7523fac20`) Deep Quantitative Breakdown

`origin/mutants-sweep` (`7523fac20`, pushed 2026-12-25, 9 commits ahead of `0ab74ae5b`, marked `"not for merging"`) runs a two-pass `cargo-mutants` sweep **exclusively over `crates/rheon-core`** (`sweep/run.py:34` hardcodes `cargo test -p rheon-core`): Pass 1 runs each mutant's own module unit tests (`--lib`), and Pass 2 queues survivors (`second*.txt`) against integration & module-filtered `model_contract` tests.

### 8.1 Sweep File Inventory & Set Relationships

| File on `origin/mutants-sweep` | Commit Added | Unique Mutants | Crate | Exact Role & Set Relationships |
|---|---|---:|---|---|
| `sweep/list.txt` | `957632736` (Dec 23) | `3,197` | `rheon-core` | Initial prototype sweep (`0` overlap with `never1.txt` / `never3.txt`) |
| `sweep/never1.txt` | `d4768492a` (Dec 23) | `75,704` | `rheon-core` | Full-crate mutants outside recent changed-line runs (`never1b`, `second1`, `second2` are strict subsets) |
| `sweep/never1b.txt` | `51d05a44e` (Dec 24) | `6,210` | `rheon-core` | Re-run of 21 `never1.txt` shards that aborted pre-flight on `dist_fit`'s source-reading test (`100% ⊂ never1.txt`) |
| `sweep/second1.txt` | `0e51bbd2e` (Dec 24) | `595` | `rheon-core` | Early Pass-1 unit-test survivors queued for Pass-2 integration tests (`100% ⊂ never1.txt`) |
| `sweep/second2.txt` | `b557c07b5` (Dec 24) | `3,613` | `rheon-core` | Full Pass-1 unit-test survivors of `never1.txt` + `never1b.txt` queued for Pass-2 `model_contract` (`100% ⊂ never1.txt`) |
| `sweep/never2.txt` | `d4768492a` (Dec 23) | `6,542` | `rheon-core` | First snapshot of untested changed-line ledger mutants (`4,576` shared with `never3.txt`; `1,966` cleared Dec 23–25) |
| **`sweep/never3.txt`** | **`7523fac20` (Dec 25)** | **`7,610`** | **`rheon-core`** | **Canonical Dec 25 untested changed-line ledger across 20 files / 9 modules (`7,610/7,610` exact line match at `0ab74ae5b`, `0` OOB; `+3,034` newly added over `never2.txt`)** |

### 8.2 All 9 Modules & 20 Files in `sweep/never3.txt` (`7,610` Untested Mutants at `0ab74ae5b`)

`7,610` mutants span `3,590` distinct `(file, line, col)` AST sites: **`5,081` (`66.8%`) non-stub algorithmic/boundary/logical mutants** across `3,098` sites and **`2,529` (`33.2%`) function-body return stubs** across `492` sites (`1,440` of which are `Rls::merge_info`'s single 6-tuple line `rls.rs:828:9`).

| Module | Module Total | File (`crates/rheon-core/src/...`) | Total | Non-Stub | Fn-Stub | Highest-Risk Untested Subsystems |
|---|---:|---|---:|---:|---:|---|
| **`glm`** | **1,712** | `glm.rs` | 1,117 | 945 | 172 | `guard_root` (128), `step_row_into` (80), `prox_learn` (79), `dispersion_read` (60), `restore` (55 — `C4-06`), `GlmRefit::fits` (48) |
| | | `glm/adaptive.rs` | 227 | 212 | 15 | `Glm::adaptive_check` (128), `deletion_move`, `bulk_settled` |
| | | `glm/level.rs` | 173 | 165 | 8 | `Level::identified` (142 — corroborates `GLX-01`), `Level::sound` |
| | | `glm/cadence.rs` | 140 | 135 | 5 | `Glm::cadence_row` (54) |
| | | `glm/curvature.rs` | 55 | 40 | 15 | Curvature re-evaluation & bounds |
| **`rls`** | **1,555** | `rls.rs` | 1,555 | 102 | **1,453** | **`Rls::merge_info` (`1,440` 6-tuple stubs @ `828:9` — `CC-32`)**, `solve_gram_in` (35), `downdate` (8) |
| **`multinomial`** | **1,367** | `multinomial/fit.rs` | 665 | 558 | 107 | `exact_scale` (88), `Problem::fit` (38), `Problem::row` (32), CG preconditioning |
| | | `multinomial.rs` | 494 | 354 | 140 | `check_restored` (91 — `C4-06`), `levels_placed` (40), `PartialEq::eq` (33) |
| | | `multinomial/start.rs` | 208 | 189 | 19 | `leverage` (51), `try_start`, `renormalize` (`C4-06`) |
| **`kalman`** | **931** | `kalman.rs` | 888 | 751 | 137 | `discount_factors_with_f` (152 — `FLT-03`), `step_as` (90), `predict` (81), `prior_quad` (65), `MatvecSymLanes` (56) |
| | | `kalman/gate.rs` | 43 | 40 | 3 | `GateSums::fits`, `retention`, `bound_gate_into` (`FLT-02`) |
| **`sarima`** | **887** | `sarima/est.rs` | 887 | 749 | 138 | `Run::gate` (100 — `ARM-02`/`06`), `fit` (78), `Run::slot` (60), `Est::buffer` (51), `spreads` (36 — `N1-05`) |
| **`sgt`** | **494** | `sgt/classifier.rs` | 211 | 143 | 68 | `learn_into` (38), `softmax_into` (19), `sigmoid` (17), `score_into` (16) |
| | | `sgt.rs` | 155 | 123 | 32 | `validate_sgt_common` (45), `SgtTree::has_shape` (36), `SgtTree::route` (10) |
| | | `sgt/regressor.rs` | 126 | 65 | 61 | `learn_into` (23), `validate` (10), `sound` (9), `predict_into` (9) |
| | | `sgt/columns.rs` | 2 | 2 | 0 | Column indexing |
| **`hoeffding_tree_regressor`** | **393** | `hoeffding_tree_regressor.rs` | 393 | 303 | 90 | **`kish_t2` (71 — live `C4-03` High bug!)**, `RegTree::attempt_split` (62), `has_shape` (40) |
| **`holt`** | **160** | `holt.rs` | 138 | 122 | 16 | `step_row_into` (26), `forecasts_into` (22), `line_fit_gains` (19), `predict` (18) |
| | | `holt/ets.rs` | 22 | 11 | 11 | `fixed_gain` (8), `decay` (3) |
| **`fm`** | **111** | `fm.rs` | 111 | 72 | 39 | `FmCfg::validate` (31), `Fm::check_restored` (14), `sigmoid` (10) |
| **Total** | **7,610** | **20 files** | **7,610** | **5,081** | **2,529** | |

### 8.3 Operator-Class Distribution (`sweep/never3.txt`) & `second2.txt` Survivors

| Operator Class (`never3.txt`) | Count | Share | Dominant Mutations |
|---|---:|---:|---|
| Function-body return stubs | `2,529` | `33.2%` | `Result/Option/tuple/Vec::leak` (`1,654`), numeric const (`360`), untyped (`289`), bool (`127`), `()` (`99`) |
| Binary arithmetic / bitwise | `2,505` | `32.9%` | `* -> +` (`599`), `* -> /` (`592`), `+ -> *` (`282`), `+ -> -` (`281`), `/ -> %` (`198`), `/ -> *` (`198`) |
| Comparison boundary | `1,231` | `16.2%` | `> -> >=` (`218`), `> -> <` (`210`), `> -> ==` (`205`), `== -> !=` (`156`), `>= -> <` (`84`), `!= -> ==` (`80`) |
| Logical connective | `570` | `7.5%` | `&& -> ||` (`394`), `|| -> &&` (`176`) |
| Compound assignment | `442` | `5.8%` | `+= -> -=` (`147`), `+= -> *=` (`147`), `-= -> +=`, `*= -> /=` |
| Boolean negation deletion (`delete !`) | `283` | `3.7%` | Guard & finiteness polarity inversions |
| Unary minus / match arm / struct field | `50` | `0.7%` | `delete -` (`29`), `delete match arm` (`17`), `delete field` (`4`) |

- **`sweep/second2.txt` (`3,613` Pass-1 unit-test survivors across older modules):** Led by `corrchange.rs` (`403`), `dependence.rs` (`377`), `ewcov.rs` (`326`), `dependence/mi.rs` (`277`), `calibration/clock_hac.rs` (`264`), `ewclass.rs` (`234`), `arf/classifier.rs` (`178`), `arf/regressor.rs` (`146`), `dcc/fit.rs` (`145`), and `ewm_moments.rs` (`134` — directly overlapping `CC-13`/`STA-02`). Top non-stub surviving functions include `CorrChange::sequential_stats` (`96`), `UpperRowsCorrLanes::with_simd` (`92` — inactive CPU dispatch tiers), `Monitoring::rebuild` (`76`), `ClockHac::try_update` (`69`), and `Summary::merge` (`53`).
- **Shard-3 `rheon-core` infrastructure mutants in `never1.txt` (`5,520+`):** `gramfit/*` (`1,896`), `ewm_moments` (`1,180`), `calibration/clock_hac.rs` (`536`), `window.rs` (`317`), `clock_kernel.rs` (`303`), `gw_metrics.rs` (`259` — overlapping `CC-25`), `gaps.rs` (`201`), `exact.rs` (`172`), `clock.rs` (`51`), `drift.rs` (`36`), `clock_span.rs` (`19`), `class_metrics.rs` (`19`), `since.rs` (`18`), `clock_drift.rs` (`13`).

---

<a id="falsified-cross-cutting"></a>
## Cross-cutting claims falsified during Pass 2 (Neon Extra-High) and live execution

The following Pass 1 (Carbon High) claims and sub-claims were refuted by Pass 2 Neon Extra-High source verification or Stage 2B live execution on `0ab74ae5b`, and are **excluded** from the canonical `CC-01`–`CC-34` counts:

1. **`C1-02` `ModelBank.load()` crash claim (`FALSIFIED` statically & live):**
   - *Claimed (Pass 1 Shard 1):* Out-of-order `label_clock` settlements deliver non-monotone timestamps `(39.0, 38.0)` into `ClockHac` / `ClockKernel` / `ClockBuckets` and crash `ModelBank.load()` with `has_shape` monotonicity failure.
   - *Refutation:* `crates/rheon-polars/src/stream/label_delay.rs:1170-1248` sorts pending labels by non-decreasing `row.label` and stamps released calibration residuals with monotone settlement time `adv.stamp` (or trigger time `read_at` when `window_size` is active), never out-of-order feature time `row.stamp`. Live Script 3 (`[FALSIFIED C1-02]`) ran Pass 1's exact reproduction: `ModelBank.save_bytes() -> load_bytes()` **succeeded cleanly (`rows_fed = 41`)**. The actual bugs are settlement-time HAC overlap distortion ([MOD-46](MODELS.md#mod-46) & [CC-14](#cc-14)) and the direct `rheon-core` one-sided `dt_ratio` footgun ([CC-14](#cc-14)).
2. **`C3-10` Python `calendar_fourier` post-2262 crash sub-claim (`FALSIFIED` statically & live):**
   - *Claimed (Pass 1 Shard 3):* `rp.ops.calendar_fourier("d", "1y", 2)` crashes with Polars nanosecond cast overflow on `date(2300, 6, 15)`.
   - *Refutation:* `python/rheon/polars/_fourier.py:409` passes `keep_unit=True` to `_wall(...)`. Live Script 3 (`[FALSIFIED C3-10]`) confirmed `rp.ops.calendar_fourier("d", every="1y", harmonics=1)` on `2300-06-15` **succeeded cleanly** (`sin = 0.2967, cos = -0.9550`). Only `rp.ops.fourier` (`keep_unit=False`) and Rust `rheon-bank/src/ops.rs` (`wrapping_mul` / `i64` overflow) are defective ([CC-20](#cc-20)).
3. **`C3-18` non-existent `SendPtr(*mut Stream)` in `bank/total.rs` (`FALSIFIED` statically):**
   - *Claimed (Pass 1 Shard 3):* `crates/rheon-polars/src/bank/total.rs:339-363` uses an unnecessary `unsafe` `SendPtr(*mut Stream)` wrapper for Rayon `par_iter` over `IndexMap` entries.
   - *Refutation:* `grep -rn "SendPtr" crates/` returns **0 matches** across the entire repository at `0ab74ae5b`. The only `unsafe` in `bank/total.rs` is macOS `sysctlbyname("hw.memsize")` (`L48, 61`). Complete verified workspace `unsafe` inventory at `0ab74ae5b`: `0` `unsafe` blocks in `rheon-core`, `rheon-py`, `rheon-bank`, `rheon-codec`, and `rheon-load`; `rheon-polars` uses `unsafe` only in `bank/total.rs:48,61`, `gbdt/{libs,lgb,xgb}.rs` (C-ABI FFI), `atomic.rs:570`, `runner.rs:1978`, and test-only `env.rs`; `rheon-cli` uses `unsafe` only in `src/main.rs:49,71,655`.
4. **`C1-08` primary claim of swapped `w_lt`/`w_le` & 100% dead treap fast path in `held_median.rs` (`FALSIFIED` statically):**
   - *Claimed (Pass 1 Shard 1):* Non-existent `weight_left_at` swapped `w_lt`/`w_le` so 100% of `Tree::centered_mad` calls fell back to $O(n \log n)$ sort even when `MAD > 0`, and `Tree::rescale()` unnecessarily cleared `self.exact = false`.
   - *Refutation:* Actual `weight_left_past` / `weight_right_past` (`held_median.rs:357-382, 486-521`) are **not** swapped; the $O(\log n)$ two-pointer `half_reach` fast path succeeds for every `MAD > 0` case and fails **only** at `MAD == 0` (`best == 0.0`, where `w_lt(0.0) = W(e == m) >= half`), completely vindicating `PLAN 910` (`de7a0fc90`). Clearing `exact = false` in `Tree::rescale()` is mathematically required for soundness once existing weights are scaled by $2^{-512}$.
5. **Cross-cutting sub-claims blocked at the public API or resized during Stage 2B live execution:**
   - `C3-01`: `drift_action="reset"` beside `label_clock` is explicitly refused (`spec/label_clock.rs:190`), and `cusum` does not false-fire on `d == 0.0` (retained in [CC-12](#cc-12) for `adwin`/`kswin`/`ddm` false flags, `EwAutoCorr` sign flip, and `selection::fold` `2.86x` `R` inflation).
   - `C3-02`: Pass 1's `q=2, hl=20, L=10` is refused upfront (`_check_ew_gate_reachable`), and EW steady state always clears $\alpha = 0.05$ (retained in [CC-25](#cc-25) for EW $\alpha = 0.01/0.001$ 0%-power saturation and summary-mode `n/(L+1)` ceiling).
   - `C3-08`: Pass 1's `n=30, L=10/15` examples and `lags >= n/2` null claims are already nulled by `_few_rows = 4*(L+1)` (retained in [CC-27](#cc-27) at exact `12.9%` distortion at `n=45, L=10`).
   - `N2-02`: `ew_class` `0/0 = NaN` poisoning is blocked via `ModelBank` because `weight == 0.0` exits at `label = None` before dividing by `f[0]` (retained in [CC-11](#cc-11) for `lasso` `load_bytes()` crash and silent late-row drops).
   - `N2-05`: Part (b) flag-only close without `"idle"` is already cleanly refused by `ModelBank.skip_learned` (retained in [CC-06](#cc-06) for zero-weight new-group boundary double-learning).
   - `N2-07`: Native LightGBM GBDT adapter is not exposed in the public Python wheel (`hasattr(rp, "gbdt") == False`; downgraded to Low Rust-internal defense-in-depth in [CC-22](#cc-22)).
